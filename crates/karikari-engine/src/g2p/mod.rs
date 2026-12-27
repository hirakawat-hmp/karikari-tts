//! Japanese G2P frontend: text normalization, word segmentation with the bundled dictionary,
//! accent phrases, and `ja-l1-1` token conversion.
//!
//! A clause is split into the words with the lowest total cost (a word unigram and class bigram
//! model, as in MeCab). The classes also say where accent phrases begin and how the accents of
//! joined words combine, following the rules of Open JTalk.

pub mod dict;
pub mod number;
pub mod rules;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use dict::{AccentKind, EDGE, WordClass, kana_char};
pub use dict::{DictError, Dictionary, Word};
use karikari_core::g2p::katakana_phrases_to_chibi_input;
use number::{
    NumberPhrase, change_digit, change_sounds, mora_count, read_day_or_people, read_number,
};

/// Costs of text that is not in the dictionary, in units of 1/4 bit like all costs.
const UNKNOWN_KATAKANA: (u32, u32) = (56, 8);
const UNKNOWN_LETTERS: (u32, u32) = (56, 4);
const UNKNOWN_HIRAGANA: u32 = 90;
const UNREADABLE: u32 = 200;
const NUMBER: u32 = 20;

fn is_hiragana(c: char) -> bool {
    matches!(c, 'ぁ'..='ゖ')
}

fn is_katakana(c: char) -> bool {
    matches!(c, 'ァ'..='ヶ' | 'ー')
}

fn to_katakana(c: char) -> char {
    if is_hiragana(c) { char::from_u32(c as u32 + 0x60).unwrap_or(c) } else { c }
}

/// A word that may start at some character of a clause.
struct Node<'a> {
    start: usize,
    class: u8,
    reading: Reading<'a>,
}

enum Reading<'a> {
    Word(&'a Word),
    /// Text that is not in the dictionary: katakana and accent nucleus.
    Kana(String, u8),
    Number(Vec<NumberPhrase>),
}

/// The cheapest way to a character boundary that ends with a word of some context.
#[derive(Clone, Copy)]
struct Path {
    cost: u32,
    node: u32,
    before: u8,
}

const NO_PATH: Path = Path { cost: u32::MAX, node: 0, before: 0 };

/// An accent phrase while its words are being joined.
struct Phrase {
    kana: String,
    morae: usize,
    accent: usize,
    /// Whether the nucleus is still at the end of the phrase, where `ます` and `ない` can move it.
    movable: bool,
    last: WordClass,
}

/// Splits a clause without punctuation into its words of the lowest total cost, each with the
/// context of the word before it.
#[optimize(speed)]
fn segment<'a>(clause: &[char], dict: &'a Dictionary) -> Vec<(Node<'a>, usize)> {
    // Characters outside the Basic Multilingual Plane are in no word, so any other one will do.
    let units: Vec<u16> =
        clause.iter().map(|&c| u16::try_from(u32::from(c)).unwrap_or(0xFFFF)).collect();
    let contexts = dict.num_contexts;
    let mut nodes: Vec<Node<'a>> = Vec::new();
    let mut best = vec![NO_PATH; (clause.len() + 1) * contexts];
    best[EDGE] = Path { cost: 0, node: 0, before: 0 };

    for start in 0..clause.len() {
        let (done, open) = best.split_at_mut((start + 1) * contexts);
        let paths = &done[start * contexts..];
        if paths.iter().all(|p| p.cost == u32::MAX) {
            continue;
        }
        let mut add = |len: usize, class: u8, cost: u32, reading: Reading<'a>| {
            let context = usize::from(dict.classes[usize::from(class)].context);
            let link = |before: usize| u32::from(dict.links[before * contexts + context] & 0x7F);
            let (before, cost) = paths
                .iter()
                .enumerate()
                .filter(|(_, p)| p.cost != u32::MAX)
                .map(|(before, p)| (before, p.cost + link(before) + cost))
                .min_by_key(|&(_, cost)| cost)
                .unwrap_or((EDGE, u32::MAX));
            let slot = &mut open[(len - 1) * contexts + context];
            if cost < slot.cost {
                *slot = Path { cost, node: nodes.len() as u32, before: before as u8 };
                nodes.push(Node { start, class, reading });
            }
        };
        dict.for_each_prefix(&units[start..], |len, word| {
            add(len, word.class, word.cost.into(), Reading::Word(word));
        });
        let rest = &clause[start..];
        if let Some((len, phrases)) = read_number(rest) {
            add(len, dict.number_class, NUMBER, Reading::Number(phrases));
        }
        let after_month = start > 0 && clause[start - 1] == '月';
        // Not in the middle of a number.
        if (start == 0 || read_number(&clause[start - 1..]).is_none())
            && let Some((len, phrases)) = read_day_or_people(rest, after_month)
        {
            add(len, dict.unknown_class, NUMBER / 2, Reading::Number(phrases));
        }
        let run = |is: fn(char) -> bool| rest.iter().take_while(|&&c| is(c)).count();
        let c = rest[0];
        let mut unknown = |len: usize, cost: u32, kana: String, accent: usize| {
            add(len, dict.unknown_class, cost, Reading::Kana(kana, accent as u8));
        };
        if is_katakana(c) {
            let len = run(is_katakana);
            let kana: String = rest[..len].iter().collect();
            // Loanwords mostly fall after the third mora from the end.
            let accent = mora_count(&kana).saturating_sub(2).max(1);
            unknown(len, UNKNOWN_KATAKANA.0 + UNKNOWN_KATAKANA.1 * len as u32, kana, accent);
        } else if c.is_ascii_alphabetic() {
            let len = run(|c| c.is_ascii_alphabetic());
            let kana: String = rest[..len].iter().map(|&c| letter_name(c)).collect();
            let accent = mora_count(&kana).saturating_sub(1).max(1);
            unknown(len, UNKNOWN_LETTERS.0 + UNKNOWN_LETTERS.1 * len as u32, kana, accent);
        } else if is_hiragana(c) {
            unknown(1, UNKNOWN_HIRAGANA, String::from(to_katakana(c)), 0);
        } else {
            unknown(1, UNREADABLE, String::new(), 0);
        }
    }

    // Walk back from the end along the cheapest path.
    let mut words = Vec::new();
    let mut end = clause.len();
    let last = &best[end * contexts..];
    let to_edge = |(context, p): &(usize, &Path)| {
        p.cost.saturating_add((dict.links[context * contexts + EDGE] & 0x7F).into())
    };
    let mut context = last.iter().enumerate().min_by_key(to_edge).map_or(EDGE, |(i, _)| i);
    while end > 0 {
        let path = best[end * contexts + context];
        words.push((path.node as usize, usize::from(path.before)));
        end = nodes[path.node as usize].start;
        context = path.before.into();
    }
    words.reverse();
    // The nodes of a path are in ascending order.
    let mut nodes = nodes.into_iter().enumerate();
    words
        .into_iter()
        .filter_map(|(index, before)| Some((nodes.find(|(i, _)| *i == index)?.1, before)))
        .collect()
}

/// Reads a clause without punctuation as accent phrases of katakana and nucleus.
#[optimize(size)]
fn read_clause(clause: &[char], dict: &Dictionary) -> Vec<(String, u8)> {
    let mut phrases: Vec<Phrase> = Vec::new();
    for (node, before) in segment(clause, dict) {
        let class = dict.classes[usize::from(node.class)];
        let context = usize::from(class.context);
        let mut joins = dict.links[before * dict.num_contexts + context] & 0x80 != 0;
        let after_prefix = phrases.last().is_some_and(|p| p.last.prefix != 0);
        let mut push = |mut kana: String, accent: usize, joins: bool, surface: &str| {
            if kana.is_empty() {
                return;
            }
            let Some(phrase) = phrases.last_mut().filter(|_| joins) else {
                phrases.push(Phrase {
                    morae: mora_count(&kana),
                    kana,
                    accent,
                    movable: accent > 0,
                    last: class,
                });
                return;
            };
            let counted = phrase.last.number && class.counter;
            if counted {
                change_digit(&mut phrase.kana, surface);
                kana = change_sounds(&mut phrase.kana, &kana);
                phrase.morae = mora_count(&phrase.kana);
            }
            // 円 and 年 make a number flat, except after 千 and 万.
            let flat = counted
                && matches!(surface, "円" | "年")
                && phrase.kana != "セン"
                && !["イチ", "マン", "オク"].iter().any(|end| phrase.kana.ends_with(end));
            phrase.join(&kana, accent, class);
            if flat {
                phrase.accent = 0;
                phrase.movable = false;
            }
        };
        match node.reading {
            Reading::Word(word) => {
                let kana: String = word.pron.iter().map(|&k| kana_char(k)).collect();
                let surface = String::from_utf16_lossy(&word.surface);
                push(kana, word.accent.into(), joins, &surface);
            }
            Reading::Kana(kana, accent) => push(kana, accent.into(), joins, ""),
            Reading::Number(parts) => {
                // Only a prefix like 第 is read in one breath with a number.
                joins = joins && after_prefix;
                for (kana, accent) in parts {
                    push(kana, accent.into(), joins, "");
                    joins = false;
                }
            }
        }
    }
    phrases.into_iter().map(Phrase::finish).collect()
}

impl Phrase {
    #[optimize(size)]
    fn join(&mut self, kana: &str, own: usize, class: WordClass) {
        let size = self.morae;
        let before = self.accent;
        let mut accent = match self.last.prefix {
            0 => {
                let rule = class.rules[usize::from(self.last.category)];
                let target =
                    (size + if rule.own { own } else { 0 }).saturating_add_signed(rule.add.into());
                match rule.kind {
                    AccentKind::IfFlat if before == 0 => target,
                    AccentKind::IfAccented if before != 0 => target,
                    AccentKind::Set => target,
                    AccentKind::Flatten => 0,
                    AccentKind::LastMora => {
                        // アイ is one long sound, so its second mora cannot fall.
                        let mut end = self.kana.chars().rev();
                        let glide = end.next() == Some('イ')
                            && end
                                .next()
                                .is_some_and(|c| "アカサタナハマヤラワガザダバパャァ".contains(c));
                        size - usize::from(glide)
                    }
                    _ => before,
                }
            }
            2 if own == 0 => size + 1,
            4 if own == 0 => before,
            1 | 2 | 4 if own > 0 => size + own,
            _ => 0,
        };
        if before > 0 {
            if class.pull > 0 && self.movable {
                accent = size + usize::from(class.pull) - 1;
            } else {
                self.movable = accent != before;
            }
        } else {
            self.movable = accent > 0;
        }
        self.accent = accent;
        self.kana.push_str(kana);
        self.morae += mora_count(kana);
        self.last = class;
    }

    #[optimize(size)]
    fn finish(self) -> (String, u8) {
        let morae: Vec<char> =
            self.kana.chars().filter(|c| !"ァィゥェォャュョヮ".contains(*c)).collect();
        let mut accent = if self.accent <= morae.len() { self.accent } else { 0 };
        // The pitch falls after a full mora, not after a long vowel, ッ or ン.
        while accent > 1 && matches!(morae[accent - 1], 'ー' | 'ッ' | 'ン') {
            accent -= 1;
        }
        (self.kana, accent as u8)
    }
}

fn letter_name(c: char) -> &'static str {
    const NAMES: [&str; 26] = [
        "エー",
        "ビー",
        "シー",
        "ディー",
        "イー",
        "エフ",
        "ジー",
        "エイチ",
        "アイ",
        "ジェー",
        "ケー",
        "エル",
        "エム",
        "エヌ",
        "オー",
        "ピー",
        "キュー",
        "アール",
        "エス",
        "ティー",
        "ユー",
        "ブイ",
        "ダブリュー",
        "エックス",
        "ワイ",
        "ゼット",
    ];
    NAMES[usize::from(c.to_ascii_lowercase() as u8 - b'a') % 26]
}

/// Converts Japanese text to `ja-l1-1` `(token_ids, stress)`. Without a dictionary only kana,
/// letters and numbers can be read.
#[optimize(size)]
pub fn text_to_chibi_input(text: &str, dict: Option<&Dictionary>) -> (Vec<u16>, Vec<i8>) {
    let kana_only;
    let dict = match dict {
        Some(dict) => dict,
        None => {
            kana_only = Dictionary::kana_only();
            &kana_only
        }
    };
    let text = rules::write_out_numbers(&rules::normalize_text(text));
    let mut phrases: Vec<(String, u8, Option<&str>)> = Vec::new();
    let mut clause: Vec<char> = Vec::new();
    let mut last_mark = None;
    for c in text.chars().map(|c| c.to_ascii_lowercase()).chain(['。']) {
        if c.is_alphanumeric() || matches!(c, 'ー' | '々' | '〇' | 'ゝ' | 'ゞ') {
            clause.push(c);
            continue;
        }
        let read = read_clause(&clause, dict);
        if !read.is_empty() {
            last_mark = None;
        }
        phrases.extend(read.into_iter().map(|(kana, accent)| (kana, accent, None)));
        clause.clear();
        if matches!(c, '、' | '。' | ',' | '.' | '!' | '?' | '〜' | '~' | '…' | ':' | ';' | '\n')
        {
            if let Some(phrase) = phrases.last_mut() {
                phrase.2 = Some("_");
            }
            last_mark = last_mark.or(match c {
                '?' => Some("?"),
                '!' => Some("!"),
                _ => None,
            });
        }
    }
    let borrowed: Vec<(&str, u8, Option<&str>)> =
        phrases.iter().map(|(kana, accent, pause)| (kana.as_str(), *accent, *pause)).collect();
    katakana_phrases_to_chibi_input(&borrowed, last_mark)
}

#[cfg(test)]
mod tests {
    use super::*;
    use karikari_core::g2p::CHIBI_SYMBOLS;

    fn symbols(text: &str, dict: Option<&Dictionary>) -> String {
        let (ids, stress) = text_to_chibi_input(text, dict);
        assert_eq!(ids.len(), stress.len());
        ids.iter().map(|&i| CHIBI_SYMBOLS[usize::from(i)]).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn words_are_joined_into_accent_phrases() {
        let dict = dict::tests::small_dictionary();
        let read = |text: &str| read_clause(&text.chars().collect::<Vec<_>>(), &dict);
        assert_eq!(read("今日は天気"), [("キョーワ".into(), 1), ("テンキ".into(), 1)]);
        assert_eq!(read("今日は三本"), [("キョーワ".into(), 1), ("サンボン".into(), 3)]);
        assert_eq!(symbols("今日は、天気？", Some(&dict)), "<bos> ky o o w a _ t e N k i ? <eos>");
    }

    #[test]
    fn unknown_text_is_read_or_skipped() {
        assert_eq!(symbols("テスト。", None), "<bos> t e s U t o _ <eos>");
        assert_eq!(symbols("ＡＢ", None), "<bos> e e b i i _ <eos>");
        assert_eq!(symbols("「あ！」", None), "<bos> a ! <eos>");
        assert_eq!(symbols("あ!あ", None), "<bos> a _ a _ <eos>");
        assert_eq!(symbols("𠮷", None), "<bos> _ <eos>");
        assert_eq!(symbols("", None), "<bos> _ <eos>");
    }
}
