//! Compact word dictionary (`KKGD` version 2).
//!
//! Every word has a surface, a pronunciation, an accent nucleus, a class and a cost. A class says
//! what a word may follow (its row and column in a table of costs) and how it changes the accent of
//! the word before it. Costs are negative log2 probabilities in units of 1/4 bit.
//!
//! Layout: magic `b"KKGD"`, version `u16`, number of contexts `u8`, number of classes `u8`, class of
//! unknown words `u8`, class of numbers `u8`, number of words `u32` (little-endian), then one
//! range-coded stream of the class records, the cost table and the words sorted by surface. The
//! whole dictionary is decoded once when it is loaded.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use karikari_core::rangecoder::{BitCoder, Decoder, Encoder, PROB_INIT, Prob};

pub const MAGIC: [u8; 4] = *b"KKGD";
pub const VERSION: u16 = 2;
const HEADER_LEN: usize = 14;
/// The context of the start and the end of a clause.
pub const EDGE: usize = 0;
const MAX_LEN: usize = 15;
/// Katakana `ァ`..=`ー` are stored as `1..=92`.
const KANA_BASE: u32 = 0x30A0;
const KANA_CONTEXTS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictError {
    BadMagic,
    UnsupportedVersion(u16),
    Truncated,
    Corrupt,
}

impl fmt::Display for DictError {
    #[optimize(size)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => f.write_str("not a KKGD dictionary"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported KKGD version {v}"),
            Self::Truncated => f.write_str("KKGD dictionary is truncated"),
            Self::Corrupt => f.write_str("KKGD dictionary is damaged"),
        }
    }
}

impl core::error::Error for DictError {}

/// How a word that joins the accent phrase before it changes the accent nucleus of the phrase.
/// `size` is the number of morae before the word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccentRule {
    pub kind: AccentKind,
    /// The nucleus is `size + add`, plus the nucleus of the word itself when `own` is set.
    pub add: i8,
    pub own: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AccentKind {
    /// The phrase keeps its accent.
    #[default]
    Keep,
    /// Only a phrase without a nucleus gets one.
    IfFlat,
    /// Only a phrase with a nucleus gets a new one.
    IfAccented,
    Set,
    Flatten,
    /// The nucleus goes to the last mora before the word.
    LastMora,
}

impl AccentRule {
    pub const fn to_bits(self) -> u8 {
        self.kind as u8 | (self.own as u8) << 3 | ((self.add + 8) as u8) << 4
    }

    pub const fn from_bits(bits: u8) -> Option<Self> {
        let kind = match bits & 7 {
            0 => AccentKind::Keep,
            1 => AccentKind::IfFlat,
            2 => AccentKind::IfAccented,
            3 => AccentKind::Set,
            4 => AccentKind::Flatten,
            5 => AccentKind::LastMora,
            _ => return None,
        };
        Some(Self { kind, add: (bits >> 4) as i8 - 8, own: bits & 8 != 0 })
    }
}

/// A group of words that behave the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WordClass {
    /// Row and column in the cost table.
    pub context: u8,
    /// Which of `rules` the next word uses: 0 after a noun, 1 a verb, 2 an adjective, 3 the rest.
    pub category: u8,
    /// A counter such as `本`, which changes its sound after a number.
    pub counter: bool,
    pub number: bool,
    /// For prefixes, how the accent of the next word is kept (1: moved along, 2: moved along or on
    /// its first mora, 3: none, 4: moved along if there is one). 0 for all other words.
    pub prefix: u8,
    /// `n + 1` when the word pulls a nucleus right before it to its own mora `n` (`ます`, `ない`).
    pub pull: u8,
    pub rules: [AccentRule; 4],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    pub surface: Vec<u16>,
    /// Katakana codes, see [`Word::kana`].
    pub pron: Vec<u8>,
    pub accent: u8,
    pub class: u8,
    pub cost: u8,
}

impl Word {
    /// Returns `None` when a character is outside the Basic Multilingual Plane, a pronunciation has
    /// a character that is not katakana, or one of them is empty or too long.
    #[optimize(size)]
    pub fn new(surface: &str, pron: &str, accent: u8, class: u8, cost: u8) -> Option<Self> {
        let surface: Vec<u16> =
            surface.chars().map(|c| u16::try_from(u32::from(c)).ok()).collect::<Option<_>>()?;
        let pron: Vec<u8> = pron.chars().map(kana_code).collect::<Option<_>>()?;
        let lengths_fit =
            (1..=MAX_LEN).contains(&surface.len()) && (1..=4 * MAX_LEN).contains(&pron.len());
        (lengths_fit && accent <= 15).then_some(Self { surface, pron, accent, class, cost })
    }
}

fn kana_code(c: char) -> Option<u8> {
    matches!(c, 'ァ'..='ヶ' | 'ー').then(|| (u32::from(c) - KANA_BASE) as u8)
}

/// The katakana for a code of [`Word::pron`].
pub fn kana_char(code: u8) -> char {
    char::from_u32(KANA_BASE + u32::from(code)).unwrap_or('ー')
}

/// The code of the katakana that a surface character stands for, or 0 when it is not kana.
fn surface_kana(c: u16) -> u8 {
    match c {
        0x3041..=0x3096 => (c - 0x3040) as u8,
        0x30A1..=0x30F6 | 0x30FC => (c - 0x30A0) as u8,
        _ => 0,
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Dictionary {
    pub unknown_class: u8,
    pub number_class: u8,
    pub classes: Vec<WordClass>,
    pub num_contexts: usize,
    /// `[num_contexts, num_contexts]`: cost of a context after another one in the low 7 bits, and in
    /// the high bit whether the second word joins the accent phrase of the first.
    pub links: Vec<u8>,
    /// Sorted by surface.
    pub words: Vec<Word>,
}

struct Models {
    shared: Vec<Prob>,
    length: Vec<Prob>,
    delta_bits: Vec<Prob>,
    delta: Vec<Prob>,
    high: Vec<Prob>,
    low: Vec<Prob>,
    pron: Vec<Prob>,
    class: Vec<Prob>,
    accent: Vec<Prob>,
    cost: Vec<Prob>,
}

impl Models {
    #[optimize(size)]
    fn new() -> Self {
        let probs = |contexts: usize, bits: u32| vec![PROB_INIT; contexts << bits];
        Self {
            shared: probs(16, 4),
            length: probs(16, 4),
            delta_bits: probs(4, 5),
            delta: probs(17, 3),
            high: probs(2, 8),
            low: probs(256, 8),
            pron: probs(KANA_CONTEXTS, 7),
            class: probs(256, 8),
            accent: probs(16, 4),
            cost: probs(4, 8),
        }
    }
}

fn context(probs: &mut [Prob], context: usize, bits: u32) -> &mut [Prob] {
    &mut probs[context << bits..(context + 1) << bits]
}

/// Codes one word, given the word before it. When it decodes, `word` is ignored.
#[optimize(speed)]
fn code_word<C: BitCoder>(c: &mut C, m: &mut Models, prev: &[u16], word: &Word) -> Option<Word> {
    let shared = prev.iter().zip(&word.surface).take_while(|(a, b)| a == b).count();
    let shared = c.tree(context(&mut m.shared, prev.len(), 4), 4, shared as u32) as usize;
    let rest = word.surface.len().wrapping_sub(shared) as u32;
    let rest = c.tree(context(&mut m.length, shared, 4), 4, rest) as usize;
    let mut surface = prev.get(..shared)?.to_vec();
    if shared + rest > MAX_LEN {
        return None;
    }
    for i in shared..shared + rest {
        let value = u32::from(word.surface.get(i).copied().unwrap_or(0));
        let decoded = if i == shared
            && let Some(&before) = prev.get(shared)
        {
            // The words are sorted, so the first new character is larger than the one it replaces.
            let delta = value.wrapping_sub(before.into());
            let bits = 32 - (delta & 0xFFFF).leading_zeros();
            let bits = c.tree(context(&mut m.delta_bits, shared.min(3), 5), 5, bits);
            if bits > 16 {
                return None;
            }
            // Below the leading 1, two bits are modelled and the rest is about random.
            let below = bits.saturating_sub(1);
            let modelled = below.min(3);
            let top = c.tree(
                context(&mut m.delta, bits as usize, 3),
                modelled,
                delta >> (below - modelled) & ((1 << modelled) - 1),
            );
            let mut decoded = if bits > 0 { 1 << modelled | top } else { 0 };
            for shift in (0..below - modelled).rev() {
                decoded =
                    decoded << 1 | u32::from(c.bit(&mut { PROB_INIT }, delta >> shift & 1 != 0));
            }
            decoded + u32::from(before)
        } else {
            let after_kana = surface.last().is_some_and(|&c| surface_kana(c) != 0);
            let high = c.tree(context(&mut m.high, usize::from(after_kana), 8), 8, value >> 8);
            high << 8 | c.tree(context(&mut m.low, high as usize, 8), 8, value & 0xFF)
        };
        surface.push(u16::try_from(decoded).ok()?);
    }

    // The pronunciation is coded from its end, where most inflected words repeat their kana.
    let mut pron = Vec::with_capacity(8);
    let mut tail = surface.iter().rev();
    let mut expected = tail.next().map_or(0, |&c| surface_kana(c));
    loop {
        let value = word.pron.len().checked_sub(pron.len() + 1).map_or(0, |i| word.pron[i]);
        let ctx = match (expected, pron.last()) {
            (0, last) => last.copied().unwrap_or(0).into(),
            (e, _) => 128 + usize::from(e),
        };
        let code = c.tree(context(&mut m.pron, ctx, 7), 7, value.into()) as u8;
        if code == 0 {
            break;
        }
        if code > 92 || pron.len() == 4 * MAX_LEN {
            return None;
        }
        expected = if code == expected { tail.next().map_or(0, |&c| surface_kana(c)) } else { 0 };
        pron.push(code);
    }
    pron.reverse();

    let last = surface.last().map_or(0, |&c| match c {
        0x3041..=0x30FF => (c - 0x3000) as usize,
        _ => 0,
    });
    let class = c.tree(context(&mut m.class, last, 8), 8, word.class.into()) as u8;
    let accent = c.tree(context(&mut m.accent, pron.len().min(15), 4), 4, word.accent.into()) as u8;
    let cost = c.tree(context(&mut m.cost, surface.len().min(3), 8), 8, word.cost.into()) as u8;
    Some(Word { surface, pron, accent, class, cost })
}

impl Dictionary {
    #[optimize(size)]
    fn code_tables<C: BitCoder>(&mut self, c: &mut C) -> Option<()> {
        let mut probs = vec![PROB_INIT; 256 * 8];
        for class in &mut self.classes {
            let flags = class.category | (class.counter as u8) << 2 | (class.number as u8) << 3;
            let mut bytes = [class.context, flags, class.prefix, class.pull, 0, 0, 0, 0];
            for (byte, rule) in bytes[4..].iter_mut().zip(class.rules) {
                *byte = rule.to_bits();
            }
            for (i, byte) in bytes.iter_mut().enumerate() {
                *byte = c.tree(context(&mut probs, i, 8), 8, (*byte).into()) as u8;
            }
            [class.context, class.prefix, class.pull] = [bytes[0], bytes[2], bytes[3]];
            class.category = bytes[1] & 3;
            class.counter = bytes[1] & 4 != 0;
            class.number = bytes[1] & 8 != 0;
            for (rule, bits) in class.rules.iter_mut().zip(&bytes[4..]) {
                *rule = AccentRule::from_bits(*bits)?;
            }
            if usize::from(class.context) >= self.num_contexts {
                return None;
            }
        }
        // A cost is close to the one above it, since that depends mostly on the second word.
        let mut probs = vec![PROB_INIT; 16 * 256];
        for i in 0..self.links.len() {
            let above = i.checked_sub(self.num_contexts).map_or(0, |j| self.links[j]);
            let ctx = usize::from(above >> 4);
            self.links[i] = c.tree(context(&mut probs, ctx, 8), 8, self.links[i].into()) as u8;
        }
        Some(())
    }

    /// A dictionary without words.
    pub fn kana_only() -> Self {
        Self {
            classes: vec![WordClass::default()],
            num_contexts: 1,
            links: vec![0],
            ..Self::default()
        }
    }

    #[optimize(size)]
    pub fn parse(bytes: &[u8]) -> Result<Self, DictError> {
        if bytes.len() < HEADER_LEN {
            return Err(DictError::Truncated);
        }
        if bytes[..4] != MAGIC {
            return Err(DictError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != VERSION {
            return Err(DictError::UnsupportedVersion(version));
        }
        let (num_contexts, num_classes) = (usize::from(bytes[6]), usize::from(bytes[7]));
        let (unknown_class, number_class) = (bytes[8], bytes[9]);
        let num_words = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
        let body = &bytes[HEADER_LEN..];
        // No word takes less than a tenth of a byte, so this bounds the memory for damaged input.
        if usize::from(unknown_class.max(number_class)) >= num_classes
            || num_contexts == 0
            || num_words > body.len().saturating_mul(10)
        {
            return Err(DictError::Corrupt);
        }
        let mut decoder = Decoder::new(body);
        let mut dict = Self {
            unknown_class,
            number_class,
            classes: vec![WordClass::default(); num_classes],
            num_contexts,
            links: vec![0; num_contexts * num_contexts],
            words: Vec::with_capacity(num_words),
        };
        dict.code_tables(&mut decoder).ok_or(DictError::Corrupt)?;
        let mut models = Models::new();
        let empty = Word { surface: vec![], pron: vec![], accent: 0, class: 0, cost: 0 };
        for _ in 0..num_words {
            let prev = dict.words.last().map_or(&[][..], |w| &w.surface);
            let word = code_word(&mut decoder, &mut models, prev, &empty)
                .filter(|w| usize::from(w.class) < num_classes && !w.surface.is_empty())
                .ok_or(DictError::Corrupt)?;
            dict.words.push(word);
        }
        Ok(dict)
    }

    /// Serializes the dictionary. The words are sorted by surface.
    #[optimize(size)]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut dict = self.clone();
        dict.words.sort_by(|a, b| a.surface.cmp(&b.surface));
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&[dict.num_contexts as u8, dict.classes.len() as u8]);
        out.extend_from_slice(&[dict.unknown_class, dict.number_class]);
        out.extend_from_slice(&(dict.words.len() as u32).to_le_bytes());
        let mut encoder = Encoder::new();
        dict.code_tables(&mut encoder).expect("a valid class table");
        let mut models = Models::new();
        let mut prev: &[u16] = &[];
        for word in &dict.words {
            code_word(&mut encoder, &mut models, prev, word).expect("a valid word");
            prev = &word.surface;
        }
        out.extend(encoder.finish());
        out
    }

    /// Calls `visit` with the length and the word for every word that `text` starts with.
    #[optimize(speed)]
    pub fn for_each_prefix<'a>(&'a self, text: &[u16], mut visit: impl FnMut(usize, &'a Word)) {
        let mut range = &self.words[..];
        for (i, &c) in text.iter().take(MAX_LEN).enumerate() {
            // All words in `range` share the first `i` characters. Those that end there come first.
            let key = |w: &Word| w.surface.get(i).copied();
            range = &range[range.partition_point(|w| key(w) < Some(c))..];
            range = &range[..range.partition_point(|w| key(w) <= Some(c))];
            for word in range.iter().take_while(|w| w.surface.len() == i + 1) {
                visit(i + 1, word);
            }
            if range.is_empty() {
                break;
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A dictionary with the contexts edge, noun, particle and number.
    pub(crate) fn small_dictionary() -> Dictionary {
        let set = |add, own| AccentRule { kind: AccentKind::Set, add, own };
        let noun = WordClass { context: 1, rules: [set(0, true); 4], ..WordClass::default() };
        let particle = WordClass { context: 2, category: 3, ..WordClass::default() };
        let number = WordClass { context: 3, number: true, ..noun };
        let counter = WordClass { counter: true, ..noun };
        // Cost 20 everywhere, but a particle after a noun is cheap and joins it.
        let mut links = vec![20u8; 16];
        links[4 + 2] = 4 | 0x80;
        links[3 * 4 + 1] = 8 | 0x80;
        let words = [
            ("は", "ワ", 0, 1, 4),
            ("三", "サン", 0, 2, 12),
            ("今", "イマ", 1, 0, 24),
            ("今日", "キョー", 1, 0, 20),
            ("天気", "テンキ", 1, 0, 24),
            ("日", "ヒ", 0, 0, 24),
            ("本", "ホン", 1, 3, 24),
        ];
        Dictionary {
            unknown_class: 0,
            number_class: 2,
            classes: vec![noun, particle, number, counter],
            num_contexts: 4,
            links,
            words: words
                .iter()
                .map(|&(s, p, a, class, cost)| Word::new(s, p, a, class, cost).unwrap())
                .collect(),
        }
    }

    #[test]
    fn dictionary_round_trip_and_prefix_lookup() {
        let dict = small_dictionary();
        let parsed = Dictionary::parse(&dict.to_bytes()).unwrap();
        assert_eq!(parsed, dict);

        let text: Vec<u16> = "今日は".encode_utf16().collect();
        let mut found = Vec::new();
        parsed.for_each_prefix(&text, |len, w| found.push((len, w.pron.len())));
        assert_eq!(found, [(1, 2), (2, 3)]);
    }

    #[test]
    fn damaged_dictionaries_do_not_panic() {
        let bytes = small_dictionary().to_bytes();
        for i in 0..bytes.len() {
            let _ = Dictionary::parse(&bytes[..i]);
            for bit in 0..8 {
                let mut damaged = bytes.clone();
                damaged[i] ^= 1 << bit;
                let _ = Dictionary::parse(&damaged);
            }
        }
        assert_eq!(
            Dictionary::parse(b"KKGD\x01\0aaaaaaaaaaaaaaa"),
            Err(DictError::UnsupportedVersion(1))
        );
    }
}
