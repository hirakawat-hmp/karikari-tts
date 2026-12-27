//! Japanese G2P frontend: text normalization, rule-based reading, clause chunking,
//! zero-copy compact binary exception dictionary (`KKGD`), and `ja-l1-1` token conversion.

pub mod dict;
pub mod rules;

use alloc::string::String;
use alloc::vec::Vec;

pub use dict::{DictBuilder, DictEntry, DictError, DictView};
use karikari_core::g2p::katakana_phrases_to_chibi_input;

#[inline]
fn is_hiragana(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{3096}')
}

#[inline]
fn is_katakana(c: char) -> bool {
    matches!(c, '\u{30A1}'..='\u{30FA}' | 'ー')
}

#[inline]
fn hiragana_to_katakana_char(c: char) -> char {
    if is_hiragana(c) { char::from_u32((c as u32) + 0x60).unwrap_or(c) } else { c }
}

/// Converts normalized Japanese text (kanji + kana + digits/dates/units + punctuation)
/// into `ja-l1-1` `(token_ids, stress)` using [`rules::expand_rules`] and greedy
/// longest-match lookup against an optional `KKGD` exception dictionary.
#[optimize(size)]
pub fn text_to_chibi_input(text: &str, dict: Option<&DictView<'_>>) -> (Vec<u16>, Vec<i8>) {
    let expanded = rules::expand_rules(text);
    let trimmed = expanded.trim();

    let final_punct = if trimmed.ends_with('?') || trimmed.ends_with('？') {
        Some("?")
    } else if trimmed.ends_with('!') || trimmed.ends_with('！') {
        Some("!")
    } else {
        None
    };

    let mut phrases: Vec<(String, u8, Option<&'static str>)> = Vec::new();
    let mut pending_kana = String::new();

    let flush_pending =
        |pending: &mut String, out: &mut Vec<(String, u8, Option<&'static str>)>| {
            if !pending.is_empty() {
                out.push((core::mem::take(pending), 0, None));
            }
        };

    let chars_slice = trimmed;
    let mut pos = 0usize;
    let max_dict_chars = 12usize;

    while pos < chars_slice.len() {
        let rest = &chars_slice[pos..];
        let ch = match rest.chars().next() {
            Some(c) => c,
            None => break,
        };

        // Punctuation -> attach clause pause to previous phrase.
        if matches!(ch, '、' | ',' | '。' | '.' | '\n' | '!' | '！' | '?' | '？' | '・' | ' ')
        {
            flush_pending(&mut pending_kana, &mut phrases);
            if matches!(ch, '、' | ',' | '。' | '.' | '\n')
                && let Some(last) = phrases.last_mut()
            {
                last.2 = Some("_");
            }
            pos += ch.len_utf8();
            continue;
        }

        // Greedy longest-match lookup in `KKGD` dictionary when available.
        if let Some(d) = dict {
            let mut boundaries = Vec::new();
            let mut byte_acc = 0usize;
            for c in rest.chars().take(max_dict_chars) {
                byte_acc += c.len_utf8();
                boundaries.push(byte_acc);
            }
            let mut matched = None;
            for &end_b in boundaries.iter().rev() {
                let candidate = &rest[..end_b];
                if let Some(entry) = d.get(candidate) {
                    matched = Some((end_b, entry));
                    break;
                }
            }
            if let Some((end_b, entry)) = matched {
                flush_pending(&mut pending_kana, &mut phrases);
                phrases.push((String::from(entry.kana), entry.accent, None));
                pos += end_b;
                continue;
            }
        }

        if is_hiragana(ch) || is_katakana(ch) {
            pending_kana.push(hiragana_to_katakana_char(ch));
        }
        pos += ch.len_utf8();
    }
    flush_pending(&mut pending_kana, &mut phrases);

    let borrowed: Vec<(&str, u8, Option<&str>)> =
        phrases.iter().map(|(k, a, p)| (k.as_str(), *a, *p)).collect();
    katakana_phrases_to_chibi_input(&borrowed, final_punct)
}

#[cfg(test)]
mod tests {
    use super::*;
    use karikari_core::g2p::{CHIBI_BOS, CHIBI_EOS, CHIBI_PAUSE, CHIBI_QUESTION};

    #[test]
    fn text_to_chibi_input_uses_dict_rules_and_punct() {
        let mut builder = DictBuilder::new();
        builder.insert("今日", "キョウ", 1);
        builder.insert("天気", "テンキ", 1);
        let bytes = builder.build();
        let view = DictView::parse(&bytes).unwrap();

        let (ids, stress) = text_to_chibi_input("今日、天気は25度ですか？", Some(&view));
        assert_eq!(ids.first().copied(), Some(CHIBI_BOS));
        assert_eq!(ids.last().copied(), Some(CHIBI_EOS));
        assert!(ids.contains(&CHIBI_PAUSE));
        assert!(ids.contains(&CHIBI_QUESTION));
        assert_eq!(ids.len(), stress.len());
        assert!(ids.len() > 12);
    }
}
