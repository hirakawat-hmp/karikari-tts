//! Rule-based Japanese text normalization, numbers written out in kanji,
//! and streaming-friendly clause chunking.

use alloc::string::String;
use alloc::vec::Vec;

/// Normalizes full-width ASCII (`！`..`～`, including digits `０`..`９`, Latin letters,
/// `％`, `.`, `-`, etc.) to half-width, converts full-width spaces (`\u{3000}`) to `' '`,
/// normalizes `\r\n`/`\r` to `\n`, and collapses redundant horizontal whitespace.
#[optimize(size)]
pub fn normalize_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = false;
    let mut chars = input.chars().peekable();

    while let Some(raw) = chars.next() {
        let c = match raw {
            '\u{FF01}'..='\u{FF5E}' => char::from_u32((raw as u32) - 0xFEE0).unwrap_or(raw),
            '\u{3000}' | '\t' => ' ',
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                '\n'
            }
            other => other,
        };

        if c == ' ' {
            if !out.is_empty() && !out.ends_with('\n') && !prev_space {
                prev_space = true;
            }
        } else if c == '\n' {
            prev_space = false;
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
        } else {
            if prev_space {
                out.push(' ');
                prev_space = false;
            }
            out.push(c);
        }
    }

    while out.ends_with('\n') || out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Largest number that is read with its place values. Longer ones are read digit by digit.
const MAX_PLACES: u64 = 9_999_999_999_999_999;

/// Rewrites the Arabic numerals of a normalized text as kanji numerals (`1,300` becomes `千三百`,
/// `3.5` becomes `三点五`) and spells out times like `10:30` and units after a number, so that
/// everything after this step only has to read Japanese words.
#[optimize(size)]
pub fn write_out_numbers(text: &str) -> String {
    const UNITS: [(&str, &str); 14] = [
        ("%", "パーセント"),
        ("℃", "度"),
        ("°C", "度"),
        ("km", "キロメートル"),
        ("cm", "センチメートル"),
        ("mm", "ミリメートル"),
        ("kg", "キログラム"),
        ("mg", "ミリグラム"),
        ("ml", "ミリリットル"),
        ("mL", "ミリリットル"),
        ("GB", "ギガバイト"),
        ("MB", "メガバイト"),
        ("KB", "キロバイト"),
        ("kB", "キロバイト"),
    ];
    let mut out = String::with_capacity(text.len() * 2);
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if !c.is_ascii_digit() {
            let negative = c == '-'
                && rest[1..].starts_with(|c: char| c.is_ascii_digit())
                && !out.ends_with(|c: char| c.is_alphanumeric());
            if negative {
                out.push_str("マイナス")
            } else {
                out.push(c)
            }
            rest = &rest[c.len_utf8()..];
            continue;
        }
        let (whole, after) = take_digits(rest);
        rest = after;
        if let Some((minutes, after)) = rest.strip_prefix(':').map(take_digits)
            && minutes.len() == 2
            && whole.len() <= 2
        {
            push_number(&whole, &mut out);
            out.push('時');
            if minutes != "00" {
                push_number(minutes.trim_start_matches('0'), &mut out);
                out.push('分');
            }
            rest = after;
            continue;
        }
        let mut number = whole;
        while let Some((group, after)) = rest.strip_prefix(',').map(take_digits)
            && group.len() == 3
        {
            number.push_str(&group);
            rest = after;
        }
        push_number(&number, &mut out);
        if let Some((decimals, after)) = rest.strip_prefix('.').map(take_digits)
            && !decimals.is_empty()
        {
            out.push('点');
            decimals.chars().for_each(|c| out.push(kanji_digit(c)));
            rest = after;
        }
        for (unit, name) in UNITS {
            if let Some(after) = rest.strip_prefix(unit)
                && !after.starts_with(|c: char| c.is_ascii_alphabetic())
            {
                out.push_str(name);
                rest = after;
                break;
            }
        }
    }
    out
}

fn take_digits(text: &str) -> (String, &str) {
    let end = text.find(|c: char| !c.is_ascii_digit()).unwrap_or(text.len());
    (String::from(&text[..end]), &text[end..])
}

fn kanji_digit(c: char) -> char {
    const DIGITS: [char; 10] = ['〇', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
    DIGITS[c.to_digit(10).unwrap_or(0) as usize]
}

/// Appends an ASCII number as kanji numerals.
#[optimize(size)]
fn push_number(digits: &str, out: &mut String) {
    let value = digits.parse::<u64>().ok().filter(|&v| v <= MAX_PLACES);
    let leading_zero = digits.len() > 1 && digits.starts_with('0');
    let Some(value) = value.filter(|&v| v > 0 && !leading_zero) else {
        digits.chars().for_each(|c| out.push(kanji_digit(c)));
        return;
    };
    for (scale, name) in [(1_000_000_000_000, "兆"), (100_000_000, "億"), (10_000, "万"), (1, "")]
    {
        let group = value / scale % 10_000;
        for (place, name) in [(1000, "千"), (100, "百"), (10, "十"), (1, "")] {
            let digit = (group / place % 10) as u8;
            // The digit 1 is silent before 十, 百 and 千, but not in 一千万.
            let silent = place > 1 && !(place == 1000 && scale > 1);
            if digit > 1 || (digit == 1 && !silent) {
                out.push(kanji_digit(char::from(b'0' + digit)));
            }
            if digit > 0 {
                out.push_str(name);
            }
        }
        if group > 0 {
            out.push_str(name);
        }
    }
}

/// Splits text into streaming-friendly clauses:
/// 1. Always splits on sentence boundaries (`。`, `！`, `？`, `!`, `?`, `\n`), keeping
///    terminal punctuation attached to the preceding clause.
/// 2. If a sentence exceeds `max_chars` (when `max_chars > 0`), splits on secondary
///    clause boundaries (`、`, `,`, `，`) and greedily packs adjacent pieces within `max_chars`.
#[optimize(size)]
pub fn split_clauses(text: &str, max_chars: usize) -> Vec<String> {
    let mut sentences: Vec<String> = Vec::new();
    let mut current = String::new();

    for c in text.chars() {
        if c == '\n' || c == '\r' {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                sentences.push(String::from(trimmed));
            }
            current.clear();
        } else {
            current.push(c);
            if matches!(c, '。' | '！' | '？' | '!' | '?') {
                let trimmed = current.trim();
                if !trimmed.is_empty() {
                    sentences.push(String::from(trimmed));
                }
                current.clear();
            }
        }
    }
    let tail = current.trim();
    if !tail.is_empty() {
        sentences.push(String::from(tail));
    }

    if max_chars == 0 {
        return sentences;
    }

    let mut clauses = Vec::with_capacity(sentences.len());
    for sentence in sentences {
        if sentence.chars().count() <= max_chars {
            clauses.push(sentence);
            continue;
        }

        // Split on secondary clause boundaries (`、`, `,`, `，`), keeping delimiters.
        let mut parts: Vec<String> = Vec::new();
        let mut part = String::new();
        for c in sentence.chars() {
            part.push(c);
            if matches!(c, '、' | ',' | '，') {
                let t = part.trim();
                if !t.is_empty() {
                    parts.push(String::from(t));
                }
                part.clear();
            }
        }
        let t = part.trim();
        if !t.is_empty() {
            parts.push(String::from(t));
        }

        // Greedily merge sub-clauses while within `max_chars`.
        let mut acc = String::new();
        let mut acc_chars = 0usize;
        for piece in parts {
            let piece_chars = piece.chars().count();
            if acc.is_empty() {
                acc = piece;
                acc_chars = piece_chars;
            } else if acc_chars + piece_chars <= max_chars {
                acc.push_str(&piece);
                acc_chars += piece_chars;
            } else {
                clauses.push(acc);
                acc = piece;
                acc_chars = piece_chars;
            }
        }
        if !acc.is_empty() {
            clauses.push(acc);
        }
    }

    clauses
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn normalize_fullwidth_and_whitespace() {
        assert_eq!(
            normalize_text("　２０２６年　１００％　ＡＢＣ　\r\n  テスト　"),
            "2026年 100% ABC\nテスト"
        );
    }

    #[test]
    fn numbers_are_written_out() {
        for (text, expected) in [
            ("0", "〇"),
            ("10", "十"),
            ("1000", "千"),
            ("2026年4月1日", "二千二十六年四月一日"),
            ("10000000", "一千万"),
            ("100000000", "一億"),
            ("合計1,300円", "合計千三百円"),
            // A list of numbers is not a number with a thousands separator.
            ("1,2", "一,二"),
            ("3.14", "三点一四"),
            ("-0.05", "マイナス〇点〇五"),
            ("10-20", "十-二十"),
            ("10:30に", "十時三十分に"),
            ("9:00", "九時"),
            ("5%増", "五パーセント増"),
            ("3kg", "三キログラム"),
            ("090", "〇九〇"),
        ] {
            assert_eq!(write_out_numbers(text), expected);
        }
    }

    #[test]
    fn clause_splitting_streaming() {
        let s = "こんにちは。元気ですか？はい！\n次の行です。";
        assert_eq!(
            split_clauses(s, 20),
            vec!["こんにちは。", "元気ですか？", "はい！", "次の行です。"]
        );

        let long = "今日は天気がよくて、風が心地よくて、散歩に行きたい。";
        assert_eq!(
            split_clauses(long, 12),
            vec!["今日は天気がよくて、", "風が心地よくて、", "散歩に行きたい。"]
        );
        // Short sentence with comma stays intact if within max_chars.
        assert_eq!(split_clauses("はい、そうです。", 12), vec!["はい、そうです。"]);
    }
}
