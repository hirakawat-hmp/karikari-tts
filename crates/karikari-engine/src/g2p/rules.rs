//! Rule-based Japanese text normalization, number/date/time/unit reading,
//! and streaming-friendly clause chunking.

use alloc::string::String;
use alloc::vec::Vec;

const DIGITS: [&str; 10] =
    ["ゼロ", "イチ", "ニ", "サン", "ヨン", "ゴ", "ロク", "ナナ", "ハチ", "キュウ"];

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

/// Appends the reading of a 1..=9999 Japanese four-digit group.
///
/// When `is_higher_group` is `true` (e.g., the `万`/`億` multiplier), `1000` is read
/// as `"イッセン"` (as in `1000万` -> `"イッセンマン"`).
#[optimize(size)]
fn push_under_10000(v: u64, is_higher_group: bool, out: &mut String) {
    let thousands = (v / 1000) % 10;
    let hundreds = (v / 100) % 10;
    let tens = (v / 10) % 10;
    let ones = v % 10;

    match thousands {
        0 => {}
        1 => out.push_str(if is_higher_group { "イッセン" } else { "セン" }),
        3 => out.push_str("サンゼン"),
        8 => out.push_str("ハッセン"),
        d => {
            out.push_str(DIGITS[d as usize]);
            out.push_str("セン");
        }
    }

    match hundreds {
        0 => {}
        1 => out.push_str("ヒャク"),
        3 => out.push_str("サンビャク"),
        6 => out.push_str("ロッピャク"),
        8 => out.push_str("ハッピャク"),
        d => {
            out.push_str(DIGITS[d as usize]);
            out.push_str("ヒャク");
        }
    }

    match tens {
        0 => {}
        1 => out.push_str("ジュウ"),
        d => {
            out.push_str(DIGITS[d as usize]);
            out.push_str("ジュウ");
        }
    }

    if ones > 0 {
        out.push_str(DIGITS[ones as usize]);
    }
}

/// Converts a non-negative integer (`0..=999_999_999_999` and up to `u64::MAX`)
/// into its katakana reading with exact rendaku and euphony rules.
#[optimize(size)]
pub fn read_integer(n: u64) -> String {
    if n == 0 {
        return String::from("ゼロ");
    }

    let mut out = String::new();
    let units: [(u64, &str, bool); 5] = [
        (10_000_000_000_000_000, "ケイ", true),
        (1_000_000_000_000, "チョウ", true),
        (100_000_000, "オク", true),
        (10_000, "マン", true),
        (1, "", false),
    ];

    let mut rem = n;
    for (divisor, suffix, higher) in units {
        let group = rem / divisor;
        if group > 0 {
            push_under_10000(group, higher, &mut out);
            out.push_str(suffix);
            rem %= divisor;
        }
    }
    out
}

/// Converts a numeric string (optional `-`, integer part with optional commas,
/// optional decimal fraction like `"3.14"`) into katakana.
#[optimize(size)]
pub fn read_decimal(num_str: &str) -> Option<String> {
    let s = num_str.trim();
    if s.is_empty() {
        return None;
    }

    let (neg, rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    if rest.is_empty() {
        return None;
    }

    let (int_part, frac_part) = match rest.split_once('.') {
        Some((i, f)) => {
            if i.is_empty() || f.is_empty() || !f.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            (i, Some(f))
        }
        None => (rest, None),
    };

    let int_val = parse_uint_with_commas(int_part)?;
    let mut out = String::new();
    if neg {
        out.push_str("マイナス");
    }
    out.push_str(&read_integer(int_val));

    if let Some(frac) = frac_part {
        out.push_str("テン");
        for b in frac.bytes() {
            out.push_str(DIGITS[(b - b'0') as usize]);
        }
    }
    Some(out)
}

/// Reads a calendar year with `年` (handling `4年` -> `ヨネン`, `2024年` -> `ニセンニジュウヨネン`).
#[optimize(size)]
pub fn read_year(year: u64) -> String {
    let mut base = read_integer(year);
    if year % 10 == 4 && base.ends_with("ヨン") {
        base.truncate(base.len() - "ヨン".len());
        base.push('ヨ');
    }
    base.push_str("ネン");
    base
}

/// Reads a calendar month `1..=12` with `月`.
#[optimize(size)]
pub fn read_month(month: u64) -> Option<String> {
    let reading = match month {
        1 => "イチガツ",
        2 => "ニガツ",
        3 => "サンガツ",
        4 => "シガツ",
        5 => "ゴガツ",
        6 => "ロクガツ",
        7 => "シチガツ",
        8 => "ハチガツ",
        9 => "クガツ",
        10 => "ジュウガツ",
        11 => "ジュウイチガツ",
        12 => "ジュウニガツ",
        _ => return None,
    };
    Some(String::from(reading))
}

/// Reads a day of month `1..=31` with `日`, including all irregular readings.
#[optimize(size)]
pub fn read_day(day: u64) -> Option<String> {
    let special = match day {
        1 => Some("ツイタチ"),
        2 => Some("フツカ"),
        3 => Some("ミッカ"),
        4 => Some("ヨッカ"),
        5 => Some("イツカ"),
        6 => Some("ムイカ"),
        7 => Some("ナノカ"),
        8 => Some("ヨウカ"),
        9 => Some("ココノカ"),
        10 => Some("トオカ"),
        14 => Some("ジュウヨッカ"),
        17 => Some("ジュウシチニチ"),
        19 => Some("ジュウクニチ"),
        20 => Some("ハツカ"),
        24 => Some("ニジュウヨッカ"),
        27 => Some("ニジュウシチニチ"),
        29 => Some("ニジュウクニチ"),
        11..=31 => None,
        _ => return None,
    };
    if let Some(s) = special {
        return Some(String::from(s));
    }
    let mut out = read_integer(day);
    out.push_str("ニチ");
    Some(out)
}

/// Reads an hour `0..=24` with `時`, including `4時=ヨジ`, `7時=シチジ`, `9時=クジ`.
#[optimize(size)]
pub fn read_hour(hour: u64) -> Option<String> {
    let special = match hour {
        0 => Some("レイジ"),
        4 => Some("ヨジ"),
        7 => Some("シチジ"),
        9 => Some("クジ"),
        14 => Some("ジュウヨジ"),
        17 => Some("ジュウシチジ"),
        19 => Some("ジュウクジ"),
        24 => Some("ニジュウヨジ"),
        1..=23 => None,
        _ => return None,
    };
    if let Some(s) = special {
        return Some(String::from(s));
    }
    let mut out = read_integer(hour);
    out.push('ジ');
    Some(out)
}

/// Reads a minute `0..=59` with `分`, including exact gemination/handakuon rules.
#[optimize(size)]
pub fn read_minute(minute: u64) -> Option<String> {
    if minute > 59 {
        return None;
    }
    if minute == 0 {
        return Some(String::from("ゼロフン"));
    }

    let tens = minute / 10;
    let ones = minute % 10;
    let mut out = String::new();

    if ones == 0 {
        if tens > 1 {
            out.push_str(DIGITS[tens as usize]);
        }
        out.push_str("ジュップン");
        return Some(out);
    }

    if tens == 1 {
        out.push_str("ジュウ");
    } else if tens > 1 {
        out.push_str(DIGITS[tens as usize]);
        out.push_str("ジュウ");
    }

    let ones_str = match ones {
        1 => "イップン",
        2 => "ニフン",
        3 => "サンプン",
        4 => "ヨンプン",
        5 => "ゴフン",
        6 => "ロップン",
        7 => "ナナフン",
        8 => "ハップン",
        9 => "キュウフン",
        _ => unreachable!(),
    };
    out.push_str(ones_str);
    Some(out)
}

/// Reads a Japanese yen amount with `円` (`4円` -> `ヨエン`, `300円` -> `サンビャクエン`).
#[optimize(size)]
pub fn read_yen(amount: u64) -> String {
    let mut base = read_integer(amount);
    if amount % 10 == 4 && base.ends_with("ヨン") {
        base.truncate(base.len() - "ヨン".len());
        base.push('ヨ');
    }
    base.push_str("エン");
    base
}

/// Reads a percentage value (`"50"` -> `"ゴジュウパーセント"`, `"3.5"` -> `"サンテンゴパーセント"`).
#[optimize(size)]
pub fn read_percent(num_str: &str) -> Option<String> {
    let mut out = read_decimal(num_str)?;
    out.push_str("パーセント");
    Some(out)
}

#[optimize(size)]
fn parse_uint_with_commas(s: &str) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    let mut val: u64 = 0;
    let mut saw_digit = false;
    for b in s.bytes() {
        if b == b',' {
            continue;
        }
        if !b.is_ascii_digit() {
            return None;
        }
        saw_digit = true;
        val = val.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
    }
    saw_digit.then_some(val)
}

/// Scans a numeric token starting at `s[0]` (digits with optional valid `,ddd` thousands groups
/// and optional `.digits` decimal part). Returns `(byte_len, has_decimal)`.
#[optimize(size)]
fn scan_number_token(s: &str) -> Option<(usize, bool)> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_digit() {
        return None;
    }

    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }

    // Consume `,ddd` thousands separators only when followed by exactly 3 digits.
    while i + 4 <= bytes.len()
        && bytes[i] == b','
        && bytes[i + 1].is_ascii_digit()
        && bytes[i + 2].is_ascii_digit()
        && bytes[i + 3].is_ascii_digit()
        && (i + 4 == bytes.len() || !bytes[i + 4].is_ascii_digit())
    {
        i += 4;
    }

    let mut has_decimal = false;
    if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        has_decimal = true;
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }

    Some((i, has_decimal))
}

/// Parses an ASCII unsigned integer followed immediately by `unit`.
#[optimize(size)]
fn parse_uint_with_unit<'a>(s: &'a str, unit: &str) -> Option<(u64, &'a str)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 {
        return None;
    }
    let rest = s[i..].strip_prefix(unit)?;
    let val = s[..i].parse::<u64>().ok()?;
    Some((val, rest))
}

/// Applies text normalization followed by deterministic rule-based expansion for
/// dates (`YYYY年M月D日`), times (`H時M分`), percentages (`%`/`％`), yen (`円`),
/// decimals, and integers.
#[optimize(size)]
pub fn expand_rules(input: &str) -> String {
    let normalized = normalize_text(input);
    let mut out = String::with_capacity(normalized.len() * 2);
    let mut rest = normalized.as_str();

    while !rest.is_empty() {
        let first = rest.as_bytes()[0];
        let is_neg_num = first == b'-'
            && rest.len() > 1
            && rest.as_bytes()[1].is_ascii_digit()
            && (out.is_empty()
                || out.ends_with(|c: char| c.is_whitespace() || "、。,.(（[「『:".contains(c)));

        if first.is_ascii_digit() {
            // Try full/partial date: YYYY年[M月[D日]]
            if let Some((year, after_year)) = parse_uint_with_unit(rest, "年") {
                out.push_str(&read_year(year));
                rest = after_year;
                if let Some((month, after_month)) = parse_uint_with_unit(rest, "月")
                    && let Some(m_str) = read_month(month)
                {
                    out.push_str(&m_str);
                    rest = after_month;
                    if let Some((day, after_day)) = parse_uint_with_unit(rest, "日")
                        && let Some(d_str) = read_day(day)
                    {
                        out.push_str(&d_str);
                        rest = after_day;
                    }
                }
                continue;
            }

            // Try M月[D日]
            if let Some((month, after_month)) = parse_uint_with_unit(rest, "月")
                && let Some(m_str) = read_month(month)
            {
                out.push_str(&m_str);
                rest = after_month;
                if let Some((day, after_day)) = parse_uint_with_unit(rest, "日")
                    && let Some(d_str) = read_day(day)
                {
                    out.push_str(&d_str);
                    rest = after_day;
                }
                continue;
            }

            // Try standalone D日
            if let Some((day, after_day)) = parse_uint_with_unit(rest, "日")
                && let Some(d_str) = read_day(day)
            {
                out.push_str(&d_str);
                rest = after_day;
                continue;
            }

            // Try H時[半 | M分]
            if let Some((hour, after_hour)) = parse_uint_with_unit(rest, "時")
                && let Some(h_str) = read_hour(hour)
            {
                out.push_str(&h_str);
                rest = after_hour;
                if let Some(after_han) = rest.strip_prefix("半") {
                    out.push_str("ハン");
                    rest = after_han;
                } else if let Some((minute, after_min)) = parse_uint_with_unit(rest, "分")
                    && let Some(min_str) = read_minute(minute)
                {
                    out.push_str(&min_str);
                    rest = after_min;
                }
                continue;
            }

            // Try standalone M分
            if let Some((minute, after_min)) = parse_uint_with_unit(rest, "分")
                && let Some(min_str) = read_minute(minute)
            {
                out.push_str(&min_str);
                rest = after_min;
                continue;
            }

            // Try general number with optional %, 円, or bare integer/decimal
            if let Some((num_len, has_decimal)) = scan_number_token(rest) {
                let num_tok = &rest[..num_len];
                let after_num = &rest[num_len..];

                if let Some(after_pct) = after_num.strip_prefix('%')
                    && let Some(reading) = read_percent(num_tok)
                {
                    out.push_str(&reading);
                    rest = after_pct;
                    continue;
                }

                if !has_decimal
                    && let Some(after_yen) = after_num.strip_prefix("円")
                    && let Some(amount) = parse_uint_with_commas(num_tok)
                {
                    out.push_str(&read_yen(amount));
                    rest = after_yen;
                    continue;
                }

                if let Some(reading) = read_decimal(num_tok) {
                    out.push_str(&reading);
                    rest = after_num;
                    continue;
                }
            }
        } else if is_neg_num && let Some((num_len, _)) = scan_number_token(&rest[1..]) {
            let full_tok = &rest[..1 + num_len];
            let after_num = &rest[1 + num_len..];
            if let Some(after_pct) = after_num.strip_prefix('%')
                && let Some(reading) = read_percent(full_tok)
            {
                out.push_str(&reading);
                rest = after_pct;
                continue;
            }
            if let Some(reading) = read_decimal(full_tok) {
                out.push_str(&reading);
                rest = after_num;
                continue;
            }
        }

        let ch = rest.chars().next().unwrap();
        out.push(ch);
        rest = &rest[ch.len_utf8()..];
    }

    out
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
    fn integer_and_decimal_readings() {
        assert_eq!(read_integer(0), "ゼロ");
        assert_eq!(read_integer(1), "イチ");
        assert_eq!(read_integer(10), "ジュウ");
        assert_eq!(read_integer(100), "ヒャク");
        assert_eq!(read_integer(300), "サンビャク");
        assert_eq!(read_integer(600), "ロッピャク");
        assert_eq!(read_integer(800), "ハッピャク");
        assert_eq!(read_integer(1000), "セン");
        assert_eq!(read_integer(3000), "サンゼン");
        assert_eq!(read_integer(8000), "ハッセン");
        assert_eq!(read_integer(10_000), "イチマン");
        assert_eq!(read_integer(10_000_000), "イッセンマン");
        assert_eq!(read_integer(100_000_000), "イチオク");
        assert_eq!(
            read_integer(999_999_999_999),
            "キュウセンキュウヒャクキュウジュウキュウオクキュウセンキュウヒャクキュウジュウキュウマンキュウセンキュウヒャクキュウジュウキュウ"
        );

        assert_eq!(read_decimal("3.14").as_deref(), Some("サンテンイチヨン"));
        assert_eq!(read_decimal("-0.05").as_deref(), Some("マイナスゼロテンゼロゴ"));
    }

    #[test]
    fn date_and_time_readings() {
        assert_eq!(expand_rules("2026年4月1日"), "ニセンニジュウロクネンシガツツイタチ");
        assert_eq!(expand_rules("2024年7月14日"), "ニセンニジュウヨネンシチガツジュウヨッカ");
        assert_eq!(expand_rules("9月20日"), "クガツハツカ");
        assert_eq!(expand_rules("12月24日"), "ジュウニガツニジュウヨッカ");

        let expected_days = [
            (1, "ツイタチ"),
            (2, "フツカ"),
            (3, "ミッカ"),
            (4, "ヨッカ"),
            (5, "イツカ"),
            (6, "ムイカ"),
            (7, "ナノカ"),
            (8, "ヨウカ"),
            (9, "ココノカ"),
            (10, "トオカ"),
            (14, "ジュウヨッカ"),
            (20, "ハツカ"),
            (24, "ニジュウヨッカ"),
        ];
        for (d, exp) in expected_days {
            assert_eq!(read_day(d).as_deref(), Some(exp));
        }

        assert_eq!(expand_rules("4時1分"), "ヨジイップン");
        assert_eq!(expand_rules("7時3分"), "シチジサンプン");
        assert_eq!(expand_rules("9時4分"), "クジヨンプン");
        assert_eq!(expand_rules("12時6分"), "ジュウニジロップン");
        assert_eq!(expand_rules("15時8分"), "ジュウゴジハップン");
        assert_eq!(expand_rules("20時10分"), "ニジュウジジュップン");
        assert_eq!(expand_rules("3時半"), "サンジハン");
    }

    #[test]
    fn percent_and_yen_rules() {
        assert_eq!(expand_rules("消費税は１０％です。"), "消費税はジュウパーセントです。");
        assert_eq!(expand_rules("成長率3.5%"), "成長率サンテンゴパーセント");
        assert_eq!(expand_rules("合計1,300円"), "合計センサンビャクエン");
        assert_eq!(expand_rules("4円"), "ヨエン");
        // Comma-separated list of numbers should not merge into a thousands group.
        assert_eq!(expand_rules("1,2"), "イチ,ニ");
        assert_eq!(expand_rules("0時0分"), "レイジゼロフン");
        assert_eq!(expand_rules("24時59分"), "ニジュウヨジゴジュウキュウフン");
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
