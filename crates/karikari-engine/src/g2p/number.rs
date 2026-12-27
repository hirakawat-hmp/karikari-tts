//! Readings of kanji numerals and the sound changes between a number and its counter.

use alloc::string::String;
use alloc::vec::Vec;

/// One accent phrase of a number: katakana and accent nucleus.
pub type NumberPhrase = (String, u8);

const DIGITS: [(&str, u8); 10] = [
    ("ゼロ", 1),
    ("イチ", 2),
    ("ニ", 1),
    ("サン", 0),
    ("ヨン", 1),
    ("ゴ", 1),
    ("ロク", 2),
    ("ナナ", 1),
    ("ハチ", 2),
    ("キュー", 1),
];

/// The value of a kanji numeral: a digit, or the power of ten of a place.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Numeral {
    Digit(usize),
    Place(u32),
}

#[optimize(size)]
fn numeral(c: char) -> Option<Numeral> {
    const DIGITS: &str = "〇一二三四五六七八九";
    const PLACES: [(char, u32); 6] =
        [('十', 1), ('百', 2), ('千', 3), ('万', 4), ('億', 8), ('兆', 12)];
    DIGITS
        .chars()
        .position(|d| d == c)
        .map(Numeral::Digit)
        .or_else(|| PLACES.iter().find(|&&(p, _)| p == c).map(|&(_, power)| Numeral::Place(power)))
}

/// Reads the longest run of at least two kanji numerals at the start of `text`. Returns the length
/// of the run in characters and its accent phrases.
#[optimize(size)]
pub fn read_number(text: &[char]) -> Option<(usize, Vec<NumberPhrase>)> {
    let run: Vec<Numeral> = text.iter().map_while(|&c| numeral(c)).collect();
    if run.len() < 2 {
        return None;
    }
    let mut phrases: Vec<NumberPhrase> = Vec::new();
    let mut i = 0;
    while let Some(&current) = run.get(i) {
        let next = run.get(i + 1).copied();
        i += 1;
        match (current, next) {
            (Numeral::Digit(digit), Some(Numeral::Place(power @ 1..=3))) => {
                i += 1;
                phrases.push(digit_and_place(digit, power));
            }
            (Numeral::Place(power @ 1..=3), _) => phrases.push(digit_and_place(1, power)),
            (Numeral::Place(power), _) => {
                // 万, 億 and 兆 join what is before them and take the accent.
                let (kana, sound) = match power {
                    4 => ("マン", 0),
                    8 => ("オク", 0),
                    _ => ("チョー", 1),
                };
                let (phrase, accent) = match phrases.last_mut() {
                    Some(last) => last,
                    None => {
                        phrases.push((String::from("イチ"), 2));
                        phrases.last_mut()?
                    }
                };
                if sound == 1 {
                    double_consonant(phrase, "チハ");
                }
                *accent = mora_count(phrase) as u8 + 1;
                phrase.push_str(kana);
            }
            (Numeral::Digit(digit), _) => {
                let (kana, accent) = DIGITS[digit];
                let after = i.checked_sub(2).map(|j| run[j]);
                // 十一 to 十九 are one phrase, and so are digits that are read one by one.
                let joins = match after {
                    Some(Numeral::Place(1)) => i < 3 || matches!(run[i - 3], Numeral::Place(_)),
                    Some(Numeral::Digit(_)) => true,
                    _ => false,
                };
                match phrases.last_mut() {
                    Some((phrase, nucleus)) if joins => {
                        *nucleus = match after {
                            Some(Numeral::Place(_)) => mora_count(phrase) as u8 + accent,
                            _ => *nucleus,
                        };
                        phrase.push_str(kana);
                    }
                    _ => phrases.push((String::from(kana), accent)),
                }
            }
        }
    }
    Some((run.len(), phrases))
}

#[optimize(size)]
fn digit_and_place(digit: usize, power: u32) -> NumberPhrase {
    let (place, accents) = match power {
        1 => ("ジュー", [0, 1, 1, 1, 1, 2, 3, 2, 3, 1]),
        2 => ("ヒャク", [0, 2, 3, 1, 1, 3, 4, 2, 4, 1]),
        _ => ("セン", [0, 1, 2, 3, 3, 2, 3, 3, 3, 3]),
    };
    let mut kana = String::new();
    if digit != 1 {
        kana.push_str(DIGITS[digit].0);
    }
    let place = match (power, digit) {
        (3, 3) => String::from("ゼン"),
        (2, 3 | 6 | 8) | (3, 8) => change_sounds(&mut kana, place),
        _ => String::from(place),
    };
    kana.push_str(&place);
    (kana, accents[digit])
}

/// Reads days of the month and numbers of people that are not a number and a counter: `二日` is
/// `フツカ`. `after_month` says whether the text before is a month. Returns the length in characters.
#[optimize(size)]
pub fn read_day_or_people(text: &[char], after_month: bool) -> Option<(usize, Vec<NumberPhrase>)> {
    const DAYS: [(&str, &str); 13] = [
        ("一", "ツイタチ"),
        ("二", "フツカ"),
        ("三", "ミッカ"),
        ("四", "ヨッカ"),
        ("五", "イツカ"),
        ("六", "ムイカ"),
        ("七", "ナノカ"),
        ("八", "ヨーカ"),
        ("九", "ココノカ"),
        ("十", "トーカ"),
        ("十四", "ヨッカ"),
        ("二十", "ハツカ"),
        ("二十四", "ヨッカ"),
    ];
    let len = text.iter().take_while(|&&c| numeral(c).is_some()).count();
    let number: String = text[..len].iter().collect();
    match (number.as_str(), text.get(len)?) {
        ("一", '人') => Some((2, [("ヒトリ".into(), 2)].into())),
        ("二", '人') => Some((2, [("フタリ".into(), 3)].into())),
        ("一", '日') if !after_month => None,
        (number, '日') => {
            let day = DAYS.iter().find(|&&(n, _)| n == number)?.1;
            let mut phrases = Vec::new();
            if number.ends_with('四') && len > 1 {
                phrases.push(digit_and_place(if len > 2 { 2 } else { 1 }, 1));
            }
            phrases.push((day.into(), if day == "ツイタチ" { 4 } else { 0 }));
            Some((len + 1, phrases))
        }
        _ => None,
    }
}

pub fn mora_count(kana: &str) -> usize {
    kana.chars().filter(|c| !"ァィゥェォャュョヮ".contains(*c)).count()
}

/// Replaces the end of a number that is one of the morae `ends` (or `ュー` of `ジュー`) with `ッ`.
#[optimize(size)]
fn double_consonant(number: &mut String, ends: &str) -> bool {
    let doubled = number.ends_with(|c| ends.contains(c)) && mora_count(number) > 1
        || (number.ends_with("ジュー"));
    if doubled {
        number.pop();
        number.push('ッ');
    }
    doubled
}

/// Changes the end of a number and the start of its counter where Japanese does: `イチ` and `ホン`
/// become `イッ` and `ポン`. Returns the counter.
#[optimize(size)]
pub fn change_sounds(number: &mut String, counter: &str) -> String {
    const PLAIN: &str = "ハヒフヘホ";
    const HALF_VOICED: &str = "パピプペポ";
    const VOICED: &str = "バビブベボ";
    let Some(first) = counter.chars().next() else { return String::new() };
    let replace = |row: &str| {
        let i = PLAIN.chars().position(|c| c == first).unwrap_or(0);
        let mut changed: String = row.chars().skip(i).take(1).collect();
        changed.push_str(&counter[first.len_utf8()..]);
        changed
    };
    match first {
        'カ' | 'キ' | 'ク' | 'ケ' | 'コ' => {
            double_consonant(number, "チク");
        }
        'サ' | 'シ' | 'ス' | 'セ' | 'ソ' | 'タ' | 'チ' | 'ツ' | 'テ' | 'ト' | 'パ' | 'ピ'
        | 'プ' | 'ペ' | 'ポ' => {
            double_consonant(number, "チ");
        }
        'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ' => {
            if double_consonant(number, "チク") {
                return replace(HALF_VOICED);
            }
            if ["サン", "セン", "マン", "ナン"].iter().any(|n| number.ends_with(n)) {
                let half = counter.starts_with("フン") || matches!(counter, "ハク" | "ホ");
                return replace(if half { HALF_VOICED } else { VOICED });
            }
            if number.ends_with("ヨン") && counter.starts_with("フン") {
                return replace(HALF_VOICED);
            }
        }
        _ => {}
    }
    String::from(counter)
}

/// The digits 4, 7 and 9 have other readings before some counters.
#[optimize(size)]
pub fn change_digit(number: &mut String, counter: &str) {
    let changes: &[(&str, &str)] = match counter {
        "年" | "円" | "人" | "年間" | "人目" | "年目" | "年生" => &[("ヨン", "ヨ")],
        "時" | "時間" | "時半" => &[("ヨン", "ヨ"), ("ナナ", "シチ"), ("キュー", "ク")],
        "月" => &[("ヨン", "シ"), ("ナナ", "シチ"), ("キュー", "ク")],
        _ => &[],
    };
    for (from, to) in changes {
        if let Some(stem) = number.strip_suffix(from) {
            *number = String::from(stem) + to;
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> String {
        let text: Vec<char> = text.chars().collect();
        let (len, phrases) = read_number(&text).unwrap();
        assert_eq!(len, text.len());
        phrases.into_iter().map(|(kana, _)| kana).collect::<Vec<_>>().join("|")
    }

    #[test]
    fn numbers_are_read_by_place() {
        assert_eq!(read("二十五"), "ニジュー|ゴ");
        assert_eq!(read("十一"), "ジューイチ");
        assert_eq!(read("百十一"), "ヒャク|ジューイチ");
        assert_eq!(read("三百"), "サンビャク");
        assert_eq!(read("六百八"), "ロッピャク|ハチ");
        assert_eq!(read("八千九百"), "ハッセン|キューヒャク");
        assert_eq!(read("三千"), "サンゼン");
        assert_eq!(read("一万二千"), "イチマン|ニセン");
        assert_eq!(read("四十八万"), "ヨンジュー|ハチマン");
        assert_eq!(read("一兆"), "イッチョー");
        assert_eq!(read("〇九〇"), "ゼロキューゼロ");
        assert!(read_number(&['三']).is_none());
        assert!(read_number(&['本']).is_none());
    }

    #[test]
    fn days_and_people_have_their_own_readings() {
        let read = |text: &str, after_month: bool| {
            let text: Vec<char> = text.chars().collect();
            let (len, phrases) = read_day_or_people(&text, after_month)?;
            Some((len, phrases.into_iter().map(|(kana, _)| kana).collect::<Vec<_>>().join("|")))
        };
        assert_eq!(read("一日に", true), Some((2, "ツイタチ".into())));
        assert_eq!(read("一日に", false), None);
        assert_eq!(read("二十四日", true), Some((4, "ニジュー|ヨッカ".into())));
        assert_eq!(read("十四日", false), Some((3, "ジュー|ヨッカ".into())));
        assert_eq!(read("十五日", true), None);
        assert_eq!(read("二人", false), Some((2, "フタリ".into())));
        assert_eq!(read("十二人", false), None);
        assert_eq!(read("二", false), None);
    }

    #[test]
    fn counters_change_sounds() {
        let count = |number: &str, counter: &str| {
            let mut number = String::from(number);
            let counter = change_sounds(&mut number, counter);
            number + &counter
        };
        for (number, counter, expected) in [
            ("イチ", "ホン", "イッポン"),
            ("サン", "ホン", "サンボン"),
            ("ロク", "ヒキ", "ロッピキ"),
            ("ハチ", "カイ", "ハッカイ"),
            ("ロク", "サツ", "ロクサツ"),
            ("ジュー", "フン", "ジュップン"),
            ("サンジュー", "フン", "サンジュップン"),
            ("サン", "フン", "サンプン"),
            ("ヨン", "フン", "ヨンプン"),
            ("ヨン", "ホン", "ヨンホン"),
            ("ヒャク", "エン", "ヒャクエン"),
            ("ゴ", "ヒャク", "ゴヒャク"),
        ] {
            assert_eq!(count(number, counter), expected);
        }
    }
}
