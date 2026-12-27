//! Reads the text form of a G2P dictionary, which `tools/g2p/build_lexicon.py` writes.
//!
//! One tab-separated record in each line:
//! - `D contexts classes unknown_class number_class`
//! - `M cost cost …`: a row of the link table for each context. `+` after a cost: the word joins.
//! - `C context category counter number prefix pull rule rule rule rule name`, where a rule is
//!   `kind,add,own`
//! - `W surface katakana accent class cost`

use karikari_engine::g2p::dict::{AccentKind, AccentRule, WordClass};
use karikari_engine::g2p::{Dictionary, Word};

#[optimize(size)]
pub fn parse_lexicon(text: &str) -> Result<Dictionary, String> {
    let mut dict = Dictionary::default();
    for (i, line) in text.lines().enumerate() {
        parse_line(line, &mut dict).ok_or_else(|| format!("line {}: {line}", i + 1))?;
    }
    let contexts = dict.num_contexts;
    let classes = dict.classes.len();
    let complete = dict.links.len() == contexts * contexts
        && (1..=255).contains(&contexts)
        && (1..=255).contains(&classes)
        && dict.unknown_class.max(dict.number_class) < classes as u8
        && dict.classes.iter().all(|c| usize::from(c.context) < contexts)
        && dict.words.iter().all(|w| usize::from(w.class) < classes);
    if complete { Ok(dict) } else { Err("the tables do not fit together".to_string()) }
}

#[optimize(size)]
fn parse_line(line: &str, dict: &mut Dictionary) -> Option<()> {
    let fields: Vec<&str> = line.split('\t').collect();
    let number = |i: usize| fields.get(i)?.parse::<u8>().ok();
    match *fields.first()? {
        "D" => {
            dict.num_contexts = number(1)?.into();
            dict.unknown_class = number(3)?;
            dict.number_class = number(4)?;
        }
        "M" => {
            for cost in fields.get(1)?.split(' ') {
                let joins = cost.ends_with('+');
                let cost: u8 = cost.trim_end_matches('+').parse().ok().filter(|&c| c < 128)?;
                dict.links.push(cost | u8::from(joins) << 7);
            }
        }
        "C" => {
            let mut rules = [AccentRule::default(); 4];
            for (i, rule) in rules.iter_mut().enumerate() {
                let mut parts = fields.get(7 + i)?.split(',');
                let kind = match parts.next()? {
                    "keep" => AccentKind::Keep,
                    "if_flat" => AccentKind::IfFlat,
                    "if_accented" => AccentKind::IfAccented,
                    "set" => AccentKind::Set,
                    "flatten" => AccentKind::Flatten,
                    "last_mora" => AccentKind::LastMora,
                    _ => return None,
                };
                let add = parts.next()?.parse().ok().filter(|a| (-8..8).contains(a))?;
                *rule = AccentRule { kind, add, own: parts.next()? == "1" };
            }
            dict.classes.push(WordClass {
                context: number(1)?,
                category: number(2).filter(|&c| c < 4)?,
                counter: number(3)? == 1,
                number: number(4)? == 1,
                prefix: number(5)?,
                pull: number(6)?,
                rules,
            });
        }
        "W" => {
            let word =
                Word::new(fields.get(1)?, fields.get(2)?, number(3)?, number(4)?, number(5)?)?;
            dict.words.push(word);
        }
        _ => return None,
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use karikari_core::g2p::CHIBI_SYMBOLS;
    use karikari_engine::g2p::text_to_chibi_input;

    const LEXICON: &str = "D\t3\t2\t0\t0\n\
        M\t9 1 9\nM\t1 9 1+\nM\t1 1 9\n\
        C\t1\t0\t0\t0\t0\t0\tset,0,1\tset,0,1\tset,0,1\tset,0,1\tnoun\n\
        C\t2\t3\t0\t0\t0\t0\tif_flat,1,0\tkeep,0,0\tkeep,0,0\tkeep,0,0\tparticle\n\
        W\t駅\tエキ\t1\t0\t20\n\
        W\tは\tワ\t0\t1\t4\n";

    #[test]
    fn lexicon_text_becomes_a_dictionary() {
        let dict = parse_lexicon(LEXICON).unwrap();
        let dict = Dictionary::parse(&dict.to_bytes()).unwrap();
        let (ids, stress) = text_to_chibi_input("駅は、", Some(&dict));
        let symbols: Vec<&str> = ids.iter().map(|&i| CHIBI_SYMBOLS[usize::from(i)]).collect();
        assert_eq!(symbols.join(" "), "<bos> e k i w a _ <eos>");
        assert_eq!(stress, [0, 3, 1, 1, 1, 1, 0, 0]);
    }

    #[test]
    fn damaged_lexicons_are_rejected() {
        assert!(parse_lexicon("").is_err());
        assert!(parse_lexicon(&LEXICON.replace("\t0\t20", "\t7\t20")).is_err());
        assert!(parse_lexicon(&LEXICON.replace("エキ", "えき")).is_err());
    }
}
