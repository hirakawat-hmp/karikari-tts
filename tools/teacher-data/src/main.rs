//! Reads sentences with chibi-yomi, into the phoneme ids and pitches that the chibi-tts teacher takes.
//!
//! `teacher-data MODELS OUT.jsonl LIMIT CORPUS.jsonl...` takes lines of `text_id`, `text`, `split` and `source_license`, and
//! writes lines of `id`, `split`, `text`, `tokens` and `stress`, in the order of the files. LIMIT is the most
//! sentences of a split, or 0 for all.

use std::collections::{HashMap, HashSet};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use chibi_tts_rs::{Engine, Precision, Reader, read_model};
use serde::{Deserialize, Serialize};

/// The licenses of sentences whose teacher data may be published.
const LICENSES: [&str; 1] = ["CC0-1.0"];

#[derive(Deserialize)]
struct Sentence {
    text_id: String,
    text: String,
    split: String,
    source_license: String,
}

#[derive(Serialize)]
struct Line<'a> {
    id: &'a str,
    split: &'a str,
    text: &'a str,
    tokens: Vec<usize>,
    stress: Vec<usize>,
}

/// The sentences of the files. Every mistake is reported, not only the first.
fn sentences(files: &[(String, String)]) -> Result<Vec<Sentence>, String> {
    let (mut all, mut wrong, mut ids) = (Vec::new(), Vec::new(), HashSet::new());
    for (name, content) in files {
        for (i, line) in content.lines().enumerate().filter(|(_, line)| !line.trim().is_empty()) {
            let at = format!("{name}:{}", i + 1);
            let sentence: Sentence = match serde_json::from_str(line) {
                Ok(sentence) => sentence,
                Err(e) => {
                    wrong.push(format!("{at}: {e}"));
                    continue;
                }
            };
            if !["train", "validation", "test"].contains(&sentence.split.as_str()) {
                wrong.push(format!(
                    "{at}: split is {:?}, not train, validation or test",
                    sentence.split
                ));
            }
            if !LICENSES.contains(&sentence.source_license.as_str()) {
                wrong.push(format!(
                    "{at}: source_license is {:?}, not CC0-1.0",
                    sentence.source_license
                ));
            }
            if !ids.insert(sentence.text_id.clone()) {
                wrong.push(format!("{at}: text_id {:?} is there already", sentence.text_id));
            }
            all.push(sentence);
        }
    }
    if wrong.is_empty() { Ok(all) } else { Err(wrong.join("\n")) }
}

fn run(args: &[String]) -> Result<(), String> {
    let [models, out, limit, corpora @ ..] = args else {
        return Err("teacher-data MODELS OUT.jsonl LIMIT CORPUS.jsonl...".into());
    };
    let limit: usize = limit.parse().map_err(|e| format!("limit {limit:?}: {e}"))?;
    if corpora.is_empty() {
        return Err("no corpus is given".into());
    }
    let files = corpora
        .iter()
        .map(|path| {
            Ok((path.clone(), std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut all = sentences(&files)?;
    if limit > 0 {
        let mut taken = HashMap::new();
        all.retain(|s| {
            let count = taken.entry(s.split.clone()).or_insert(0);
            *count += 1;
            *count <= limit
        });
    }

    let models = Path::new(models);
    let reader = Reader::from_folder(models, "chibi").map_err(|e| e.to_string())?;
    let voice = read_model(&models.join("chibi-tts-int4.gguf")).map_err(|e| e.to_string())?;
    let engine = Engine::new(voice, reader, Precision::default()).map_err(|e| e.to_string())?;

    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut read: Vec<(usize, Result<Line, String>)> = std::thread::scope(|scope| {
        let work = || {
            let mut done = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(s) = all.get(i) else { return done };
                done.push((
                    i,
                    match engine.read(&s.text) {
                        Ok(Some(u)) => Ok(Line {
                            id: &s.text_id,
                            split: &s.split,
                            text: &s.text,
                            tokens: u.ids,
                            stress: u.pitch,
                        }),
                        Ok(None) => Err(format!("{}: there is nothing to pronounce", s.text_id)),
                        Err(e) => Err(format!("{}: {e}", s.text_id)),
                    },
                ));
            }
        };
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        workers.into_iter().flat_map(|w| w.join().unwrap()).collect()
    });
    read.sort_by_key(|(i, _)| *i);
    let wrong: Vec<_> = read.iter().filter_map(|(_, line)| line.as_ref().err().cloned()).collect();
    if !wrong.is_empty() {
        return Err(wrong.join("\n"));
    }

    let mut file = BufWriter::new(std::fs::File::create(out).map_err(|e| format!("{out}: {e}"))?);
    for line in read.into_iter().filter_map(|(_, line)| line.ok()) {
        serde_json::to_writer(&mut file, &line).map_err(|e| e.to_string())?;
        file.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    file.flush().map_err(|e| e.to_string())?;
    println!("{} sentences read into {out}", all.len());
    Ok(())
}

fn main() {
    if let Err(why) = run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        eprintln!("{why}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_every_mistake() {
        let good =
            r#"{"text_id": "a", "text": "はい。", "split": "train", "source_license": "CC0-1.0"}"#;
        let file = |content: String| [("f".to_string(), content)];
        assert_eq!(sentences(&file(format!("{good}\n\n"))).unwrap().len(), 1);
        let bad =
            [good, good, &good.replace("CC0-1.0", "unknown"), &good.replace("train", "dev"), "{"]
                .join("\n");
        let why = sentences(&file(bad)).err().unwrap();
        for expected in ["f:2: text_id", "f:3: source_license", "f:4: split", "f:5: "] {
            assert!(why.contains(expected), "{expected} is not in {why}");
        }
    }
}
