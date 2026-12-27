//! Speaks the sentences of one split of a corpus, one WAV per sentence, for `tools/listen/cer.py`.
//!
//! `speak_corpus <corpus.jsonl> <split> <tokens | text> <model.kkts | teacher.safetensors> <out dir>`
//!
//! With `text`, a `.kkts` model reads the sentences with its own dictionary. The teacher can't read.

use std::error::Error;
use std::path::Path;

use karikari_engine::vocoder::Vocoder;
use karikari_engine::wav::encode_pcm16;
use karikari_engine::{SAMPLE_RATE, TtsEngine};
use karikari_train::safetensors::parse_corpus_line;
use karikari_train::teacher::ChibiTtsTeacher;

const SEED: u64 = 42;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [corpus, split, input, model, out] = &args[..] else {
        return Err("usage: speak_corpus <corpus.jsonl> <split> <tokens|text> <model> <out>".into());
    };
    let from_text = match input.as_str() {
        "tokens" => false,
        "text" => true,
        _ => return Err("the input is tokens or text".into()),
    };
    std::fs::create_dir_all(out)?;
    let is_teacher = model.ends_with(".safetensors");
    let teacher = is_teacher.then(|| ChibiTtsTeacher::from_safetensors_file(Path::new(model)));
    let teacher = teacher.transpose().map_err(|e| e.to_string())?;
    let student = match &teacher {
        Some(_) => None,
        None => {
            Some(TtsEngine::from_kkts_bytes(&std::fs::read(model)?).map_err(|e| format!("{e:?}"))?)
        }
    };
    if from_text && student.as_ref().is_some_and(|s| s.dictionary().is_none()) {
        return Err(format!("{model} has no dictionary to read text with").into());
    }

    let lines = std::fs::read_to_string(corpus)?;
    let lines = lines.lines().map(parse_corpus_line).collect::<Result<Vec<_>, _>>();
    let lines = lines.map_err(|e| e.to_string())?.into_iter().filter(|line| line.split == *split);
    // The voices take turns.
    for (i, u) in lines.enumerate() {
        let voice = i % 2;
        let pcm = if let Some(teacher) = &teacher {
            let f = teacher
                .synthesize_features(&u.token_ids, &u.stress, voice as u16, 1.0)
                .map_err(|e| e.to_string())?;
            Vocoder::new().synthesize_flat(&f.frames_135, f.num_frames(), SEED)
        } else if let Some(student) = &student {
            let spoken = if from_text {
                student.synthesize_text(&u.text, voice, 1.0, SEED)
            } else {
                student.synthesize_tokens(&u.token_ids, &u.stress, voice, 1.0, SEED)
            };
            spoken.map_err(|e| format!("{e:?}"))?.0
        } else {
            unreachable!("one of the two was loaded");
        };
        std::fs::write(Path::new(out).join(format!("{i}.wav")), encode_pcm16(&pcm, SAMPLE_RATE))?;
    }
    Ok(())
}
