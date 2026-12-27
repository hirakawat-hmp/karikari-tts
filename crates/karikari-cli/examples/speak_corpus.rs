//! Speaks the validation sentences of a corpus, one WAV per sentence, for `tools/listen/cer.py`.
//!
//! `speak_corpus <corpus.jsonl> <model.kkts | teacher.safetensors> <out dir>`

use std::error::Error;
use std::path::Path;

use karikari_engine::vocoder::Vocoder;
use karikari_engine::wav::encode_pcm16;
use karikari_engine::{SAMPLE_RATE, TtsEngine};
use karikari_train::teacher::{ChibiTtsTeacher, read_corpus};

const SEED: u64 = 42;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [corpus, model, out] = &args[..] else {
        return Err("usage: speak_corpus <corpus.jsonl> <model> <out dir>".into());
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

    // The corpus holds each sentence once per voice. The voices take turns.
    let corpus = read_corpus(Path::new(corpus), "validation").map_err(|e| e.to_string())?;
    for (i, pair) in corpus.as_chunks::<2>().0.iter().enumerate() {
        let u = &pair[i % 2];
        let pcm = if let Some(teacher) = &teacher {
            let f = teacher
                .synthesize_features(&u.token_ids, &u.stress, u.voice_id, 1.0)
                .map_err(|e| e.to_string())?;
            Vocoder::new().synthesize_flat(&f.frames_135, f.num_frames(), SEED)
        } else if let Some(student) = &student {
            student
                .synthesize_tokens(&u.token_ids, &u.stress, u.voice_id as usize, 1.0, SEED)
                .map_err(|e| format!("{e:?}"))?
                .0
        } else {
            unreachable!("one of the two was loaded");
        };
        std::fs::write(Path::new(out).join(format!("{i}.wav")), encode_pcm16(&pcm, SAMPLE_RATE))?;
    }
    Ok(())
}
