//! With the models of README.md in models/: cargo test -- --include-ignored
use std::path::Path;
use std::sync::Arc;

use karikari_tts::{Engine, Options, Precision, Reader, Stream, VOICE};

const TEXT: &str = "今日は朝から晴れているので、散歩に行きます。帰りにパンを買いました。";

fn reader(name: &str) -> Reader {
    Reader::from_folder(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models")), name)
        .expect("the models, see README.md")
}

fn power(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

#[test]
fn the_voice_stays_small() {
    assert!(VOICE.len() < 700_000, "{} bytes", VOICE.len());
}

#[test]
#[ignore = "needs the models"]
fn both_sizes_speak_alike() {
    let large = include_bytes!("../../../voice/chibi-tts-mixed.gguf").to_vec();
    for name in ["chibi", "lexibit"] {
        let small = karikari_tts::engine(reader(name)).unwrap();
        let large = Engine::new(large.clone(), reader(name), Precision::default()).unwrap();
        assert_eq!(small.voices(), ["yamato", "mio"]);
        for voice in 0..2 {
            let options = Options { voice, ..Options::default() };
            let (a, b) = (small.speak(TEXT, &options).unwrap(), large.speak(TEXT, &options).unwrap());
            let (length, loudness) = (a.len() as f32 / b.len() as f32, power(&a) / power(&b));
            assert!((0.9..1.1).contains(&length), "{name}, voice {voice}: x{length} the length");
            assert!((0.7..1.4).contains(&loudness), "{name}, voice {voice}: x{loudness} the loudness");
        }
    }
}

#[test]
#[ignore = "needs the models"]
fn speaks_while_the_text_comes_in() {
    let mut stream =
        Stream::new(Arc::new(karikari_tts::engine(reader("lexibit")).unwrap()), Options::default());
    stream.push("今日は朝から晴れているので、");
    assert!(stream.next_audio().unwrap().is_some_and(|audio| power(&audio) > 0.01));
    assert!(stream.next_audio().unwrap().is_none());
}
