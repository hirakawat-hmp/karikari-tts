//! The voice in `assets/` loads, reads text with its own dictionary, and speaks on every platform.

use karikari_engine::{SAMPLE_RATE, TtsEngine};

#[test]
fn the_bundled_voice_speaks() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/ja.kkts");
    let engine = TtsEngine::from_kkts_bytes(&std::fs::read(path).unwrap()).unwrap();
    for voice in 0..2 {
        let (pcm, _) = engine.synthesize_text("今日は良い天気ですね。", voice, 1.0, 42).unwrap();
        let seconds = pcm.len() as f32 / SAMPLE_RATE as f32;
        assert!((1.0..3.0).contains(&seconds), "voice {voice}: {seconds} s");
        let rms = (pcm.iter().map(|v| v * v).sum::<f32>() / pcm.len() as f32).sqrt();
        assert!((0.03..0.5).contains(&rms), "voice {voice}: rms {rms}");
        assert!(pcm.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }
}
