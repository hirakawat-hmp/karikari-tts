//! Times the voice model and the vocoder on one thread: `bench_model <model.kkts>`.

use std::hint::black_box;
use std::time::Instant;

use karikari_engine::{HOP_LENGTH, SAMPLE_RATE, TtsEngine, expand_frames, vocoder::Vocoder};

fn main() {
    let path = std::env::args().nth(1).expect("usage: bench_model <model.kkts>");
    let engine = TtsEngine::from_kkts_bytes(&std::fs::read(path).unwrap()).unwrap();
    let tokens: Vec<u16> = (0..80).map(|i| 5 + (i * 7 % 30) as u16).collect();
    let frames = expand_frames(&vec![12; tokens.len()]).unwrap();
    let stress = vec![0i8; tokens.len()];
    let n = 12 * tokens.len();
    let per_10s = 1e3 * 10.0 / ((n * HOP_LENGTH) as f64 / SAMPLE_RATE as f64);
    let vocoder = Vocoder::new();
    let (mut a, mut v) = (Vec::new(), Vec::new());
    let mut x = Vec::new();
    for _ in 0..25 {
        let t = Instant::now();
        x = engine.acoustic.infer(black_box(&tokens), &stress, &frames, 0).unwrap();
        a.push(t.elapsed().as_secs_f64() * per_10s);
        let t = Instant::now();
        black_box(vocoder.synthesize_flat(black_box(&x), n, 1));
        v.push(t.elapsed().as_secs_f64() * per_10s);
    }
    a.sort_by(f64::total_cmp);
    v.sort_by(f64::total_cmp);
    println!("ms per 10 s: acoustic {:.1}, vocoder {:.1} (check {:.4})", a[5], v[5], x[1000]);
}
