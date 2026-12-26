use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

use karikari_core::quant::pack_ternary5;
use karikari_core::{ACOUSTIC_DIM, CEP_CAUSAL, HARMONIC_DIM, HOP_LENGTH, SAMPLE_RATE};
use karikari_engine::bitlinear::ternary5_matvec;
use karikari_engine::vocoder::{DEFAULT_PEAK_LIMIT, Vocoder, encode_log_f0};
use karikari_engine::wav::encode_pcm16;

#[optimize(size)]
fn print_help() {
    eprintln!(
        "karikari-tts v2 CLI\n\
         Usage:\n\
         \x20 karikari info                     Show engine constants\n\
         \x20 karikari bench-bitlinear          Run baseline Ternary5 matvec verification & timing (JSON)\n\
         \x20 karikari synth-test [-o <out.wav>] Synthesize a 40-frame voiced+unvoiced vocoder test"
    );
}

#[optimize(size)]
fn run_bench_bitlinear() -> ExitCode {
    let rows = 512usize;
    let cols = 512usize;
    let mut packed = Vec::new();
    let mut dense = Vec::with_capacity(rows * cols);
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    for _ in 0..rows {
        let mut row = Vec::with_capacity(cols);
        for _ in 0..cols {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let t = ((state >> 61) % 3) as i8 - 1;
            row.push(t);
            dense.push(t as f32);
        }
        packed.extend_from_slice(&pack_ternary5(&row));
    }

    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) - 256.0) * 0.005).collect();
    let scale = 0.25f32;
    let mut expected = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += dense[r * cols + c] * x[c];
        }
        expected[r] = acc * scale;
    }

    let mut out = vec![0.0f32; rows];
    let mut times = Vec::with_capacity(10);
    let mut max_err = 0.0f32;

    for rep in 0..12 {
        let t0 = Instant::now();
        for _ in 0..100 {
            ternary5_matvec(
                black_box(&packed),
                black_box(scale),
                rows,
                cols,
                black_box(&x),
                black_box(&mut out),
            );
        }
        let dt = t0.elapsed().as_secs_f64();
        if rep >= 2 {
            times.push(dt);
        }
    }

    for (a, b) in out.iter().zip(&expected) {
        max_err = max_err.max((a - b).abs());
    }
    if max_err > 1e-4 {
        eprintln!("verification failed: max_err={max_err}");
        return ExitCode::FAILURE;
    }

    times.sort_by(f64::total_cmp);
    let best_s = times[0];
    let median_s = times[times.len() / 2];
    println!(
        "{{\"impl\": \"rust-baseline\", \"error\": {max_err:.3e}, \"best_s\": {best_s:.6}, \"median_s\": {median_s:.6}}}"
    );
    ExitCode::SUCCESS
}

#[optimize(size)]
fn run_synth_test(args: &[String]) -> ExitCode {
    let mut out_path: Option<&str> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                if i + 1 >= args.len() {
                    eprintln!("missing path argument after {}", args[i]);
                    return ExitCode::FAILURE;
                }
                out_path = Some(args[i + 1].as_str());
                i += 2;
            }
            other => {
                eprintln!("unknown synth-test argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    const NUM_FRAMES: usize = 40;
    let mut frames = vec![[0.0f32; ACOUSTIC_DIM]; NUM_FRAMES];

    for (t, frame) in frames.iter_mut().enumerate() {
        // Default both branches to quiet floor (-7.0 * lifter[0]=2.0 => -14.0).
        frame[0] = -7.0;
        frame[HARMONIC_DIM] = -7.0;

        if t < 10 {
            // Unvoiced fricative-like onset (high-frequency noise burst).
            let env = ((t as f32) / 9.0).sin().max(0.25);
            frame[HARMONIC_DIM] = -1.4 + 0.5 * env;
            frame[HARMONIC_DIM + 1] = -0.65;
            frame[HARMONIC_DIM + 2] = 0.25;
            frame[ACOUSTIC_DIM - 1] = encode_log_f0(200.0);
        } else if t < 32 {
            // Voiced vowel-like core with rising-falling pitch contour (170 -> 240 -> 155 Hz).
            let p = ((t - 10) as f32) / 21.0;
            let f0_hz = 170.0 + 70.0 * (core::f32::consts::PI * p).sin() - 15.0 * p;
            frame[0] = -1.1;
            frame[1] = 0.75;
            frame[2] = 0.45;
            frame[3] = -0.35;
            frame[4] = 0.22;
            frame[CEP_CAUSAL] = 0.12;
            // Subtle breathiness on noise branch.
            frame[HARMONIC_DIM] = -3.4;
            frame[HARMONIC_DIM + 1] = -0.3;
            frame[ACOUSTIC_DIM - 1] = encode_log_f0(f0_hz);
        } else {
            // Unvoiced breathy release tail.
            let decay = 1.0 - ((t - 32) as f32) / 8.0;
            frame[HARMONIC_DIM] = -3.5 + 1.5 * decay;
            frame[HARMONIC_DIM + 1] = -0.4;
            frame[ACOUSTIC_DIM - 1] = encode_log_f0(155.0);
        }
    }

    let vocoder = Vocoder::new();
    let t0 = Instant::now();
    let samples = vocoder.synthesize(&frames, 42);
    let elapsed_s = t0.elapsed().as_secs_f64();

    let expected_samples = NUM_FRAMES * HOP_LENGTH;
    if samples.len() != expected_samples {
        eprintln!("synth-test failed: expected {expected_samples} samples, got {}", samples.len());
        return ExitCode::FAILURE;
    }

    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    for (idx, &s) in samples.iter().enumerate() {
        if !s.is_finite() {
            eprintln!("synth-test failed: non-finite sample at index {idx}");
            return ExitCode::FAILURE;
        }
        peak = peak.max(s.abs());
        sum_sq += (s as f64) * (s as f64);
    }
    let rms = (sum_sq / (samples.len() as f64)).sqrt();
    if peak > DEFAULT_PEAK_LIMIT + 1e-5 || rms <= 1e-3 {
        eprintln!("synth-test failed: unexpected levels rms={rms:.6}, peak={peak:.6}");
        return ExitCode::FAILURE;
    }

    let duration_s = (samples.len() as f64) / (SAMPLE_RATE as f64);
    let rtf = elapsed_s / duration_s;

    if let Some(path) = out_path {
        let wav = encode_pcm16(&samples, SAMPLE_RATE);
        if let Err(err) = std::fs::write(path, &wav) {
            eprintln!("failed to write WAV to {path}: {err}");
            return ExitCode::FAILURE;
        }
        println!(
            "synth-test ok | frames={NUM_FRAMES} | samples={} | duration={duration_s:.3}s | rms={rms:.4} | peak={peak:.4} | elapsed={:.3}ms | rtf={rtf:.4} | wav={path} ({} bytes)",
            samples.len(),
            elapsed_s * 1_000.0,
            wav.len()
        );
    } else {
        println!(
            "synth-test ok | frames={NUM_FRAMES} | samples={} | duration={duration_s:.3}s | rms={rms:.4} | peak={peak:.4} | elapsed={:.3}ms | rtf={rtf:.4}",
            samples.len(),
            elapsed_s * 1_000.0
        );
    }
    ExitCode::SUCCESS
}

#[optimize(size)]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("info") => {
            println!(
                "karikari-tts v2 | sample_rate={SAMPLE_RATE} Hz | hop={HOP_LENGTH} | acoustic_dim={ACOUSTIC_DIM}"
            );
            ExitCode::SUCCESS
        }
        Some("bench-bitlinear") => run_bench_bitlinear(),
        Some("synth-test") => run_synth_test(&args[2..]),
        _ => {
            print_help();
            ExitCode::SUCCESS
        }
    }
}
