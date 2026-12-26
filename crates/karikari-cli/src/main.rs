use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

use karikari_core::quant::pack_ternary5;
use karikari_core::{ACOUSTIC_DIM, HOP_LENGTH, SAMPLE_RATE};
use karikari_engine::bitlinear::ternary5_matvec;

#[optimize(size)]
fn print_help() {
    eprintln!(
        "karikari-tts v2 CLI\n\
         Usage:\n\
         \x20 karikari info             Show engine constants\n\
         \x20 karikari bench-bitlinear  Run baseline Ternary5 matvec verification & timing (JSON)"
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
fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        Some("info") => {
            println!(
                "karikari-tts v2 | sample_rate={SAMPLE_RATE} Hz | hop={HOP_LENGTH} | acoustic_dim={ACOUSTIC_DIM}"
            );
            ExitCode::SUCCESS
        }
        Some("bench-bitlinear") => run_bench_bitlinear(),
        _ => {
            print_help();
            ExitCode::SUCCESS
        }
    }
}
