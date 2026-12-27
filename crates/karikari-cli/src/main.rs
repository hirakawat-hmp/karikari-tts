use std::hint::black_box;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use karikari_core::container::{ContainerView, SectionKind};
use karikari_core::quant::pack_ternary5;
use karikari_core::{ACOUSTIC_DIM, CEP_CAUSAL, HARMONIC_DIM, HOP_LENGTH, QuantKind, SAMPLE_RATE};
use karikari_engine::TtsEngine;
use karikari_engine::bitlinear::ternary5_matvec;
use karikari_engine::vocoder::{DEFAULT_PEAK_LIMIT, Vocoder, encode_log_f0};
use karikari_engine::wav::encode_pcm16;
use karikari_train::ablation::{
    AcousticSample, ArchKind, StudentConfig, TrainConfig, run_ablation_experiment,
};
use karikari_train::duration::{DurationSample, DurationTrainConfig, train_duration_model};
use karikari_train::export::{build_starter_g2p_dict, export_kkts_bundle};
use karikari_train::loss::AcousticLossWeights;
use karikari_train::parallel::default_num_threads;
use karikari_train::safetensors::TeacherCacheRecord;
use karikari_train::teacher::{
    ChibiTtsTeacher, builtin_japanese_corpus, read_teacher_cache, write_teacher_cache,
};

#[optimize(size)]
fn print_help() {
    eprintln!(
        "karikari-tts v2 CLI\n\
         Usage:\n\
         \x20 karikari info                                  Show engine constants\n\
         \x20 karikari bench-bitlinear                       Run Ternary5 matvec verification & timing (JSON)\n\
         \x20 karikari synth-test [-o <out.wav>]             Synthesize a 40-frame voiced+unvoiced vocoder test\n\
         \x20 karikari dump-teacher --model <path> --out <kktc> [--wav-sample <wav>] [--threads N]\n\
         \x20                                                Run pure-Rust chibi-tts teacher & dump KKTC cache\n\
         \x20 karikari ablate --cache <kktc> [--suite all|iso-width|iso-100k|iso-150k] [--epochs N] [--batch N] [--threads N] [--save-dir <dir>]\n\
         \x20                                                Run Phase 2 pure-Rust architecture ablation\n\
         \x20 karikari train-kkts --cache <kktc> --out <f16.kkts> [--out-i8 <i8.kkts>] [--epochs N] [--dur-epochs N] [--batch N] [--threads N]\n\
         \x20                                                Train HybridConvRgLruBit158 + duration model and export .kkts\n\
         \x20 karikari synth --model <model.kkts> --text <text> --out <out.wav> [--voice 0|1] [--speed 1.0] [--seed 42]\n\
         \x20                                                Synthesize Japanese speech end-to-end from a .kkts bundle"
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
        "{{\"impl\": \"rust-lut16\", \"error\": {max_err:.3e}, \"best_s\": {best_s:.6}, \"median_s\": {median_s:.6}}}"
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
fn synthesize_frames_to_wav(
    frames_flat: &[f32],
    wav_path: &Path,
    seed: u64,
) -> Result<(f64, f32), String> {
    let n_frames = frames_flat.len() / ACOUSTIC_DIM;
    let mut frames = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let mut arr = [0.0f32; ACOUSTIC_DIM];
        arr.copy_from_slice(&frames_flat[f * ACOUSTIC_DIM..(f + 1) * ACOUSTIC_DIM]);
        frames.push(arr);
    }
    let vocoder = Vocoder::new();
    let samples = vocoder.synthesize(&frames, seed);
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    for &s in &samples {
        if !s.is_finite() {
            return Err("non-finite sample generated by vocoder".to_string());
        }
        peak = peak.max(s.abs());
        sum_sq += (s as f64) * (s as f64);
    }
    let rms = (sum_sq / (samples.len().max(1) as f64)).sqrt();
    if let Some(parent) = wav_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let wav = encode_pcm16(&samples, SAMPLE_RATE);
    std::fs::write(wav_path, wav).map_err(|e| e.to_string())?;
    Ok((rms, peak))
}

#[optimize(size)]
fn run_dump_teacher(args: &[String]) -> ExitCode {
    let mut model_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut wav_sample: Option<String> = None;
    let mut num_threads = default_num_threads();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --model");
                    return ExitCode::FAILURE;
                }
                model_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--out" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --out");
                    return ExitCode::FAILURE;
                }
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--wav-sample" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --wav-sample");
                    return ExitCode::FAILURE;
                }
                wav_sample = Some(args[i + 1].clone());
                i += 2;
            }
            "--threads" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --threads");
                    return ExitCode::FAILURE;
                }
                match args[i + 1].parse::<usize>() {
                    Ok(n) if n > 0 => num_threads = n,
                    _ => {
                        eprintln!("invalid --threads value: {}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("unknown dump-teacher argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    let (Some(model_path), Some(out_path)) = (model_path, out_path) else {
        eprintln!("dump-teacher requires --model <model.safetensors> --out <cache.kktc>");
        return ExitCode::FAILURE;
    };

    let t_load = Instant::now();
    let teacher = match ChibiTtsTeacher::from_safetensors_file(Path::new(&model_path)) {
        Ok(t) => Arc::new(t),
        Err(err) => {
            eprintln!("failed to load teacher model {model_path}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    let corpus = builtin_japanese_corpus();
    let n = corpus.len();
    let active_threads = num_threads.min(n).max(1);

    let t_run = Instant::now();
    let shard_results: Result<Vec<Vec<TeacherCacheRecord>>, String> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(active_threads);
        for tid in 0..active_threads {
            let start = (tid * n) / active_threads;
            let end = ((tid + 1) * n) / active_threads;
            let slice = &corpus[start..end];
            let teacher_ref = Arc::clone(&teacher);
            handles.push(s.spawn(move || -> Result<Vec<TeacherCacheRecord>, String> {
                let mut local = Vec::with_capacity(slice.len());
                for u in slice {
                    let rec = teacher_ref
                        .synthesize_features(&u.token_ids, &u.stress, u.voice_id, 1.0)
                        .map_err(|e| format!("utterance {}: {e}", u.id))?;
                    local.push(rec);
                }
                Ok(local)
            }));
        }
        let mut all = Vec::with_capacity(active_threads);
        for h in handles {
            all.push(h.join().map_err(|_| "teacher worker thread panicked".to_string())??);
        }
        Ok(all)
    });

    let records: Vec<TeacherCacheRecord> = match shard_results {
        Ok(shards) => shards.into_iter().flatten().collect(),
        Err(err) => {
            eprintln!("teacher synthesis failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let synth_s = t_run.elapsed().as_secs_f64();

    if let Err(err) = write_teacher_cache(Path::new(&out_path), &records) {
        eprintln!("failed to write KKTC cache {out_path}: {err}");
        return ExitCode::FAILURE;
    }

    let total_frames: usize = records.iter().map(TeacherCacheRecord::num_frames).sum();
    let total_audio_s = (total_frames as f64) * (HOP_LENGTH as f64) / (SAMPLE_RATE as f64);
    let cache_bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "dump-teacher ok | load={load_ms:.1}ms | utterances={} | frames={total_frames} | audio={total_audio_s:.1}s | elapsed={synth_s:.2}s ({active_threads} threads, RTF={:.4}) | cache={out_path} ({:.2} MB)",
        records.len(),
        synth_s / total_audio_s,
        cache_bytes as f64 / (1024.0 * 1024.0)
    );

    if let Some(wav_path) = wav_sample
        && let Some(first) = records.first()
    {
        match synthesize_frames_to_wav(&first.frames_135, Path::new(&wav_path), 42) {
            Ok((rms, peak)) => {
                println!(
                    "teacher-wav ok | frames={} | rms={rms:.4} | peak={peak:.4} | wav={wav_path}",
                    first.num_frames()
                );
            }
            Err(err) => {
                eprintln!("failed to synthesize sample WAV: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    ExitCode::SUCCESS
}

#[optimize(size)]
fn run_ablate(args: &[String]) -> ExitCode {
    let mut cache_path: Option<String> = None;
    let mut suite = String::from("all");
    let mut epochs = 120usize;
    let mut batch_size = 8usize;
    let mut num_threads = default_num_threads();
    let mut save_dir: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--cache" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --cache");
                    return ExitCode::FAILURE;
                }
                cache_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--suite" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --suite");
                    return ExitCode::FAILURE;
                }
                suite = args[i + 1].clone();
                i += 2;
            }
            "--epochs" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --epochs");
                    return ExitCode::FAILURE;
                }
                match args[i + 1].parse::<usize>() {
                    Ok(n) if n > 0 => epochs = n,
                    _ => {
                        eprintln!("invalid --epochs value: {}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--batch" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --batch");
                    return ExitCode::FAILURE;
                }
                match args[i + 1].parse::<usize>() {
                    Ok(n) if n > 0 => batch_size = n,
                    _ => {
                        eprintln!("invalid --batch value: {}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--threads" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --threads");
                    return ExitCode::FAILURE;
                }
                match args[i + 1].parse::<usize>() {
                    Ok(n) if n > 0 => num_threads = n,
                    _ => {
                        eprintln!("invalid --threads value: {}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--save-dir" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --save-dir");
                    return ExitCode::FAILURE;
                }
                save_dir = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                eprintln!("unknown ablate argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    let Some(cache_path) = cache_path else {
        eprintln!("ablate requires --cache <cache.kktc>");
        return ExitCode::FAILURE;
    };

    let records = match read_teacher_cache(Path::new(&cache_path)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("failed to read KKTC cache {cache_path}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let corpus_meta = builtin_japanese_corpus();
    let use_builtin_split = records.len() == corpus_meta.len();
    let mut train_samples = Vec::new();
    let mut eval_samples = Vec::new();

    for (idx, rec) in records.iter().enumerate() {
        let (is_eval, category) = if use_builtin_split {
            (corpus_meta[idx].is_eval, corpus_meta[idx].category)
        } else {
            (idx % 5 == 4, AcousticSample::infer_category(rec))
        };
        let sample = AcousticSample::from_teacher_record(idx, category, rec);
        if is_eval {
            eval_samples.push(sample);
        } else {
            train_samples.push(sample);
        }
    }

    let train_frames: usize = train_samples.iter().map(|s| s.num_frames).sum();
    let eval_frames: usize = eval_samples.iter().map(|s| s.num_frames).sum();
    println!(
        "ablate dataset | train={} utt ({train_frames} frames) | eval={} utt ({eval_frames} frames) | epochs={epochs} | batch={batch_size} | threads={num_threads}",
        train_samples.len(),
        eval_samples.len()
    );

    let mut configs: Vec<(&'static str, StudentConfig)> = Vec::new();
    let add_iso_width = |list: &mut Vec<(&'static str, StudentConfig)>| {
        for arch in [
            ArchKind::LoopedConvI4,
            ArchKind::LoopedConvBit158,
            ArchKind::HybridConvRgLruBit158,
            ArchKind::HybridConvBiRgLruBit158,
        ] {
            list.push((
                match arch {
                    ArchKind::LoopedConvI4 => "iso-width/baseline-c-i4 (C128 H512 L6)",
                    ArchKind::LoopedConvBit158 => "iso-width/cand-a-bit158 (C128 H512 L6)",
                    ArchKind::HybridConvRgLruBit158 => "iso-width/cand-b-causal (C128 H512 L6)",
                    ArchKind::HybridConvBiRgLruBit158 => "iso-width/cand-b-bi (C128 H512 L6)",
                },
                StudentConfig {
                    arch,
                    channels: 128,
                    hidden_dim: 512,
                    kernel_size: 7,
                    num_loops: 6,
                    seed: 42,
                },
            ));
        }
    };
    let add_iso_100k = |list: &mut Vec<(&'static str, StudentConfig)>| {
        list.push((
            "iso-100k/baseline-c-i4 (C96 H576 L6)",
            StudentConfig {
                arch: ArchKind::LoopedConvI4,
                channels: 96,
                hidden_dim: 576,
                kernel_size: 7,
                num_loops: 6,
                seed: 42,
            },
        ));
        list.push((
            "iso-100k/cand-a-bit158 (C128 H768 L6)",
            StudentConfig {
                arch: ArchKind::LoopedConvBit158,
                channels: 128,
                hidden_dim: 768,
                kernel_size: 7,
                num_loops: 6,
                seed: 42,
            },
        ));
        list.push((
            "iso-100k/cand-b-causal (C128 H640 L6)",
            StudentConfig {
                arch: ArchKind::HybridConvRgLruBit158,
                channels: 128,
                hidden_dim: 640,
                kernel_size: 7,
                num_loops: 6,
                seed: 42,
            },
        ));
        list.push((
            "iso-100k/cand-b-bi (C128 H640 L6)",
            StudentConfig {
                arch: ArchKind::HybridConvBiRgLruBit158,
                channels: 128,
                hidden_dim: 640,
                kernel_size: 7,
                num_loops: 6,
                seed: 42,
            },
        ));
    };
    let add_iso_150k = |list: &mut Vec<(&'static str, StudentConfig)>| {
        list.push((
            "iso-150k/baseline-c-i4 (C128 H704 L6)",
            StudentConfig {
                arch: ArchKind::LoopedConvI4,
                channels: 128,
                hidden_dim: 704,
                kernel_size: 7,
                num_loops: 6,
                seed: 42,
            },
        ));
        list.push((
            "iso-150k/cand-a-bit158 (C160 H1152 L6)",
            StudentConfig {
                arch: ArchKind::LoopedConvBit158,
                channels: 160,
                hidden_dim: 1152,
                kernel_size: 7,
                num_loops: 6,
                seed: 42,
            },
        ));
        list.push((
            "iso-150k/cand-b-causal (C160 H1024 L6)",
            StudentConfig {
                arch: ArchKind::HybridConvRgLruBit158,
                channels: 160,
                hidden_dim: 1024,
                kernel_size: 7,
                num_loops: 6,
                seed: 42,
            },
        ));
        list.push((
            "iso-150k/cand-b-bi (C160 H1024 L6)",
            StudentConfig {
                arch: ArchKind::HybridConvBiRgLruBit158,
                channels: 160,
                hidden_dim: 1024,
                kernel_size: 7,
                num_loops: 6,
                seed: 42,
            },
        ));
    };

    match suite.as_str() {
        "iso-width" => add_iso_width(&mut configs),
        "iso-100k" => add_iso_100k(&mut configs),
        "iso-150k" => add_iso_150k(&mut configs),
        "all" => {
            add_iso_width(&mut configs);
            add_iso_100k(&mut configs);
            add_iso_150k(&mut configs);
        }
        other => {
            eprintln!("unknown --suite '{other}' (expected all|iso-width|iso-100k|iso-150k)");
            return ExitCode::FAILURE;
        }
    }

    let train_cfg = TrainConfig { epochs, batch_size, num_threads, ..TrainConfig::default() };
    let loss_w = AcousticLossWeights { log_f0: 20.0, ..AcousticLossWeights::default() };

    println!(
        "\n| Model | Params | Size (F16 head) | Size (I8 head) | Eval Loss | Causal LSD (dB) | Noise LSD (dB) | F0 RMSE (cents) | Short F0 | Long F0 | Quest F0 | 1T RTF | Train s |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    for (label, cfg) in configs {
        let (mut model, res) =
            run_ablation_experiment(label, cfg, &train_samples, &eval_samples, train_cfg, &loss_w);
        let ov = res.final_eval.overall;
        println!(
            "| {label} | {} | {:.1} KB | {:.1} KB | {:.4} | {:.2} | {:.2} | {:.1} | {:.1} | {:.1} | {:.1} | {:.4} | {:.1}s |",
            res.size.total_params,
            res.size.total_bytes_f16_head as f64 / 1024.0,
            res.size.total_bytes_i8_head as f64 / 1024.0,
            ov.weighted_loss,
            ov.causal_lsd_db,
            ov.noise_lsd_db,
            ov.f0_rmse_cents,
            res.final_eval.short.f0_rmse_cents,
            res.final_eval.long.f0_rmse_cents,
            res.final_eval.question.f0_rmse_cents,
            res.infer_rtf_1thread,
            res.train_seconds,
        );

        if let Some(dir) = &save_dir {
            let safe_name: String =
                label.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
            let dir_path = Path::new(dir);
            let _ = std::fs::create_dir_all(dir_path);
            let packed = model.export_packed_bytes();
            let bin_path = dir_path.join(format!("{safe_name}.bin"));
            let _ = std::fs::write(&bin_path, packed);

            if let Some(sample) = eval_samples.first() {
                let mut pred = vec![0.0f32; sample.num_frames * ACOUSTIC_DIM];
                model.forward(sample, &mut pred);
                let wav_path = dir_path.join(format!("{safe_name}_eval0.wav"));
                let _ = synthesize_frames_to_wav(&pred, &wav_path, 42);
            }
        }
    }

    ExitCode::SUCCESS
}

#[optimize(size)]
fn run_train_kkts(args: &[String]) -> ExitCode {
    let mut cache_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut out_i8_path: Option<String> = None;
    let mut epochs = 100usize;
    let mut dur_epochs = 120usize;
    let mut batch_size = 8usize;
    let mut num_threads = default_num_threads();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--cache" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --cache");
                    return ExitCode::FAILURE;
                }
                cache_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--out" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --out");
                    return ExitCode::FAILURE;
                }
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--out-i8" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --out-i8");
                    return ExitCode::FAILURE;
                }
                out_i8_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--epochs" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --epochs");
                    return ExitCode::FAILURE;
                }
                match args[i + 1].parse::<usize>() {
                    Ok(n) if n > 0 => epochs = n,
                    _ => {
                        eprintln!("invalid --epochs value: {}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--dur-epochs" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --dur-epochs");
                    return ExitCode::FAILURE;
                }
                match args[i + 1].parse::<usize>() {
                    Ok(n) if n > 0 => dur_epochs = n,
                    _ => {
                        eprintln!("invalid --dur-epochs value: {}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--batch" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --batch");
                    return ExitCode::FAILURE;
                }
                match args[i + 1].parse::<usize>() {
                    Ok(n) if n > 0 => batch_size = n,
                    _ => {
                        eprintln!("invalid --batch value: {}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--threads" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --threads");
                    return ExitCode::FAILURE;
                }
                match args[i + 1].parse::<usize>() {
                    Ok(n) if n > 0 => num_threads = n,
                    _ => {
                        eprintln!("invalid --threads value: {}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("unknown train-kkts argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    let (Some(cache_path), Some(out_path)) = (cache_path, out_path) else {
        eprintln!("train-kkts requires --cache <cache.kktc> --out <model.kkts>");
        return ExitCode::FAILURE;
    };

    let records = match read_teacher_cache(Path::new(&cache_path)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("failed to read KKTC cache {cache_path}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let corpus_meta = builtin_japanese_corpus();
    let use_builtin_split = records.len() == corpus_meta.len();
    let mut train_ac = Vec::new();
    let mut eval_ac = Vec::new();
    let mut train_dur = Vec::new();
    let mut eval_dur = Vec::new();

    for (idx, rec) in records.iter().enumerate() {
        let (is_eval, category) = if use_builtin_split {
            (corpus_meta[idx].is_eval, corpus_meta[idx].category)
        } else {
            (idx % 5 == 4, AcousticSample::infer_category(rec))
        };
        let ac_s = AcousticSample::from_teacher_record(idx, category, rec);
        let dur_s = DurationSample::from_teacher_record(rec);
        if is_eval {
            eval_ac.push(ac_s);
            eval_dur.push(dur_s);
        } else {
            train_ac.push(ac_s);
            train_dur.push(dur_s);
        }
    }

    println!(
        "train-kkts | train={} utt | eval={} utt | ac_epochs={epochs} | dur_epochs={dur_epochs} | batch={batch_size} | threads={num_threads}",
        train_ac.len(),
        eval_ac.len()
    );

    // 1. Train DurationRgLruBit158
    let dur_cfg = DurationTrainConfig::default();
    let (dur_model, dur_metrics) =
        train_duration_model(dur_cfg, &train_dur, &eval_dur, dur_epochs, batch_size, num_threads);
    println!(
        "duration-model ok | bytes={} ({:.2} KB) | eval_loss={:.4} | frame_mae={:.2} | pause_acc={:.1}% | train={:.1}s",
        dur_metrics.packed_bytes,
        dur_metrics.packed_bytes as f64 / 1024.0,
        dur_metrics.eval_loss,
        dur_metrics.frame_mae,
        dur_metrics.pause_accuracy * 100.0,
        dur_metrics.train_secs
    );

    // 2. Train winning ADR-0006 HybridConvRgLruBit158 (C128 H512 K7 L6)
    let ac_cfg = StudentConfig {
        arch: ArchKind::HybridConvRgLruBit158,
        channels: 128,
        hidden_dim: 512,
        kernel_size: 7,
        num_loops: 6,
        seed: 42,
    };
    let train_cfg = TrainConfig { epochs, batch_size, num_threads, ..TrainConfig::default() };
    let loss_w = AcousticLossWeights { log_f0: 20.0, ..AcousticLossWeights::default() };
    let (ac_model, ac_res) = run_ablation_experiment(
        "karikari-v2-hybrid-bit158",
        ac_cfg,
        &train_ac,
        &eval_ac,
        train_cfg,
        &loss_w,
    );
    let ov = ac_res.final_eval.overall;
    println!(
        "acoustic-model ok | eval_loss={:.4} | causal_lsd={:.2} dB | noise_lsd={:.2} dB | f0_rmse={:.1} cents | train={:.1}s",
        ov.weighted_loss, ov.causal_lsd_db, ov.noise_lsd_db, ov.f0_rmse_cents, ac_res.train_seconds
    );

    let dict_bytes = build_starter_g2p_dict();
    let meta = b"karikari-tts-v2;arch=HybridConvRgLruBit158;voices=yamato,mio".to_vec();

    let save_bundle = |path_str: &str, head_q: QuantKind| -> Result<Vec<u8>, String> {
        let bytes = export_kkts_bundle(
            &ac_model,
            &dur_model,
            head_q,
            Some(dict_bytes.clone()),
            Some(meta.clone()),
        )
        .map_err(|e| e.to_string())?;
        if let Some(parent) = Path::new(path_str).parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(path_str, &bytes).map_err(|e| e.to_string())?;
        let view = ContainerView::parse(&bytes).map_err(|e| format!("{e:?}"))?;
        let ac_len = view.section(SectionKind::AcousticModel).map(|(_, b)| b.len()).unwrap_or(0);
        let dur_len = view.section(SectionKind::DurationModel).map(|(_, b)| b.len()).unwrap_or(0);
        let dict_len = view.section(SectionKind::G2pDict).map(|(_, b)| b.len()).unwrap_or(0);
        println!(
            "exported {path_str} ({head_q:?} head) | total={} B ({:.2} KB) | acoustic={} B | duration={} B | dict={} B",
            bytes.len(),
            bytes.len() as f64 / 1024.0,
            ac_len,
            dur_len,
            dict_len
        );
        Ok(bytes)
    };

    let f16_bytes = match save_bundle(&out_path, QuantKind::F16) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("failed to export {out_path}: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(i8_path) = &out_i8_path
        && let Err(err) = save_bundle(i8_path, QuantKind::I8)
    {
        eprintln!("failed to export {i8_path}: {err}");
        return ExitCode::FAILURE;
    }

    // Verify end-to-end karikari-engine inference speed on held-out eval utterances.
    match TtsEngine::from_kkts_bytes(&f16_bytes) {
        Ok(engine) => {
            let t0 = Instant::now();
            let mut total_samples = 0usize;
            for rec in records.iter().enumerate().filter(|(i, _)| {
                if use_builtin_split { corpus_meta[*i].is_eval } else { i % 5 == 4 }
            }) {
                if let Ok((pcm, _)) = engine.synthesize_tokens(
                    &rec.1.token_ids,
                    &rec.1.stress,
                    rec.1.voice_id as usize,
                    1.0,
                    42,
                ) {
                    total_samples += pcm.len();
                }
            }
            let elapsed = t0.elapsed().as_secs_f64();
            let audio_s = total_samples as f64 / SAMPLE_RATE as f64;
            println!(
                "engine-e2e-bench (1 thread, dur+acoustic+vocoder) | audio={audio_s:.2}s | elapsed={elapsed:.3}s | RTF={:.4} ({:.1}x realtime)",
                elapsed / audio_s.max(1e-6),
                audio_s / elapsed.max(1e-6)
            );
        }
        Err(err) => {
            eprintln!("engine load verification failed: {err:?}");
            return ExitCode::FAILURE;
        }
    }

    ExitCode::SUCCESS
}

#[optimize(size)]
fn run_synth(args: &[String]) -> ExitCode {
    let mut model_path: Option<String> = None;
    let mut text: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut voice_id = 0usize;
    let mut speed = 1.0f32;
    let mut seed = 42u64;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --model");
                    return ExitCode::FAILURE;
                }
                model_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--text" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --text");
                    return ExitCode::FAILURE;
                }
                text = Some(args[i + 1].clone());
                i += 2;
            }
            "--out" | "-o" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after {}", args[i]);
                    return ExitCode::FAILURE;
                }
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--voice" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --voice");
                    return ExitCode::FAILURE;
                }
                voice_id = match args[i + 1].parse() {
                    Ok(v) => v,
                    Err(_) => {
                        eprintln!("invalid --voice: {}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                };
                i += 2;
            }
            "--speed" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --speed");
                    return ExitCode::FAILURE;
                }
                speed = match args[i + 1].parse() {
                    Ok(v) => v,
                    Err(_) => {
                        eprintln!("invalid --speed: {}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                };
                i += 2;
            }
            "--seed" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value after --seed");
                    return ExitCode::FAILURE;
                }
                seed = match args[i + 1].parse() {
                    Ok(v) => v,
                    Err(_) => {
                        eprintln!("invalid --seed: {}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                };
                i += 2;
            }
            other => {
                eprintln!("unknown synth argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    let (Some(model_path), Some(text), Some(out_path)) = (model_path, text, out_path) else {
        eprintln!("synth requires --model <model.kkts> --text <japanese> --out <out.wav>");
        return ExitCode::FAILURE;
    };

    let bytes = match std::fs::read(&model_path) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("failed to read {model_path}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let t_load = Instant::now();
    let engine = match TtsEngine::from_kkts_bytes(&bytes) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("failed to parse .kkts model {model_path}: {err:?}");
            return ExitCode::FAILURE;
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    let t_synth = Instant::now();
    let (pcm, info) = match engine.synthesize_text(&text, voice_id, speed, seed) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("synthesis failed: {err:?}");
            return ExitCode::FAILURE;
        }
    };
    let synth_ms = t_synth.elapsed().as_secs_f64() * 1_000.0;
    let wav = encode_pcm16(&pcm, SAMPLE_RATE);

    if let Some(parent) = Path::new(&out_path).parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Err(err) = std::fs::write(&out_path, &wav) {
        eprintln!("failed to write {out_path}: {err}");
        return ExitCode::FAILURE;
    }

    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in &pcm {
        sum_sq += (s as f64) * (s as f64);
        peak = peak.max(s.abs());
    }
    let rms = (sum_sq / pcm.len().max(1) as f64).sqrt();
    let dur_s = pcm.len() as f64 / SAMPLE_RATE as f64;
    let rtf = (synth_ms / 1_000.0) / dur_s.max(1e-6);
    println!(
        "synth ok | load={load_ms:.2}ms | synth={synth_ms:.2}ms | tokens={} | frames={} | dur={dur_s:.2}s | RTF={rtf:.4} ({:.1}x) | rms={rms:.4} | peak={peak:.4} | wav={out_path}",
        info.num_tokens,
        info.num_frames,
        1.0 / rtf.max(1e-6)
    );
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
        Some("dump-teacher") => run_dump_teacher(&args[2..]),
        Some("ablate") => run_ablate(&args[2..]),
        Some("train-kkts") => run_train_kkts(&args[2..]),
        Some("synth") => run_synth(&args[2..]),
        _ => {
            print_help();
            ExitCode::SUCCESS
        }
    }
}
