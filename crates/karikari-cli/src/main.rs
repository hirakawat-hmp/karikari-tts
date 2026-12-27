use std::hint::black_box;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use karikari_core::container::{ContainerView, SectionKind};
use karikari_core::g2p::CHIBI_SYMBOLS;
use karikari_core::quant::pack_ternary5;
use karikari_core::{ACOUSTIC_DIM, CEP_CAUSAL, HARMONIC_DIM, HOP_LENGTH, QuantKind, SAMPLE_RATE};
use karikari_engine::TtsEngine;
use karikari_engine::bitlinear::ternary5_matvec;
use karikari_engine::g2p::{Dictionary, text_to_chibi_input};
use karikari_engine::vocoder::{DEFAULT_PEAK_LIMIT, Vocoder, encode_log_f0};
use karikari_engine::wav::encode_pcm16;
use karikari_train::ablation::{
    AcousticSample, ArchKind, EncoderConfig, StudentConfig, TrainConfig, run_ablation_experiment,
};
use karikari_train::duration::{DurationSample, DurationTrainConfig, train_duration_model};
use karikari_train::export::export_kkts_bundle;
use karikari_train::lexicon::parse_lexicon;
use karikari_train::loss::AcousticLossWeights;
use karikari_train::parallel::default_num_threads;
use karikari_train::safetensors::parse_corpus_line;
use karikari_train::teacher::{
    ChibiTtsTeacher, builtin_japanese_corpus, dump_teacher_cache, for_each_cached, read_corpus,
    read_teacher_cache,
};

#[optimize(size)]
fn print_help() {
    eprintln!(
        "karikari-tts v2 CLI\n\
         Usage:\n\
         \x20 karikari info                                  Show engine constants\n\
         \x20 karikari bench-bitlinear                       Run Ternary5 matvec verification & timing (JSON)\n\
         \x20 karikari synth-test [-o <out.wav>]             Synthesize a 40-frame voiced+unvoiced vocoder test\n\
         \x20 karikari dump-teacher --model <path> --out <kktc> [--corpus <ids.jsonl>] [--split train] [--limit N] [--wav-sample <wav>] [--threads N]\n\
         \x20                                                Run pure-Rust chibi-tts teacher on a corpus (both voices) & dump KKTC cache\n\
         \x20 karikari ablate --cache <kktc> [--suite all|iso-width|iso-100k|iso-150k] [--epochs N] [--batch N] [--threads N] [--save-dir <dir>]\n\
         \x20                                                Run Phase 2 pure-Rust architecture ablation\n\
         \x20 karikari train-kkts --cache <train.kktc> --eval-cache <validation.kktc> --out <f16.kkts> [--out-i8 <i8.kkts>] [--dict <kkgd>]\n\
         \x20                 [--arch bi|causal] [--channels N] [--hidden N] [--loops N] [--blocks N] [--dilation-cycle N] [--encoder-hidden N] [--encoder-loops N] [--encoder-blocks N] [--epochs N] [--dur-epochs N] [--batch N] [--lr X] [--threads N] [--seed N] [--checkpoint file]\n\
         \x20                                                Train the acoustic and duration models and export .kkts\n\
         \x20 karikari build-dict --lexicon <lexicon.tsv> --out <kkgd>\n\
         \x20                                                Pack a G2P dictionary\n\
         \x20 karikari g2p --dict <kkgd> (--text <text> | --sentences <file> | --corpus <ids.jsonl> [--split test] [--show N])\n\
         \x20                                                Print tokens, write a corpus for dump-teacher, or measure reading errors\n\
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

/// `--name value` arguments of a command.
struct Flags<'a>(Vec<(&'a str, &'a str)>);

impl<'a> Flags<'a> {
    #[optimize(size)]
    fn parse(args: &'a [String], known: &[&str]) -> Result<Self, String> {
        args.chunks(2)
            .map(|pair| match pair {
                [name, _] if !known.contains(&name.as_str()) => {
                    Err(format!("unknown argument: {name}"))
                }
                [name, value] => Ok((name.as_str(), value.as_str())),
                _ => Err(format!("missing value after {}", pair[0])),
            })
            .collect::<Result<_, _>>()
            .map(Self)
    }

    fn get(&self, name: &str) -> Option<&'a str> {
        self.0.iter().rev().find(|(n, _)| *n == name).map(|&(_, value)| value)
    }

    /// The positive whole number given for `name`, or `default`.
    fn number(&self, name: &str, default: usize) -> Result<usize, String> {
        match self.get(name) {
            None => Ok(default),
            Some(value) => value
                .parse()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("invalid {name} value: {value}")),
        }
    }
}

fn fail(message: &str) -> ExitCode {
    eprintln!("{message}");
    ExitCode::FAILURE
}

#[optimize(size)]
fn run_dump_teacher(args: &[String]) -> ExitCode {
    let flags = match Flags::parse(
        args,
        &["--model", "--out", "--corpus", "--split", "--limit", "--wav-sample", "--threads"],
    ) {
        Ok(flags) => flags,
        Err(err) => return fail(&err),
    };
    let (Some(model_path), Some(out_path)) = (flags.get("--model"), flags.get("--out")) else {
        return fail("dump-teacher requires --model <model.safetensors> --out <cache.kktc>");
    };
    let (num_threads, limit) = match (
        flags.number("--threads", default_num_threads()),
        flags.number("--limit", usize::MAX),
    ) {
        (Ok(threads), Ok(limit)) => (threads, limit),
        (Err(err), _) | (_, Err(err)) => return fail(&err),
    };
    let mut corpus = match flags.get("--corpus") {
        Some(path) => match read_corpus(Path::new(path), flags.get("--split").unwrap_or("train")) {
            Ok(corpus) => corpus,
            Err(err) => return fail(&format!("failed to read corpus {path}: {err}")),
        },
        None => builtin_japanese_corpus(),
    };
    corpus.truncate(limit);

    let t_load = Instant::now();
    let teacher = match ChibiTtsTeacher::from_safetensors_file(Path::new(model_path)) {
        Ok(t) => t,
        Err(err) => return fail(&format!("failed to load teacher model {model_path}: {err}")),
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    let t_run = Instant::now();
    let total_frames = match dump_teacher_cache(&teacher, &corpus, num_threads, Path::new(out_path))
    {
        Ok(frames) => frames,
        Err(err) => return fail(&format!("teacher synthesis failed: {err}")),
    };
    let synth_s = t_run.elapsed().as_secs_f64();
    let total_audio_s = (total_frames as f64) * (HOP_LENGTH as f64) / (SAMPLE_RATE as f64);
    let cache_bytes = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "dump-teacher ok | load={load_ms:.1}ms | utterances={} | frames={total_frames} | audio={total_audio_s:.1}s | elapsed={synth_s:.2}s ({num_threads} threads, RTF={:.4}) | cache={out_path} ({:.2} MB)",
        corpus.len(),
        synth_s / total_audio_s,
        cache_bytes as f64 / (1024.0 * 1024.0)
    );

    if let Some(wav_path) = flags.get("--wav-sample")
        && let Some(u) = corpus.first()
    {
        let first = match teacher.synthesize_features(&u.token_ids, &u.stress, u.voice_id, 1.0) {
            Ok(first) => first,
            Err(err) => return fail(&format!("teacher synthesis failed: {err}")),
        };
        match synthesize_frames_to_wav(&first.frames_135, Path::new(wav_path), 42) {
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
                    num_blocks: 1,
                    dilation_cycle: 1,
                    encoder: None,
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
                num_blocks: 1,
                dilation_cycle: 1,
                encoder: None,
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
                num_blocks: 1,
                dilation_cycle: 1,
                encoder: None,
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
                num_blocks: 1,
                dilation_cycle: 1,
                encoder: None,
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
                num_blocks: 1,
                dilation_cycle: 1,
                encoder: None,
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
                num_blocks: 1,
                dilation_cycle: 1,
                encoder: None,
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
                num_blocks: 1,
                dilation_cycle: 1,
                encoder: None,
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
                num_blocks: 1,
                dilation_cycle: 1,
                encoder: None,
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
                num_blocks: 1,
                dilation_cycle: 1,
                encoder: None,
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
    let loss_w = AcousticLossWeights::default();

    println!(
        "\n| Model | Params | Size (F16 head) | Size (I8 head) | Eval Loss | Causal LSD (dB) | Noise LSD (dB) | F0 RMSE (cents) | Short F0 | Long F0 | Quest F0 | 1T RTF | Train s |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    for (label, cfg) in configs {
        let (mut model, res) = run_ablation_experiment(
            label,
            cfg,
            &train_samples,
            &eval_samples,
            train_cfg,
            &loss_w,
            None,
        );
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

/// `build-dict`: packs the text form of a dictionary.
#[optimize(size)]
fn build_dict(flags: &Flags) -> Result<(), String> {
    let (Some(lexicon), Some(out)) = (flags.get("--lexicon"), flags.get("--out")) else {
        return Err("build-dict requires --lexicon <lexicon.tsv> --out <dictionary.kkgd>".into());
    };
    let text = std::fs::read_to_string(lexicon).map_err(|err| format!("{lexicon}: {err}"))?;
    let dict = parse_lexicon(&text).map_err(|err| format!("{lexicon}: {err}"))?;
    let bytes = dict.to_bytes();
    std::fs::write(out, &bytes).map_err(|err| format!("{out}: {err}"))?;
    println!("build-dict ok | words={} | bytes={} | dict={out}", dict.words.len(), bytes.len());
    Ok(())
}

/// `g2p`: prints the tokens of a text, or compares the readings of a corpus with the dictionary's.
#[optimize(size)]
fn run_g2p(flags: &Flags) -> Result<(), String> {
    let path = flags.get("--dict").ok_or("g2p requires --dict <dictionary.kkgd>")?;
    let bytes = std::fs::read(path).map_err(|err| format!("{path}: {err}"))?;
    let t0 = Instant::now();
    let dict = Dictionary::parse(&bytes).map_err(|err| format!("{path}: {err}"))?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let show = |ids: &[u16], stress: &[i8]| -> String {
        let mark = |(&id, &s): (&u16, &i8)| {
            let symbol = CHIBI_SYMBOLS[usize::from(id)];
            let accent = if id < 18 || symbol == "N" || symbol == "cl" { s } else { 0 };
            format!("{symbol}{}", ["", "", "-", "'"][accent.clamp(0, 3) as usize])
        };
        ids.iter().zip(stress).map(mark).collect::<Vec<_>>().join(" ")
    };
    if let Some(text) = flags.get("--text") {
        let (ids, stress) = text_to_chibi_input(text, Some(&dict));
        println!("{}", show(&ids, &stress));
        return Ok(());
    }
    if let Some(path) = flags.get("--sentences") {
        // A corpus for `dump-teacher`, from a file with one sentence in each line.
        let text = std::fs::read_to_string(path).map_err(|err| format!("{path}: {err}"))?;
        for (i, line) in text.lines().map(str::trim).filter(|l| !l.is_empty()).enumerate() {
            let (ids, stress) = text_to_chibi_input(line, Some(&dict));
            let escaped = line.replace('\\', "\\\\").replace('"', "\\\"").replace('\t', " ");
            println!(
                "{{\"id\": \"{i}\", \"split\": \"train\", \"text\": \"{escaped}\", \"tokens\": {ids:?}, \"stress\": {stress:?}}}"
            );
        }
        return Ok(());
    }
    let corpus = flags
        .get("--corpus")
        .ok_or("g2p requires --text, --sentences <file> or --corpus <ids.jsonl>")?;
    let split = flags.get("--split").unwrap_or("test");
    let errors_shown = flags.number("--show", 5)?;
    let lines = std::fs::read_to_string(corpus).map_err(|err| format!("{corpus}: {err}"))?;
    let (mut sentences, mut exact, mut same_phones) = (0usize, 0usize, 0usize);
    let (mut phone_errors, mut phones, mut stress_errors, mut stresses) = (0, 0, 0usize, 0usize);
    let t0 = Instant::now();
    for line in lines.lines() {
        let line = parse_corpus_line(line).map_err(|err| format!("{corpus}: {err}"))?;
        if line.split != split {
            continue;
        }
        let (ids, stress) = text_to_chibi_input(&line.text, Some(&dict));
        // Devoiced vowels count as the same phone, and boundaries are not phones.
        let voiced = |ids: &[u16], stress: &[i8]| -> Vec<(u16, i8)> {
            let phones = ids.iter().zip(stress).filter(|&(&id, _)| id >= 8);
            phones.map(|(&id, &s)| (if id > 12 && id < 18 { id - 5 } else { id }, s)).collect()
        };
        let (ours, theirs) = (voiced(&ids, &stress), voiced(&line.token_ids, &line.stress));
        let distance = edit_distance(&ours, &theirs);
        sentences += 1;
        phone_errors += distance;
        phones += theirs.len();
        if distance == 0 {
            same_phones += 1;
            stress_errors += ours.iter().zip(&theirs).filter(|(a, b)| a.1 != b.1).count();
            stresses += theirs.len();
        }
        let same = ids == line.token_ids && stress == line.stress;
        exact += usize::from(same);
        if distance > 0 && sentences - same_phones <= errors_shown {
            println!("{}\n  corpus {}", line.text, show(&line.token_ids, &line.stress));
            println!("  ours   {}", show(&ids, &stress));
        }
    }
    let percent = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    println!(
        "g2p | dict={} bytes, loaded in {load_ms:.1} ms | sentences={sentences} ({:.3} ms each) | phone errors {:.2}% | sentences with the right phones {:.1}% | stress errors in those {:.2}% | identical {:.1}%",
        bytes.len(),
        t0.elapsed().as_secs_f64() * 1e3 / sentences.max(1) as f64,
        percent(phone_errors, phones),
        percent(same_phones, sentences),
        percent(stress_errors, stresses),
        percent(exact, sentences)
    );
    Ok(())
}

/// Levenshtein distance of two phone sequences, ignoring stress.
fn edit_distance(a: &[(u16, i8)], b: &[(u16, i8)]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let substituted = diagonal + usize::from(x.0 != y.0);
            diagonal = row[j + 1];
            row[j + 1] = substituted.min(diagonal + 1).min(row[j] + 1);
        }
    }
    row[b.len()]
}

/// Parses the arguments of a command and runs it.
#[optimize(size)]
fn run(args: &[String], known: &[&str], command: fn(&Flags) -> Result<(), String>) -> ExitCode {
    match Flags::parse(args, known).and_then(|flags| command(&flags)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => fail(&err),
    }
}

/// Trains both student models on teacher caches and writes them as a `.kkts` bundle.
#[optimize(size)]
fn train_kkts(flags: &Flags) -> Result<(), String> {
    let (Some(cache_path), Some(eval_path), Some(out_path)) =
        (flags.get("--cache"), flags.get("--eval-cache"), flags.get("--out"))
    else {
        return Err("train-kkts requires --cache <train.kktc> --eval-cache <validation.kktc> \
                    --out <model.kkts>"
            .to_string());
    };
    let epochs = flags.number("--epochs", 10)?;
    let dur_epochs = flags.number("--dur-epochs", 10)?;
    let batch_size = flags.number("--batch", 16)?;
    let num_threads = flags.number("--threads", default_num_threads())?;
    let arch = match flags.get("--arch") {
        None | Some("bi") => ArchKind::HybridConvBiRgLruBit158,
        Some("causal") => ArchKind::HybridConvRgLruBit158,
        Some(other) => return Err(format!("unknown --arch {other} (bi or causal)")),
    };
    let ac_cfg = StudentConfig {
        arch,
        channels: flags.number("--channels", 128)?,
        hidden_dim: flags.number("--hidden", 512)?,
        kernel_size: 7,
        num_loops: flags.number("--loops", 6)?,
        num_blocks: flags.number("--blocks", 1)?,
        dilation_cycle: flags.number("--dilation-cycle", 1)?,
        encoder: match flags.number("--encoder-hidden", 0)? {
            0 => None,
            hidden_dim => Some(EncoderConfig {
                hidden_dim,
                num_loops: flags.number("--encoder-loops", 4)?,
                num_blocks: flags.number("--encoder-blocks", 2)?,
            }),
        },
        seed: flags.number("--seed", 42)? as u64,
    };
    let mut train_cfg = TrainConfig { epochs, batch_size, num_threads, ..TrainConfig::default() };
    if let Some(lr) = flags.get("--lr") {
        train_cfg.lr_max = lr.parse().map_err(|_| format!("invalid --lr value: {lr}"))?;
        train_cfg.lr_min = train_cfg.lr_max * 0.01;
    }

    let load = |path: &str| {
        let (mut acoustic, mut duration) = (Vec::new(), Vec::new());
        for_each_cached(Path::new(path), |rec| {
            let category = AcousticSample::infer_category(&rec);
            acoustic.push(AcousticSample::from_teacher_record(acoustic.len(), category, &rec));
            duration.push(DurationSample::from_teacher_record(&rec));
        })
        .map_err(|err| format!("failed to read KKTC cache {path}: {err}"))?;
        Ok::<_, String>((acoustic, duration))
    };
    let (train_ac, train_dur) = load(cache_path)?;
    let (eval_ac, eval_dur) = load(eval_path)?;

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

    // 2. Train the acoustic model
    let loss_w = AcousticLossWeights::default();
    let (ac_model, ac_res) = run_ablation_experiment(
        "karikari-v2-hybrid-bit158",
        ac_cfg,
        &train_ac,
        &eval_ac,
        train_cfg,
        &loss_w,
        flags.get("--checkpoint").map(Path::new),
    );
    let ov = ac_res.final_eval.overall;
    println!(
        "acoustic-model ok | eval_loss={:.4} | causal_lsd={:.2} dB | noise_lsd={:.2} dB | f0_rmse={:.1} cents | train={:.1}s",
        ov.weighted_loss, ov.causal_lsd_db, ov.noise_lsd_db, ov.f0_rmse_cents, ac_res.train_seconds
    );

    let dict_bytes = match flags.get("--dict") {
        Some(path) => {
            Some(std::fs::read(path).map_err(|err| format!("failed to read {path}: {err}"))?)
        }
        None => None,
    };
    let meta = b"karikari-tts-v2;arch=HybridConvRgLruBit158;voices=yamato,mio".to_vec();

    let save_bundle = |path_str: &str, head_q: QuantKind| -> Result<Vec<u8>, String> {
        let bytes = export_kkts_bundle(
            &ac_model,
            &dur_model,
            head_q,
            dict_bytes.clone(),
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

    let f16_bytes =
        save_bundle(out_path, QuantKind::F16).map_err(|e| format!("export {out_path}: {e}"))?;
    if let Some(i8_path) = flags.get("--out-i8") {
        save_bundle(i8_path, QuantKind::I8).map_err(|e| format!("export {i8_path}: {e}"))?;
    }

    // Verify end-to-end karikari-engine inference speed on held-out eval utterances.
    let engine = TtsEngine::from_kkts_bytes(&f16_bytes)
        .map_err(|err| format!("engine load verification failed: {err:?}"))?;
    let t0 = Instant::now();
    let mut total_samples = 0usize;
    for sample in eval_dur.iter().take(32) {
        let tokens: Vec<u16> = sample.token_ids.iter().map(|&t| t as u16).collect();
        let stress: Vec<i8> = sample.stress_ids.iter().map(|&s| s as i8).collect();
        let (pcm, _) = engine
            .synthesize_tokens(&tokens, &stress, sample.voice_id, 1.0, 42)
            .map_err(|err| format!("engine synthesis failed: {err:?}"))?;
        total_samples += pcm.len();
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let audio_s = total_samples as f64 / SAMPLE_RATE as f64;
    println!(
        "engine-e2e-bench (1 thread, dur+acoustic+vocoder) | audio={audio_s:.2}s | elapsed={elapsed:.3}s | RTF={:.4} ({:.1}x realtime)",
        elapsed / audio_s.max(1e-6),
        audio_s / elapsed.max(1e-6)
    );
    Ok(())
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
        Some("train-kkts") => run(
            &args[2..],
            &[
                "--cache",
                "--eval-cache",
                "--dict",
                "--out",
                "--out-i8",
                "--arch",
                "--channels",
                "--hidden",
                "--loops",
                "--blocks",
                "--dilation-cycle",
                "--encoder-hidden",
                "--encoder-loops",
                "--encoder-blocks",
                "--epochs",
                "--dur-epochs",
                "--batch",
                "--lr",
                "--threads",
                "--seed",
                "--checkpoint",
            ],
            train_kkts,
        ),
        Some("build-dict") => run(&args[2..], &["--lexicon", "--out"], build_dict),
        Some("g2p") => run(
            &args[2..],
            &["--dict", "--text", "--sentences", "--corpus", "--split", "--show"],
            run_g2p,
        ),
        Some("synth") => run_synth(&args[2..]),
        _ => {
            print_help();
            ExitCode::SUCCESS
        }
    }
}
