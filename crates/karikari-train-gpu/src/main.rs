use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use karikari_core::{ACOUSTIC_DIM, QuantKind};
use karikari_train::ablation::{
    AcousticSample, ArchKind, StudentAcousticModel, StudentConfig, TrainConfig, evaluate_model,
};
use karikari_train::duration::{DurationSample, DurationTrainConfig, train_duration_model};
use karikari_train::export::export_kkts_bundle;
use karikari_train::loss::{AcousticLossWeights, acoustic_loss};
use karikari_train::optim::AdamW;
use karikari_train::parallel::{accumulate_sample_gradients, balance, default_num_threads};
use karikari_train::safetensors::f32_to_f16;
use karikari_train::schedule::clip_grad_norm;
use karikari_train::teacher::{
    CHIBI_STRESS_SIZE, CHIBI_VOCAB_SIZE, CHIBI_VOICES_DEFAULT, UtteranceCategory, for_each_cached,
};
use karikari_train_gpu::engine::{Engine, Error, Gpu, Timing};
use karikari_train_gpu::student;

const HELP: &str = "\
karikari-train-gpu bench [--batches 16,64] [--steps 10] [--warmup 3] [--threads N] [--dump DIR]
    Time a training step of the CPU engine and of this one on the same made-up batches. --dump also
    writes them for bench/torch_step.py. bench/run.sh does all three.
karikari-train-gpu train --cache train.kktc --eval-cache validation.kktc --out model.kkts
    [--epochs 5] [--dur-epochs 1] [--batch 16] [--lr 4e-3] [--channels 128] [--hidden 512] [--loops 6]
    [--blocks 1] [--arch bi|causal]
    Like `karikari train-kkts`, with the acoustic model on the GPU.";

struct Flags(Vec<String>);

impl Flags {
    fn get(&self, name: &str) -> Option<&str> {
        let at = self.0.iter().position(|a| a == name)?;
        self.0.get(at + 1).map(String::as_str)
    }

    fn or<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, Error> {
        match self.get(name) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("invalid {name}: {v}").into()),
        }
    }

    fn required(&self, name: &str) -> Result<&str, Error> {
        self.get(name).ok_or_else(|| format!("{name} is missing\n\n{HELP}").into())
    }
}

fn student_config(flags: &Flags) -> Result<StudentConfig, Error> {
    Ok(StudentConfig {
        arch: match flags.get("--arch") {
            None | Some("bi") => ArchKind::HybridConvBiRgLruBit158,
            Some("causal") => ArchKind::HybridConvRgLruBit158,
            Some(other) => return Err(format!("unknown --arch {other}").into()),
        },
        channels: flags.or("--channels", 128)?,
        hidden_dim: flags.or("--hidden", 512)?,
        kernel_size: 7,
        num_loops: flags.or("--loops", 6)?,
        num_blocks: flags.or("--blocks", 1)?,
        seed: 42,
    })
}

/// Utterances of 1.6 to 8 seconds with the shape of real ones and noise for targets.
fn made_up(count: usize) -> Vec<AcousticSample> {
    let mut state = 1u64;
    let mut next = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    (0..count)
        .map(|id| {
            let frames = 150 + (next() * 600.0) as usize;
            let (mut token_ids, mut stress_ids, mut pos_feats) = (vec![], vec![], vec![]);
            while token_ids.len() < frames {
                let duration = (3 + (next() * 12.0) as usize).min(frames - token_ids.len());
                let token = (next() * CHIBI_VOCAB_SIZE as f32) as usize % CHIBI_VOCAB_SIZE;
                let stress = (next() * CHIBI_STRESS_SIZE as f32) as usize % CHIBI_STRESS_SIZE;
                for i in 0..duration {
                    let along = (i as f32 + 0.5) / duration as f32;
                    token_ids.push(token);
                    stress_ids.push(stress);
                    pos_feats.extend([along, 1.0 - along, (duration as f32).ln_1p() / 4.0]);
                }
            }
            AcousticSample {
                id,
                category: UtteranceCategory::Standard,
                voice_id: id % CHIBI_VOICES_DEFAULT,
                num_frames: frames,
                token_ids,
                stress_ids,
                pos_feats,
                target_f16: (0..frames * ACOUSTIC_DIM)
                    .map(|_| f32_to_f16(next() * 0.4 - 0.2))
                    .collect(),
            }
        })
        .collect()
}

/// The step of `run_ablation_experiment`: milliseconds per step and the last loss.
fn cpu_steps(
    cfg: StudentConfig,
    batch: &[AcousticSample],
    threads: usize,
    lr: f32,
    warmup: usize,
    steps: usize,
) -> (f64, f32) {
    let loss_weights = AcousticLossWeights::default();
    let model = StudentAcousticModel::new(cfg);
    let mut params = vec![0.0f32; model.param_count()];
    model.copy_params_to(&mut params);
    let mut opt = AdamW::new(params.len(), lr, 0.0);
    opt.beta2 = 0.99;
    let mut start = Instant::now();
    let mut last = 0.0;
    for step in 0..warmup + steps {
        if step == warmup {
            start = Instant::now();
        }
        let batch = balance(batch.iter().collect(), threads, |s: &&AcousticSample| s.num_frames);
        let now = &params;
        let mut result = accumulate_sample_gradients(
            &batch,
            params.len(),
            threads,
            true,
            || {
                let mut m = StudentAcousticModel::new(cfg);
                m.copy_params_from(now);
                m
            },
            |m, s, grads| {
                m.zero_grad();
                let mut pred = vec![0.0f32; s.num_frames * ACOUSTIC_DIM];
                m.forward(s, &mut pred);
                let (loss, out) = acoustic_loss(&pred, &s.target(), s.num_frames, &loss_weights);
                m.backward(s, &out);
                m.accumulate_grads_into(grads);
                loss
            },
        );
        clip_grad_norm(&mut [&mut result.grads[..]], 2.0);
        opt.step(&mut params, &result.grads);
        last = result.loss;
    }
    (start.elapsed().as_secs_f64() * 1e3 / steps as f64, last)
}

/// Writes the weights and the batches for `bench/torch_step.py`.
fn dump(
    dir: &Path,
    cfg: StudentConfig,
    batches: &[Vec<AcousticSample>],
    [lr, warmup, steps]: [f64; 3],
) -> Result<(), Error> {
    if cfg.arch != ArchKind::HybridConvBiRgLruBit158 || cfg.num_blocks != 1 {
        return Err("--dump knows only the bi architecture with shared weights".into());
    }
    std::fs::create_dir_all(dir)?;
    let model = StudentAcousticModel::new(cfg);
    let mut params = vec![0.0f32; model.param_count()];
    model.copy_params_to(&mut params);
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    std::fs::write(dir.join("params"), bytes(&params))?;
    let mut entries = Vec::new();
    for batch in batches {
        let name = format!("batch{}", batch.len());
        let (mut ids, mut place, mut target) = (Vec::new(), Vec::new(), Vec::new());
        for s in batch {
            for (&token, &stress) in s.token_ids.iter().zip(&s.stress_ids) {
                for id in [token, stress, s.voice_id] {
                    ids.extend((id as u32).to_le_bytes());
                }
            }
            place.extend(bytes(&s.pos_feats));
            target.extend(s.target_f16.iter().flat_map(|v| v.to_le_bytes()));
        }
        for (part, data) in [("ids", ids), ("place", place), ("target", target)] {
            std::fs::write(dir.join(format!("{name}.{part}")), data)?;
        }
        let lengths: Vec<_> = batch.iter().map(|s| s.num_frames).collect();
        entries
            .push(format!(r#"{{"name":"{name}","size":{},"lengths":{lengths:?}}}"#, batch.len()));
    }
    let StudentConfig { channels, hidden_dim, kernel_size, num_loops, .. } = cfg;
    std::fs::write(
        dir.join("meta.json"),
        format!(
            r#"{{"channels":{channels},"hidden":{hidden_dim},"kernel":{kernel_size},"loops":{num_loops},"tables":[{CHIBI_VOCAB_SIZE},{CHIBI_STRESS_SIZE},{CHIBI_VOICES_DEFAULT}],"lr":{lr},"warmup":{warmup},"steps":{steps},"batches":[{}]}}"#,
            entries.join(",")
        ),
    )?;
    Ok(())
}

fn bench(flags: &Flags) -> Result<(), Error> {
    let cfg = student_config(flags)?;
    let sizes: Vec<usize> = flags
        .get("--batches")
        .unwrap_or("16,64")
        .split(',')
        .map(|v| v.parse().map_err(|_| format!("invalid --batches: {v}")))
        .collect::<Result<_, _>>()?;
    let steps = flags.or("--steps", 10)?.max(1);
    let warmup = flags.or("--warmup", 3)?;
    let threads = flags.or("--threads", default_num_threads())?;
    let lr = 1e-3f32;
    let batches: Vec<_> = sizes.iter().map(|&n| made_up(n)).collect();
    if let Some(dir) = flags.get("--dump") {
        dump(Path::new(dir), cfg, &batches, [1e-3, warmup as f64, steps as f64])?;
    }

    let gpu = Gpu::new()?;
    let model = StudentAcousticModel::new(cfg);
    let graph = student::graph(&model, &AcousticLossWeights::default());
    println!(
        "C{} H{} L{}, {} weights, {warmup} + {steps} steps",
        cfg.channels,
        cfg.hidden_dim,
        cfg.num_loops,
        model.param_count()
    );
    if gpu.software {
        println!("NOTE: {} runs on the CPU. Its times say nothing about a GPU.", gpu.name);
    }
    let line = |name: &str, size: usize, frames: usize, ms: f64, loss: f32| {
        let (speed, name) = (frames as f64 / ms, name.chars().take(34).collect::<String>());
        println!("{name:<34} | {size:>5} | {frames:>7} | {ms:>8.1} | {speed:>9.0} | {loss:.4}");
    };
    println!("\n{:<34} | batch |  frames |  ms/step | frames/ms | last loss", "engine");
    let mut notes = String::new();
    for samples in &batches {
        let (size, frames) = (samples.len(), samples.iter().map(|s| s.num_frames).sum::<usize>());
        let (ms, loss) = cpu_steps(cfg, samples, threads, lr, warmup, steps);
        line(&format!("karikari-train ({threads} threads)"), size, frames, ms, loss);

        let batch = student::batch(&samples.iter().collect::<Vec<_>>());
        let capacity = student::capacity(samples, size);
        notes += &format!("\nbatch {size}, ms/step by block size:");
        let (tuning, _) = student::tune(&gpu, &graph, &capacity, &batch, |t, ms| {
            notes += &format!("  {}x{} {ms:.1}", t.rows, t.cols);
        })?;
        let mut engine = Engine::new(&gpu, &graph, &capacity, tuning, false)?;
        for _ in 0..warmup {
            engine.step(&batch, lr)?;
        }
        engine.stats()?;
        let start = Instant::now();
        for _ in 0..steps {
            engine.step(&batch, lr)?;
        }
        let last = engine.stats()?.last().map_or(f32::NAN, |s| s[0]);
        let ms = start.elapsed().as_secs_f64() * 1e3 / steps as f64;
        line(&format!("wgpu {}", gpu.name), size, frames, ms, last);
        notes += &format!(
            "\n  {} dispatches, {:.0} MB of GPU memory",
            engine.dispatches(),
            engine.memory as f64 / 1e6
        );
        if let Some(profile) = engine.profile(&batch, lr)? {
            let total: f64 = profile.iter().map(|p| p.ms).sum();
            for Timing { label, count, ms } in profile {
                let share = 100.0 * ms / total;
                notes += &format!("\n  {label:<12} x{count:<3} {ms:>8.2} ms {share:>5.1}%");
            }
        }
    }
    match flags.get("--notes") {
        Some(path) => std::fs::write(path, notes + "\n")?,
        None => println!("{notes}"),
    }
    Ok(())
}

fn train(flags: &Flags) -> Result<(), Error> {
    let out = flags.required("--out")?;
    let load = |path: &str| -> Result<(Vec<AcousticSample>, Vec<DurationSample>), Error> {
        let (mut acoustic, mut duration) = (Vec::new(), Vec::new());
        for_each_cached(Path::new(path), |rec| {
            let category = AcousticSample::infer_category(&rec);
            acoustic.push(AcousticSample::from_teacher_record(acoustic.len(), category, &rec));
            duration.push(DurationSample::from_teacher_record(&rec));
        })
        .map_err(|err| format!("cannot read {path}: {err}"))?;
        Ok((acoustic, duration))
    };
    let (train_ac, train_dur) = load(flags.required("--cache")?)?;
    let (eval_ac, eval_dur) = load(flags.required("--eval-cache")?)?;
    let lr = flags.or("--lr", 4e-3)?;
    let cfg = TrainConfig {
        epochs: flags.or("--epochs", 5)?,
        batch_size: flags.or("--batch", 16)?,
        lr_max: lr,
        lr_min: 0.01 * lr,
        ..TrainConfig::default()
    };
    let loss = AcousticLossWeights::default();
    let gpu = Gpu::new()?;
    let start = Instant::now();
    let mut acoustic = student::train(&gpu, student_config(flags)?, &train_ac, cfg, &loss)?;
    let seconds = start.elapsed().as_secs_f64();
    let e = evaluate_model(&mut acoustic, &eval_ac, &loss).0.overall;
    println!(
        "acoustic | eval_loss={:.4} | causal_lsd={:.2} dB | noise_lsd={:.2} dB | f0_rmse={:.1} cents | {seconds:.1}s",
        e.weighted_loss, e.causal_lsd_db, e.noise_lsd_db, e.f0_rmse_cents
    );
    let (duration, metrics) = train_duration_model(
        DurationTrainConfig::default(),
        &train_dur,
        &eval_dur,
        flags.or("--dur-epochs", 1)?,
        cfg.batch_size,
        default_num_threads(),
    );
    println!("duration | eval_loss={:.4} | {:.1}s", metrics.eval_loss, metrics.train_secs);
    let bytes = export_kkts_bundle(&acoustic, &duration, QuantKind::F16, None, None)?;
    std::fs::write(out, &bytes)?;
    println!("wrote {out}, {} bytes", bytes.len());
    Ok(())
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let command = args.next();
    let flags = Flags(args.collect());
    let result = match command.as_deref() {
        Some("bench") => bench(&flags),
        Some("train") => train(&flags),
        _ => Err(HELP.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
