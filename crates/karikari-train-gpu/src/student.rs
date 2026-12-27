//! `StudentAcousticModel` as a [`Graph`], its batches, and its training loop.

use std::time::Instant;

use karikari_core::ACOUSTIC_DIM;
use karikari_train::ablation::{
    AcousticSample, ArchKind, StudentAcousticModel, StudentConfig, TrainConfig,
};
use karikari_train::loss::AcousticLossWeights;
use karikari_train::schedule::CosineLr;
use karikari_train::teacher::{CHIBI_STRESS_SIZE, CHIBI_VOCAB_SIZE, CHIBI_VOICES_DEFAULT};

use crate::engine::{Batch, Capacity, Engine, Error, Gpu, Rows, STATS};
use crate::graph::{After, Graph, Param, Quant};
use crate::kernels::Tuning;

/// `karikari_train::loss::acoustic_loss` for one frame.
///
/// All three parts are `weight * sqrt(sum)`, so `g` first takes half the slope of `sum`.
pub fn acoustic_loss_source(w: &AcousticLossWeights) -> String {
    format!(
        "fn lifter(k: u32) -> f32 {{ return select(1.0 / (1.0 + f32(k) / 4.0), 2.0, k == 0u); }}
fn part(weight: f32, sum: f32, lo: u32, hi: u32) -> f32 {{
    let norm = sqrt(sum + 1e-6);
    for (var i = lo; i < hi; i++) {{ g[i] *= weight / norm; }}
    return weight * norm;
}}
fn row_loss() -> f32 {{
    var d: array<f32, WIDTH>;
    for (var i = 0u; i < WIDTH; i++) {{ d[i] = p[i] - t[i]; g[i] = 0.0; }}

    var sum = 0.0;
    for (var i = 96u; i < 98u; i++) {{
        let level = d[0] * 2.0 + d[i];
        sum += 0.5 * level * level;
        g[0] += level;
        g[i] = 0.5 * level;
    }}
    for (var k = 1u; k < 80u; k++) {{
        let l = lifter(k);
        sum += d[k] * l * d[k] * l;
        g[k] = d[k] * l * l;
        if (k <= 16u) {{
            let a = 79u + k;
            sum += d[a] * l * d[a] * l;
            g[a] = d[a] * l * l;
        }}
    }}
    var total = part({harmonic:?}, sum, 0u, 98u);

    sum = 0.0;
    for (var i = 130u; i < 134u; i++) {{
        let level = d[98] * 2.0 + d[i];
        sum += 0.25 * level * level;
        g[98] += 0.5 * level;
        g[i] = 0.25 * level;
    }}
    for (var k = 1u; k < 32u; k++) {{
        let l = lifter(k);
        sum += 0.5 * d[98u + k] * l * d[98u + k] * l;
        g[98u + k] = 0.5 * d[98u + k] * l * l;
    }}
    total += part({noise:?}, sum, 98u, 134u);

    g[134] = d[134];
    return total + part({log_f0:?}, d[134] * d[134], 134u, 135u);
}}",
        harmonic = w.harmonic,
        noise = w.noise,
        log_f0 = w.log_f0,
    )
}

/// The graph of a student model, with its current weights. The parameters are in the order of
/// `StudentAcousticModel::copy_params_to`, so that both sides exchange flat vectors.
pub fn graph(model: &StudentAcousticModel, loss: &AcousticLossWeights) -> Graph {
    let StudentConfig {
        arch, channels: c, hidden_dim: h, kernel_size, num_loops, num_blocks, ..
    } = model.config;
    let mut flat = vec![0.0f32; model.param_count()];
    model.copy_params_to(&mut flat);
    let mut rest = &flat[..];
    let mut g = Graph::new();
    let mut take = |g: &mut Graph, rows: usize, cols: usize, quant: Quant| -> Param {
        let (now, later) = rest.split_at(rows * cols);
        rest = later;
        g.param(rows, cols, now, quant)
    };

    let tokens = take(&mut g, CHIBI_VOCAB_SIZE, c, Quant::None);
    let stress = take(&mut g, CHIBI_STRESS_SIZE, c, Quant::None);
    let voices = take(&mut g, CHIBI_VOICES_DEFAULT, c, Quant::None);
    let position = take(&mut g, c, 3, Quant::None);
    let position_bias = take(&mut g, 1, c, Quant::None);
    let convs: Vec<_> = (0..num_blocks)
        .map(|_| (take(&mut g, kernel_size, c, Quant::None), take(&mut g, 1, c, Quant::None)))
        .collect();
    let recurs: Vec<_> = (0..if arch.has_rglru() { num_loops } else { 0 })
        .map(|_| take(&mut g, 5, c, Quant::None))
        .collect();
    let quant = if arch.is_i4() { Quant::Int4 } else { Quant::Ternary };
    let feeds: Vec<_> = (0..num_blocks)
        .map(|_| {
            let gamma = take(&mut g, 1, c, Quant::None);
            (gamma, take(&mut g, h, c, quant), take(&mut g, c, h, quant))
        })
        .collect();
    let films: Vec<_> = (0..num_loops).map(|_| take(&mut g, 2, c, Quant::None)).collect();
    let out_gamma = take(&mut g, 1, c, Quant::None);
    let head = take(&mut g, ACOUSTIC_DIM, c, Quant::None);
    let head_bias = take(&mut g, 1, ACOUSTIC_DIM, Quant::None);
    assert!(rest.is_empty(), "the model has weights that the graph does not know");

    let place = g.input(0, 3);
    let place = g.matmul(place, position, Some(position_bias), After::Nothing);
    let mut x = g.embed(0, &[(tokens, 0), (stress, 1), (voices, 2)], Some(place));
    for step in 0..num_loops {
        let (weight, bias) = convs[step % num_blocks];
        let (gamma, expand, project) = feeds[step % num_blocks];
        let mut y = g.conv(x, weight, bias, 1);
        if let Some(&weight) = recurs.get(step) {
            let reverse = arch == ArchKind::HybridConvBiRgLruBit158 && step % 2 == 1;
            y = g.recur(y, weight, reverse);
        }
        let y = g.norm(y, gamma);
        let y = g.matmul(y, expand, None, After::Silu);
        x = g.matmul(y, project, None, After::FilmResidual { film: films[step], base: x });
    }
    let x = g.norm(x, out_gamma);
    let pred = g.matmul(x, head, Some(head_bias), After::Nothing);
    g.loss(pred, acoustic_loss_source(loss));
    g
}

/// Packs utterances into a batch, one after another.
pub fn batch(samples: &[&AcousticSample]) -> Batch {
    let ids = |f: fn(&AcousticSample) -> &[usize]| -> Vec<u32> {
        samples.iter().flat_map(|s| f(s).iter().map(|&id| id as u32)).collect()
    };
    let voices =
        samples.iter().flat_map(|s| std::iter::repeat_n(s.voice_id as u32, s.num_frames)).collect();
    Batch {
        domains: vec![Rows {
            lengths: samples.iter().map(|s| s.num_frames).collect(),
            ids: vec![ids(|s| &s.token_ids), ids(|s| &s.stress_ids), voices],
        }],
        inputs: vec![samples.iter().flat_map(|s| s.pos_feats.iter().copied()).collect()],
        owner: Vec::new(),
        target: samples.iter().flat_map(|s| s.target_f16.iter().copied()).collect(),
    }
}

/// Room for any batch of `size` utterances.
pub fn capacity(samples: &[AcousticSample], size: usize) -> Capacity {
    let mut lengths: Vec<usize> = samples.iter().map(|s| s.num_frames).collect();
    lengths.sort_unstable_by(|a, b| b.cmp(a));
    Capacity { rows: vec![lengths.iter().take(size).sum()], sequences: size }
}

/// Block sizes worth trying on a GPU that has not been measured.
pub const CANDIDATES: [(usize, usize); 6] = [(2, 8), (4, 4), (4, 8), (4, 16), (8, 4), (8, 8)];

/// Times a few steps with each of [`CANDIDATES`] and returns the fastest with its milliseconds per step.
/// The weights of `model` stay as they are.
pub fn tune(
    gpu: &Gpu,
    graph: &Graph,
    capacity: &Capacity,
    batch: &Batch,
    mut report: impl FnMut(Tuning, f64),
) -> Result<(Tuning, f64), Error> {
    let mut best = (Tuning::default(), f64::INFINITY);
    for (rows, cols) in CANDIDATES {
        let tuning = Tuning { rows, cols, ..Tuning::default() };
        let mut engine = Engine::new(gpu, graph, capacity, tuning, false)?;
        let ms = time_steps(&mut engine, batch, 3, 8)?;
        report(tuning, ms);
        if ms < best.1 {
            best = (tuning, ms);
        }
    }
    Ok(best)
}

/// Milliseconds per step over `steps` steps, after `warmup`.
pub fn time_steps(
    engine: &mut Engine,
    batch: &Batch,
    warmup: usize,
    steps: usize,
) -> Result<f64, Error> {
    for _ in 0..warmup {
        engine.step(batch, 0.0)?;
    }
    engine.stats()?;
    let start = Instant::now();
    for _ in 0..steps {
        engine.step(batch, 0.0)?;
    }
    engine.stats()?;
    Ok(start.elapsed().as_secs_f64() * 1e3 / steps as f64)
}

/// Trains like `karikari_train::ablation::run_ablation_experiment`: the same first weights, order of
/// utterances, schedule and optimizer.
pub fn train(
    gpu: &Gpu,
    model_cfg: StudentConfig,
    samples: &[AcousticSample],
    cfg: TrainConfig,
    loss: &AcousticLossWeights,
) -> Result<StudentAcousticModel, Error> {
    if samples.is_empty() {
        return Err("no training data".into());
    }
    let size = cfg.batch_size.max(1);
    let mut model = StudentAcousticModel::new(model_cfg);
    let mut mean = [0.0f64; ACOUSTIC_DIM];
    for s in samples {
        for row in s.target().as_chunks::<ACOUSTIC_DIM>().0 {
            mean.iter_mut().zip(row).for_each(|(m, &v)| *m += f64::from(v));
        }
    }
    let frames: usize = samples.iter().map(|s| s.num_frames).sum();
    for (bias, sum) in model.head.bias.iter_mut().zip(mean) {
        *bias = (sum / frames as f64) as f32;
    }

    let graph = graph(&model, loss);
    let capacity = capacity(samples, size);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let probe: Vec<_> = order.iter().take(size).map(|&i| &samples[i]).collect();
    let (tuning, ms) = tune(gpu, &graph, &capacity, &batch(&probe), |_, _| {})?;
    println!("{} | {tuning:?} | {ms:.1} ms/step", gpu.name);
    let mut engine = Engine::new(gpu, &graph, &capacity, tuning, false)?;
    engine.adam.weight_decay = cfg.weight_decay;
    engine.adam.clip = cfg.grad_clip;

    let total = (cfg.epochs * samples.len().div_ceil(size)).max(1);
    let schedule = CosineLr::new(cfg.lr_max, cfg.lr_min, (total / 12).max(1), total);
    let mut state = model_cfg.seed.wrapping_add(0xCAFE_BABE_1234_5678);
    let (mut step, mut running) = (0usize, 0.0f32);
    let start = Instant::now();
    for _ in 0..cfg.epochs {
        for i in (1..order.len()).rev() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            order.swap(i, ((state >> 33) as usize) % (i + 1));
        }
        for chunk in order.chunks(size) {
            let chunk: Vec<_> = chunk.iter().map(|&i| &samples[i]).collect();
            engine.step(&batch(&chunk), schedule.lr_at(step))?;
            step += 1;
            if step.is_multiple_of(500.min(STATS)) || step == total {
                let stats = engine.stats()?;
                for (i, [loss, _]) in stats.iter().enumerate() {
                    let seen = step - stats.len() + i + 1;
                    running += (loss - running) / seen.min(500) as f32;
                }
                if !running.is_finite() {
                    return Err(format!("the loss is {running} by step {step}").into());
                }
                let seconds = start.elapsed().as_secs_f64();
                println!("step {step}/{total} | loss={running:.4} | {seconds:.0}s");
            }
        }
    }
    model.copy_params_from(&engine.params()?);
    Ok(model)
}
