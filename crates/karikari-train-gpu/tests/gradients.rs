//! The CPU engine is the reference: the same weights and batch must give the same loss, gradients and
//! steps. Parts that it does not have are held to finite differences.
//!
//! Needs a Vulkan, Metal or DirectX 12 adapter; Mesa's lavapipe will do. The shaders run with bounds
//! checks on, and once without.

use std::sync::LazyLock;

use karikari_core::ACOUSTIC_DIM;
use karikari_train::ablation::{
    AcousticSample, ArchKind, EncoderConfig, StudentAcousticModel, StudentConfig, TrainConfig,
    evaluate_model, run_ablation_experiment,
};
use karikari_train::loss::{AcousticLossWeights, acoustic_loss};
use karikari_train::optim::AdamW;
use karikari_train::safetensors::f32_to_f16;
use karikari_train::schedule::clip_grad_norm;
use karikari_train::teacher::UtteranceCategory;
use karikari_train_gpu::engine::{Batch, Capacity, Engine, Gpu, Rows};
use karikari_train_gpu::graph::{After, Graph, Quant};
use karikari_train_gpu::kernels::Tuning;
use karikari_train_gpu::student;

/// One for all tests, which run at the same time. The Vulkan loader names objects by walking its lists of
/// instances and devices without a lock, and crashes if another thread is creating one meanwhile.
static GPU: LazyLock<Gpu> = LazyLock::new(|| Gpu::new().expect("an adapter"));

struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn signed(&mut self) -> f32 {
        self.next() * 2.0 - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() * n as f32) as usize % n
    }
}

fn sample(frames: usize, seed: u64) -> AcousticSample {
    let mut r = Random(seed);
    // Every fourth token gets no frames, like the first and the last.
    let (mut tokens, mut token_stress, mut owners) = (vec![0], vec![1], Vec::new());
    while owners.len() < frames {
        let repeats = if tokens.len() % 4 == 0 { 0 } else { 1 + r.below(6) };
        owners.extend(vec![tokens.len() as u32; repeats.min(frames - owners.len())]);
        tokens.push(r.below(40));
        token_stress.push(r.below(3));
    }
    tokens.push(2);
    token_stress.push(0);
    AcousticSample {
        id: 0,
        category: UtteranceCategory::Standard,
        voice_id: r.below(2),
        num_frames: frames,
        token_ids: owners.iter().map(|&o| tokens[o as usize]).collect(),
        stress_ids: owners.iter().map(|&o| token_stress[o as usize]).collect(),
        tokens,
        token_stress,
        owners,
        pos_feats: (0..3 * frames).map(|_| r.next()).collect(),
        target_f16: (0..frames * ACOUSTIC_DIM).map(|_| f32_to_f16(r.signed())).collect(),
    }
}

/// Mean loss and gradient of a batch on the CPU.
fn reference(model: &mut StudentAcousticModel, samples: &[AcousticSample]) -> (f32, Vec<f32>) {
    let mut grads = vec![0.0; model.param_count()];
    let mut total = 0.0;
    for s in samples {
        let mut pred = vec![0.0; s.num_frames * ACOUSTIC_DIM];
        model.zero_grad();
        model.forward(s, &mut pred);
        let (loss, out) =
            acoustic_loss(&pred, &s.target(), s.num_frames, &AcousticLossWeights::default());
        model.backward(s, &out);
        model.accumulate_grads_into(&mut grads);
        total += loss;
    }
    let n = samples.len() as f32;
    grads.iter_mut().for_each(|g| *g /= n);
    (total / n, grads)
}

/// Largest difference relative to the norm of the reference.
fn distance(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()));
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    norm(&mut got.iter().zip(want).map(|(a, b)| a - b)) / norm(&mut want.iter().copied())
}

fn config(arch: ArchKind, num_blocks: usize) -> StudentConfig {
    StudentConfig {
        arch,
        channels: 24,
        hidden_dim: 56,
        kernel_size: 5,
        num_loops: 3,
        num_blocks,
        dilation_cycle: 1,
        encoder: None,
        seed: 7,
    }
}

/// With layers over the tokens and convolutions of different widths.
fn wide(arch: ArchKind) -> StudentConfig {
    let encoder = Some(EncoderConfig { hidden_dim: 32, num_loops: 4, num_blocks: 2 });
    StudentConfig { dilation_cycle: 3, encoder, ..config(arch, 1) }
}

/// Weights away from their first values, where gains are zero and hide mistakes.
fn stirred(cfg: StudentConfig) -> StudentAcousticModel {
    let mut model = StudentAcousticModel::new(cfg);
    let mut flat = vec![0.0; model.param_count()];
    model.copy_params_to(&mut flat);
    let mut r = Random(99);
    flat.iter_mut().for_each(|v| *v += 0.1 * r.signed());
    model.copy_params_from(&flat);
    model
}

#[test]
fn gradients_match_the_cpu_engine() {
    let samples: Vec<_> =
        [37, 1, 80, 13, 5].iter().enumerate().map(|(i, &n)| sample(n, i as u64 + 1)).collect();
    let default = Tuning::default();
    let cases = [
        (config(ArchKind::LoopedConvI4, 1), default, true),
        (config(ArchKind::LoopedConvBit158, 2), Tuning { rows: 2, cols: 16, chunks: 3 }, true),
        (config(ArchKind::HybridConvRgLruBit158, 1), Tuning { rows: 8, cols: 4, chunks: 1 }, true),
        (config(ArchKind::HybridConvBiRgLruBit158, 3), default, true),
        (config(ArchKind::HybridConvBiRgLruBit158, 1), default, false),
        (wide(ArchKind::HybridConvRgLruBit158), default, true),
        (wide(ArchKind::HybridConvBiRgLruBit158), default, false),
        (wide(ArchKind::LoopedConvI4), default, true),
    ];
    for (cfg, tuning, checks) in cases {
        let batch = student::batch(&cfg, &samples.iter().collect::<Vec<_>>());
        let capacity = student::capacity(&cfg, &samples, samples.len());
        let mut model = stirred(cfg);
        let (loss, want) = reference(&mut model, &samples);
        let graph = student::graph(&model, &AcousticLossWeights::default());
        let mut engine = Engine::new(&GPU, &graph, &capacity, tuning, checks).unwrap();
        // Twice: nothing of the first run may be left in the second.
        engine.gradients(&batch).unwrap();
        let (got_loss, got) = engine.gradients(&batch).unwrap();
        let d = distance(&got, &want);
        println!(
            "{} x{}, encoder {:?}, {tuning:?}: loss {got_loss} vs {loss}, gradient off by {d:e}",
            cfg.arch.name(),
            cfg.num_blocks,
            cfg.encoder
        );
        assert!((got_loss - loss).abs() < 1e-5 * loss);
        assert!(d < 1e-4, "{cfg:?}: {d}");
    }
}

#[test]
fn steps_match_the_cpu_engine() {
    let samples: Vec<_> = (0..6).map(|i| sample(20 + 9 * i, i as u64 + 11)).collect();
    let mut model = StudentAcousticModel::new(config(ArchKind::HybridConvBiRgLruBit158, 1));
    let graph = student::graph(&model, &AcousticLossWeights::default());
    let capacity = student::capacity(&model.config, &samples, 3);
    let mut engine = Engine::new(&GPU, &graph, &capacity, Tuning::default(), true).unwrap();
    engine.adam.weight_decay = 0.01;

    let mut params = vec![0.0; model.param_count()];
    model.copy_params_to(&mut params);
    let mut opt = AdamW::new(params.len(), 0.0, 0.01);
    opt.beta2 = 0.99;
    let mut losses = Vec::new();
    for step in 0..6 {
        let part = &samples[step % 2 * 3..][..3];
        opt.lr = 1e-3 * (step + 1) as f32;
        engine
            .step(&student::batch(&model.config, &part.iter().collect::<Vec<_>>()), opt.lr)
            .unwrap();
        model.copy_params_from(&params);
        let (loss, mut grads) = reference(&mut model, part);
        clip_grad_norm(&mut [&mut grads], 2.0);
        opt.step(&mut params, &grads);
        losses.push(loss);
    }
    let stats = engine.stats().unwrap();
    assert_eq!(stats.len(), losses.len());
    for ([got, _], want) in stats.iter().zip(&losses) {
        assert!((got - want).abs() < 1e-3 * want, "{got} vs {want}");
    }
    let d = distance(&engine.params().unwrap(), &params);
    println!("weights off by {d:e} after 6 steps");
    assert!(d < 1e-3);
}

#[test]
fn a_run_matches_the_cpu_run() {
    let samples: Vec<_> = (0..10).map(|i| sample(12 + 7 * i, i as u64 + 31)).collect();
    let cfg = wide(ArchKind::HybridConvRgLruBit158);
    let train = TrainConfig { epochs: 3, batch_size: 4, num_threads: 2, ..TrainConfig::default() };
    let loss = AcousticLossWeights::default();
    let (want, _) = run_ablation_experiment("cpu", cfg, &samples, &[], train, &loss, None);
    let mut seen = Vec::new();
    let got = student::train(&GPU, cfg, &samples, train, &loss, 4, |p| {
        seen.push((p.step, p.total));
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, [(4, 9), (8, 9)]);
    let flat = |m: &StudentAcousticModel| {
        let mut v = vec![0.0; m.param_count()];
        m.copy_params_to(&mut v);
        v
    };
    let d = distance(&flat(&got), &flat(&want));
    println!("weights off by {d:e} after a run");
    assert!(d < 1e-2, "{d}");

    let whole = evaluate_model(&mut got.clone(), &samples, &loss).0.overall;
    let parts = student::evaluate(&got, &samples, &loss, 3);
    assert_eq!((parts.utterances, parts.frames), (whole.utterances, whole.frames));
    for (a, b) in [
        (parts.weighted_loss, whole.weighted_loss),
        (parts.causal_lsd_db, whole.causal_lsd_db),
        (parts.noise_lsd_db, whole.noise_lsd_db),
        (parts.f0_rmse_cents, whole.f0_rmse_cents),
        (parts.harm_gain_mae, whole.harm_gain_mae),
        (parts.noise_gain_mae, whole.noise_gain_mae),
    ] {
        assert!((a - b).abs() < 1e-5 * b, "{a} vs {b}");
    }
}

/// Values that several operations read, and other shapes that the CPU engine does not have.
#[test]
fn other_shapes_match_finite_differences() {
    const C: usize = 8;
    let mut r = Random(5);
    let mut g = Graph::new();
    let mut p = |g: &mut Graph, rows: usize, cols: usize| {
        let init: Vec<f32> = (0..rows * cols).map(|_| 0.4 * r.signed()).collect();
        g.param(rows, cols, &init, Quant::None)
    };
    let table = p(&mut g, 6, C);
    let places = p(&mut g, 3, C);
    let (w1, b1) = (p(&mut g, 3, C), p(&mut g, 1, C));
    let (up, down, film) = (p(&mut g, 12, C), p(&mut g, C, 12), p(&mut g, 2, C));
    let (w2, b2) = (p(&mut g, 3, C), p(&mut g, 1, C));
    let (r1, gamma) = (p(&mut g, 5, C), p(&mut g, 1, C));
    let square = p(&mut g, C, C);
    let (head, head_bias) = (p(&mut g, 5, C), p(&mut g, 1, 5));

    // Tokens, then frames.
    let t = g.embed(0, &[(table, 0)], None);
    let y = g.conv(t, w1, b1, 1);
    let y = g.matmul(y, up, None, After::Silu);
    let t = g.matmul(y, down, None, After::FilmResidual { film, base: t });
    let base = g.embed(1, &[(places, 0)], None);
    let x = g.gather(t, base);
    let y = g.conv(x, w2, b2, 2);
    let y = g.recur(y, r1, true);
    // `y` and, after its activation, `z` are both read twice.
    let z = g.matmul(y, square, None, After::Silu);
    let y = g.matmul(z, square, None, After::FilmResidual { film, base: y });
    let y = g.matmul(y, square, None, After::FilmResidual { film, base: z });
    let y = g.norm(y, gamma);
    let pred = g.matmul(y, head, Some(head_bias), After::Nothing);
    g.loss(
        pred,
        "fn row_loss() -> f32 {
             var sum = 0.0;
             for (var i = 0u; i < WIDTH; i++) { g[i] = p[i] - t[i]; sum += 0.5 * g[i] * g[i]; }
             return sum;
         }",
    );

    let tokens = [3usize, 5];
    let repeats = [2usize, 4, 1, 3, 3, 2, 5, 1];
    let owner: Vec<u32> = (0..8).flat_map(|i| vec![i as u32; repeats[i]]).collect();
    let lengths = vec![repeats[..3].iter().sum(), repeats[3..].iter().sum()];
    let mut r = Random(8);
    let batch = Batch {
        domains: vec![
            Rows { lengths: tokens.to_vec(), ids: vec![vec![0, 3, 5, 1, 1, 2, 4, 0]] },
            Rows { lengths, ids: vec![(0..21).map(|i| i % 3).collect()] },
        ],
        inputs: Vec::new(),
        target: (0..owner.len() * 5).map(|_| f32_to_f16(r.signed())).collect(),
        owner,
    };
    let capacity = Capacity { rows: vec![8, 21], sequences: 2 };
    let mut engine = Engine::new(&GPU, &g, &capacity, Tuning::default(), true).unwrap();
    let (_, grads) = engine.gradients(&batch).unwrap();
    let start = engine.params().unwrap();
    let eps = 1e-2;
    let mut slopes = Vec::new();
    for i in 0..start.len() {
        let mut at = |delta: f32| {
            let mut moved = start.clone();
            moved[i] += delta;
            engine.set_params(&moved);
            engine.gradients(&batch).unwrap().0
        };
        slopes.push((at(eps) - at(-eps)) / (2.0 * eps));
    }
    let d = distance(&grads, &slopes);
    println!("gradient off by {d:e} from finite differences");
    assert!(d < 2e-3, "{d}");
    for (i, (a, b)) in grads.iter().zip(&slopes).enumerate() {
        assert!((a - b).abs() < 2e-3, "parameter {i}: {a} vs {b}");
    }
}

#[test]
fn a_batch_that_does_not_fit_is_refused() {
    let samples = [sample(20, 1), sample(30, 2)];
    let model = StudentAcousticModel::new(config(ArchKind::LoopedConvBit158, 1));
    let graph = student::graph(&model, &AcousticLossWeights::default());
    let capacity = student::capacity(&model.config, &samples, 1);
    let mut engine = Engine::new(&GPU, &graph, &capacity, Tuning::default(), true).unwrap();
    assert!(engine.step(&student::batch(&model.config, &[&samples[0], &samples[1]]), 0.0).is_err());
    let mut wrong = student::batch(&model.config, &[&samples[0]]);
    wrong.domains[0].ids[0][3] = 10_000;
    assert!(engine.step(&wrong, 0.0).is_err());
    assert!(engine.step(&student::batch(&model.config, &[&samples[0]]), 0.0).is_ok());
}
