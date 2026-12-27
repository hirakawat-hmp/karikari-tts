//! Pure-Rust Phase 2 student architecture ablation harness (ADR-0001).
//!
//! Compares four student acoustic architectures on identical `KKTC` teacher targets:
//! 1. `LoopedConvI4` (Baseline C): Looped Depthwise-Separable ConvNeXt with 4-bit (`I4`) QAT.
//! 2. `LoopedConvBit158` (Candidate A): Looped ConvNeXt with 1.58-bit (`Ternary5`) QAT.
//! 3. `HybridConvRgLruBit158` (Candidate B, causal): DWConv + causal per-loop `RgLru` + 1.58-bit FFN.
//! 4. `HybridConvBiRgLruBit158` (Candidate B-Bi, alternating fwd/bwd): DWConv + alternating
//!    forward/backward per-loop `RgLru` + 1.58-bit FFN (zero extra parameters vs causal).

use std::path::Path;
use std::time::Instant;

use karikari_core::{ACOUSTIC_DIM, CEP_CAUSAL, HARMONIC_DIM, HOP_LENGTH, NOISE_CEP, SAMPLE_RATE};

use crate::layers::{Embedding, Linear};
use crate::loss::{
    ANTI_CEP_END, AcousticLossWeights, CAUSAL_CEP_END, HARM_GAINS_END, LOG_F0_INDEX, NOISE_CEP_END,
    NOISE_GAINS_END, acoustic_loss,
};
use crate::optim::AdamW;
use crate::parallel::{accumulate_sample_gradients, balance, default_num_threads};
use crate::safetensors::{TeacherCacheRecord, f16_to_f32, f32_to_f16};
use crate::schedule::{CosineLr, clip_grad_norm};
use crate::teacher::{
    CHIBI_QUESTION, CHIBI_STRESS_SIZE, CHIBI_VOCAB_SIZE, CHIBI_VOICES_DEFAULT, UtteranceCategory,
};
use crate::trunk::{Trunk, TrunkConfig};

/// Student acoustic model architecture variant under test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchKind {
    /// Baseline (C): Looped ConvNeXt with per-row 4-bit (`I4`) QAT pointwise layers.
    LoopedConvI4,
    /// Candidate A: Looped ConvNeXt with 1.58-bit (`Ternary5`) QAT pointwise layers.
    LoopedConvBit158,
    /// Candidate B (causal): DWConv + causal per-loop `RgLru` + 1.58-bit (`Ternary5`) FFN.
    HybridConvRgLruBit158,
    /// Candidate B-Bi: DWConv + alternating fwd/bwd per-loop `RgLru` + 1.58-bit (`Ternary5`) FFN.
    HybridConvBiRgLruBit158,
}

impl ArchKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::LoopedConvI4 => "baseline-c-looped-i4",
            Self::LoopedConvBit158 => "cand-a-looped-bit158",
            Self::HybridConvRgLruBit158 => "cand-b-causal-rglru-bit158",
            Self::HybridConvBiRgLruBit158 => "cand-b-bi-rglru-bit158",
        }
    }

    pub const fn has_rglru(self) -> bool {
        matches!(self, Self::HybridConvRgLruBit158 | Self::HybridConvBiRgLruBit158)
    }

    pub const fn is_i4(self) -> bool {
        matches!(self, Self::LoopedConvI4)
    }
}

/// Hyperparameters defining a student acoustic model configuration.
#[derive(Debug, Clone, Copy)]
pub struct StudentConfig {
    pub arch: ArchKind,
    pub channels: usize,
    pub hidden_dim: usize,
    pub kernel_size: usize,
    pub num_loops: usize,
    /// Sets of `DWConv + RmsNorm + FFN` weights. 1 shares them between all loops.
    pub num_blocks: usize,
    /// Rounds after which the spacing of the convolutions (1, 2, 4, ...) starts over. 1 keeps them dense.
    pub dilation_cycle: usize,
    /// Layers over the tokens, before they are spread over the frames.
    pub encoder: Option<EncoderConfig>,
    pub seed: u64,
}

/// The layers over the tokens. The channels, kernel and dilation are those of the frame layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderConfig {
    pub hidden_dim: usize,
    pub num_loops: usize,
    pub num_blocks: usize,
}

/// Detailed parameter and byte-size breakdown for size-budget verification.
#[derive(Debug, Clone, Copy)]
pub struct ModelSizeBreakdown {
    pub total_params: usize,
    pub quantized_pw_params: usize,
    pub f16_small_params: usize,
    pub head_params: usize,
    pub pw_bytes: usize,
    pub f16_small_bytes: usize,
    pub head_f16_bytes: usize,
    pub head_i8_bytes: usize,
    pub total_bytes_f16_head: usize,
    pub total_bytes_i8_head: usize,
}

/// Pre-expanded frame-level inputs + teacher targets for a single utterance.
#[derive(Debug, Clone)]
pub struct AcousticSample {
    pub id: usize,
    pub category: UtteranceCategory,
    pub voice_id: usize,
    pub num_frames: usize,
    pub token_ids: Vec<usize>,
    pub stress_ids: Vec<usize>,
    /// The tokens themselves, with those that got no frames.
    pub tokens: Vec<usize>,
    pub token_stress: Vec<usize>,
    /// The index in `tokens` that each frame belongs to.
    pub owners: Vec<u32>,
    /// Flattened `[num_frames, 3]`: `[rel, 1 - rel, log1p(dur) / 4]`.
    pub pos_feats: Vec<f32>,
    /// Flattened `[num_frames, 135]` teacher acoustic targets in half precision, since a whole corpus
    /// of them is kept in memory. [`Self::target`] gives them back in `f32`.
    pub target_f16: Vec<u16>,
}

impl AcousticSample {
    /// Expands a `TeacherCacheRecord` into frame-aligned inputs matching `chibi-tts::expand`.
    #[optimize(size)]
    pub fn from_teacher_record(
        id: usize,
        category: UtteranceCategory,
        rec: &TeacherCacheRecord,
    ) -> Self {
        let num_frames = rec.num_frames();
        let mut token_ids = Vec::with_capacity(num_frames);
        let mut stress_ids = Vec::with_capacity(num_frames);
        let mut owners = Vec::with_capacity(num_frames);
        let mut pos_feats = Vec::with_capacity(num_frames * 3);

        for (i, &dur_u16) in rec.durations.iter().enumerate() {
            let dur = dur_u16 as usize;
            if dur == 0 {
                continue;
            }
            let tid = rec.token_ids[i] as usize;
            let sid = rec.stress[i] as usize;
            let dur_f = dur as f32;
            let log_dur = (1.0 + dur_f).ln() / 4.0;
            for offset in 0..dur {
                let rel = (offset as f32 + 0.5) / dur_f;
                token_ids.push(tid);
                stress_ids.push(sid);
                owners.push(i as u32);
                pos_feats.push(rel);
                pos_feats.push(1.0 - rel);
                pos_feats.push(log_dur);
            }
        }
        assert_eq!(token_ids.len(), num_frames, "duration sum must match frames_135 length");

        Self {
            id,
            category,
            voice_id: rec.voice_id as usize,
            num_frames,
            token_ids,
            stress_ids,
            tokens: rec.token_ids.iter().map(|&t| t as usize).collect(),
            token_stress: rec.stress.iter().map(|&s| s as usize).collect(),
            owners,
            pos_feats,
            target_f16: rec.frames_135.iter().map(|&v| f32_to_f16(v)).collect(),
        }
    }

    pub fn target(&self) -> Vec<f32> {
        self.target_f16.iter().map(|&v| f16_to_f32(v)).collect()
    }

    /// Infers utterance category from record metadata when loading standalone `.kktc` files.
    #[optimize(size)]
    pub fn infer_category(rec: &TeacherCacheRecord) -> UtteranceCategory {
        if rec.token_ids.contains(&CHIBI_QUESTION) {
            UtteranceCategory::Question
        } else if rec.num_frames() < 110 {
            UtteranceCategory::Short
        } else if rec.num_frames() >= 260 {
            UtteranceCategory::Long
        } else {
            UtteranceCategory::Standard
        }
    }
}

/// Unified student acoustic model supporting all four ADR-0001 candidates.
///
/// Without an encoder, each frame starts from the embedding of the token that it belongs to. With one,
/// it starts from the encoder's output for that token, which has seen the tokens around it.
#[derive(Debug, Clone)]
pub struct StudentAcousticModel {
    pub config: StudentConfig,
    pub tok_emb: Embedding,
    pub stress_emb: Embedding,
    pub voice_emb: Embedding,
    pub frame_pos: Linear,
    pub encoder: Option<Trunk>,
    pub trunk: Trunk,
    pub head: Linear,
    encoded: Vec<f32>,
    trunk_out: Vec<f32>,
}

impl StudentAcousticModel {
    #[optimize(size)]
    pub fn new(config: StudentConfig) -> Self {
        let c = config.channels;
        let s = config.seed;
        let trunk = TrunkConfig {
            channels: c,
            hidden_dim: config.hidden_dim,
            kernel_size: config.kernel_size,
            num_loops: config.num_loops,
            num_blocks: config.num_blocks,
            dilation_cycle: config.dilation_cycle,
            i4: config.arch.is_i4(),
            rglru: config.arch.has_rglru(),
            bidirectional: config.arch == ArchKind::HybridConvBiRgLruBit158,
            seed: s,
        };
        // The text is known before any frame, so the encoder may always look both ways.
        let encoder = config.encoder.map(|e| {
            Trunk::new(TrunkConfig {
                hidden_dim: e.hidden_dim,
                num_loops: e.num_loops,
                num_blocks: e.num_blocks,
                bidirectional: true,
                seed: s.wrapping_add(500_000),
                ..trunk
            })
        });
        Self {
            config,
            tok_emb: Embedding::new(CHIBI_VOCAB_SIZE, c, s.wrapping_add(1)),
            stress_emb: Embedding::new(CHIBI_STRESS_SIZE, c, s.wrapping_add(2)),
            voice_emb: Embedding::new(CHIBI_VOICES_DEFAULT, c, s.wrapping_add(3)),
            frame_pos: Linear::new(3, c, s.wrapping_add(4)),
            encoder,
            trunk: Trunk::new(trunk),
            head: Linear::new(c, ACOUSTIC_DIM, s.wrapping_add(8)),
            encoded: Vec::new(),
            trunk_out: Vec::new(),
        }
    }

    pub fn zero_grad(&mut self) {
        self.tok_emb.zero_grad();
        self.stress_emb.zero_grad();
        self.voice_emb.zero_grad();
        self.frame_pos.zero_grad();
        self.encoder.iter_mut().for_each(Trunk::zero_grad);
        self.trunk.zero_grad();
        self.head.zero_grad();
    }

    /// Every weight. [`Self::weights_mut`] and [`Self::grads`] have the same order.
    #[optimize(size)]
    fn weights(&self) -> Vec<&[f32]> {
        let mut out = vec![&self.tok_emb.weight[..], &self.stress_emb.weight];
        out.extend([&self.voice_emb.weight[..], &self.frame_pos.weight, &self.frame_pos.bias]);
        out.extend(self.encoder.iter().chain([&self.trunk]).flat_map(Trunk::weights));
        out.extend([&self.head.weight[..], &self.head.bias]);
        out
    }

    #[optimize(size)]
    fn weights_mut(&mut self) -> Vec<&mut [f32]> {
        let mut out = vec![&mut self.tok_emb.weight[..], &mut self.stress_emb.weight];
        out.push(&mut self.voice_emb.weight);
        out.extend([&mut self.frame_pos.weight[..], &mut self.frame_pos.bias]);
        out.extend(self.encoder.iter_mut().chain([&mut self.trunk]).flat_map(Trunk::weights_mut));
        out.extend([&mut self.head.weight[..], &mut self.head.bias]);
        out
    }

    #[optimize(size)]
    fn grads(&self) -> Vec<&[f32]> {
        let mut out = vec![&self.tok_emb.grad_weight[..], &self.stress_emb.grad_weight];
        out.push(&self.voice_emb.grad_weight);
        out.extend([&self.frame_pos.grad_weight[..], &self.frame_pos.grad_bias]);
        out.extend(self.encoder.iter().chain([&self.trunk]).flat_map(Trunk::grads));
        out.extend([&self.head.grad_weight[..], &self.head.grad_bias]);
        out
    }

    /// Computes exact parameter counts and packed `.kkts` byte sizes.
    #[optimize(size)]
    pub fn size_breakdown(&self) -> ModelSizeBreakdown {
        let total_params = self.param_count();
        let head_params = self.head.weight.len() + self.head.bias.len();
        let (quantized_pw_params, pw_bytes) = self
            .encoder
            .iter()
            .chain([&self.trunk])
            .map(Trunk::pointwise_size)
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let f16_small_params = total_params - quantized_pw_params - head_params;
        let f16_small_bytes = f16_small_params * 2;
        let head_f16_bytes = head_params * 2;
        // Per-row I8 output head weight + F16 scale & F16 bias per output dim.
        let head_i8_bytes = self.head.weight.len() + self.head.out_dim * 4;

        ModelSizeBreakdown {
            total_params,
            quantized_pw_params,
            f16_small_params,
            head_params,
            pw_bytes,
            f16_small_bytes,
            head_f16_bytes,
            head_i8_bytes,
            total_bytes_f16_head: pw_bytes + f16_small_bytes + head_f16_bytes,
            total_bytes_i8_head: pw_bytes + f16_small_bytes + head_i8_bytes,
        }
    }

    pub fn param_count(&self) -> usize {
        self.weights().iter().map(|w| w.len()).sum()
    }

    #[optimize(size)]
    pub fn copy_params_to(&self, dst: &mut [f32]) {
        let mut rest = dst;
        for w in self.weights() {
            let part = rest.split_off_mut(..w.len()).expect("dst is shorter than the weights");
            part.copy_from_slice(w);
        }
        assert!(rest.is_empty(), "dst is longer than the weights");
    }

    #[optimize(size)]
    pub fn copy_params_from(&mut self, src: &[f32]) {
        let mut rest = src;
        for w in self.weights_mut() {
            let part = rest.split_off(..w.len()).expect("src is shorter than the weights");
            w.copy_from_slice(part);
        }
        assert!(rest.is_empty(), "src is longer than the weights");
    }

    #[optimize(speed)]
    pub fn accumulate_grads_into(&self, dst: &mut [f32]) {
        let mut rest = dst;
        for g in self.grads() {
            let part = rest.split_off_mut(..g.len()).expect("dst is shorter than the weights");
            part.iter_mut().zip(g).for_each(|(d, s)| *d += s);
        }
        assert!(rest.is_empty(), "dst is longer than the weights");
    }

    /// Exports quantized pointwise weights (`Ternary5`/`I4`) + `F16` small layers + `F16` head
    /// as a real binary payload (for accurate compressed-size benchmarking via gzip/brotli).
    #[optimize(size)]
    pub fn export_packed_bytes(&self) -> Vec<u8> {
        let sz = self.size_breakdown();
        let mut out = Vec::with_capacity(sz.total_bytes_f16_head);
        let trunks = || self.encoder.iter().chain([&self.trunk]);
        for b in trunks().flat_map(|t| &t.blocks) {
            b.pw_expand.export_packed_into(&mut out);
            b.pw_project.export_packed_into(&mut out);
        }
        let quantized: Vec<_> = trunks().flat_map(Trunk::pointwise_weights).collect();
        for w in self.weights() {
            if !quantized.iter().any(|q| std::ptr::eq(*q, w)) {
                out.extend(w.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()));
            }
        }
        debug_assert_eq!(out.len(), sz.total_bytes_f16_head);
        out
    }

    /// The sum of the token, stress and voice embeddings of each position.
    fn embed(&self, tokens: &[usize], stress: &[usize], voice_id: usize) -> Vec<f32> {
        let c = self.config.channels;
        let mut out = vec![0.0f32; tokens.len() * c];
        let mut stress_out = vec![0.0f32; tokens.len() * c];
        self.tok_emb.forward(tokens, &mut out);
        self.stress_emb.forward(stress, &mut stress_out);
        let voice = &self.voice_emb.weight[voice_id * c..(voice_id + 1) * c];
        for (row, s) in out.chunks_exact_mut(c).zip(stress_out.chunks_exact(c)) {
            for ch in 0..c {
                row[ch] += s[ch] + voice[ch];
            }
        }
        out
    }

    fn voice_backward(&mut self, voice_id: usize, grad: &[f32]) {
        let c = self.config.channels;
        let voice = &mut self.voice_emb.grad_weight[voice_id * c..(voice_id + 1) * c];
        for row in grad.chunks_exact(c) {
            voice.iter_mut().zip(row).for_each(|(v, g)| *v += g);
        }
    }

    #[optimize(speed)]
    pub fn forward(&mut self, sample: &AcousticSample, out_135: &mut [f32]) {
        let t_len = sample.num_frames;
        let c = self.config.channels;
        assert_eq!(out_135.len(), t_len * ACOUSTIC_DIM);

        let mut start = vec![0.0f32; t_len * c];
        self.frame_pos.forward(&sample.pos_feats, t_len, &mut start);
        let (ids, stress) = match self.encoder {
            Some(_) => (&sample.tokens, &sample.token_stress),
            None => (&sample.token_ids, &sample.stress_ids),
        };
        let embedded = self.embed(ids, stress, sample.voice_id);
        if let Some(encoder) = &mut self.encoder {
            encoder.forward(embedded, sample.tokens.len(), &mut self.encoded);
            let voice = &self.voice_emb.weight[sample.voice_id * c..(sample.voice_id + 1) * c];
            for (row, &owner) in start.chunks_exact_mut(c).zip(&sample.owners) {
                let encoded = &self.encoded[owner as usize * c..(owner as usize + 1) * c];
                for ch in 0..c {
                    row[ch] += encoded[ch] + voice[ch];
                }
            }
        } else {
            start.iter_mut().zip(&embedded).for_each(|(s, e)| *s += e);
        }

        self.trunk.forward(start, t_len, &mut self.trunk_out);
        self.head.forward(&self.trunk_out, t_len, out_135);
    }

    #[optimize(speed)]
    pub fn backward(&mut self, sample: &AcousticSample, grad_out_135: &[f32]) {
        let t_len = sample.num_frames;
        let c = self.config.channels;
        assert_eq!(grad_out_135.len(), t_len * ACOUSTIC_DIM);

        let mut grad_trunk = vec![0.0f32; t_len * c];
        self.head.backward(&self.trunk_out, grad_out_135, t_len, &mut grad_trunk);
        let grad_start = self.trunk.backward(&grad_trunk, t_len);

        let mut grad_pos_in = vec![0.0f32; t_len * 3];
        self.frame_pos.backward(&sample.pos_feats, &grad_start, t_len, &mut grad_pos_in);
        self.voice_backward(sample.voice_id, &grad_start);
        if let Some(encoder) = &mut self.encoder {
            let n = sample.tokens.len();
            let mut grad_encoded = vec![0.0f32; n * c];
            for (row, &owner) in grad_start.chunks_exact(c).zip(&sample.owners) {
                let to = &mut grad_encoded[owner as usize * c..(owner as usize + 1) * c];
                to.iter_mut().zip(row).for_each(|(t, g)| *t += g);
            }
            let grad_tokens = encoder.backward(&grad_encoded, n);
            self.tok_emb.backward(&sample.tokens, &grad_tokens);
            self.stress_emb.backward(&sample.token_stress, &grad_tokens);
            self.voice_backward(sample.voice_id, &grad_tokens);
        } else {
            self.tok_emb.backward(&sample.token_ids, &grad_start);
            self.stress_emb.backward(&sample.stress_ids, &grad_start);
        }
    }
}

// --- Acoustic Quality Metrics (ADR-0001) ---

/// Acoustic evaluation metrics computed against float32 `chibi-tts` teacher targets.
#[derive(Debug, Clone, Copy, Default)]
pub struct EvalMetrics {
    pub utterances: usize,
    pub frames: usize,
    pub weighted_loss: f32,
    /// Mean causal harmonic Log-Spectral Distortion (dB) via exact Parseval cepstral norm.
    pub causal_lsd_db: f32,
    /// Mean noise branch Log-Spectral Distortion (dB) via exact Parseval cepstral norm.
    pub noise_lsd_db: f32,
    /// Root-mean-square pitch error in cents (`1200 / ln(2) * RMS(delta_log_f0)`).
    pub f0_rmse_cents: f32,
    /// Mean absolute error on harmonic sub-frame log gains.
    pub harm_gain_mae: f32,
    /// Mean absolute error on noise sub-frame log gains.
    pub noise_gain_mae: f32,
}

/// Stratified evaluation metrics across overall + short / long / question buckets.
#[derive(Debug, Clone, Copy, Default)]
pub struct StratifiedEval {
    pub overall: EvalMetrics,
    pub short: EvalMetrics,
    pub standard: EvalMetrics,
    pub long: EvalMetrics,
    pub question: EvalMetrics,
}

/// Computes exact `chibi-tts` lifter weights (`[2.0, 1/(1+1/4), 1/(1+2/4), ...]`).
fn make_lifter(size: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(size);
    for i in 0..size {
        if i == 0 {
            out.push(2.0);
        } else {
            out.push(1.0 / (1.0 + (i as f32) / 4.0));
        }
    }
    out
}

/// Exact Log-Spectral Distortion (dB) between two causal cepstrum vectors via Parseval's theorem.
///
/// For `S[k] = Re(FFT_N(lifter * c))[k] = c_0 + sum_{m=1}^{M-1} c_m cos(2 pi m k / N)` with
/// `M < N / 2`, the average squared natural-log spectral error over all `N` bins is exactly
/// `d_0^2 + 0.5 * sum_{m=1}^{M-1} d_m^2`, and multiplying by `20 / ln(10)` converts to dB.
#[inline]
pub fn cepstral_lsd_db(pred: &[f32], target: &[f32], lifter: &[f32]) -> f32 {
    const NAT_LOG_TO_DB: f32 = 8.685_889; // 20 / ln(10)
    debug_assert_eq!(pred.len(), lifter.len());
    debug_assert_eq!(target.len(), lifter.len());
    let d0 = (pred[0] - target[0]) * lifter[0];
    let mut sum_sq = d0 * d0;
    for i in 1..lifter.len() {
        let di = (pred[i] - target[i]) * lifter[i];
        sum_sq += 0.5 * di * di;
    }
    NAT_LOG_TO_DB * sum_sq.sqrt()
}

/// Evaluates `model` over `samples` and returns stratified metrics + 1-thread inference timing.
#[optimize(speed)]
pub fn evaluate_model(
    model: &mut StudentAcousticModel,
    samples: &[AcousticSample],
    loss_weights: &AcousticLossWeights,
) -> (StratifiedEval, f64) {
    let causal_lifter = make_lifter(CEP_CAUSAL);
    let noise_lifter = make_lifter(NOISE_CEP);
    const CENTS_PER_NEPER: f64 = 1200.0 / core::f64::consts::LN_2;

    #[derive(Default)]
    struct BucketAcc {
        utterances: usize,
        frames: usize,
        loss_weighted_sum: f64,
        causal_lsd_sum: f64,
        noise_lsd_sum: f64,
        f0_sq_sum: f64,
        harm_gain_sum: f64,
        noise_gain_sum: f64,
    }

    impl BucketAcc {
        fn finish(self) -> EvalMetrics {
            if self.frames == 0 {
                return EvalMetrics::default();
            }
            let f = self.frames as f64;
            EvalMetrics {
                utterances: self.utterances,
                frames: self.frames,
                weighted_loss: (self.loss_weighted_sum / (self.utterances as f64)) as f32,
                causal_lsd_db: (self.causal_lsd_sum / f) as f32,
                noise_lsd_db: (self.noise_lsd_sum / f) as f32,
                f0_rmse_cents: (CENTS_PER_NEPER * (self.f0_sq_sum / f).sqrt()) as f32,
                harm_gain_mae: (self.harm_gain_sum / (f * 2.0)) as f32,
                noise_gain_mae: (self.noise_gain_sum / (f * 4.0)) as f32,
            }
        }
    }

    let mut overall = BucketAcc::default();
    let mut short = BucketAcc::default();
    let mut standard = BucketAcc::default();
    let mut long = BucketAcc::default();
    let mut question = BucketAcc::default();

    let mut total_infer_s = 0.0f64;

    for sample in samples {
        let mut pred = vec![0.0f32; sample.num_frames * ACOUSTIC_DIM];
        let t0 = Instant::now();
        model.forward(sample, &mut pred);
        total_infer_s += t0.elapsed().as_secs_f64();

        let target = sample.target();
        let (loss, _) = acoustic_loss(&pred, &target, sample.num_frames, loss_weights);

        let mut c_lsd = 0.0f64;
        let mut n_lsd = 0.0f64;
        let mut f0_sq = 0.0f64;
        let mut h_gain = 0.0f64;
        let mut n_gain = 0.0f64;

        for f in 0..sample.num_frames {
            let p = &pred[f * ACOUSTIC_DIM..(f + 1) * ACOUSTIC_DIM];
            let t = &target[f * ACOUSTIC_DIM..(f + 1) * ACOUSTIC_DIM];
            c_lsd +=
                cepstral_lsd_db(&p[..CAUSAL_CEP_END], &t[..CAUSAL_CEP_END], &causal_lifter) as f64;
            n_lsd += cepstral_lsd_db(
                &p[HARMONIC_DIM..NOISE_CEP_END],
                &t[HARMONIC_DIM..NOISE_CEP_END],
                &noise_lifter,
            ) as f64;
            let df0 = (p[LOG_F0_INDEX] - t[LOG_F0_INDEX]) as f64;
            f0_sq += df0 * df0;
            for d in ANTI_CEP_END..HARM_GAINS_END {
                h_gain += (p[d] - t[d]).abs() as f64;
            }
            for d in NOISE_CEP_END..NOISE_GAINS_END {
                n_gain += (p[d] - t[d]).abs() as f64;
            }
        }

        let add = |acc: &mut BucketAcc| {
            acc.utterances += 1;
            acc.frames += sample.num_frames;
            acc.loss_weighted_sum += loss as f64;
            acc.causal_lsd_sum += c_lsd;
            acc.noise_lsd_sum += n_lsd;
            acc.f0_sq_sum += f0_sq;
            acc.harm_gain_sum += h_gain;
            acc.noise_gain_sum += n_gain;
        };
        add(&mut overall);
        match sample.category {
            UtteranceCategory::Short => add(&mut short),
            UtteranceCategory::Standard => add(&mut standard),
            UtteranceCategory::Long => add(&mut long),
            UtteranceCategory::Question => add(&mut question),
        }
    }

    let total_audio_s = (overall.frames as f64) * (HOP_LENGTH as f64) / (SAMPLE_RATE as f64);
    let rtf = if total_audio_s > 0.0 { total_infer_s / total_audio_s } else { 0.0 };

    (
        StratifiedEval {
            overall: overall.finish(),
            short: short.finish(),
            standard: standard.finish(),
            long: long.finish(),
            question: question.finish(),
        },
        rtf,
    )
}

/// Training configuration for an ablation run.
#[derive(Debug, Clone, Copy)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr_max: f32,
    pub lr_min: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub num_threads: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 120,
            batch_size: 8,
            lr_max: 4e-3,
            lr_min: 4e-5,
            weight_decay: 0.0,
            grad_clip: 2.0,
            num_threads: default_num_threads(),
        }
    }
}

/// Result summary for a single architecture ablation experiment.
#[derive(Debug, Clone)]
pub struct AblationResult {
    pub label: String,
    pub config: StudentConfig,
    pub size: ModelSizeBreakdown,
    pub initial_eval: EvalMetrics,
    pub final_train_loss: f32,
    pub final_eval: StratifiedEval,
    pub infer_rtf_1thread: f64,
    pub train_seconds: f64,
    pub total_steps: usize,
}

/// Trains a `StudentAcousticModel` using multi-core data-parallel AdamW + CosineLr and evaluates it.
///
/// With `checkpoint`, the state is saved there every 500 steps, and a run that finds a file of the
/// same parameter count and number of steps goes on from it with the same result as without a stop.
#[optimize(speed)]
pub fn run_ablation_experiment(
    label: impl Into<String>,
    model_cfg: StudentConfig,
    train_samples: &[AcousticSample],
    eval_samples: &[AcousticSample],
    train_cfg: TrainConfig,
    loss_weights: &AcousticLossWeights,
    checkpoint: Option<&Path>,
) -> (StudentAcousticModel, AblationResult) {
    let label = label.into();
    let mut model = StudentAcousticModel::new(model_cfg);
    // Initialize output head bias to the training target per-dimension mean so DC cepstral
    // and F0 offsets start aligned instead of spending hundreds of AdamW steps chasing DC bias.
    if !train_samples.is_empty() {
        let mut mean = [0.0f64; ACOUSTIC_DIM];
        let mut total_f = 0usize;
        for s in train_samples {
            for f in 0..s.num_frames {
                let row = &s.target_f16[f * ACOUSTIC_DIM..(f + 1) * ACOUSTIC_DIM];
                for (d, &v) in row.iter().enumerate() {
                    mean[d] += f16_to_f32(v) as f64;
                }
            }
            total_f += s.num_frames;
        }
        if total_f > 0 {
            let inv = 1.0 / (total_f as f64);
            for (b, &m) in model.head.bias.iter_mut().zip(&mean) {
                *b = (m * inv) as f32;
            }
        }
    }
    let size = model.size_breakdown();
    let num_params = size.total_params;

    let (init_eval, _) = evaluate_model(&mut model, eval_samples, loss_weights);

    let steps_per_epoch = train_samples.len().div_ceil(train_cfg.batch_size.max(1));
    let total_steps = (train_cfg.epochs * steps_per_epoch).max(1);
    let warmup_steps = (total_steps / 12).max(1);

    let sched = CosineLr::new(train_cfg.lr_max, train_cfg.lr_min, warmup_steps, total_steps);
    let mut opt = AdamW::new(num_params, train_cfg.lr_max, train_cfg.weight_decay);
    opt.beta2 = 0.99;
    let mut params = vec![0.0f32; num_params];
    model.copy_params_to(&mut params);

    let mut order: Vec<usize> = (0..train_samples.len()).collect();
    let mut shuffle_state = model_cfg.seed.wrapping_add(0xCAFE_BABE_1234_5678);
    let mut step_idx = 0usize;
    let mut running = 0.0f32;
    let mut resume_at = 0usize;
    if let Some(saved) = checkpoint.and_then(|path| std::fs::read(path).ok())
        && let Some((step, loss)) = opt.restore(&mut params, &saved, total_steps)
    {
        (resume_at, running) = (step, loss);
        println!("{label} | resumed at step {resume_at}/{total_steps}");
    }

    let t_start = Instant::now();
    for _epoch in 0..train_cfg.epochs {
        // Deterministic Fisher-Yates shuffle per epoch
        for i in (1..order.len()).rev() {
            shuffle_state =
                shuffle_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = ((shuffle_state >> 33) as usize) % (i + 1);
            order.swap(i, j);
        }

        for chunk in order.chunks(train_cfg.batch_size.max(1)) {
            if step_idx < resume_at {
                step_idx += 1;
                continue;
            }
            let mut batch: Vec<&AcousticSample> = Vec::with_capacity(chunk.len());
            for &idx in chunk {
                batch.push(&train_samples[idx]);
            }
            let batch = balance(batch, train_cfg.num_threads, |s| s.num_frames);

            let params_ref = &params;
            let mut res = accumulate_sample_gradients(
                &batch,
                num_params,
                train_cfg.num_threads,
                true,
                || {
                    let mut m = StudentAcousticModel::new(model_cfg);
                    m.copy_params_from(params_ref);
                    m
                },
                |worker_model, sample, local_grads| {
                    worker_model.zero_grad();
                    let mut pred = vec![0.0f32; sample.num_frames * ACOUSTIC_DIM];
                    worker_model.forward(sample, &mut pred);
                    let (loss, grad_out) =
                        acoustic_loss(&pred, &sample.target(), sample.num_frames, loss_weights);
                    worker_model.backward(sample, &grad_out);
                    worker_model.accumulate_grads_into(local_grads);
                    loss
                },
            );

            clip_grad_norm(&mut [&mut res.grads[..]], train_cfg.grad_clip);
            opt.lr = sched.lr_at(step_idx);
            opt.step(&mut params, &res.grads);
            step_idx += 1;
            running += (res.loss - running) / step_idx.min(500) as f32;
            if step_idx.is_multiple_of(500) {
                println!(
                    "{label} | step {step_idx}/{total_steps} | loss={running:.4} | {:.0}s",
                    t_start.elapsed().as_secs_f64()
                );
                if let Some(path) = checkpoint {
                    let part = path.with_extension("part");
                    let state = opt.snapshot(&params, running, total_steps);
                    if let Err(e) =
                        std::fs::write(&part, state).and_then(|()| std::fs::rename(&part, path))
                    {
                        eprintln!("{label} | could not save {}: {e}", path.display());
                    }
                }
            }
        }
    }
    let train_seconds = t_start.elapsed().as_secs_f64();

    model.copy_params_from(&params);
    let (final_eval, infer_rtf_1thread) = evaluate_model(&mut model, eval_samples, loss_weights);

    let result = AblationResult {
        label,
        config: model_cfg,
        size,
        initial_eval: init_eval.overall,
        final_train_loss: running,
        final_eval,
        infer_rtf_1thread,
        train_seconds,
        total_steps: step_idx,
    };
    (model, result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dummy_sample(seed: u64, num_frames: usize) -> AcousticSample {
        let mut st = seed.wrapping_add(1337);
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32) / (u32::MAX as f32)
        };
        let token_ids: Vec<usize> =
            (0..num_frames).map(|i| (i * 3 + 8) % CHIBI_VOCAB_SIZE).collect();
        let stress_ids: Vec<usize> = (0..num_frames).map(|i| i % CHIBI_STRESS_SIZE).collect();
        let mut pos_feats = Vec::with_capacity(num_frames * 3);
        for t in 0..num_frames {
            let r = (t as f32 + 0.5) / (num_frames as f32);
            pos_feats.extend_from_slice(&[r, 1.0 - r, 0.4]);
        }
        let target_135: Vec<f32> =
            (0..num_frames * ACOUSTIC_DIM).map(|_| (next() - 0.5) * 0.4).collect();
        AcousticSample {
            id: 0,
            category: UtteranceCategory::Short,
            voice_id: 0,
            num_frames,
            token_ids,
            // Two frames for each token, and a last token without any.
            tokens: (0..=num_frames.div_ceil(2)).map(|i| (i * 5 + 8) % CHIBI_VOCAB_SIZE).collect(),
            token_stress: (0..=num_frames.div_ceil(2)).map(|i| i % CHIBI_STRESS_SIZE).collect(),
            owners: (0..num_frames as u32).map(|t| t / 2).collect(),
            stress_ids,
            pos_feats,
            target_f16: target_135.iter().map(|&v| f32_to_f16(v)).collect(),
        }
    }

    #[test]
    fn cepstral_lsd_parseval_matches_direct_dft() {
        let lifter = make_lifter(CEP_CAUSAL);
        let pred: Vec<f32> = (0..CEP_CAUSAL).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let target: Vec<f32> = (0..CEP_CAUSAL).map(|i| ((i as f32) * 0.19).cos() * 0.4).collect();

        let fast = cepstral_lsd_db(&pred, &target, &lifter);

        // Direct 512-point real DFT magnitude check
        const N: usize = 512;
        let mut sq_sum = 0.0f64;
        for k in 0..N {
            let mut sp = 0.0f64;
            let mut st = 0.0f64;
            for m in 0..CEP_CAUSAL {
                let angle = 2.0 * core::f64::consts::PI * (m as f64) * (k as f64) / (N as f64);
                let cs = angle.cos();
                sp += (pred[m] * lifter[m]) as f64 * cs;
                st += (target[m] * lifter[m]) as f64 * cs;
            }
            let diff = sp - st;
            sq_sum += diff * diff;
        }
        let direct = (20.0 / 10.0f64.ln() * (sq_sum / (N as f64)).sqrt()) as f32;
        assert!(
            (fast - direct).abs() < 1e-4,
            "Parseval LSD mismatch: fast={fast}, direct={direct}"
        );
    }

    #[test]
    fn student_bi_rglru_continuous_params_match_finite_differences() {
        let cfg = StudentConfig {
            arch: ArchKind::HybridConvBiRgLruBit158,
            channels: 4,
            hidden_dim: 6,
            kernel_size: 3,
            num_loops: 2,
            num_blocks: 2,
            dilation_cycle: 1,
            encoder: None,
            seed: 42,
        };
        let sample = make_dummy_sample(99, 5);
        let weights = AcousticLossWeights::default();
        let mut model = StudentAcousticModel::new(cfg);

        // Compute analytic gradients
        model.zero_grad();
        let mut pred = vec![0.0f32; sample.num_frames * ACOUSTIC_DIM];
        model.forward(&sample, &mut pred);
        let (_, grad_out) = acoustic_loss(&pred, &sample.target(), sample.num_frames, &weights);
        model.backward(&sample, &grad_out);

        let eval_loss = |m: &mut StudentAcousticModel| -> f32 {
            let mut p = vec![0.0f32; sample.num_frames * ACOUSTIC_DIM];
            m.forward(&sample, &mut p);
            acoustic_loss(&p, &sample.target(), sample.num_frames, &weights).0
        };

        // Check continuous (non-quantized) parameters: rglrus[0], rglrus[1] (reversed!), dw_conv, head, tok_emb
        let eps = 1e-3f32;

        // 1. Reversed RgLru (step 1) a_param & w_r
        for c in 0..cfg.channels {
            let mut mp = model.clone();
            let mut mm = model.clone();
            mp.trunk.rglrus[1].a_param[c] += eps;
            mm.trunk.rglrus[1].a_param[c] -= eps;
            let num = (eval_loss(&mut mp) - eval_loss(&mut mm)) / (2.0 * eps);
            let ana = model.trunk.rglrus[1].grad_a_param[c];
            assert!(
                (ana - num).abs() < 2e-3,
                "rglru[1].a_param[{c}]: analytic={ana}, numeric={num}"
            );

            let mut mp2 = model.clone();
            let mut mm2 = model.clone();
            mp2.trunk.rglrus[0].w_i[c] += eps;
            mm2.trunk.rglrus[0].w_i[c] -= eps;
            let num2 = (eval_loss(&mut mp2) - eval_loss(&mut mm2)) / (2.0 * eps);
            let ana2 = model.trunk.rglrus[0].grad_w_i[c];
            assert!(
                (ana2 - num2).abs() < 2e-3,
                "rglru[0].w_i[{c}]: analytic={ana2}, numeric={num2}"
            );
        }

        // 2. Depthwise conv weight
        for i in 0..model.trunk.blocks[1].dw_conv.weight.len() {
            let mut mp = model.clone();
            let mut mm = model.clone();
            mp.trunk.blocks[1].dw_conv.weight[i] += eps;
            mm.trunk.blocks[1].dw_conv.weight[i] -= eps;
            let num = (eval_loss(&mut mp) - eval_loss(&mut mm)) / (2.0 * eps);
            let ana = model.trunk.blocks[1].dw_conv.grad_weight[i];
            assert!((ana - num).abs() < 2e-3, "dw_conv.weight[{i}]: analytic={ana}, numeric={num}");
        }

        // 3. Token embedding weight for active token
        let active_tok = sample.token_ids[0];
        for c in 0..cfg.channels {
            let idx = active_tok * cfg.channels + c;
            let mut mp = model.clone();
            let mut mm = model.clone();
            mp.tok_emb.weight[idx] += eps;
            mm.tok_emb.weight[idx] -= eps;
            let num = (eval_loss(&mut mp) - eval_loss(&mut mm)) / (2.0 * eps);
            let ana = model.tok_emb.grad_weight[idx];
            assert!(
                (ana - num).abs() < 2e-3,
                "tok_emb[{active_tok},{c}]: analytic={ana}, numeric={num}"
            );
        }
    }

    #[test]
    fn gradients_through_the_encoder_and_dilation_match_finite_differences() {
        let cfg = StudentConfig {
            arch: ArchKind::HybridConvRgLruBit158,
            channels: 4,
            hidden_dim: 6,
            kernel_size: 3,
            num_loops: 3,
            num_blocks: 1,
            dilation_cycle: 2,
            encoder: Some(EncoderConfig { hidden_dim: 5, num_loops: 4, num_blocks: 2 }),
            seed: 42,
        };
        let sample = make_dummy_sample(99, 7);
        let weights = AcousticLossWeights::default();
        let mut model = StudentAcousticModel::new(cfg);
        let loss = |m: &mut StudentAcousticModel| {
            let mut pred = vec![0.0f32; sample.num_frames * ACOUSTIC_DIM];
            m.forward(&sample, &mut pred);
            acoustic_loss(&pred, &sample.target(), sample.num_frames, &weights)
        };
        let (_, grad_out) = loss(&mut model);
        model.zero_grad();
        model.backward(&sample, &grad_out);

        let eps = 1e-3f32;
        let trunks = [model.encoder.as_ref().unwrap(), &model.trunk];
        let quantized: Vec<_> = trunks.into_iter().flat_map(Trunk::pointwise_weights).collect();
        for (n, w) in model.weights().iter().enumerate() {
            // The straight-through gradients of the quantized weights are not those of the loss.
            if quantized.iter().any(|q| std::ptr::eq(*q, *w)) {
                continue;
            }
            for i in (0..w.len()).step_by(w.len().div_ceil(24)) {
                let nudged = |by: f32| {
                    let mut m = model.clone();
                    m.weights_mut()[n][i] += by;
                    loss(&mut m).0
                };
                let numeric = (nudged(eps) - nudged(-eps)) / (2.0 * eps);
                let analytic = model.grads()[n][i];
                assert!(
                    (analytic - numeric).abs() < 2e-3,
                    "weight {n}[{i}]: analytic={analytic}, numeric={numeric}"
                );
            }
        }

        // The last token has no frames. The others still hear of it.
        let last = *sample.tokens.last().unwrap() * cfg.channels;
        assert!(model.tok_emb.grad_weight[last..last + cfg.channels].iter().any(|&g| g != 0.0));
    }

    #[test]
    fn all_four_architectures_train_and_reduce_loss_and_export_exact_size() {
        let samples: Vec<AcousticSample> = (0..4).map(|i| make_dummy_sample(10 + i, 8)).collect();
        let loss_w = AcousticLossWeights::default();
        let train_cfg = TrainConfig {
            epochs: 12,
            batch_size: 2,
            lr_max: 2e-2,
            lr_min: 5e-3,
            weight_decay: 0.0,
            grad_clip: 2.0,
            num_threads: 2,
        };

        for arch in [
            ArchKind::LoopedConvI4,
            ArchKind::LoopedConvBit158,
            ArchKind::HybridConvRgLruBit158,
            ArchKind::HybridConvBiRgLruBit158,
        ] {
            let cfg = StudentConfig {
                arch,
                channels: 8,
                hidden_dim: 16,
                kernel_size: 3,
                num_loops: 2,
                num_blocks: 2,
                dilation_cycle: 1,
                encoder: None,
                seed: 7,
            };
            let (model, res) = run_ablation_experiment(
                arch.name(),
                cfg,
                &samples,
                &samples,
                train_cfg,
                &loss_w,
                None,
            );
            assert!(
                res.final_eval.overall.weighted_loss < res.initial_eval.weighted_loss * 0.6,
                "{} failed to reduce loss: init={}, final={}",
                arch.name(),
                res.initial_eval.weighted_loss,
                res.final_eval.overall.weighted_loss
            );
            let packed = model.export_packed_bytes();
            assert_eq!(packed.len(), res.size.total_bytes_f16_head);
        }
    }
}
