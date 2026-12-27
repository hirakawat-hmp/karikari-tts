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

use karikari_core::quant::{i4_byte_len, ternary5_byte_len};
use karikari_core::{ACOUSTIC_DIM, CEP_CAUSAL, HARMONIC_DIM, HOP_LENGTH, NOISE_CEP, SAMPLE_RATE};

use crate::conv::{DepthwiseConv1d, Film, Silu};
use crate::layers::{BitLinear, Embedding, Int4Linear, Linear, RmsNorm};
use crate::loss::{
    ANTI_CEP_END, AcousticLossWeights, CAUSAL_CEP_END, HARM_GAINS_END, LOG_F0_INDEX, NOISE_CEP_END,
    NOISE_GAINS_END, acoustic_loss,
};
use crate::optim::AdamW;
use crate::parallel::{accumulate_sample_gradients, balance, default_num_threads};
use crate::rglru::RgLru;
use crate::safetensors::{TeacherCacheRecord, f16_to_f32, f32_to_f16};
use crate::schedule::{CosineLr, clip_grad_norm};
use crate::teacher::{
    CHIBI_QUESTION, CHIBI_STRESS_SIZE, CHIBI_VOCAB_SIZE, CHIBI_VOICES_DEFAULT, UtteranceCategory,
};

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
    pub seed: u64,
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

#[derive(Debug, Clone)]
enum PointwiseLayer {
    I4(Int4Linear),
    Bit158(BitLinear),
}

impl PointwiseLayer {
    fn new(is_i4: bool, in_dim: usize, out_dim: usize, seed: u64) -> Self {
        if is_i4 {
            Self::I4(Int4Linear::new(in_dim, out_dim, seed))
        } else {
            Self::Bit158(BitLinear::new(in_dim, out_dim, seed))
        }
    }

    fn zero_grad(&mut self) {
        match self {
            Self::I4(l) => l.zero_grad(),
            Self::Bit158(l) => l.zero_grad(),
        }
    }

    fn param_count(&self) -> usize {
        match self {
            Self::I4(l) => l.shadow_weight.len(),
            Self::Bit158(l) => l.shadow_weight.len(),
        }
    }

    fn packed_bytes(&self) -> usize {
        match self {
            // I4 nibbles + F16 scale per row
            Self::I4(l) => l.out_dim * i4_byte_len(l.in_dim) + l.out_dim * 2,
            // Ternary5 bytes + F32 global scale
            Self::Bit158(l) => l.out_dim * ternary5_byte_len(l.in_dim) + 4,
        }
    }

    fn shadow_weight(&self) -> &[f32] {
        match self {
            Self::I4(l) => &l.shadow_weight,
            Self::Bit158(l) => &l.shadow_weight,
        }
    }

    fn shadow_weight_mut(&mut self) -> &mut [f32] {
        match self {
            Self::I4(l) => &mut l.shadow_weight,
            Self::Bit158(l) => &mut l.shadow_weight,
        }
    }

    fn grad_weight(&self) -> &[f32] {
        match self {
            Self::I4(l) => &l.grad_weight,
            Self::Bit158(l) => &l.grad_weight,
        }
    }

    fn forward(&mut self, x: &[f32], batch: usize, out: &mut [f32]) {
        match self {
            Self::I4(l) => l.forward(x, batch, out),
            Self::Bit158(l) => l.forward(x, batch, out),
        }
    }

    fn backward(&mut self, x: &[f32], grad_out: &[f32], batch: usize, grad_x: &mut [f32]) {
        match self {
            Self::I4(l) => l.backward(x, grad_out, batch, grad_x),
            Self::Bit158(l) => l.backward(x, grad_out, batch, grad_x),
        }
    }

    fn export_packed_into(&self, dst: &mut Vec<u8>) {
        match self {
            Self::I4(l) => {
                let (packed, scales) = l.export_i4();
                dst.extend_from_slice(&packed);
                for s in scales {
                    dst.extend_from_slice(&f32_to_f16(s).to_le_bytes());
                }
            }
            Self::Bit158(l) => {
                let (packed, scale) = l.export_ternary5();
                dst.extend_from_slice(&packed);
                dst.extend_from_slice(&scale.to_le_bytes());
            }
        }
    }
}

/// One set of `DWConv + RmsNorm + FFN` weights.
#[derive(Debug, Clone)]
pub struct Block {
    pub dw_conv: DepthwiseConv1d,
    pub norm: RmsNorm,
    pw_expand: PointwiseLayer,
    pw_project: PointwiseLayer,
}

/// Unified student acoustic model supporting all four ADR-0001 candidates.
#[derive(Debug, Clone)]
pub struct StudentAcousticModel {
    pub config: StudentConfig,
    pub tok_emb: Embedding,
    pub stress_emb: Embedding,
    pub voice_emb: Embedding,
    pub frame_pos: Linear,
    pub blocks: Vec<Block>,
    pub rglrus: Vec<RgLru>,
    pub films: Vec<Film>,
    pub out_norm: RmsNorm,
    pub head: Linear,
    // Forward caches for exact reverse-mode differentiation.
    cached_seq_len: usize,
    cached_h0: Vec<f32>,
    step_inputs: Vec<Vec<f32>>,
    dw_outs: Vec<Vec<f32>>,
    rglru_outs: Vec<Vec<f32>>,
    mix_outs: Vec<Vec<f32>>,
    norm_outs: Vec<Vec<f32>>,
    exp_outs: Vec<Vec<f32>>,
    act_outs: Vec<Vec<f32>>,
    proj_outs: Vec<Vec<f32>>,
    cached_trunk_out: Vec<f32>,
    cached_out_norm: Vec<f32>,
}

/// Packed `(bytes, scale)` for one 1.58-bit `Ternary5` matrix.
pub(crate) type Ternary5Export = (Vec<u8>, f32);

/// Exports `(pw_expand, pw_project)` packed `Ternary5` tensors.
pub(crate) type PointwiseTernary5Pair = (Ternary5Export, Ternary5Export);

impl StudentAcousticModel {
    #[optimize(size)]
    pub fn new(config: StudentConfig) -> Self {
        let c = config.channels;
        let h = config.hidden_dim;
        let l = config.num_loops;
        let s = config.seed;

        let rglrus = if config.arch.has_rglru() {
            (0..l).map(|i| RgLru::new(c, s.wrapping_add(100 + i as u64))).collect()
        } else {
            Vec::new()
        };
        let films = (0..l).map(|_| Film::new(c)).collect();
        assert!((1..=l).contains(&config.num_blocks), "num_blocks must be in 1..=num_loops");
        let blocks = (0..config.num_blocks as u64)
            .map(|b| {
                let s = s.wrapping_add(b * 1000);
                Block {
                    dw_conv: DepthwiseConv1d::new(c, config.kernel_size, s.wrapping_add(5)),
                    norm: RmsNorm::new(c, 1e-5),
                    pw_expand: PointwiseLayer::new(config.arch.is_i4(), c, h, s.wrapping_add(6)),
                    pw_project: PointwiseLayer::new(config.arch.is_i4(), h, c, s.wrapping_add(7)),
                }
            })
            .collect();

        Self {
            config,
            tok_emb: Embedding::new(CHIBI_VOCAB_SIZE, c, s.wrapping_add(1)),
            stress_emb: Embedding::new(CHIBI_STRESS_SIZE, c, s.wrapping_add(2)),
            voice_emb: Embedding::new(CHIBI_VOICES_DEFAULT, c, s.wrapping_add(3)),
            frame_pos: Linear::new(3, c, s.wrapping_add(4)),
            blocks,
            rglrus,
            films,
            out_norm: RmsNorm::new(c, 1e-5),
            head: Linear::new(c, ACOUSTIC_DIM, s.wrapping_add(8)),
            cached_seq_len: 0,
            cached_h0: Vec::new(),
            step_inputs: vec![Vec::new(); l],
            dw_outs: vec![Vec::new(); l],
            rglru_outs: vec![Vec::new(); l],
            mix_outs: vec![Vec::new(); l],
            norm_outs: vec![Vec::new(); l],
            exp_outs: vec![Vec::new(); l],
            act_outs: vec![Vec::new(); l],
            proj_outs: vec![Vec::new(); l],
            cached_trunk_out: Vec::new(),
            cached_out_norm: Vec::new(),
        }
    }

    pub fn zero_grad(&mut self) {
        self.tok_emb.zero_grad();
        self.stress_emb.zero_grad();
        self.voice_emb.zero_grad();
        self.frame_pos.zero_grad();
        for b in &mut self.blocks {
            b.dw_conv.zero_grad();
            b.norm.zero_grad();
            b.pw_expand.zero_grad();
            b.pw_project.zero_grad();
        }
        for r in &mut self.rglrus {
            r.zero_grad();
        }
        for f in &mut self.films {
            f.zero_grad();
        }
        self.out_norm.zero_grad();
        self.head.zero_grad();
    }

    /// Computes exact parameter counts and packed `.kkts` byte sizes.
    #[optimize(size)]
    pub fn size_breakdown(&self) -> ModelSizeBreakdown {
        let of_blocks = |count: fn(&Block) -> usize| self.blocks.iter().map(count).sum::<usize>();
        let quantized_pw_params =
            of_blocks(|b| b.pw_expand.param_count() + b.pw_project.param_count());
        let rglru_params: usize = self.rglrus.iter().map(RgLru::param_count).sum();
        let film_params: usize = self.films.iter().map(|f| f.gamma.len() + f.beta.len()).sum();
        let f16_small_params = self.tok_emb.weight.len()
            + self.stress_emb.weight.len()
            + self.voice_emb.weight.len()
            + self.frame_pos.weight.len()
            + self.frame_pos.bias.len()
            + of_blocks(|b| b.dw_conv.weight.len() + b.dw_conv.bias.len() + b.norm.gamma.len())
            + rglru_params
            + film_params
            + self.out_norm.gamma.len();
        let head_params = self.head.weight.len() + self.head.bias.len();
        let total_params = quantized_pw_params + f16_small_params + head_params;

        let pw_bytes = of_blocks(|b| b.pw_expand.packed_bytes() + b.pw_project.packed_bytes());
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
        self.size_breakdown().total_params
    }

    /// Exports `(packed_bytes, scale)` for each block's 1.58-bit `pw_expand` and `pw_project`.
    #[optimize(size)]
    pub(crate) fn export_pointwise_ternary5(&self) -> Option<Vec<PointwiseTernary5Pair>> {
        self.blocks
            .iter()
            .map(|b| match (&b.pw_expand, &b.pw_project) {
                (PointwiseLayer::Bit158(exp), PointwiseLayer::Bit158(proj)) => {
                    Some((exp.export_ternary5(), proj.export_ternary5()))
                }
                _ => None,
            })
            .collect()
    }

    #[optimize(size)]
    pub fn copy_params_to(&self, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.param_count());
        let mut off = 0;
        let mut push = |src: &[f32]| {
            dst[off..off + src.len()].copy_from_slice(src);
            off += src.len();
        };
        push(&self.tok_emb.weight);
        push(&self.stress_emb.weight);
        push(&self.voice_emb.weight);
        push(&self.frame_pos.weight);
        push(&self.frame_pos.bias);
        for b in &self.blocks {
            push(&b.dw_conv.weight);
            push(&b.dw_conv.bias);
        }
        for r in &self.rglrus {
            let mut tmp = vec![0.0f32; r.param_count()];
            r.copy_params_to(&mut tmp);
            push(&tmp);
        }
        for b in &self.blocks {
            push(&b.norm.gamma);
            push(b.pw_expand.shadow_weight());
            push(b.pw_project.shadow_weight());
        }
        for f in &self.films {
            push(&f.gamma);
            push(&f.beta);
        }
        push(&self.out_norm.gamma);
        push(&self.head.weight);
        push(&self.head.bias);
        debug_assert_eq!(off, dst.len());
    }

    #[optimize(size)]
    pub fn copy_params_from(&mut self, src: &[f32]) {
        assert_eq!(src.len(), self.param_count());
        let mut off = 0;
        let mut pull = |dst: &mut [f32]| {
            dst.copy_from_slice(&src[off..off + dst.len()]);
            off += dst.len();
        };
        pull(&mut self.tok_emb.weight);
        pull(&mut self.stress_emb.weight);
        pull(&mut self.voice_emb.weight);
        pull(&mut self.frame_pos.weight);
        pull(&mut self.frame_pos.bias);
        for b in &mut self.blocks {
            pull(&mut b.dw_conv.weight);
            pull(&mut b.dw_conv.bias);
        }
        for r in &mut self.rglrus {
            let mut tmp = vec![0.0f32; r.param_count()];
            pull(&mut tmp);
            r.copy_params_from(&tmp);
        }
        for b in &mut self.blocks {
            pull(&mut b.norm.gamma);
            pull(b.pw_expand.shadow_weight_mut());
            pull(b.pw_project.shadow_weight_mut());
        }
        for f in &mut self.films {
            pull(&mut f.gamma);
            pull(&mut f.beta);
        }
        pull(&mut self.out_norm.gamma);
        pull(&mut self.head.weight);
        pull(&mut self.head.bias);
        debug_assert_eq!(off, src.len());
    }

    #[optimize(size)]
    pub fn accumulate_grads_into(&self, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.param_count());
        let mut off = 0;
        let mut add = |src: &[f32]| {
            for (d, &s) in dst[off..off + src.len()].iter_mut().zip(src) {
                *d += s;
            }
            off += src.len();
        };
        add(&self.tok_emb.grad_weight);
        add(&self.stress_emb.grad_weight);
        add(&self.voice_emb.grad_weight);
        add(&self.frame_pos.grad_weight);
        add(&self.frame_pos.grad_bias);
        for b in &self.blocks {
            add(&b.dw_conv.grad_weight);
            add(&b.dw_conv.grad_bias);
        }
        for r in &self.rglrus {
            let n = r.param_count();
            let mut tmp = vec![0.0f32; n];
            r.copy_grads_to(&mut tmp);
            add(&tmp);
        }
        for b in &self.blocks {
            add(&b.norm.grad_gamma);
            add(b.pw_expand.grad_weight());
            add(b.pw_project.grad_weight());
        }
        for f in &self.films {
            add(&f.grad_gamma);
            add(&f.grad_beta);
        }
        add(&self.out_norm.grad_gamma);
        add(&self.head.grad_weight);
        add(&self.head.grad_bias);
        debug_assert_eq!(off, dst.len());
    }

    /// Exports quantized pointwise weights (`Ternary5`/`I4`) + `F16` small layers + `F16` head
    /// as a real binary payload (for accurate compressed-size benchmarking via gzip/brotli).
    #[optimize(size)]
    pub fn export_packed_bytes(&self) -> Vec<u8> {
        let sz = self.size_breakdown();
        let mut out = Vec::with_capacity(sz.total_bytes_f16_head);
        for b in &self.blocks {
            b.pw_expand.export_packed_into(&mut out);
            b.pw_project.export_packed_into(&mut out);
        }

        let mut push_f16 = |slice: &[f32]| {
            for &v in slice {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        };
        push_f16(&self.tok_emb.weight);
        push_f16(&self.stress_emb.weight);
        push_f16(&self.voice_emb.weight);
        push_f16(&self.frame_pos.weight);
        push_f16(&self.frame_pos.bias);
        for b in &self.blocks {
            push_f16(&b.dw_conv.weight);
            push_f16(&b.dw_conv.bias);
        }
        for r in &self.rglrus {
            let mut tmp = vec![0.0f32; r.param_count()];
            r.copy_params_to(&mut tmp);
            push_f16(&tmp);
        }
        for b in &self.blocks {
            push_f16(&b.norm.gamma);
        }
        for f in &self.films {
            push_f16(&f.gamma);
            push_f16(&f.beta);
        }
        push_f16(&self.out_norm.gamma);
        push_f16(&self.head.weight);
        push_f16(&self.head.bias);
        debug_assert_eq!(out.len(), sz.total_bytes_f16_head);
        out
    }

    #[inline]
    fn step_is_reversed(&self, step: usize) -> bool {
        self.config.arch == ArchKind::HybridConvBiRgLruBit158 && step % 2 == 1
    }

    #[optimize(speed)]
    pub fn forward(&mut self, sample: &AcousticSample, out_135: &mut [f32]) {
        let t_len = sample.num_frames;
        let c = self.config.channels;
        let h = self.config.hidden_dim;
        let len_c = t_len * c;
        let len_h = t_len * h;
        assert_eq!(out_135.len(), t_len * ACOUSTIC_DIM);

        self.cached_seq_len = t_len;
        self.cached_h0.resize(len_c, 0.0);
        let mut tok_out = vec![0.0f32; len_c];
        let mut stress_out = vec![0.0f32; len_c];
        let mut pos_out = vec![0.0f32; len_c];

        self.tok_emb.forward(&sample.token_ids, &mut tok_out);
        self.stress_emb.forward(&sample.stress_ids, &mut stress_out);
        self.frame_pos.forward(&sample.pos_feats, t_len, &mut pos_out);
        let voice_vec = &self.voice_emb.weight[sample.voice_id * c..(sample.voice_id + 1) * c];

        for t in 0..t_len {
            let base = t * c;
            for ch in 0..c {
                self.cached_h0[base + ch] =
                    tok_out[base + ch] + stress_out[base + ch] + pos_out[base + ch] + voice_vec[ch];
            }
        }

        let mut cur = self.cached_h0.clone();
        let mut film_out = vec![0.0f32; len_c];
        let mut rev_in = Vec::new();
        let mut rev_out = Vec::new();

        for step in 0..self.config.num_loops {
            let block = step % self.blocks.len();
            self.step_inputs[step].clear();
            self.step_inputs[step].extend_from_slice(&cur);

            self.dw_outs[step].resize(len_c, 0.0);
            self.blocks[block].dw_conv.forward(
                &self.step_inputs[step],
                t_len,
                &mut self.dw_outs[step],
            );

            self.mix_outs[step].resize(len_c, 0.0);
            if self.config.arch.has_rglru() {
                self.rglru_outs[step].resize(len_c, 0.0);
                if self.step_is_reversed(step) {
                    reverse_seq(&self.dw_outs[step], t_len, c, &mut rev_in);
                    rev_out.resize(len_c, 0.0);
                    self.rglrus[step].forward(&rev_in, t_len, &mut rev_out);
                    reverse_seq(&rev_out, t_len, c, &mut self.rglru_outs[step]);
                } else {
                    self.rglrus[step].forward(
                        &self.dw_outs[step],
                        t_len,
                        &mut self.rglru_outs[step],
                    );
                }
                for i in 0..len_c {
                    self.mix_outs[step][i] = self.dw_outs[step][i] + self.rglru_outs[step][i];
                }
            } else {
                self.mix_outs[step].copy_from_slice(&self.dw_outs[step]);
            }

            self.norm_outs[step].resize(len_c, 0.0);
            self.blocks[block].norm.forward(&self.mix_outs[step], t_len, &mut self.norm_outs[step]);

            self.exp_outs[step].resize(len_h, 0.0);
            self.blocks[block].pw_expand.forward(
                &self.norm_outs[step],
                t_len,
                &mut self.exp_outs[step],
            );

            self.act_outs[step].resize(len_h, 0.0);
            Silu::forward(&self.exp_outs[step], &mut self.act_outs[step]);

            self.proj_outs[step].resize(len_c, 0.0);
            self.blocks[block].pw_project.forward(
                &self.act_outs[step],
                t_len,
                &mut self.proj_outs[step],
            );

            self.films[step].forward(&self.proj_outs[step], t_len, &mut film_out);
            for i in 0..len_c {
                cur[i] += film_out[i];
            }
        }

        self.cached_trunk_out = cur;
        self.cached_out_norm.resize(len_c, 0.0);
        self.out_norm.forward(&self.cached_trunk_out, t_len, &mut self.cached_out_norm);
        self.head.forward(&self.cached_out_norm, t_len, out_135);
    }

    #[optimize(speed)]
    pub fn backward(&mut self, sample: &AcousticSample, grad_out_135: &[f32]) {
        let t_len = sample.num_frames;
        let c = self.config.channels;
        let h = self.config.hidden_dim;
        let len_c = t_len * c;
        let len_h = t_len * h;
        assert_eq!(self.cached_seq_len, t_len);
        assert_eq!(grad_out_135.len(), t_len * ACOUSTIC_DIM);

        let mut grad_out_norm = vec![0.0f32; len_c];
        self.head.backward(&self.cached_out_norm, grad_out_135, t_len, &mut grad_out_norm);

        let mut grad_h = vec![0.0f32; len_c];
        self.out_norm.backward(&self.cached_trunk_out, &grad_out_norm, t_len, &mut grad_h);

        let mut grad_proj = vec![0.0f32; len_c];
        let mut grad_act = vec![0.0f32; len_h];
        let mut grad_exp = vec![0.0f32; len_h];
        let mut grad_norm = vec![0.0f32; len_c];
        let mut grad_mix = vec![0.0f32; len_c];
        let mut grad_dw = vec![0.0f32; len_c];
        let mut grad_rglru_in = vec![0.0f32; len_c];
        let mut grad_branch = vec![0.0f32; len_c];
        let mut rev_in = Vec::new();
        let mut rev_go = Vec::new();
        let mut rev_gx = Vec::new();

        for step in (0..self.config.num_loops).rev() {
            let block = step % self.blocks.len();
            self.films[step].backward(&self.proj_outs[step], &grad_h, t_len, &mut grad_proj);
            self.blocks[block].pw_project.backward(
                &self.act_outs[step],
                &grad_proj,
                t_len,
                &mut grad_act,
            );
            Silu::backward(&self.exp_outs[step], &grad_act, &mut grad_exp);
            self.blocks[block].pw_expand.backward(
                &self.norm_outs[step],
                &grad_exp,
                t_len,
                &mut grad_norm,
            );
            self.blocks[block].norm.backward(
                &self.mix_outs[step],
                &grad_norm,
                t_len,
                &mut grad_mix,
            );

            if self.config.arch.has_rglru() {
                if self.step_is_reversed(step) {
                    reverse_seq(&self.dw_outs[step], t_len, c, &mut rev_in);
                    reverse_seq(&grad_mix, t_len, c, &mut rev_go);
                    rev_gx.resize(len_c, 0.0);
                    self.rglrus[step].backward(&rev_in, &rev_go, t_len, &mut rev_gx);
                    reverse_seq(&rev_gx, t_len, c, &mut grad_rglru_in);
                } else {
                    self.rglrus[step].backward(
                        &self.dw_outs[step],
                        &grad_mix,
                        t_len,
                        &mut grad_rglru_in,
                    );
                }
                for i in 0..len_c {
                    grad_dw[i] = grad_mix[i] + grad_rglru_in[i];
                }
            } else {
                grad_dw.copy_from_slice(&grad_mix);
            }

            self.blocks[block].dw_conv.backward(
                &self.step_inputs[step],
                &grad_dw,
                t_len,
                &mut grad_branch,
            );
            for i in 0..len_c {
                grad_h[i] += grad_branch[i];
            }
        }

        // Backprop into frontend embeddings and frame_pos
        self.tok_emb.backward(&sample.token_ids, &grad_h);
        self.stress_emb.backward(&sample.stress_ids, &grad_h);
        let mut grad_pos_in = vec![0.0f32; t_len * 3];
        self.frame_pos.backward(&sample.pos_feats, &grad_h, t_len, &mut grad_pos_in);

        let v_grad =
            &mut self.voice_emb.grad_weight[sample.voice_id * c..(sample.voice_id + 1) * c];
        for t in 0..t_len {
            let gh = &grad_h[t * c..(t + 1) * c];
            for ch in 0..c {
                v_grad[ch] += gh[ch];
            }
        }
    }
}

#[inline]
pub(crate) fn reverse_seq(src: &[f32], seq_len: usize, channels: usize, dst: &mut Vec<f32>) {
    dst.resize(seq_len * channels, 0.0);
    for t in 0..seq_len {
        let rev_t = seq_len - 1 - t;
        dst[rev_t * channels..(rev_t + 1) * channels]
            .copy_from_slice(&src[t * channels..(t + 1) * channels]);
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
            mp.rglrus[1].a_param[c] += eps;
            mm.rglrus[1].a_param[c] -= eps;
            let num = (eval_loss(&mut mp) - eval_loss(&mut mm)) / (2.0 * eps);
            let ana = model.rglrus[1].grad_a_param[c];
            assert!(
                (ana - num).abs() < 2e-3,
                "rglru[1].a_param[{c}]: analytic={ana}, numeric={num}"
            );

            let mut mp2 = model.clone();
            let mut mm2 = model.clone();
            mp2.rglrus[0].w_i[c] += eps;
            mm2.rglrus[0].w_i[c] -= eps;
            let num2 = (eval_loss(&mut mp2) - eval_loss(&mut mm2)) / (2.0 * eps);
            let ana2 = model.rglrus[0].grad_w_i[c];
            assert!(
                (ana2 - num2).abs() < 2e-3,
                "rglru[0].w_i[{c}]: analytic={ana2}, numeric={num2}"
            );
        }

        // 2. Depthwise conv weight
        for i in 0..model.blocks[1].dw_conv.weight.len() {
            let mut mp = model.clone();
            let mut mm = model.clone();
            mp.blocks[1].dw_conv.weight[i] += eps;
            mm.blocks[1].dw_conv.weight[i] -= eps;
            let num = (eval_loss(&mut mp) - eval_loss(&mut mm)) / (2.0 * eps);
            let ana = model.blocks[1].dw_conv.grad_weight[i];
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
