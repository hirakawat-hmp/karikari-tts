//! The repeated blocks of the student models: `DWConv (+ RgLru) + RmsNorm + FFN + FiLM`, with a residual.

use karikari_core::quant::{i4_byte_len, ternary5_byte_len};
use karikari_engine::acoustic::step_dilation;

use crate::conv::{DepthwiseConv1d, Film};
use crate::ffn::FeedForward;
use crate::layers::{BitLinear, Int4Linear, RmsNorm};
use crate::rglru::RgLru;
use crate::safetensors::f32_to_f16;
use crate::simd;

/// Packed `(bytes, scale)` for one 1.58-bit `Ternary5` matrix.
pub(crate) type Ternary5Export = (Vec<u8>, f32);

/// Exports `(pw_expand, pw_project)` packed `Ternary5` tensors.
pub(crate) type PointwiseTernary5Pair = (Ternary5Export, Ternary5Export);

#[derive(Debug, Clone)]
pub(crate) enum PointwiseLayer {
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

    pub(crate) fn param_count(&self) -> usize {
        match self {
            Self::I4(l) => l.shadow_weight.len(),
            Self::Bit158(l) => l.shadow_weight.len(),
        }
    }

    pub(crate) fn packed_bytes(&self) -> usize {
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

    fn grad_weight_mut(&mut self) -> &mut [f32] {
        match self {
            Self::I4(l) => &mut l.grad_weight,
            Self::Bit158(l) => &mut l.grad_weight,
        }
    }

    /// The weights of a forward pass, and the scale of 1.58-bit ones.
    fn quantized(&mut self) -> (&[f32], f32) {
        match self {
            Self::I4(l) => (l.quantized(), 1.0),
            Self::Bit158(l) => l.quantized(),
        }
    }

    pub(crate) fn export_packed_into(&self, dst: &mut Vec<u8>) {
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
    pub(crate) pw_expand: PointwiseLayer,
    pub(crate) pw_project: PointwiseLayer,
    ffn: FeedForward,
}

/// The shape of a [`Trunk`].
#[derive(Debug, Clone, Copy)]
pub struct TrunkConfig {
    pub channels: usize,
    pub hidden_dim: usize,
    pub kernel_size: usize,
    pub num_loops: usize,
    /// Sets of block weights. Step `i` uses set `i % num_blocks`.
    pub num_blocks: usize,
    /// The convolutions of successive rounds through the blocks are spaced 1, 2, 4, ... frames, and
    /// start over after this many rounds. 1 keeps every convolution dense.
    pub dilation_cycle: usize,
    /// 4-bit FFN weights instead of 1.58-bit ones.
    pub i4: bool,
    pub rglru: bool,
    /// Runs the `RgLru` of every second step from the last frame to the first.
    pub bidirectional: bool,
    pub seed: u64,
}

impl TrunkConfig {
    fn is_reversed(&self, step: usize) -> bool {
        self.bidirectional && step % 2 == 1
    }
}

/// `num_loops` steps through `num_blocks` sets of weights, followed by a norm.
#[derive(Debug, Clone)]
pub struct Trunk {
    pub config: TrunkConfig,
    pub blocks: Vec<Block>,
    pub rglrus: Vec<RgLru>,
    pub films: Vec<Film>,
    pub out_norm: RmsNorm,
    // Forward caches for exact reverse-mode differentiation.
    steps: Vec<StepCache>,
    cached_out: Vec<f32>,
    /// Whether the FFNs have the current weights.
    prepared: bool,
    scratch: Scratch,
}

/// Buffers that a pass works in, kept for the next one.
#[derive(Debug, Clone, Default)]
struct Scratch {
    film: Vec<f32>,
    projected: Vec<f32>,
    norm: Vec<f32>,
    mix: Vec<f32>,
    dw: Vec<f32>,
    input: Vec<f32>,
    reversed: [Vec<f32>; 3],
}

#[derive(Debug, Clone, Default)]
struct StepCache {
    input: Vec<f32>,
    dw: Vec<f32>,
    mix: Vec<f32>,
    norm: Vec<f32>,
    projected: Vec<f32>,
}

impl Trunk {
    #[optimize(size)]
    pub fn new(config: TrunkConfig) -> Self {
        let TrunkConfig { channels: c, hidden_dim: h, num_loops: l, num_blocks, seed, .. } = config;
        assert!((1..=l).contains(&num_blocks), "num_blocks must be in 1..=num_loops");
        assert!(config.dilation_cycle >= 1, "dilation_cycle must be at least 1");
        let blocks = (0..num_blocks as u64)
            .map(|b| {
                let s = seed.wrapping_add(b * 1000);
                Block {
                    dw_conv: DepthwiseConv1d::new(c, config.kernel_size, s.wrapping_add(5)),
                    norm: RmsNorm::new(c, 1e-5),
                    pw_expand: PointwiseLayer::new(config.i4, c, h, s.wrapping_add(6)),
                    pw_project: PointwiseLayer::new(config.i4, h, c, s.wrapping_add(7)),
                    ffn: FeedForward::new(c, h, !config.i4),
                }
            })
            .collect();
        let recurrent = if config.rglru { l as u64 } else { 0 };
        Self {
            config,
            blocks,
            rglrus: (0..recurrent).map(|i| RgLru::new(c, seed.wrapping_add(100 + i))).collect(),
            films: (0..l).map(|_| Film::new(c)).collect(),
            out_norm: RmsNorm::new(c, 1e-5),
            steps: vec![StepCache::default(); l],
            cached_out: Vec::new(),
            prepared: false,
            scratch: Scratch::default(),
        }
    }

    pub fn zero_grad(&mut self) {
        for b in &mut self.blocks {
            b.dw_conv.zero_grad();
            b.norm.zero_grad();
            b.pw_expand.zero_grad();
            b.pw_project.zero_grad();
        }
        self.rglrus.iter_mut().for_each(RgLru::zero_grad);
        self.films.iter_mut().for_each(Film::zero_grad);
        self.out_norm.zero_grad();
    }

    /// Every weight. [`Self::weights_mut`] and [`Self::grads`] have the same order.
    #[optimize(size)]
    pub fn weights(&self) -> Vec<&[f32]> {
        let mut out: Vec<&[f32]> = Vec::new();
        for b in &self.blocks {
            out.extend([&b.dw_conv.weight[..], &b.dw_conv.bias, &b.norm.gamma]);
            out.extend([b.pw_expand.shadow_weight(), b.pw_project.shadow_weight()]);
        }
        for r in &self.rglrus {
            out.extend([&r.w_r[..], &r.b_r, &r.w_i, &r.b_i, &r.a_param]);
        }
        for f in &self.films {
            out.extend([&f.gamma[..], &f.beta]);
        }
        out.push(&self.out_norm.gamma);
        out
    }

    #[optimize(size)]
    pub fn weights_mut(&mut self) -> Vec<&mut [f32]> {
        self.prepared = false;
        let mut out: Vec<&mut [f32]> = Vec::new();
        for b in &mut self.blocks {
            out.extend([&mut b.dw_conv.weight[..], &mut b.dw_conv.bias, &mut b.norm.gamma]);
            out.extend([b.pw_expand.shadow_weight_mut(), b.pw_project.shadow_weight_mut()]);
        }
        for r in &mut self.rglrus {
            out.extend([&mut r.w_r[..], &mut r.b_r, &mut r.w_i, &mut r.b_i, &mut r.a_param]);
        }
        for f in &mut self.films {
            out.extend([&mut f.gamma[..], &mut f.beta]);
        }
        out.push(&mut self.out_norm.gamma);
        out
    }

    #[optimize(size)]
    pub fn grads(&self) -> Vec<&[f32]> {
        let mut out: Vec<&[f32]> = Vec::new();
        for b in &self.blocks {
            out.extend([&b.dw_conv.grad_weight[..], &b.dw_conv.grad_bias, &b.norm.grad_gamma]);
            out.extend([b.pw_expand.grad_weight(), b.pw_project.grad_weight()]);
        }
        for r in &self.rglrus {
            out.extend([&r.grad_w_r[..], &r.grad_b_r, &r.grad_w_i, &r.grad_b_i, &r.grad_a_param]);
        }
        for f in &self.films {
            out.extend([&f.grad_gamma[..], &f.grad_beta]);
        }
        out.push(&self.out_norm.grad_gamma);
        out
    }

    pub fn param_count(&self) -> usize {
        self.weights().iter().map(|w| w.len()).sum()
    }

    /// The full-precision copies of the quantized FFN weights.
    pub fn pointwise_weights(&self) -> impl Iterator<Item = &[f32]> {
        self.blocks.iter().flat_map(|b| [b.pw_expand.shadow_weight(), b.pw_project.shadow_weight()])
    }

    /// The number of quantized FFN weights, and the bytes that they take when packed.
    pub fn pointwise_size(&self) -> (usize, usize) {
        self.blocks
            .iter()
            .flat_map(|b| [&b.pw_expand, &b.pw_project])
            .fold((0, 0), |(n, b), l| (n + l.param_count(), b + l.packed_bytes()))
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

    /// Runs the steps over `cur` (`[T, C]`) and leaves the normalized result in `out`.
    #[optimize(speed)]
    pub fn forward(&mut self, mut cur: Vec<f32>, t_len: usize, out: &mut Vec<f32>) {
        let TrunkConfig { channels: c, num_blocks, dilation_cycle, .. } = self.config;
        let len_c = t_len * c;
        assert_eq!(cur.len(), len_c);
        let Scratch { film: film_out, reversed: [rev_in, rev_out, _], .. } = &mut self.scratch;
        film_out.resize(len_c, 0.0);
        if !self.prepared {
            for b in &mut self.blocks {
                b.ffn.set_weights(b.pw_expand.quantized(), b.pw_project.quantized());
            }
            self.prepared = true;
        }

        for step in 0..self.config.num_loops {
            let reversed = self.config.is_reversed(step);
            let dilation = step_dilation(step, num_blocks, dilation_cycle);
            let block = &mut self.blocks[step % num_blocks];
            let s = &mut self.steps[step];
            s.input.clear();
            s.input.extend_from_slice(&cur);

            s.dw.resize(len_c, 0.0);
            block.dw_conv.forward_dilated(&s.input, t_len, dilation, &mut s.dw);

            s.mix.resize(len_c, 0.0);
            if let Some(rglru) = self.rglrus.get_mut(step) {
                if reversed {
                    reverse_seq(&s.dw, t_len, c, rev_in);
                    rev_out.resize(len_c, 0.0);
                    rglru.forward(rev_in, t_len, rev_out);
                    reverse_seq(rev_out, t_len, c, &mut s.mix);
                } else {
                    rglru.forward(&s.dw, t_len, &mut s.mix);
                }
                simd::add(&mut s.mix, &s.dw);
            } else {
                s.mix.copy_from_slice(&s.dw);
            }

            s.norm.resize(len_c, 0.0);
            block.norm.forward(&s.mix, t_len, &mut s.norm);
            s.projected.resize(len_c, 0.0);
            block.ffn.forward(&s.norm, &mut s.projected);

            self.films[step].forward(&s.projected, t_len, film_out);
            simd::add(&mut cur, film_out);
        }

        self.cached_out = cur;
        out.resize(len_c, 0.0);
        self.out_norm.forward(&self.cached_out, t_len, out);
    }

    /// Adds to the gradients of the weights, and returns the gradient of the input of [`Self::forward`].
    #[optimize(speed)]
    pub fn backward(&mut self, grad_out: &[f32], t_len: usize) -> Vec<f32> {
        let TrunkConfig { channels: c, num_blocks, dilation_cycle, .. } = self.config;
        let len_c = t_len * c;
        assert_eq!(self.cached_out.len(), len_c, "backward needs the matching forward");

        let mut grad_h = vec![0.0f32; len_c];
        self.out_norm.backward(&self.cached_out, grad_out, t_len, &mut grad_h);

        let Scratch {
            projected: grad_proj,
            norm: grad_norm,
            mix: grad_mix,
            dw: grad_dw,
            input: grad_in,
            reversed: [rev_in, rev_go, rev_gx],
            ..
        } = &mut self.scratch;
        for buffer in [&mut *grad_proj, grad_norm, grad_mix, grad_dw, grad_in] {
            buffer.resize(len_c, 0.0);
        }

        for step in (0..self.config.num_loops).rev() {
            let reversed = self.config.is_reversed(step);
            let dilation = step_dilation(step, num_blocks, dilation_cycle);
            let block = &mut self.blocks[step % num_blocks];
            let s = &self.steps[step];
            self.films[step].backward(&s.projected, &grad_h, t_len, grad_proj);
            block.ffn.backward(&s.norm, grad_proj, grad_norm);
            block.norm.backward(&s.mix, grad_norm, t_len, grad_mix);

            if let Some(rglru) = self.rglrus.get_mut(step) {
                if reversed {
                    reverse_seq(&s.dw, t_len, c, rev_in);
                    reverse_seq(grad_mix, t_len, c, rev_go);
                    rev_gx.resize(len_c, 0.0);
                    rglru.backward(rev_in, rev_go, t_len, rev_gx);
                    reverse_seq(rev_gx, t_len, c, grad_dw);
                } else {
                    rglru.backward(&s.dw, grad_mix, t_len, grad_dw);
                }
                simd::add(grad_dw, grad_mix);
            } else {
                grad_dw.copy_from_slice(grad_mix);
            }

            block.dw_conv.backward_dilated(&s.input, grad_dw, t_len, dilation, grad_in);
            simd::add(&mut grad_h, grad_in);
        }
        for b in &mut self.blocks {
            b.ffn.add_grads(b.pw_expand.grad_weight_mut(), b.pw_project.grad_weight_mut());
        }
        grad_h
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
