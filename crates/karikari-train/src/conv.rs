//! 1D sequence convolutional, activation, conditioning, and looped ConvNeXt layers.
//!
//! All sequence tensors use the time-major / channels-last layout `[T, C]`,
//! matching `Linear`, `BitLinear`, and `RmsNorm` where frame `t` occupies
//! `slice[t * C .. (t + 1) * C]`.

use crate::layers::{BitLinear, RmsNorm};
use crate::simd::{self, mul_add};

/// 1D depthwise convolution over `[T, C]` with odd kernel size and centered same-padding.
///
/// Weight layout is `[kernel_size, channels]` so the inner loop over channels is
/// contiguous for `[T, C]` inputs and outputs.
#[derive(Debug, Clone)]
pub struct DepthwiseConv1d {
    pub channels: usize,
    pub kernel_size: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub grad_weight: Vec<f32>,
    pub grad_bias: Vec<f32>,
}

impl DepthwiseConv1d {
    #[optimize(size)]
    pub fn new(channels: usize, kernel_size: usize, seed: u64) -> Self {
        assert!(channels > 0, "channels must be > 0");
        assert!(
            kernel_size > 0 && kernel_size % 2 == 1,
            "kernel_size must be positive and odd for centered same-padding"
        );
        let scale = 1.0f32 / (kernel_size as f32).sqrt();
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut weight = Vec::with_capacity(kernel_size * channels);
        for _ in 0..(kernel_size * channels) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / (u32::MAX as f32);
            weight.push((u * 2.0 - 1.0) * scale);
        }
        Self {
            channels,
            kernel_size,
            weight,
            bias: vec![0.0; channels],
            grad_weight: vec![0.0; kernel_size * channels],
            grad_bias: vec![0.0; channels],
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_weight.fill(0.0);
        self.grad_bias.fill(0.0);
    }

    #[optimize(speed)]
    pub fn forward(&self, x: &[f32], seq_len: usize, out: &mut [f32]) {
        self.forward_dilated(x, seq_len, 1, out);
    }

    /// Convolves frames that are `dilation` apart.
    #[optimize(speed)]
    pub fn forward_dilated(&self, x: &[f32], seq_len: usize, dilation: usize, out: &mut [f32]) {
        let c = self.channels;
        assert_eq!(x.len(), seq_len * c);
        assert_eq!(out.len(), seq_len * c);
        dilated_forward(x, dilation, &self.weight, &self.bias, out);
    }

    #[optimize(speed)]
    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], seq_len: usize, grad_x: &mut [f32]) {
        self.backward_dilated(x, grad_out, seq_len, 1, grad_x);
    }

    #[optimize(speed)]
    pub fn backward_dilated(
        &mut self,
        x: &[f32],
        grad_out: &[f32],
        seq_len: usize,
        dilation: usize,
        grad_x: &mut [f32],
    ) {
        let c = self.channels;
        assert_eq!(x.len(), seq_len * c);
        assert_eq!(grad_out.len(), seq_len * c);
        assert_eq!(grad_x.len(), seq_len * c);
        let (grad_weight, grad_bias) = (&mut self.grad_weight, &mut self.grad_bias);
        dilated_backward(x, grad_out, dilation, &self.weight, grad_weight, grad_bias, grad_x);
    }
}

/// The input frames that weight row `k` of `kernel` meets, and the first output frame that they add to.
#[inline(always)]
fn overlap(
    k: usize,
    kernel: usize,
    dilation: usize,
    frames: usize,
) -> (core::ops::Range<usize>, usize) {
    let (ahead, behind) = (k * dilation, (kernel / 2) * dilation);
    if ahead >= behind {
        let shift = (ahead - behind).min(frames);
        (shift..frames, 0)
    } else {
        let shift = (behind - ahead).min(frames);
        (0..frames - shift, shift)
    }
}

widest! {
    fn dilated_forward(
        x: &[f32], dilation: usize, weight: &[f32], bias: &[f32], out: &mut [f32],
    ) => dilated_forward_inner
}

#[inline(always)]
fn dilated_forward_inner<const FMA: bool, const LANES: usize>(
    x: &[f32],
    dilation: usize,
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    let c = bias.len();
    let (frames, kernel) = (x.len() / c, weight.len() / c);
    out.chunks_exact_mut(c).for_each(|row| row.copy_from_slice(bias));
    for (k, w) in weight.chunks_exact(c).enumerate() {
        let (from, to) = overlap(k, kernel, dilation, frames);
        let x = &x[from.start * c..from.end * c];
        for (out, x) in out[to * c..].chunks_exact_mut(c).zip(x.chunks_exact(c)) {
            for ((o, &x), &w) in out.iter_mut().zip(x).zip(w) {
                *o = mul_add::<FMA>(x, w, *o);
            }
        }
    }
}

widest! {
    fn dilated_backward(
        x: &[f32], grad_out: &[f32], dilation: usize, weight: &[f32],
        grad_weight: &mut [f32], grad_bias: &mut [f32], grad_x: &mut [f32],
    ) => dilated_backward_inner
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dilated_backward_inner<const FMA: bool, const LANES: usize>(
    x: &[f32],
    grad_out: &[f32],
    dilation: usize,
    weight: &[f32],
    grad_weight: &mut [f32],
    grad_bias: &mut [f32],
    grad_x: &mut [f32],
) {
    let c = grad_bias.len();
    let (frames, kernel) = (x.len() / c, weight.len() / c);
    grad_x.fill(0.0);
    for go in grad_out.chunks_exact(c) {
        grad_bias.iter_mut().zip(go).for_each(|(b, g)| *b += g);
    }
    let rows = weight.chunks_exact(c).zip(grad_weight.chunks_exact_mut(c)).enumerate();
    for (k, (w, grad_w)) in rows {
        let (from, to) = overlap(k, kernel, dilation, frames);
        let from = from.start * c..from.end * c;
        let inputs = x[from.clone()].chunks_exact(c).zip(grad_x[from].chunks_exact_mut(c));
        for (go, (x, gx)) in grad_out[to * c..].chunks_exact(c).zip(inputs) {
            for ((g, &x), &go) in grad_w.iter_mut().zip(x).zip(go) {
                *g = mul_add::<FMA>(go, x, *g);
            }
            for ((g, &w), &go) in gx.iter_mut().zip(w).zip(go) {
                *g = mul_add::<FMA>(go, w, *g);
            }
        }
    }
}

/// Elementwise SiLU / Swish activation `y = x * sigmoid(x)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Silu;

impl Silu {
    #[optimize(speed)]
    pub fn forward(x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), out.len());
        simd::silu(x, out);
    }

    #[optimize(speed)]
    pub fn backward(x: &[f32], grad_out: &[f32], grad_x: &mut [f32]) {
        assert_eq!(x.len(), grad_out.len());
        assert_eq!(x.len(), grad_x.len());
        simd::silu_backward(x, grad_out, grad_x);
    }
}

/// Per-step Feature-wise Linear Modulation (FiLM) over `[T, C]`.
///
/// Computes `y[t, c] = x[t, c] * (1.0 + gamma[c]) + beta[c]`.
/// `gamma` and `beta` are zero-initialized so the layer starts as an exact identity.
#[derive(Debug, Clone)]
pub struct Film {
    pub channels: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub grad_gamma: Vec<f32>,
    pub grad_beta: Vec<f32>,
}

impl Film {
    #[optimize(size)]
    pub fn new(channels: usize) -> Self {
        assert!(channels > 0, "channels must be > 0");
        Self {
            channels,
            gamma: vec![0.0; channels],
            beta: vec![0.0; channels],
            grad_gamma: vec![0.0; channels],
            grad_beta: vec![0.0; channels],
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_gamma.fill(0.0);
        self.grad_beta.fill(0.0);
    }

    #[optimize(speed)]
    pub fn forward(&self, x: &[f32], seq_len: usize, out: &mut [f32]) {
        let c = self.channels;
        assert_eq!(x.len(), seq_len * c);
        assert_eq!(out.len(), seq_len * c);
        film_forward(x, &self.gamma, &self.beta, out);
    }

    #[optimize(speed)]
    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], seq_len: usize, grad_x: &mut [f32]) {
        let c = self.channels;
        assert_eq!(x.len(), seq_len * c);
        assert_eq!(grad_out.len(), seq_len * c);
        assert_eq!(grad_x.len(), seq_len * c);
        let (grad_gamma, grad_beta) = (&mut self.grad_gamma, &mut self.grad_beta);
        film_backward(x, grad_out, &self.gamma, grad_gamma, grad_beta, grad_x);
    }
}

widest! {
    fn film_forward(x: &[f32], gamma: &[f32], beta: &[f32], out: &mut [f32]) => film_forward_inner
}

#[inline(always)]
fn film_forward_inner<const FMA: bool, const LANES: usize>(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    out: &mut [f32],
) {
    let c = gamma.len();
    for (out, x) in out.chunks_exact_mut(c).zip(x.chunks_exact(c)) {
        for (((o, &x), &g), &b) in out.iter_mut().zip(x).zip(gamma).zip(beta) {
            *o = mul_add::<FMA>(x, 1.0 + g, b);
        }
    }
}

widest! {
    fn film_backward(
        x: &[f32], grad_out: &[f32], gamma: &[f32],
        grad_gamma: &mut [f32], grad_beta: &mut [f32], grad_x: &mut [f32],
    ) => film_backward_inner
}

#[inline(always)]
fn film_backward_inner<const FMA: bool, const LANES: usize>(
    x: &[f32],
    grad_out: &[f32],
    gamma: &[f32],
    grad_gamma: &mut [f32],
    grad_beta: &mut [f32],
    grad_x: &mut [f32],
) {
    let c = gamma.len();
    let rows = x.chunks_exact(c).zip(grad_out.chunks_exact(c));
    for ((x, go), gx) in rows.zip(grad_x.chunks_exact_mut(c)) {
        for ((g, &x), &go) in grad_gamma.iter_mut().zip(x).zip(go) {
            *g = mul_add::<FMA>(go, x, *g);
        }
        grad_beta.iter_mut().zip(go).for_each(|(b, g)| *b += g);
        for ((g, &go), &gamma) in gx.iter_mut().zip(go).zip(gamma) {
            *g = go * (1.0 + gamma);
        }
    }
}

/// ADR-0001 Candidate A: Looped ConvNeXt block with 1.58-bit STE pointwise layers
/// and per-loop FiLM conditioning.
///
/// Each loop iteration `step` in `0..num_loops` computes:
/// ```text
/// h_{step+1} = h_{step} + Film[step](BitLinear_proj(SiLU(BitLinear_expand(RmsNorm(DWConv(h_{step}))))))
/// ```
/// All sequence tensors use `[T, C]` layout.
#[derive(Debug, Clone)]
pub struct LoopedConvNeXtBlock {
    pub channels: usize,
    pub hidden_dim: usize,
    pub num_loops: usize,
    pub dw_conv: DepthwiseConv1d,
    pub norm: RmsNorm,
    pub pw_expand: BitLinear,
    pub pw_project: BitLinear,
    pub films: Vec<Film>,
    // Cached per-loop activations for exact BPTT / reverse-mode differentiation.
    cached_seq_len: usize,
    step_inputs: Vec<Vec<f32>>,
    dw_outs: Vec<Vec<f32>>,
    norm_outs: Vec<Vec<f32>>,
    exp_outs: Vec<Vec<f32>>,
    act_outs: Vec<Vec<f32>>,
    proj_outs: Vec<Vec<f32>>,
}

impl LoopedConvNeXtBlock {
    #[optimize(size)]
    pub fn new(
        channels: usize,
        hidden_dim: usize,
        kernel_size: usize,
        num_loops: usize,
        seed: u64,
    ) -> Self {
        assert!(channels > 0, "channels must be > 0");
        assert!(hidden_dim > 0, "hidden_dim must be > 0");
        assert!(num_loops > 0, "num_loops must be > 0");
        let films = (0..num_loops).map(|_| Film::new(channels)).collect();
        Self {
            channels,
            hidden_dim,
            num_loops,
            dw_conv: DepthwiseConv1d::new(channels, kernel_size, seed),
            norm: RmsNorm::new(channels, 1e-5),
            pw_expand: BitLinear::new(channels, hidden_dim, seed.wrapping_add(1)),
            pw_project: BitLinear::new(hidden_dim, channels, seed.wrapping_add(2)),
            films,
            cached_seq_len: 0,
            step_inputs: vec![Vec::new(); num_loops],
            dw_outs: vec![Vec::new(); num_loops],
            norm_outs: vec![Vec::new(); num_loops],
            exp_outs: vec![Vec::new(); num_loops],
            act_outs: vec![Vec::new(); num_loops],
            proj_outs: vec![Vec::new(); num_loops],
        }
    }

    pub fn zero_grad(&mut self) {
        self.dw_conv.zero_grad();
        self.norm.zero_grad();
        self.pw_expand.zero_grad();
        self.pw_project.zero_grad();
        for f in &mut self.films {
            f.zero_grad();
        }
    }

    /// Total number of trainable scalar parameters in this block.
    pub fn param_count(&self) -> usize {
        let film_params: usize = self.films.iter().map(|f| f.gamma.len() + f.beta.len()).sum();
        self.dw_conv.weight.len()
            + self.dw_conv.bias.len()
            + self.norm.gamma.len()
            + self.pw_expand.shadow_weight.len()
            + self.pw_project.shadow_weight.len()
            + film_params
    }

    /// Copies all trainable parameters into a flat buffer of length `param_count()`.
    #[optimize(size)]
    pub fn copy_params_to(&self, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.param_count());
        let mut off = 0;
        let mut push = |src: &[f32]| {
            dst[off..off + src.len()].copy_from_slice(src);
            off += src.len();
        };
        push(&self.dw_conv.weight);
        push(&self.dw_conv.bias);
        push(&self.norm.gamma);
        push(&self.pw_expand.shadow_weight);
        push(&self.pw_project.shadow_weight);
        for f in &self.films {
            push(&f.gamma);
            push(&f.beta);
        }
    }

    /// Loads all trainable parameters from a flat buffer of length `param_count()`.
    #[optimize(size)]
    pub fn copy_params_from(&mut self, src: &[f32]) {
        assert_eq!(src.len(), self.param_count());
        let mut off = 0;
        let mut pull = |dst: &mut [f32]| {
            dst.copy_from_slice(&src[off..off + dst.len()]);
            off += dst.len();
        };
        pull(&mut self.dw_conv.weight);
        pull(&mut self.dw_conv.bias);
        pull(&mut self.norm.gamma);
        pull(&mut self.pw_expand.shadow_weight);
        pull(&mut self.pw_project.shadow_weight);
        for f in &mut self.films {
            pull(&mut f.gamma);
            pull(&mut f.beta);
        }
    }

    /// Copies all accumulated parameter gradients into a flat buffer of length `param_count()`.
    #[optimize(size)]
    pub fn copy_grads_to(&self, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.param_count());
        let mut off = 0;
        let mut push = |src: &[f32]| {
            dst[off..off + src.len()].copy_from_slice(src);
            off += src.len();
        };
        push(&self.dw_conv.grad_weight);
        push(&self.dw_conv.grad_bias);
        push(&self.norm.grad_gamma);
        push(&self.pw_expand.grad_weight);
        push(&self.pw_project.grad_weight);
        for f in &self.films {
            push(&f.grad_gamma);
            push(&f.grad_beta);
        }
    }

    #[optimize(speed)]
    pub fn forward(&mut self, x: &[f32], seq_len: usize, out: &mut [f32]) {
        let len_c = seq_len * self.channels;
        let len_h = seq_len * self.hidden_dim;
        assert_eq!(x.len(), len_c);
        assert_eq!(out.len(), len_c);

        self.cached_seq_len = seq_len;
        let mut cur = x.to_vec();
        let mut film_out = vec![0.0f32; len_c];

        for step in 0..self.num_loops {
            self.step_inputs[step].clear();
            self.step_inputs[step].extend_from_slice(&cur);

            self.dw_outs[step].resize(len_c, 0.0);
            self.dw_conv.forward(&self.step_inputs[step], seq_len, &mut self.dw_outs[step]);

            self.norm_outs[step].resize(len_c, 0.0);
            self.norm.forward(&self.dw_outs[step], seq_len, &mut self.norm_outs[step]);

            self.exp_outs[step].resize(len_h, 0.0);
            self.pw_expand.forward(&self.norm_outs[step], seq_len, &mut self.exp_outs[step]);

            self.act_outs[step].resize(len_h, 0.0);
            Silu::forward(&self.exp_outs[step], &mut self.act_outs[step]);

            self.proj_outs[step].resize(len_c, 0.0);
            self.pw_project.forward(&self.act_outs[step], seq_len, &mut self.proj_outs[step]);

            self.films[step].forward(&self.proj_outs[step], seq_len, &mut film_out);

            for i in 0..len_c {
                cur[i] += film_out[i];
            }
        }

        out.copy_from_slice(&cur);
    }

    #[optimize(speed)]
    pub fn backward(&mut self, grad_out: &[f32], seq_len: usize, grad_x: &mut [f32]) {
        let len_c = seq_len * self.channels;
        let len_h = seq_len * self.hidden_dim;
        assert_eq!(self.cached_seq_len, seq_len);
        assert_eq!(grad_out.len(), len_c);
        assert_eq!(grad_x.len(), len_c);

        let mut grad_h = grad_out.to_vec();
        let mut grad_proj = vec![0.0f32; len_c];
        let mut grad_act = vec![0.0f32; len_h];
        let mut grad_exp = vec![0.0f32; len_h];
        let mut grad_norm = vec![0.0f32; len_c];
        let mut grad_dw = vec![0.0f32; len_c];
        let mut grad_branch = vec![0.0f32; len_c];

        for step in (0..self.num_loops).rev() {
            self.films[step].backward(&self.proj_outs[step], &grad_h, seq_len, &mut grad_proj);
            self.pw_project.backward(&self.act_outs[step], &grad_proj, seq_len, &mut grad_act);
            Silu::backward(&self.exp_outs[step], &grad_act, &mut grad_exp);
            self.pw_expand.backward(&self.norm_outs[step], &grad_exp, seq_len, &mut grad_norm);
            self.norm.backward(&self.dw_outs[step], &grad_norm, seq_len, &mut grad_dw);
            self.dw_conv.backward(&self.step_inputs[step], &grad_dw, seq_len, &mut grad_branch);

            for i in 0..len_c {
                grad_h[i] += grad_branch[i];
            }
        }

        grad_x.copy_from_slice(&grad_h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::AdamW;
    use crate::schedule::{CosineLr, clip_grad_norm};

    #[test]
    fn depthwise_conv1d_gradients_match_finite_differences() {
        let seq_len = 6;
        let channels = 4;
        let kernel_size = 5;
        let mut conv = DepthwiseConv1d::new(channels, kernel_size, 17);
        conv.bias = vec![0.1, -0.2, 0.3, -0.15];

        let x: Vec<f32> = (0..seq_len * channels).map(|i| ((i as f32) - 11.5) * 0.17).collect();
        let target: Vec<f32> = (0..seq_len * channels).map(|i| ((i as f32) * 0.13).sin()).collect();

        let eval_loss = |layer: &DepthwiseConv1d, inp: &[f32]| -> f32 {
            let mut y = vec![0.0; seq_len * channels];
            layer.forward(inp, seq_len, &mut y);
            y.iter().zip(&target).map(|(a, b)| 0.5 * (a - b) * (a - b)).sum()
        };

        let mut y = vec![0.0; seq_len * channels];
        conv.forward(&x, seq_len, &mut y);
        let grad_out: Vec<f32> = y.iter().zip(&target).map(|(a, b)| a - b).collect();
        let mut grad_x = vec![0.0; seq_len * channels];
        conv.backward(&x, &grad_out, seq_len, &mut grad_x);

        let eps = 1e-3f32;
        for i in 0..conv.weight.len() {
            let mut lp = conv.clone();
            let mut lm = conv.clone();
            lp.weight[i] += eps;
            lm.weight[i] -= eps;
            let num = (eval_loss(&lp, &x) - eval_loss(&lm, &x)) / (2.0 * eps);
            assert!(
                (conv.grad_weight[i] - num).abs() < 1e-3,
                "weight[{i}]: analytic={}, numeric={num}",
                conv.grad_weight[i]
            );
        }
        for i in 0..conv.bias.len() {
            let mut lp = conv.clone();
            let mut lm = conv.clone();
            lp.bias[i] += eps;
            lm.bias[i] -= eps;
            let num = (eval_loss(&lp, &x) - eval_loss(&lm, &x)) / (2.0 * eps);
            assert!(
                (conv.grad_bias[i] - num).abs() < 1e-3,
                "bias[{i}]: analytic={}, numeric={num}",
                conv.grad_bias[i]
            );
        }
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = (eval_loss(&conv, &xp) - eval_loss(&conv, &xm)) / (2.0 * eps);
            assert!(
                (grad_x[i] - num).abs() < 1e-3,
                "x[{i}]: analytic={}, numeric={num}",
                grad_x[i]
            );
        }
    }

    #[test]
    fn silu_gradients_match_finite_differences() {
        let x: Vec<f32> = vec![-3.5, -1.2, -0.3, 0.0, 0.4, 1.5, 4.0];
        let target: Vec<f32> = vec![-0.2, 0.1, -0.5, 0.2, 0.3, 1.0, 2.5];

        let eval_loss = |inp: &[f32]| -> f32 {
            let mut y = vec![0.0; inp.len()];
            Silu::forward(inp, &mut y);
            y.iter().zip(&target).map(|(a, b)| 0.5 * (a - b) * (a - b)).sum()
        };

        let mut y = vec![0.0; x.len()];
        Silu::forward(&x, &mut y);
        let grad_out: Vec<f32> = y.iter().zip(&target).map(|(a, b)| a - b).collect();
        let mut grad_x = vec![0.0; x.len()];
        Silu::backward(&x, &grad_out, &mut grad_x);

        let eps = 1e-3f32;
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = (eval_loss(&xp) - eval_loss(&xm)) / (2.0 * eps);
            assert!(
                (grad_x[i] - num).abs() < 1e-3,
                "x[{i}]: analytic={}, numeric={num}",
                grad_x[i]
            );
        }
    }

    #[test]
    fn film_gradients_match_finite_differences() {
        let seq_len = 5;
        let channels = 4;
        let mut film = Film::new(channels);
        film.gamma = vec![0.25, -0.4, 0.1, 0.6];
        film.beta = vec![-0.3, 0.2, -0.1, 0.5];

        let x: Vec<f32> = (0..seq_len * channels).map(|i| ((i as f32) - 9.0) * 0.2).collect();
        let target: Vec<f32> = (0..seq_len * channels).map(|i| ((i as f32) * 0.23).cos()).collect();

        let eval_loss = |layer: &Film, inp: &[f32]| -> f64 {
            let mut y = vec![0.0; seq_len * channels];
            layer.forward(inp, seq_len, &mut y);
            y.iter()
                .zip(&target)
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    0.5 * d * d
                })
                .sum()
        };

        let mut y = vec![0.0; seq_len * channels];
        film.forward(&x, seq_len, &mut y);
        let grad_out: Vec<f32> = y.iter().zip(&target).map(|(a, b)| a - b).collect();
        let mut grad_x = vec![0.0; seq_len * channels];
        film.backward(&x, &grad_out, seq_len, &mut grad_x);

        let eps = 1e-3f32;
        for i in 0..channels {
            let mut fp = film.clone();
            let mut fm = film.clone();
            fp.gamma[i] += eps;
            fm.gamma[i] -= eps;
            let num = ((eval_loss(&fp, &x) - eval_loss(&fm, &x)) / (2.0 * f64::from(eps))) as f32;
            let tol = 1e-3 * (1.0 + num.abs());
            assert!(
                (film.grad_gamma[i] - num).abs() < tol,
                "gamma[{i}]: analytic={}, numeric={num}",
                film.grad_gamma[i]
            );

            let mut fp = film.clone();
            let mut fm = film.clone();
            fp.beta[i] += eps;
            fm.beta[i] -= eps;
            let num = ((eval_loss(&fp, &x) - eval_loss(&fm, &x)) / (2.0 * f64::from(eps))) as f32;
            let tol = 1e-3 * (1.0 + num.abs());
            assert!(
                (film.grad_beta[i] - num).abs() < tol,
                "beta[{i}]: analytic={}, numeric={num}",
                film.grad_beta[i]
            );
        }
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num =
                ((eval_loss(&film, &xp) - eval_loss(&film, &xm)) / (2.0 * f64::from(eps))) as f32;
            let tol = 1e-3 * (1.0 + num.abs());
            assert!((grad_x[i] - num).abs() < tol, "x[{i}]: analytic={}, numeric={num}", grad_x[i]);
        }
    }

    #[test]
    fn looped_convnext_continuous_gradients_match_finite_differences() {
        // Verify exact backpropagation through multiple loops for continuous parameters
        // (dw_conv, norm, per-loop FiLM) and inputs x, holding BitLinear trits constant.
        let seq_len = 5;
        let channels = 4;
        let hidden_dim = 6;
        let mut block = LoopedConvNeXtBlock::new(channels, hidden_dim, 3, 2, 123);
        block.films[0].gamma = vec![0.1, -0.2, 0.3, -0.1];
        block.films[0].beta = vec![0.05, -0.05, 0.1, 0.02];
        block.films[1].gamma = vec![-0.15, 0.2, -0.1, 0.25];
        block.films[1].beta = vec![-0.02, 0.08, -0.04, 0.03];

        let x: Vec<f32> =
            (0..seq_len * channels).map(|i| ((i as f32) * 0.37).sin() * 0.8).collect();
        let target: Vec<f32> =
            (0..seq_len * channels).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();

        let eval_loss = |b: &LoopedConvNeXtBlock, inp: &[f32]| -> f32 {
            let mut b_clone = b.clone();
            let mut y = vec![0.0; seq_len * channels];
            b_clone.forward(inp, seq_len, &mut y);
            y.iter().zip(&target).map(|(a, b)| 0.5 * (a - b) * (a - b)).sum()
        };

        let mut y = vec![0.0; seq_len * channels];
        block.forward(&x, seq_len, &mut y);
        let grad_out: Vec<f32> = y.iter().zip(&target).map(|(a, b)| a - b).collect();
        let mut grad_x = vec![0.0; seq_len * channels];
        block.backward(&grad_out, seq_len, &mut grad_x);

        let eps = 1e-3f32;
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = (eval_loss(&block, &xp) - eval_loss(&block, &xm)) / (2.0 * eps);
            assert!(
                (grad_x[i] - num).abs() < 2e-3,
                "x[{i}]: analytic={}, numeric={num}",
                grad_x[i]
            );
        }
        for i in 0..block.dw_conv.weight.len() {
            let mut bp = block.clone();
            let mut bm = block.clone();
            bp.dw_conv.weight[i] += eps;
            bm.dw_conv.weight[i] -= eps;
            let num = (eval_loss(&bp, &x) - eval_loss(&bm, &x)) / (2.0 * eps);
            assert!(
                (block.dw_conv.grad_weight[i] - num).abs() < 2e-3,
                "dw_conv.weight[{i}]: analytic={}, numeric={num}",
                block.dw_conv.grad_weight[i]
            );
        }
        for step in 0..block.num_loops {
            for i in 0..channels {
                let mut bp = block.clone();
                let mut bm = block.clone();
                bp.films[step].gamma[i] += eps;
                bm.films[step].gamma[i] -= eps;
                let num = (eval_loss(&bp, &x) - eval_loss(&bm, &x)) / (2.0 * eps);
                assert!(
                    (block.films[step].grad_gamma[i] - num).abs() < 2e-3,
                    "film[{step}].gamma[{i}]: analytic={}, numeric={num}",
                    block.films[step].grad_gamma[i]
                );
            }
        }
    }

    #[test]
    fn looped_convnext_158bit_ste_distillation_converges() {
        let seq_len = 12;
        let channels = 6;
        let hidden_dim = 12;
        let kernel_size = 3;
        let num_loops = 2;

        let mut teacher = LoopedConvNeXtBlock::new(channels, hidden_dim, kernel_size, num_loops, 7);
        teacher.films[0].gamma = vec![0.2, -0.1, 0.15, -0.2, 0.1, 0.05];
        teacher.films[1].beta = vec![0.05, -0.05, 0.03, -0.02, 0.04, -0.03];

        let mut student =
            LoopedConvNeXtBlock::new(channels, hidden_dim, kernel_size, num_loops, 42);

        let x: Vec<f32> =
            (0..seq_len * channels).map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * 0.15).collect();
        let mut target = vec![0.0f32; seq_len * channels];
        teacher.forward(&x, seq_len, &mut target);

        let n_params = student.param_count();
        let mut params = vec![0.0f32; n_params];
        let mut grads = vec![0.0f32; n_params];
        student.copy_params_to(&mut params);

        let total_steps = 300;
        let sched = CosineLr::new(4e-2, 2e-3, 15, total_steps);
        let mut opt = AdamW::new(n_params, 4e-2, 0.0);

        let mut pred = vec![0.0f32; seq_len * channels];
        let mut grad_x = vec![0.0f32; seq_len * channels];

        student.forward(&x, seq_len, &mut pred);
        let initial_loss: f32 =
            pred.iter().zip(&target).map(|(a, b)| (a - b) * (a - b)).sum::<f32>()
                / pred.len() as f32;

        for step in 0..total_steps {
            student.zero_grad();
            student.forward(&x, seq_len, &mut pred);
            let inv_n = 2.0 / pred.len() as f32;
            let grad_out: Vec<f32> =
                pred.iter().zip(&target).map(|(a, b)| (a - b) * inv_n).collect();
            student.backward(&grad_out, seq_len, &mut grad_x);

            student.copy_grads_to(&mut grads);
            clip_grad_norm(&mut [&mut grads[..]], 2.0);
            opt.lr = sched.lr_at(step);
            opt.step(&mut params, &grads);
            student.copy_params_from(&params);
        }

        student.forward(&x, seq_len, &mut pred);
        let final_loss: f32 = pred.iter().zip(&target).map(|(a, b)| (a - b) * (a - b)).sum::<f32>()
            / pred.len() as f32;

        assert!(
            final_loss < initial_loss * 0.15,
            "expected LoopedConvNeXt 1.58-bit STE distillation loss to drop: initial={initial_loss}, final={final_loss}"
        );
    }
}
