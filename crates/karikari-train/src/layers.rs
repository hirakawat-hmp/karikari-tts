//! Core differentiable layers for 1D acoustic & G2P sequence models.
//!
//! Every layer implements explicit forward and backward passes and must be
//! verified against central finite-difference gradients in unit tests.

use karikari_core::quant::{pack_i4, pack_ternary5, quantize_absmean_ternary};

/// Pure-Rust 4x4 register-tiled `Y[m, n] = bias[n] + X[m, k] * W[n, k]^T`.
#[optimize(speed)]
fn sgemm_nt(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    let mut b = 0usize;
    while b + 4 <= m {
        let x0 = &x[b * k..(b + 1) * k];
        let x1 = &x[(b + 1) * k..(b + 2) * k];
        let x2 = &x[(b + 2) * k..(b + 3) * k];
        let x3 = &x[(b + 3) * k..(b + 4) * k];

        let mut o = 0usize;
        while o + 4 <= n {
            let w0 = &w[o * k..(o + 1) * k];
            let w1 = &w[(o + 1) * k..(o + 2) * k];
            let w2 = &w[(o + 2) * k..(o + 3) * k];
            let w3 = &w[(o + 3) * k..(o + 4) * k];

            let (b0, b1, b2, b3) = match bias {
                Some(bs) => (bs[o], bs[o + 1], bs[o + 2], bs[o + 3]),
                None => (0.0, 0.0, 0.0, 0.0),
            };
            let (mut c00, mut c01, mut c02, mut c03) = (b0, b1, b2, b3);
            let (mut c10, mut c11, mut c12, mut c13) = (b0, b1, b2, b3);
            let (mut c20, mut c21, mut c22, mut c23) = (b0, b1, b2, b3);
            let (mut c30, mut c31, mut c32, mut c33) = (b0, b1, b2, b3);

            for i in 0..k {
                let xv0 = x0[i];
                let xv1 = x1[i];
                let xv2 = x2[i];
                let xv3 = x3[i];
                let wv0 = w0[i];
                let wv1 = w1[i];
                let wv2 = w2[i];
                let wv3 = w3[i];

                c00 += xv0 * wv0;
                c01 += xv0 * wv1;
                c02 += xv0 * wv2;
                c03 += xv0 * wv3;
                c10 += xv1 * wv0;
                c11 += xv1 * wv1;
                c12 += xv1 * wv2;
                c13 += xv1 * wv3;
                c20 += xv2 * wv0;
                c21 += xv2 * wv1;
                c22 += xv2 * wv2;
                c23 += xv2 * wv3;
                c30 += xv3 * wv0;
                c31 += xv3 * wv1;
                c32 += xv3 * wv2;
                c33 += xv3 * wv3;
            }

            let y0 = &mut out[b * n + o..b * n + o + 4];
            y0[0] = c00;
            y0[1] = c01;
            y0[2] = c02;
            y0[3] = c03;
            let y1 = &mut out[(b + 1) * n + o..(b + 1) * n + o + 4];
            y1[0] = c10;
            y1[1] = c11;
            y1[2] = c12;
            y1[3] = c13;
            let y2 = &mut out[(b + 2) * n + o..(b + 2) * n + o + 4];
            y2[0] = c20;
            y2[1] = c21;
            y2[2] = c22;
            y2[3] = c23;
            let y3 = &mut out[(b + 3) * n + o..(b + 3) * n + o + 4];
            y3[0] = c30;
            y3[1] = c31;
            y3[2] = c32;
            y3[3] = c33;
            o += 4;
        }
        while o < n {
            let wo = &w[o * k..(o + 1) * k];
            let bo = bias.map_or(0.0, |bs| bs[o]);
            let (mut c0, mut c1, mut c2, mut c3) = (bo, bo, bo, bo);
            for i in 0..k {
                let wv = wo[i];
                c0 += x0[i] * wv;
                c1 += x1[i] * wv;
                c2 += x2[i] * wv;
                c3 += x3[i] * wv;
            }
            out[b * n + o] = c0;
            out[(b + 1) * n + o] = c1;
            out[(b + 2) * n + o] = c2;
            out[(b + 3) * n + o] = c3;
            o += 1;
        }
        b += 4;
    }
    while b < m {
        let xb = &x[b * k..(b + 1) * k];
        let yb = &mut out[b * n..(b + 1) * n];
        for o in 0..n {
            let wo = &w[o * k..(o + 1) * k];
            let mut acc = bias.map_or(0.0, |bs| bs[o]);
            for i in 0..k {
                acc += xb[i] * wo[i];
            }
            yb[o] = acc;
        }
        b += 1;
    }
}

/// Pure-Rust 4-row-tiled `dX[m, k] = dY[m, n] * W[n, k]` (contiguous inner loop over `k`).
#[optimize(speed)]
fn sgemm_nn(dy: &[f32], w: &[f32], m: usize, n: usize, k: usize, dx: &mut [f32]) {
    dx.fill(0.0);
    let mut b = 0usize;
    while b + 4 <= m {
        let (dx0, rest) = dx[b * k..(b + 4) * k].split_at_mut(k);
        let (dx1, rest) = rest.split_at_mut(k);
        let (dx2, dx3) = rest.split_at_mut(k);
        let dy0 = &dy[b * n..(b + 1) * n];
        let dy1 = &dy[(b + 1) * n..(b + 2) * n];
        let dy2 = &dy[(b + 2) * n..(b + 3) * n];
        let dy3 = &dy[(b + 3) * n..(b + 4) * n];

        for o in 0..n {
            let g0 = dy0[o];
            let g1 = dy1[o];
            let g2 = dy2[o];
            let g3 = dy3[o];
            let wo = &w[o * k..(o + 1) * k];
            for i in 0..k {
                let wi = wo[i];
                dx0[i] += g0 * wi;
                dx1[i] += g1 * wi;
                dx2[i] += g2 * wi;
                dx3[i] += g3 * wi;
            }
        }
        b += 4;
    }
    while b < m {
        let dxb = &mut dx[b * k..(b + 1) * k];
        let dyb = &dy[b * n..(b + 1) * n];
        for o in 0..n {
            let g = dyb[o];
            let wo = &w[o * k..(o + 1) * k];
            for i in 0..k {
                dxb[i] += g * wo[i];
            }
        }
        b += 1;
    }
}

/// Pure-Rust L1-resident `dW[n, k] += dY[m, n]^T * X[m, k]` (each `dW` row updated once per utterance).
#[optimize(speed)]
fn sgemm_tn_add(dy: &[f32], x: &[f32], m: usize, n: usize, k: usize, dw: &mut [f32]) {
    for o in 0..n {
        let dwo = &mut dw[o * k..(o + 1) * k];
        let mut b = 0usize;
        while b + 4 <= m {
            let g0 = dy[b * n + o];
            let g1 = dy[(b + 1) * n + o];
            let g2 = dy[(b + 2) * n + o];
            let g3 = dy[(b + 3) * n + o];
            let x0 = &x[b * k..(b + 1) * k];
            let x1 = &x[(b + 1) * k..(b + 2) * k];
            let x2 = &x[(b + 2) * k..(b + 3) * k];
            let x3 = &x[(b + 3) * k..(b + 4) * k];
            for i in 0..k {
                dwo[i] += g0 * x0[i] + g1 * x1[i] + g2 * x2[i] + g3 * x3[i];
            }
            b += 4;
        }
        while b < m {
            let g = dy[b * n + o];
            let xb = &x[b * k..(b + 1) * k];
            for i in 0..k {
                dwo[i] += g * xb[i];
            }
            b += 1;
        }
    }
}

/// Row-major dense linear projection `y = x W^T + b` over `batch` frames.
///
/// `x`: `[batch, in_dim]`, `weight`: `[out_dim, in_dim]`, `bias`: `[out_dim]`,
/// `y`: `[batch, out_dim]`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub grad_weight: Vec<f32>,
    pub grad_bias: Vec<f32>,
}

impl Linear {
    pub fn new(in_dim: usize, out_dim: usize, seed: u64) -> Self {
        let scale = (2.0f32 / (in_dim + out_dim) as f32).sqrt();
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut weight = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / (u32::MAX as f32);
            weight.push((u * 2.0 - 1.0) * scale);
        }
        Self {
            in_dim,
            out_dim,
            weight,
            bias: vec![0.0; out_dim],
            grad_weight: vec![0.0; out_dim * in_dim],
            grad_bias: vec![0.0; out_dim],
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_weight.fill(0.0);
        self.grad_bias.fill(0.0);
    }

    #[optimize(speed)]
    pub fn forward(&self, x: &[f32], batch: usize, out: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_dim);
        assert_eq!(out.len(), batch * self.out_dim);
        sgemm_nt(x, &self.weight, Some(&self.bias), batch, self.out_dim, self.in_dim, out);
    }

    #[optimize(speed)]
    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], batch: usize, grad_x: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_dim);
        assert_eq!(grad_out.len(), batch * self.out_dim);
        assert_eq!(grad_x.len(), batch * self.in_dim);
        for b in 0..batch {
            let go = &grad_out[b * self.out_dim..(b + 1) * self.out_dim];
            for o in 0..self.out_dim {
                self.grad_bias[o] += go[o];
            }
        }
        sgemm_nn(grad_out, &self.weight, batch, self.out_dim, self.in_dim, grad_x);
        sgemm_tn_add(grad_out, x, batch, self.out_dim, self.in_dim, &mut self.grad_weight);
    }
}

/// Lookup table embedding layer (`y[t] = weight[ids[t]]`) with exact sparse-to-dense backward.
#[derive(Debug, Clone)]
pub struct Embedding {
    pub vocab_size: usize,
    pub dim: usize,
    pub weight: Vec<f32>,
    pub grad_weight: Vec<f32>,
}

impl Embedding {
    #[optimize(size)]
    pub fn new(vocab_size: usize, dim: usize, seed: u64) -> Self {
        assert!(vocab_size > 0 && dim > 0);
        let scale = 1.0f32 / (dim as f32).sqrt();
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut weight = Vec::with_capacity(vocab_size * dim);
        for _ in 0..(vocab_size * dim) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / (u32::MAX as f32);
            weight.push((u * 2.0 - 1.0) * scale);
        }
        Self { vocab_size, dim, weight, grad_weight: vec![0.0; vocab_size * dim] }
    }

    pub fn zero_grad(&mut self) {
        self.grad_weight.fill(0.0);
    }

    #[optimize(speed)]
    pub fn forward(&self, ids: &[usize], out: &mut [f32]) {
        let d = self.dim;
        assert_eq!(out.len(), ids.len() * d);
        for (t, &id) in ids.iter().enumerate() {
            assert!(id < self.vocab_size, "embedding id {id} >= vocab_size {}", self.vocab_size);
            out[t * d..(t + 1) * d].copy_from_slice(&self.weight[id * d..(id + 1) * d]);
        }
    }

    #[optimize(speed)]
    pub fn backward(&mut self, ids: &[usize], grad_out: &[f32]) {
        let d = self.dim;
        assert_eq!(grad_out.len(), ids.len() * d);
        for (t, &id) in ids.iter().enumerate() {
            assert!(id < self.vocab_size, "embedding id {id} >= vocab_size {}", self.vocab_size);
            let go = &grad_out[t * d..(t + 1) * d];
            let gw = &mut self.grad_weight[id * d..(id + 1) * d];
            for c in 0..d {
                gw[c] += go[c];
            }
        }
    }
}

/// BitNet b1.58 Quantization-Aware Training (QAT) linear layer using STE.
///
/// Shadow weights are kept in `f32` for AdamW updates. During forward, weights are
/// absmean-quantized to `{-1, 0, +1} * scale`; backward passes gradients straight
/// through (STE) to the shadow weights.
#[derive(Debug, Clone)]
pub struct BitLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub shadow_weight: Vec<f32>,
    pub grad_weight: Vec<f32>,
    cached_q: Vec<f32>,
    cached_scale: f32,
}

impl BitLinear {
    pub fn new(in_dim: usize, out_dim: usize, seed: u64) -> Self {
        let base = Linear::new(in_dim, out_dim, seed);
        Self {
            in_dim,
            out_dim,
            shadow_weight: base.weight,
            grad_weight: vec![0.0; out_dim * in_dim],
            cached_q: vec![0.0; out_dim * in_dim],
            cached_scale: 0.0,
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_weight.fill(0.0);
    }

    /// Recomputes `cached_q = trit * scale` in-place from `shadow_weight`.
    #[inline]
    fn refresh_quantized(&mut self) {
        let n = self.shadow_weight.len();
        if n == 0 {
            self.cached_scale = 0.0;
            return;
        }
        let sum_abs: f32 = self.shadow_weight.iter().map(|w| w.abs()).sum();
        let scale = sum_abs / (n as f32);
        self.cached_scale = scale;
        if scale <= 1e-12 {
            self.cached_q.fill(0.0);
            return;
        }
        let inv = 1.0 / scale;
        for (q, &w) in self.cached_q.iter_mut().zip(&self.shadow_weight) {
            let v = w * inv;
            *q = if v >= 0.5 {
                scale
            } else if v <= -0.5 {
                -scale
            } else {
                0.0
            };
        }
    }

    #[optimize(speed)]
    pub fn forward(&mut self, x: &[f32], batch: usize, out: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_dim);
        assert_eq!(out.len(), batch * self.out_dim);
        self.refresh_quantized();
        sgemm_nt(x, &self.cached_q, None, batch, self.out_dim, self.in_dim, out);
    }

    #[optimize(speed)]
    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], batch: usize, grad_x: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_dim);
        assert_eq!(grad_out.len(), batch * self.out_dim);
        assert_eq!(grad_x.len(), batch * self.in_dim);
        // STE: input gradient uses quantized weight; shadow weight gradient uses straight-through.
        sgemm_nn(grad_out, &self.cached_q, batch, self.out_dim, self.in_dim, grad_x);
        sgemm_tn_add(grad_out, x, batch, self.out_dim, self.in_dim, &mut self.grad_weight);
    }

    /// Exports row-major `Ternary5`-packed weights plus absmean scale for `karikari-engine`.
    #[optimize(size)]
    pub fn export_ternary5(&self) -> (Vec<u8>, f32) {
        let (trits, scale) = quantize_absmean_ternary(&self.shadow_weight);
        let mut packed = Vec::new();
        for o in 0..self.out_dim {
            let row = &trits[o * self.in_dim..(o + 1) * self.in_dim];
            packed.extend_from_slice(&pack_ternary5(row));
        }
        (packed, scale)
    }
}

/// Symmetric per-row 4-bit (`I4`, `[-7, +7]`) Quantization-Aware Training (QAT) linear layer.
///
/// Serves as the ADR-0001 Baseline (C) 4-bit quantized pointwise layer alongside [`BitLinear`].
#[derive(Debug, Clone)]
pub struct Int4Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub shadow_weight: Vec<f32>,
    pub grad_weight: Vec<f32>,
    cached_q: Vec<f32>,
}

impl Int4Linear {
    #[optimize(size)]
    pub fn new(in_dim: usize, out_dim: usize, seed: u64) -> Self {
        let base = Linear::new(in_dim, out_dim, seed);
        Self {
            in_dim,
            out_dim,
            shadow_weight: base.weight,
            grad_weight: vec![0.0; out_dim * in_dim],
            cached_q: vec![0.0; out_dim * in_dim],
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_weight.fill(0.0);
    }

    #[inline]
    fn refresh_quantized(&mut self) {
        let in_d = self.in_dim;
        for o in 0..self.out_dim {
            let src = &self.shadow_weight[o * in_d..(o + 1) * in_d];
            let dst = &mut self.cached_q[o * in_d..(o + 1) * in_d];
            let max_abs = src.iter().fold(0.0f32, |m, &w| m.max(w.abs()));
            if max_abs <= 1e-12 {
                dst.fill(0.0);
                continue;
            }
            let scale = max_abs / 7.0;
            let inv = 7.0 / max_abs;
            for (q, &w) in dst.iter_mut().zip(src) {
                let qi = (w * inv).round().clamp(-7.0, 7.0);
                *q = qi * scale;
            }
        }
    }

    #[optimize(speed)]
    pub fn forward(&mut self, x: &[f32], batch: usize, out: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_dim);
        assert_eq!(out.len(), batch * self.out_dim);
        self.refresh_quantized();
        sgemm_nt(x, &self.cached_q, None, batch, self.out_dim, self.in_dim, out);
    }

    #[optimize(speed)]
    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], batch: usize, grad_x: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_dim);
        assert_eq!(grad_out.len(), batch * self.out_dim);
        assert_eq!(grad_x.len(), batch * self.in_dim);
        sgemm_nn(grad_out, &self.cached_q, batch, self.out_dim, self.in_dim, grad_x);
        sgemm_tn_add(grad_out, x, batch, self.out_dim, self.in_dim, &mut self.grad_weight);
    }

    /// Exports row-major `I4`-packed nibbles plus per-row scales.
    #[optimize(size)]
    pub fn export_i4(&self) -> (Vec<u8>, Vec<f32>) {
        let in_d = self.in_dim;
        let mut packed = Vec::new();
        let mut scales = Vec::with_capacity(self.out_dim);
        let mut qrow = vec![0i8; in_d];
        for o in 0..self.out_dim {
            let src = &self.shadow_weight[o * in_d..(o + 1) * in_d];
            let max_abs = src.iter().fold(0.0f32, |m, &w| m.max(w.abs()));
            if max_abs <= 1e-12 {
                scales.push(0.0);
                qrow.fill(0);
            } else {
                let scale = max_abs / 7.0;
                let inv = 7.0 / max_abs;
                scales.push(scale);
                for (q, &w) in qrow.iter_mut().zip(src) {
                    *q = (w * inv).round().clamp(-7.0, 7.0) as i8;
                }
            }
            packed.extend_from_slice(&pack_i4(&qrow));
        }
        (packed, scales)
    }
}

/// Root-mean-square layer normalization (`y = x / rms(x) * gamma`).
#[derive(Debug, Clone)]
pub struct RmsNorm {
    pub dim: usize,
    pub eps: f32,
    pub gamma: Vec<f32>,
    pub grad_gamma: Vec<f32>,
}

impl RmsNorm {
    pub fn new(dim: usize, eps: f32) -> Self {
        Self { dim, eps, gamma: vec![1.0; dim], grad_gamma: vec![0.0; dim] }
    }

    pub fn zero_grad(&mut self) {
        self.grad_gamma.fill(0.0);
    }

    #[optimize(speed)]
    pub fn forward(&self, x: &[f32], batch: usize, out: &mut [f32]) {
        assert_eq!(x.len(), batch * self.dim);
        assert_eq!(out.len(), batch * self.dim);
        for b in 0..batch {
            let xb = &x[b * self.dim..(b + 1) * self.dim];
            let yb = &mut out[b * self.dim..(b + 1) * self.dim];
            let mean_sq = xb.iter().map(|v| v * v).sum::<f32>() / (self.dim as f32);
            let inv_rms = 1.0 / (mean_sq + self.eps).sqrt();
            for i in 0..self.dim {
                yb[i] = xb[i] * inv_rms * self.gamma[i];
            }
        }
    }

    #[optimize(speed)]
    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], batch: usize, grad_x: &mut [f32]) {
        assert_eq!(x.len(), batch * self.dim);
        assert_eq!(grad_out.len(), batch * self.dim);
        assert_eq!(grad_x.len(), batch * self.dim);
        let inv_n = 1.0 / (self.dim as f32);

        for b in 0..batch {
            let xb = &x[b * self.dim..(b + 1) * self.dim];
            let go = &grad_out[b * self.dim..(b + 1) * self.dim];
            let gx = &mut grad_x[b * self.dim..(b + 1) * self.dim];
            let mean_sq = xb.iter().map(|v| v * v).sum::<f32>() * inv_n;
            let inv_rms = 1.0 / (mean_sq + self.eps).sqrt();

            let mut dot = 0.0f32;
            for i in 0..self.dim {
                let x_norm = xb[i] * inv_rms;
                self.grad_gamma[i] += go[i] * x_norm;
                dot += go[i] * self.gamma[i] * xb[i];
            }
            let coeff = dot * inv_rms * inv_rms * inv_rms * inv_n;
            for i in 0..self.dim {
                gx[i] = go[i] * self.gamma[i] * inv_rms - xb[i] * coeff;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::AdamW;

    #[test]
    fn linear_gradients_match_finite_differences() {
        let batch = 3;
        let in_dim = 4;
        let out_dim = 5;
        let mut layer = Linear::new(in_dim, out_dim, 42);
        let x: Vec<f32> = (0..batch * in_dim).map(|i| (i as f32 - 5.0) * 0.2).collect();
        let target: Vec<f32> = (0..batch * out_dim).map(|i| (i as f32) * 0.1 - 0.5).collect();

        let eval_loss = |l: &Linear, inp: &[f32]| -> f32 {
            let mut y = vec![0.0; batch * out_dim];
            l.forward(inp, batch, &mut y);
            y.iter().zip(&target).map(|(a, b)| 0.5 * (a - b) * (a - b)).sum()
        };

        let mut y = vec![0.0; batch * out_dim];
        layer.forward(&x, batch, &mut y);
        let grad_out: Vec<f32> = y.iter().zip(&target).map(|(a, b)| a - b).collect();
        let mut grad_x = vec![0.0; batch * in_dim];
        layer.backward(&x, &grad_out, batch, &mut grad_x);

        let eps = 1e-3f32;
        for i in 0..layer.weight.len() {
            let mut lp = layer.clone();
            let mut lm = layer.clone();
            lp.weight[i] += eps;
            lm.weight[i] -= eps;
            let num = (eval_loss(&lp, &x) - eval_loss(&lm, &x)) / (2.0 * eps);
            assert!(
                (layer.grad_weight[i] - num).abs() < 1e-3,
                "weight[{i}]: analytic={}, numeric={num}",
                layer.grad_weight[i]
            );
        }
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = (eval_loss(&layer, &xp) - eval_loss(&layer, &xm)) / (2.0 * eps);
            assert!(
                (grad_x[i] - num).abs() < 1e-3,
                "x[{i}]: analytic={}, numeric={num}",
                grad_x[i]
            );
        }
    }

    #[test]
    fn rmsnorm_gradients_match_finite_differences() {
        let batch = 2;
        let dim = 6;
        let mut norm = RmsNorm::new(dim, 1e-5);
        norm.gamma = vec![0.8, 1.2, 0.9, 1.1, 1.0, 0.7];
        let x: Vec<f32> = (0..batch * dim).map(|i| (i as f32 - 5.5) * 0.3).collect();
        let target: Vec<f32> = (0..batch * dim).map(|i| (i as f32) * 0.05).collect();

        let eval_loss = |n: &RmsNorm, inp: &[f32]| -> f32 {
            let mut y = vec![0.0; batch * dim];
            n.forward(inp, batch, &mut y);
            y.iter().zip(&target).map(|(a, b)| 0.5 * (a - b) * (a - b)).sum()
        };

        let mut y = vec![0.0; batch * dim];
        norm.forward(&x, batch, &mut y);
        let grad_out: Vec<f32> = y.iter().zip(&target).map(|(a, b)| a - b).collect();
        let mut grad_x = vec![0.0; batch * dim];
        norm.backward(&x, &grad_out, batch, &mut grad_x);

        let eps = 1e-3f32;
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = (eval_loss(&norm, &xp) - eval_loss(&norm, &xm)) / (2.0 * eps);
            assert!(
                (grad_x[i] - num).abs() < 1e-3,
                "x[{i}]: analytic={}, numeric={num}",
                grad_x[i]
            );
        }
        for i in 0..dim {
            let mut np = norm.clone();
            let mut nm = norm.clone();
            np.gamma[i] += eps;
            nm.gamma[i] -= eps;
            let num = (eval_loss(&np, &x) - eval_loss(&nm, &x)) / (2.0 * eps);
            assert!(
                (norm.grad_gamma[i] - num).abs() < 1e-3,
                "gamma[{i}]: analytic={}, numeric={num}",
                norm.grad_gamma[i]
            );
        }
    }

    #[test]
    fn bitlinear_qat_converges_on_synthetic_teacher() {
        let batch = 16;
        let in_dim = 6;
        let out_dim = 4;
        let mut teacher = BitLinear::new(in_dim, out_dim, 7);
        let mut student = BitLinear::new(in_dim, out_dim, 99);
        let mut opt = AdamW::new(student.shadow_weight.len(), 5e-2, 0.0);

        let x: Vec<f32> =
            (0..batch * in_dim).map(|i| (((i * 13 + 5) % 11) as f32 - 5.0) * 0.3).collect();
        let mut target = vec![0.0; batch * out_dim];
        teacher.forward(&x, batch, &mut target);

        let mut pred = vec![0.0; batch * out_dim];
        let mut grad_x = vec![0.0; batch * in_dim];

        student.forward(&x, batch, &mut pred);
        let initial_loss: f32 = pred.iter().zip(&target).map(|(a, b)| (a - b).powi(2)).sum();

        for _ in 0..250 {
            student.zero_grad();
            student.forward(&x, batch, &mut pred);
            let grad_out: Vec<f32> = pred
                .iter()
                .zip(&target)
                .map(|(a, b)| 2.0 * (a - b) / (batch * out_dim) as f32)
                .collect();
            student.backward(&x, &grad_out, batch, &mut grad_x);
            opt.step(&mut student.shadow_weight, &student.grad_weight);
        }

        student.forward(&x, batch, &mut pred);
        let final_loss: f32 = pred.iter().zip(&target).map(|(a, b)| (a - b).powi(2)).sum();
        assert!(
            final_loss < initial_loss * 0.1,
            "expected QAT loss to drop significantly: initial={initial_loss}, final={final_loss}"
        );
    }

    #[test]
    fn embedding_gradients_match_finite_differences() {
        let mut emb = Embedding::new(7, 4, 19);
        let ids = [2usize, 5, 2, 0, 6];
        let target: Vec<f32> = (0..ids.len() * 4).map(|i| ((i as f32) - 9.0) * 0.13).collect();

        let eval_loss = |e: &Embedding| -> f32 {
            let mut y = vec![0.0; ids.len() * 4];
            e.forward(&ids, &mut y);
            y.iter().zip(&target).map(|(a, b)| 0.5 * (a - b) * (a - b)).sum()
        };

        let mut y = vec![0.0; ids.len() * 4];
        emb.forward(&ids, &mut y);
        let grad_out: Vec<f32> = y.iter().zip(&target).map(|(a, b)| a - b).collect();
        emb.backward(&ids, &grad_out);

        let eps = 1e-3f32;
        for i in 0..emb.weight.len() {
            let mut ep = emb.clone();
            let mut em = emb.clone();
            ep.weight[i] += eps;
            em.weight[i] -= eps;
            let num = (eval_loss(&ep) - eval_loss(&em)) / (2.0 * eps);
            assert!(
                (emb.grad_weight[i] - num).abs() < 1e-3,
                "emb weight[{i}]: analytic={}, numeric={num}",
                emb.grad_weight[i]
            );
        }
    }

    #[test]
    fn int4_linear_input_gradients_and_qat_convergence() {
        let batch = 12;
        let in_dim = 6;
        let out_dim = 4;
        let mut teacher = Int4Linear::new(in_dim, out_dim, 11);
        let mut student = Int4Linear::new(in_dim, out_dim, 77);
        let mut opt = AdamW::new(student.shadow_weight.len(), 3e-2, 0.0);

        let x: Vec<f32> =
            (0..batch * in_dim).map(|i| (((i * 17 + 3) % 13) as f32 - 6.0) * 0.25).collect();
        let mut target = vec![0.0; batch * out_dim];
        teacher.forward(&x, batch, &mut target);

        // Verify exact analytic input gradient w.r.t. x via finite differences.
        let mut y0 = vec![0.0; batch * out_dim];
        student.forward(&x, batch, &mut y0);
        let grad_out0: Vec<f32> = y0.iter().zip(&target).map(|(a, b)| a - b).collect();
        let mut grad_x = vec![0.0; batch * in_dim];
        student.backward(&x, &grad_out0, batch, &mut grad_x);
        let eps = 1e-3f32;
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let mut yp = vec![0.0; batch * out_dim];
            let mut ym = vec![0.0; batch * out_dim];
            let mut sp = student.clone();
            let mut sm = student.clone();
            sp.forward(&xp, batch, &mut yp);
            sm.forward(&xm, batch, &mut ym);
            let lp: f32 = yp.iter().zip(&target).map(|(a, b)| 0.5 * (a - b) * (a - b)).sum();
            let lm: f32 = ym.iter().zip(&target).map(|(a, b)| 0.5 * (a - b) * (a - b)).sum();
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (grad_x[i] - num).abs() < 1e-3,
                "int4 grad_x[{i}]: analytic={}, numeric={num}",
                grad_x[i]
            );
        }

        // Verify QAT convergence and export_i4 shape.
        let mut pred = vec![0.0; batch * out_dim];
        student.forward(&x, batch, &mut pred);
        let initial_loss: f32 = pred.iter().zip(&target).map(|(a, b)| (a - b).powi(2)).sum();
        for _ in 0..200 {
            student.zero_grad();
            student.forward(&x, batch, &mut pred);
            let grad_out: Vec<f32> = pred
                .iter()
                .zip(&target)
                .map(|(a, b)| 2.0 * (a - b) / (batch * out_dim) as f32)
                .collect();
            student.backward(&x, &grad_out, batch, &mut grad_x);
            opt.step(&mut student.shadow_weight, &student.grad_weight);
        }
        student.forward(&x, batch, &mut pred);
        let final_loss: f32 = pred.iter().zip(&target).map(|(a, b)| (a - b).powi(2)).sum();
        assert!(
            final_loss < initial_loss * 0.05,
            "expected Int4 QAT loss to drop significantly: initial={initial_loss}, final={final_loss}"
        );

        let (packed, scales) = student.export_i4();
        assert_eq!(scales.len(), out_dim);
        assert_eq!(packed.len(), out_dim * karikari_core::quant::i4_byte_len(in_dim));
    }
}
