//! Core differentiable layers for 1D acoustic & G2P sequence models.
//!
//! Every layer implements explicit forward and backward passes and must be
//! verified against central finite-difference gradients in unit tests.

use karikari_core::quant::{pack_ternary5, quantize_absmean_ternary};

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
        for b in 0..batch {
            let xb = &x[b * self.in_dim..(b + 1) * self.in_dim];
            let yb = &mut out[b * self.out_dim..(b + 1) * self.out_dim];
            for o in 0..self.out_dim {
                let w = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc = self.bias[o];
                for i in 0..self.in_dim {
                    acc += xb[i] * w[i];
                }
                yb[o] = acc;
            }
        }
    }

    #[optimize(speed)]
    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], batch: usize, grad_x: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_dim);
        assert_eq!(grad_out.len(), batch * self.out_dim);
        assert_eq!(grad_x.len(), batch * self.in_dim);
        grad_x.fill(0.0);

        for b in 0..batch {
            let xb = &x[b * self.in_dim..(b + 1) * self.in_dim];
            let go = &grad_out[b * self.out_dim..(b + 1) * self.out_dim];
            let gx = &mut grad_x[b * self.in_dim..(b + 1) * self.in_dim];
            for o in 0..self.out_dim {
                let g = go[o];
                self.grad_bias[o] += g;
                let w = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
                let gw = &mut self.grad_weight[o * self.in_dim..(o + 1) * self.in_dim];
                for i in 0..self.in_dim {
                    gw[i] += g * xb[i];
                    gx[i] += g * w[i];
                }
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
    cached_trits: Vec<i8>,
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
            cached_trits: vec![0; out_dim * in_dim],
            cached_scale: 0.0,
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_weight.fill(0.0);
    }

    #[optimize(speed)]
    pub fn forward(&mut self, x: &[f32], batch: usize, out: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_dim);
        assert_eq!(out.len(), batch * self.out_dim);
        let (trits, scale) = quantize_absmean_ternary(&self.shadow_weight);
        self.cached_trits = trits;
        self.cached_scale = scale;

        for b in 0..batch {
            let xb = &x[b * self.in_dim..(b + 1) * self.in_dim];
            let yb = &mut out[b * self.out_dim..(b + 1) * self.out_dim];
            for o in 0..self.out_dim {
                let row = &self.cached_trits[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc = 0.0f32;
                for i in 0..self.in_dim {
                    match row[i] {
                        1 => acc += xb[i],
                        -1 => acc -= xb[i],
                        _ => {}
                    }
                }
                yb[o] = acc * scale;
            }
        }
    }

    #[optimize(speed)]
    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], batch: usize, grad_x: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_dim);
        assert_eq!(grad_out.len(), batch * self.out_dim);
        assert_eq!(grad_x.len(), batch * self.in_dim);
        grad_x.fill(0.0);
        let scale = self.cached_scale;

        for b in 0..batch {
            let xb = &x[b * self.in_dim..(b + 1) * self.in_dim];
            let go = &grad_out[b * self.out_dim..(b + 1) * self.out_dim];
            let gx = &mut grad_x[b * self.in_dim..(b + 1) * self.in_dim];
            for o in 0..self.out_dim {
                let g = go[o];
                let gw = &mut self.grad_weight[o * self.in_dim..(o + 1) * self.in_dim];
                let row = &self.cached_trits[o * self.in_dim..(o + 1) * self.in_dim];
                for i in 0..self.in_dim {
                    // STE: pass gradient directly to shadow weight; input gradient uses quantized weight.
                    gw[i] += g * xb[i];
                    gx[i] += g * (row[i] as f32) * scale;
                }
            }
        }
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
}
