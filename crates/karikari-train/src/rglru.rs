//! Griffin-style Real-Gated Linear Recurrent Unit (`RgLru`) with exact BPTT.
//!
//! Operates over `[T, C]` time-major / channels-last sequences using diagonal
//! per-channel recurrence and input gates:
//! ```text
//! r[t, c] = sigmoid(w_r[c] * x[t, c] + b_r[c])
//! i[t, c] = sigmoid(w_i[c] * x[t, c] + b_i[c])
//! a[t, c] = exp(-C_CONST * softplus(a_param[c]) * r[t, c])
//! s[t, c] = sqrt(1.0 - a[t, c]^2 + EPS)
//! h[t, c] = a[t, c] * h[t - 1, c] + s[t, c] * (i[t, c] * x[t, c])
//! ```
//! where `h[-1, c] = 0`, `C_CONST = 8.0`, and `EPS = 1e-6` ensures smooth
//! derivatives even when `a[t, c]` approaches `1.0`.

use crate::simd;

const C_CONST: f32 = 8.0;
const SQRT_EPS: f32 = 1e-6;

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Real-Gated Linear Recurrent Unit (`RgLru`) over `[T, C]` sequences.
#[derive(Debug, Clone)]
pub struct RgLru {
    pub channels: usize,
    pub w_r: Vec<f32>,
    pub b_r: Vec<f32>,
    pub w_i: Vec<f32>,
    pub b_i: Vec<f32>,
    /// Unconstrained log-decay parameter; mapped via `-C_CONST * softplus(a_param)`.
    pub a_param: Vec<f32>,
    pub grad_w_r: Vec<f32>,
    pub grad_b_r: Vec<f32>,
    pub grad_w_i: Vec<f32>,
    pub grad_b_i: Vec<f32>,
    pub grad_a_param: Vec<f32>,
    // Cached forward intermediates for exact BPTT.
    cached_seq_len: usize,
    cached_r: Vec<f32>,
    cached_i: Vec<f32>,
    cached_a: Vec<f32>,
    cached_s: Vec<f32>,
    cached_h: Vec<f32>,
}

impl RgLru {
    #[optimize(size)]
    pub fn new(channels: usize, seed: u64) -> Self {
        assert!(channels > 0, "channels must be > 0");
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_u = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as f32) / (u32::MAX as f32)
        };

        let mut w_r = Vec::with_capacity(channels);
        let mut w_i = Vec::with_capacity(channels);
        let mut a_param = Vec::with_capacity(channels);
        for _ in 0..channels {
            w_r.push((next_u() * 2.0 - 1.0) * 0.25);
            w_i.push((next_u() * 2.0 - 1.0) * 0.25);
            // Spread initial decay timescales across short and long memory horizons.
            a_param.push(-4.0 + next_u() * 2.5);
        }

        Self {
            channels,
            w_r,
            b_r: vec![0.0; channels],
            w_i,
            b_i: vec![0.0; channels],
            a_param,
            grad_w_r: vec![0.0; channels],
            grad_b_r: vec![0.0; channels],
            grad_w_i: vec![0.0; channels],
            grad_b_i: vec![0.0; channels],
            grad_a_param: vec![0.0; channels],
            cached_seq_len: 0,
            cached_r: Vec::new(),
            cached_i: Vec::new(),
            cached_a: Vec::new(),
            cached_s: Vec::new(),
            cached_h: Vec::new(),
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_w_r.fill(0.0);
        self.grad_b_r.fill(0.0);
        self.grad_w_i.fill(0.0);
        self.grad_b_i.fill(0.0);
        self.grad_a_param.fill(0.0);
    }

    pub fn param_count(&self) -> usize {
        5 * self.channels
    }

    #[optimize(size)]
    pub fn copy_params_to(&self, dst: &mut [f32]) {
        let c = self.channels;
        assert_eq!(dst.len(), 5 * c);
        dst[0..c].copy_from_slice(&self.w_r);
        dst[c..2 * c].copy_from_slice(&self.b_r);
        dst[2 * c..3 * c].copy_from_slice(&self.w_i);
        dst[3 * c..4 * c].copy_from_slice(&self.b_i);
        dst[4 * c..5 * c].copy_from_slice(&self.a_param);
    }

    #[optimize(size)]
    pub fn copy_params_from(&mut self, src: &[f32]) {
        let c = self.channels;
        assert_eq!(src.len(), 5 * c);
        self.w_r.copy_from_slice(&src[0..c]);
        self.b_r.copy_from_slice(&src[c..2 * c]);
        self.w_i.copy_from_slice(&src[2 * c..3 * c]);
        self.b_i.copy_from_slice(&src[3 * c..4 * c]);
        self.a_param.copy_from_slice(&src[4 * c..5 * c]);
    }

    #[optimize(size)]
    pub fn copy_grads_to(&self, dst: &mut [f32]) {
        let c = self.channels;
        assert_eq!(dst.len(), 5 * c);
        dst[0..c].copy_from_slice(&self.grad_w_r);
        dst[c..2 * c].copy_from_slice(&self.grad_b_r);
        dst[2 * c..3 * c].copy_from_slice(&self.grad_w_i);
        dst[3 * c..4 * c].copy_from_slice(&self.grad_b_i);
        dst[4 * c..5 * c].copy_from_slice(&self.grad_a_param);
    }

    #[optimize(speed)]
    pub fn forward(&mut self, x: &[f32], seq_len: usize, out: &mut [f32]) {
        let c = self.channels;
        let total = seq_len * c;
        assert_eq!(x.len(), total);
        assert_eq!(out.len(), total);

        self.cached_seq_len = seq_len;
        self.cached_r.resize(total, 0.0);
        self.cached_i.resize(total, 0.0);
        self.cached_a.resize(total, 0.0);
        self.cached_s.resize(total, 0.0);
        self.cached_h.resize(total, 0.0);

        let sp: Vec<f32> = self.a_param.iter().map(|&p| softplus(p)).collect();

        let rate: Vec<f32> = sp.iter().map(|s| -C_CONST * s).collect();

        for t in 0..seq_len {
            let row = t * c..(t + 1) * c;
            let x = &x[row.clone()];
            let r = &mut self.cached_r[row.clone()];
            let i = &mut self.cached_i[row.clone()];
            let a = &mut self.cached_a[row.clone()];
            simd::gate(x, &self.w_r, &self.b_r, r);
            simd::gate(x, &self.w_i, &self.b_i, i);
            simd::decay(&rate, r, a);
            let s = &mut self.cached_s[row.clone()];
            let (before, now) = self.cached_h.split_at_mut(t * c);
            let now = &mut now[..c];
            for ch in 0..c {
                s[ch] = (1.0 - a[ch] * a[ch] + SQRT_EPS).sqrt();
                now[ch] = s[ch] * (i[ch] * x[ch]);
            }
            if t > 0 {
                for ((now, a), before) in now.iter_mut().zip(a.iter()).zip(&before[(t - 1) * c..]) {
                    *now += a * before;
                }
            }
            out[row].copy_from_slice(now);
        }
    }

    /// Exact Backpropagation Through Time (BPTT) accumulating parameter gradients
    /// into `grad_w_r`, `grad_b_r`, `grad_w_i`, `grad_b_i`, `grad_a_param` and
    /// writing input gradients into `grad_x`.
    #[optimize(speed)]
    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], seq_len: usize, grad_x: &mut [f32]) {
        let c = self.channels;
        let total = seq_len * c;
        assert_eq!(self.cached_seq_len, seq_len);
        assert_eq!(x.len(), total);
        assert_eq!(grad_out.len(), total);
        assert_eq!(grad_x.len(), total);

        let sp: Vec<f32> = self.a_param.iter().map(|&p| softplus(p)).collect();
        let dsp: Vec<f32> = self.a_param.iter().map(|&p| sigmoid(p)).collect();
        let mut dh_next = vec![0.0f32; c];

        for t in (0..seq_len).rev() {
            let base = t * c;
            for ch in 0..c {
                let idx = base + ch;
                let xv = x[idx];
                let r = self.cached_r[idx];
                let i = self.cached_i[idx];
                let a = self.cached_a[idx];
                let s = self.cached_s[idx];
                let h_prev = if t == 0 { 0.0 } else { self.cached_h[idx - c] };

                let dh = grad_out[idx] + dh_next[ch];
                dh_next[ch] = dh * a;

                let u = i * xv;
                let da = dh * (h_prev - (a / s) * u);

                let dlog_a = da * a;
                self.grad_a_param[ch] += dlog_a * (-C_CONST * r) * dsp[ch];

                let dr = dlog_a * (-C_CONST * sp[ch]);
                let dz_r = dr * r * (1.0 - r);
                self.grad_w_r[ch] += dz_r * xv;
                self.grad_b_r[ch] += dz_r;

                let du = dh * s;
                let di = du * xv;
                let dz_i = di * i * (1.0 - i);
                self.grad_w_i[ch] += dz_i * xv;
                self.grad_b_i[ch] += dz_i;

                grad_x[idx] = du * i + dz_r * self.w_r[ch] + dz_i * self.w_i[ch];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::AdamW;
    use crate::schedule::{CosineLr, clip_grad_norm};

    #[test]
    fn rglru_bptt_gradients_match_finite_differences() {
        let seq_len = 7;
        let channels = 4;
        let mut gru = RgLru::new(channels, 31);
        gru.b_r = vec![0.2, -0.3, 0.1, -0.15];
        gru.b_i = vec![-0.1, 0.25, -0.2, 0.3];
        gru.a_param = vec![-2.5, -1.2, -0.4, 0.3];

        let x: Vec<f32> =
            (0..seq_len * channels).map(|i| ((i as f32) * 0.41).sin() * 0.9).collect();
        let target: Vec<f32> =
            (0..seq_len * channels).map(|i| ((i as f32) * 0.27).cos() * 0.6).collect();

        let eval_loss = |layer: &RgLru, inp: &[f32]| -> f32 {
            let mut l = layer.clone();
            let mut y = vec![0.0; seq_len * channels];
            l.forward(inp, seq_len, &mut y);
            y.iter().zip(&target).map(|(a, b)| 0.5 * (a - b) * (a - b)).sum()
        };

        let mut y = vec![0.0; seq_len * channels];
        gru.forward(&x, seq_len, &mut y);
        let grad_out: Vec<f32> = y.iter().zip(&target).map(|(a, b)| a - b).collect();
        let mut grad_x = vec![0.0; seq_len * channels];
        gru.backward(&x, &grad_out, seq_len, &mut grad_x);

        let eps = 1e-3f32;
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = (eval_loss(&gru, &xp) - eval_loss(&gru, &xm)) / (2.0 * eps);
            assert!(
                (grad_x[i] - num).abs() < 2e-3,
                "x[{i}]: analytic={}, numeric={num}",
                grad_x[i]
            );
        }

        let n_params = gru.param_count();
        let mut base_params = vec![0.0f32; n_params];
        let mut analytic_grads = vec![0.0f32; n_params];
        gru.copy_params_to(&mut base_params);
        gru.copy_grads_to(&mut analytic_grads);

        for i in 0..n_params {
            let mut p_plus = base_params.clone();
            let mut p_minus = base_params.clone();
            p_plus[i] += eps;
            p_minus[i] -= eps;

            let mut gp = gru.clone();
            let mut gm = gru.clone();
            gp.copy_params_from(&p_plus);
            gm.copy_params_from(&p_minus);

            let num = (eval_loss(&gp, &x) - eval_loss(&gm, &x)) / (2.0 * eps);
            assert!(
                (analytic_grads[i] - num).abs() < 2e-3,
                "param[{i}]: analytic={}, numeric={num}",
                analytic_grads[i]
            );
        }
    }

    #[test]
    fn rglru_distillation_converges_on_synthetic_teacher() {
        let seq_len = 16;
        let channels = 8;

        let mut teacher = RgLru::new(channels, 11);
        teacher.b_r = vec![0.3, -0.2, 0.1, -0.4, 0.25, -0.1, 0.0, 0.2];
        teacher.b_i = vec![-0.2, 0.3, -0.1, 0.2, -0.3, 0.15, 0.1, -0.25];
        teacher.a_param = vec![-3.2, -2.5, -1.8, -1.0, -2.8, -1.5, -0.7, -2.0];

        let mut student = RgLru::new(channels, 99);

        let x: Vec<f32> = (0..seq_len * channels)
            .map(|i| ((i as f32) * 0.31).sin() + 0.5 * ((i as f32) * 0.13).cos())
            .collect();
        let mut target = vec![0.0f32; seq_len * channels];
        teacher.forward(&x, seq_len, &mut target);

        let n_params = student.param_count();
        let mut params = vec![0.0f32; n_params];
        let mut grads = vec![0.0f32; n_params];
        student.copy_params_to(&mut params);

        let total_steps = 350;
        let sched = CosineLr::new(5e-2, 2e-3, 15, total_steps);
        let mut opt = AdamW::new(n_params, 5e-2, 0.0);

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
            student.backward(&x, &grad_out, seq_len, &mut grad_x);

            student.copy_grads_to(&mut grads);
            clip_grad_norm(&mut [&mut grads[..]], 5.0);
            opt.lr = sched.lr_at(step);
            opt.step(&mut params, &grads);
            student.copy_params_from(&params);
        }

        student.forward(&x, seq_len, &mut pred);
        let final_loss: f32 = pred.iter().zip(&target).map(|(a, b)| (a - b) * (a - b)).sum::<f32>()
            / pred.len() as f32;

        assert!(
            final_loss < initial_loss * 0.05,
            "expected RgLru distillation loss to drop sharply: initial={initial_loss}, final={final_loss}"
        );
    }
}
