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

use crate::simd::{self, mul_add};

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

        let rate: Vec<f32> = self.a_param.iter().map(|&p| -C_CONST * softplus(p)).collect();
        forward(self, &rate, x, out);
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

        let rate: Vec<f32> = self.a_param.iter().map(|&p| -C_CONST * softplus(p)).collect();
        // The gradient of the log decay is first summed without what depends on the channel alone.
        let mut grad_rate = vec![0.0f32; c];
        backward(self, &rate, x, grad_out, &mut grad_rate, grad_x);
        for ((g, &sum), &p) in self.grad_a_param.iter_mut().zip(&grad_rate).zip(&self.a_param) {
            *g += sum * -C_CONST * sigmoid(p);
        }
    }
}

widest! {
    fn forward(lru: &mut RgLru, rate: &[f32], x: &[f32], out: &mut [f32]) => forward_inner
}

#[inline(always)]
fn forward_inner<const FMA: bool, const LANES: usize>(
    lru: &mut RgLru,
    rate: &[f32],
    x: &[f32],
    out: &mut [f32],
) {
    let c = lru.channels;
    let mut before = vec![0.0f32; c];
    let gates = lru.cached_r.chunks_exact_mut(c).zip(lru.cached_i.chunks_exact_mut(c));
    let states = lru.cached_a.chunks_exact_mut(c).zip(lru.cached_s.chunks_exact_mut(c));
    let rows = x.chunks_exact(c).zip(out.chunks_exact_mut(c)).zip(lru.cached_h.chunks_exact_mut(c));
    for (((x, out), h), ((r, i), (a, s))) in rows.zip(gates.zip(states)) {
        simd::gate_inner::<FMA, LANES>(x, &lru.w_r, &lru.b_r, r);
        simd::gate_inner::<FMA, LANES>(x, &lru.w_i, &lru.b_i, i);
        simd::decay_inner::<FMA, LANES>(rate, r, a);
        for (s, &a) in s.iter_mut().zip(a.iter()) {
            *s = (1.0 - a * a + SQRT_EPS).sqrt();
        }
        for (((h, &s), &i), &x) in h.iter_mut().zip(s.iter()).zip(i.iter()).zip(x) {
            *h = s * (i * x);
        }
        for ((h, &a), before) in h.iter_mut().zip(a.iter()).zip(&mut before) {
            *h = mul_add::<FMA>(a, *before, *h);
            *before = *h;
        }
        out.copy_from_slice(h);
    }
}

widest! {
    fn backward(
        lru: &mut RgLru, rate: &[f32], x: &[f32], grad_out: &[f32],
        grad_rate: &mut [f32], grad_x: &mut [f32],
    ) => backward_inner
}

#[inline(always)]
fn backward_inner<const FMA: bool, const LANES: usize>(
    lru: &mut RgLru,
    rate: &[f32],
    x: &[f32],
    grad_out: &[f32],
    grad_rate: &mut [f32],
    grad_x: &mut [f32],
) {
    let c = lru.channels;
    let zeros = vec![0.0f32; c];
    let [mut dh_next, mut dz_r, mut dz_i, mut du] =
        [const { Vec::new() }; 4].map(|mut v: Vec<f32>| {
            v.resize(c, 0.0);
            v
        });
    for (t, gx) in grad_x.chunks_exact_mut(c).enumerate().rev() {
        let row = t * c..(t + 1) * c;
        let (x, go) = (&x[row.clone()], &grad_out[row.clone()]);
        let (r, i) = (&lru.cached_r[row.clone()], &lru.cached_i[row.clone()]);
        let (a, s) = (&lru.cached_a[row.clone()], &lru.cached_s[row]);
        let before = if t == 0 { &zeros[..] } else { &lru.cached_h[(t - 1) * c..t * c] };

        // Few arrays in each loop, or the compiler gives up on proving that they are apart.
        let inputs = a.iter().zip(s).zip(i.iter().zip(x)).zip(go.iter().zip(before));
        let sums = dh_next.iter_mut().zip(&mut dz_r).zip(&mut du);
        for (((dh_next, da), du), (((&a, &s), (&i, &x)), (&go, &before))) in sums.zip(inputs) {
            let dh = go + *dh_next;
            *dh_next = dh * a;
            *du = dh * s;
            // The gradient of log a.
            *da = dh * (before - (a / s) * (i * x)) * a;
        }
        for ((g, &da), &r) in grad_rate.iter_mut().zip(&dz_r).zip(r) {
            *g = mul_add::<FMA>(da, r, *g);
        }
        for ((dz, &rate), &r) in dz_r.iter_mut().zip(rate).zip(r) {
            *dz *= rate * (r * (1.0 - r));
        }
        for (((dz, &du), &x), &i) in dz_i.iter_mut().zip(&du).zip(x).zip(i) {
            *dz = du * x * (i * (1.0 - i));
        }
        for (dz, w, b) in [
            (&dz_r, &mut lru.grad_w_r, &mut lru.grad_b_r),
            (&dz_i, &mut lru.grad_w_i, &mut lru.grad_b_i),
        ] {
            for ((w, &dz), &x) in w.iter_mut().zip(dz).zip(x) {
                *w = mul_add::<FMA>(dz, x, *w);
            }
            b.iter_mut().zip(dz).for_each(|(b, dz)| *b += dz);
        }
        for ((gx, &du), &i) in gx.iter_mut().zip(&du).zip(i) {
            *gx = du * i;
        }
        for (dz, w) in [(&dz_r, &lru.w_r), (&dz_i, &lru.w_i)] {
            for ((gx, &dz), &w) in gx.iter_mut().zip(dz).zip(w) {
                *gx = mul_add::<FMA>(dz, w, *gx);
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
