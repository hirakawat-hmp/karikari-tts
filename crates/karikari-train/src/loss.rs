//! Acoustic regression and duration loss functions for 135-dim TTS distillation.
//!
//! Frame layout (`karikari_core::ACOUSTIC_DIM == 135`):
//! - `0..80`   : causal cepstrum (80 dims)
//! - `80..96`  : anti-causal cepstrum (16 dims)
//! - `96..98`  : harmonic gains (2 dims)
//! - `98..130` : noise cepstrum (32 dims)
//! - `130..134`: noise gains (4 dims)
//! - `134`     : log F0 (1 dim)

use karikari_core::ACOUSTIC_DIM;

pub const CAUSAL_CEP_END: usize = 80;
pub const ANTI_CEP_END: usize = 96;
pub const HARM_GAINS_END: usize = 98;
pub const NOISE_CEP_END: usize = 130;
pub const NOISE_GAINS_END: usize = 134;
pub const LOG_F0_INDEX: usize = 134;

/// Weights of the parts of [`acoustic_loss`].
#[derive(Debug, Clone, Copy)]
pub struct AcousticLossWeights {
    /// Of the harmonic branch's log-spectral distance, in nepers.
    pub harmonic: f32,
    /// Of the noise branch's log-spectral distance, in nepers.
    pub noise: f32,
    /// Of the absolute error of log F0.
    pub log_f0: f32,
}

impl Default for AcousticLossWeights {
    fn default() -> Self {
        Self { harmonic: 1.0, noise: 1.0, log_f0: 5.0 }
    }
}

/// Keeps the square roots smooth at zero.
const SQRT_EPS: f32 = 1e-6;

/// What the vocoder multiplies cepstral coefficient `k` by.
#[inline]
pub fn lifter(k: usize) -> f32 {
    if k == 0 { 2.0 } else { 1.0 / (1.0 + k as f32 / 4.0) }
}

/// The distance between two frames as they are heard, and its gradient with respect to `pred`.
///
/// Comparing the 134 raw coefficients one by one spends most of the loss on high quefrencies that the
/// vocoder's lifter shrinks until they hardly matter, and too little on the level and the broad shape.
/// So the error is taken after the lifter. By Parseval, its norm is the RMS difference of the log spectra:
/// `log|H|` has the sum of causal and anticausal coefficients, the phase of `H` their difference.
#[inline(always)]
fn frame_loss(pred: &[f32], target: &[f32], w: &AcousticLossWeights, grad: &mut [f32]) -> f32 {
    let d = |i: usize| pred[i] - target[i];
    let mut total = 0.0f32;

    // Harmonic: level per sub-frame, then the even (magnitude) and odd (phase) parts.
    let steps = HARM_GAINS_END - ANTI_CEP_END;
    let inv_steps = 1.0 / steps as f32;
    let mut sum = 0.0f32;
    for i in ANTI_CEP_END..HARM_GAINS_END {
        let level = d(0) * lifter(0) + d(i);
        sum += inv_steps * level * level;
        grad[0] += inv_steps * level * lifter(0);
        grad[i] += inv_steps * level;
    }
    for k in 1..CAUSAL_CEP_END {
        let l = lifter(k);
        let causal = d(k) * l;
        let anti_at = CAUSAL_CEP_END + k - 1;
        let anti = if anti_at < ANTI_CEP_END { d(anti_at) * l } else { 0.0 };
        // 0.5 * ((causal + anti)^2 + (causal - anti)^2)
        sum += causal * causal + anti * anti;
        grad[k] += 2.0 * causal * l;
        if anti_at < ANTI_CEP_END {
            grad[anti_at] += 2.0 * anti * l;
        }
    }
    let norm = (sum + SQRT_EPS).sqrt();
    total += w.harmonic * norm;
    for g in &mut grad[ANTI_CEP_END..HARM_GAINS_END] {
        *g *= 2.0;
    }
    grad[0] *= 2.0;
    for g in &mut grad[..HARM_GAINS_END] {
        *g *= 0.5 * w.harmonic / norm;
    }

    // Noise: its phase is not heard, so the magnitude alone.
    let steps = NOISE_GAINS_END - NOISE_CEP_END;
    let inv_steps = 1.0 / steps as f32;
    let base = HARM_GAINS_END;
    let mut sum = 0.0f32;
    for i in NOISE_CEP_END..NOISE_GAINS_END {
        let level = d(base) * lifter(0) + d(i);
        sum += inv_steps * level * level;
        grad[base] += inv_steps * level * lifter(0);
        grad[i] += inv_steps * level;
    }
    for k in 1..NOISE_CEP_END - base {
        let v = d(base + k) * lifter(k);
        sum += 0.5 * v * v;
        grad[base + k] += 0.5 * v * lifter(k);
    }
    let norm = (sum + SQRT_EPS).sqrt();
    total += w.noise * norm;
    for g in &mut grad[base..NOISE_GAINS_END] {
        *g *= w.noise / norm;
    }

    let f0 = d(LOG_F0_INDEX);
    let norm = (f0 * f0 + SQRT_EPS).sqrt();
    total += w.log_f0 * norm;
    grad[LOG_F0_INDEX] = w.log_f0 * f0 / norm;
    total
}

/// The mean of [`frame_loss`] over `[frames, 135]`, and its gradient.
#[optimize(speed)]
pub fn acoustic_loss(
    pred: &[f32],
    target: &[f32],
    frames: usize,
    weights: &AcousticLossWeights,
) -> (f32, Vec<f32>) {
    let total = frames * ACOUSTIC_DIM;
    assert_eq!(pred.len(), total);
    assert_eq!(target.len(), total);
    let mut grad = vec![0.0f32; total];
    if frames == 0 {
        return (0.0, grad);
    }
    let mut loss = 0.0f32;
    all_frames(pred, target, weights, &mut grad, &mut loss);
    (loss, grad)
}

widest! {
    fn all_frames(
        pred: &[f32], target: &[f32], weights: &AcousticLossWeights, grad: &mut [f32], loss: &mut f32,
    ) => all_frames_inner
}

#[inline(always)]
fn all_frames_inner<const FMA: bool, const LANES: usize>(
    pred: &[f32],
    target: &[f32],
    weights: &AcousticLossWeights,
    grad: &mut [f32],
    loss: &mut f32,
) {
    let inverse = 1.0 / (pred.len() / ACOUSTIC_DIM) as f32;
    let mut sum = 0.0f64;
    let rows = pred.as_chunks::<ACOUSTIC_DIM>().0.iter().zip(target.as_chunks::<ACOUSTIC_DIM>().0);
    for ((p, t), g) in rows.zip(grad.as_chunks_mut::<ACOUSTIC_DIM>().0) {
        sum += frame_loss(p, t, weights, g) as f64;
        g.iter_mut().for_each(|g| *g *= inverse);
    }
    *loss = (sum * inverse as f64) as f32;
}

#[inline]
fn element_loss_and_grad(diff: f32, beta: f32) -> (f32, f32) {
    if beta > 0.0 {
        let abs = diff.abs();
        if abs < beta {
            (0.5 * diff * diff / beta, diff / beta)
        } else {
            (abs - 0.5 * beta, diff.signum())
        }
    } else {
        (0.5 * diff * diff, diff)
    }
}

/// Computes mean-reduced Smooth-L1 / MSE duration regression loss and gradient w.r.t. `pred`.
///
/// Uses Smooth-L1 when `smooth_l1_beta > 0.0` and MSE (`0.5 * d^2`) when `smooth_l1_beta <= 0.0`.
#[optimize(speed)]
pub fn duration_loss(pred: &[f32], target: &[f32], smooth_l1_beta: f32) -> (f32, Vec<f32>) {
    assert_eq!(pred.len(), target.len());
    if pred.is_empty() {
        return (0.0, Vec::new());
    }

    let inv_n = 1.0 / (pred.len() as f32);
    let mut grad = vec![0.0f32; pred.len()];
    let mut loss_sum = 0.0f64;

    for i in 0..pred.len() {
        let (l, dl) = element_loss_and_grad(pred[i] - target[i], smooth_l1_beta);
        loss_sum += l as f64;
        grad[i] = dl * inv_n;
    }

    ((loss_sum * inv_n as f64) as f32, grad)
}

/// Convenience helper for log-domain duration regression (`pred_log` vs `ln(1 + max(target_frames, 0))`).
#[optimize(speed)]
pub fn log_duration_loss(
    pred_log: &[f32],
    target_frames: &[f32],
    smooth_l1_beta: f32,
) -> (f32, Vec<f32>) {
    assert_eq!(pred_log.len(), target_frames.len());
    let target_log: Vec<f32> = target_frames.iter().map(|&d| d.max(0.0).ln_1p()).collect();
    duration_loss(pred_log, &target_log, smooth_l1_beta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acoustic_loss_gradient_matches_finite_differences_in_every_dimension() {
        let frames = 2;
        let total = frames * ACOUSTIC_DIM;
        let pred: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.19).sin() * 1.2).collect();
        let target: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.11).cos() * 0.8).collect();
        let weights = AcousticLossWeights { harmonic: 0.7, noise: 1.3, log_f0: 5.0 };
        let (_, grad) = acoustic_loss(&pred, &target, frames, &weights);
        let eps = 1e-2f32;
        for i in 0..total {
            let at = |delta: f32| {
                let mut p = pred.clone();
                p[i] += delta;
                acoustic_loss(&p, &target, frames, &weights).0
            };
            let num = (at(eps) - at(-eps)) / (2.0 * eps);
            assert!((grad[i] - num).abs() < 1e-3, "dim {i}: analytic={}, numeric={num}", grad[i]);
        }
    }

    #[test]
    fn an_error_the_lifter_shrinks_costs_less() {
        let target = vec![0.0f32; ACOUSTIC_DIM];
        let cost = |i: usize| {
            let mut pred = target.clone();
            pred[i] = 1.0;
            acoustic_loss(&pred, &target, 1, &AcousticLossWeights::default()).0
        };
        assert!(cost(0) > 2.0 * cost(1) && cost(1) > 10.0 * cost(70));
    }

    #[test]
    fn duration_loss_gradients_match_finite_differences() {
        let pred = vec![0.1, 1.5, -0.4, 2.8, 0.7, 3.2];
        let target = vec![0.0, 0.4, 0.9, 2.6, 1.8, 1.0];

        for &beta in &[0.5f32, 0.0f32] {
            let (_loss, grad) = duration_loss(&pred, &target, beta);
            let eps = 1e-3f32;
            for i in 0..pred.len() {
                let mut pp = pred.clone();
                let mut pm = pred.clone();
                pp[i] += eps;
                pm[i] -= eps;
                let (lp, _) = duration_loss(&pp, &target, beta);
                let (lm, _) = duration_loss(&pm, &target, beta);
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (grad[i] - num).abs() < 5e-4,
                    "beta={beta}, idx={i}: analytic={}, numeric={num}",
                    grad[i]
                );
            }
        }

        // Also check log_duration_loss gradient against finite differences.
        let target_frames = vec![0.0, 5.0, 12.0, 3.0, 8.0, 1.0];
        let (_loss, grad) = log_duration_loss(&pred, &target_frames, 0.5);
        let eps = 1e-3f32;
        for i in 0..pred.len() {
            let mut pp = pred.clone();
            let mut pm = pred.clone();
            pp[i] += eps;
            pm[i] -= eps;
            let (lp, _) = log_duration_loss(&pp, &target_frames, 0.5);
            let (lm, _) = log_duration_loss(&pm, &target_frames, 0.5);
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (grad[i] - num).abs() < 5e-4,
                "log_duration idx={i}: analytic={}, numeric={num}",
                grad[i]
            );
        }
    }
}
