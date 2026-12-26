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

/// Per-component weights and Smooth-L1 threshold for 135-dim acoustic regression.
#[derive(Debug, Clone, Copy)]
pub struct AcousticLossWeights {
    pub causal_cep: f32,
    pub anti_cep: f32,
    pub harm_gains: f32,
    pub noise_cep: f32,
    pub noise_gains: f32,
    pub log_f0: f32,
    /// Smooth-L1 transition threshold `beta`.
    /// - `beta > 0.0`: Smooth-L1 (`0.5 * d^2 / beta` for `|d| < beta`, `|d| - 0.5 * beta` otherwise).
    /// - `beta <= 0.0`: pure MSE (`0.5 * d^2`).
    pub smooth_l1_beta: f32,
}

impl Default for AcousticLossWeights {
    fn default() -> Self {
        Self {
            causal_cep: 1.0,
            anti_cep: 0.5,
            harm_gains: 2.0,
            noise_cep: 0.5,
            noise_gains: 1.5,
            log_f0: 5.0,
            smooth_l1_beta: 0.5,
        }
    }
}

impl AcousticLossWeights {
    #[inline]
    pub fn weight_for_dim(&self, dim: usize) -> f32 {
        match dim {
            0..CAUSAL_CEP_END => self.causal_cep,
            CAUSAL_CEP_END..ANTI_CEP_END => self.anti_cep,
            ANTI_CEP_END..HARM_GAINS_END => self.harm_gains,
            HARM_GAINS_END..NOISE_CEP_END => self.noise_cep,
            NOISE_CEP_END..NOISE_GAINS_END => self.noise_gains,
            LOG_F0_INDEX => self.log_f0,
            _ => panic!("acoustic dim {dim} out of range (expected < {ACOUSTIC_DIM})"),
        }
    }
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

/// Computes weighted Smooth-L1 / MSE regression loss and gradient over `[frames, 135]`.
///
/// Loss is mean-reduced over `frames * ACOUSTIC_DIM`.
#[optimize(speed)]
pub fn acoustic_regression_loss(
    pred: &[f32],
    target: &[f32],
    frames: usize,
    weights: &AcousticLossWeights,
) -> (f32, Vec<f32>) {
    let total = frames * ACOUSTIC_DIM;
    assert_eq!(pred.len(), total);
    assert_eq!(target.len(), total);
    if frames == 0 {
        return (0.0, Vec::new());
    }

    let mut dim_weights = [0.0f32; ACOUSTIC_DIM];
    for (d, w) in dim_weights.iter_mut().enumerate() {
        *w = weights.weight_for_dim(d);
    }

    let inv_n = 1.0 / (total as f32);
    let beta = weights.smooth_l1_beta;
    let mut grad = vec![0.0f32; total];
    let mut loss_sum = 0.0f64;

    for f in 0..frames {
        let base = f * ACOUSTIC_DIM;
        for (d, &w) in dim_weights.iter().enumerate() {
            let idx = base + d;
            let (l, dl) = element_loss_and_grad(pred[idx] - target[idx], beta);
            loss_sum += (w * l) as f64;
            grad[idx] = w * dl * inv_n;
        }
    }

    ((loss_sum * inv_n as f64) as f32, grad)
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
    fn acoustic_regression_loss_smooth_l1_and_mse_match_finite_differences() {
        let frames = 3;
        let total = frames * ACOUSTIC_DIM;
        let pred: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.19).sin() * 1.2).collect();
        let target: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.11).cos() * 0.8).collect();

        for &beta in &[0.5f32, 0.0f32] {
            let weights =
                AcousticLossWeights { smooth_l1_beta: beta, ..AcousticLossWeights::default() };
            let (_loss, grad) = acoustic_regression_loss(&pred, &target, frames, &weights);

            let eps = 1e-3f32;
            // Sample indices across all 6 sub-bands (causal, anti, harm, noise cep, noise gains, log_f0).
            let probe_dims = [0, 40, 79, 80, 95, 96, 97, 98, 129, 130, 133, 134];
            for f in 0..frames {
                for &d in &probe_dims {
                    let idx = f * ACOUSTIC_DIM + d;
                    let mut pp = pred.clone();
                    let mut pm = pred.clone();
                    pp[idx] += eps;
                    pm[idx] -= eps;
                    let (lp, _) = acoustic_regression_loss(&pp, &target, frames, &weights);
                    let (lm, _) = acoustic_regression_loss(&pm, &target, frames, &weights);
                    let num = (lp - lm) / (2.0 * eps);
                    assert!(
                        (grad[idx] - num).abs() < 5e-4,
                        "beta={beta}, frame={f}, dim={d}: analytic={}, numeric={num}",
                        grad[idx]
                    );
                }
            }
        }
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
