//! Learning-rate schedules and gradient clipping utilities.

use core::f32::consts::PI;

/// Linear warmup followed by cosine decay down to `min_lr`.
#[derive(Debug, Clone, Copy)]
pub struct CosineLr {
    pub base_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl CosineLr {
    #[optimize(size)]
    pub fn new(base_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Self {
        assert!(base_lr >= 0.0, "base_lr must be non-negative");
        assert!(min_lr >= 0.0, "min_lr must be non-negative");
        assert!(min_lr <= base_lr, "min_lr must be <= base_lr");
        assert!(total_steps >= warmup_steps, "total_steps must be >= warmup_steps");
        Self { base_lr, min_lr, warmup_steps, total_steps }
    }

    /// Returns the scheduled learning rate for 0-indexed `step`.
    #[inline]
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.base_lr * ((step + 1) as f32 / self.warmup_steps as f32);
        }
        if step >= self.total_steps || self.total_steps == self.warmup_steps {
            return self.min_lr;
        }
        let decay_steps = (self.total_steps - self.warmup_steps) as f32;
        let progress = ((step - self.warmup_steps) as f32 / decay_steps).clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (PI * progress).cos());
        self.min_lr + (self.base_lr - self.min_lr) * cosine
    }
}

/// Clips the global L2 norm across all gradient slices in-place to `max_norm`.
///
/// Returns the pre-clip global L2 norm.
#[optimize(speed)]
pub fn clip_grad_norm(grads: &mut [&mut [f32]], max_norm: f32) -> f32 {
    let mut sum_sq = 0.0f64;
    for slice in grads.iter() {
        for &v in slice.iter() {
            let vf = v as f64;
            sum_sq += vf * vf;
        }
    }
    let total_norm = sum_sq.sqrt() as f32;
    if max_norm > 0.0 && total_norm > max_norm && total_norm.is_finite() {
        let scale = max_norm / total_norm;
        for slice in grads.iter_mut() {
            for v in slice.iter_mut() {
                *v *= scale;
            }
        }
    }
    total_norm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_lr_warmup_decay_and_floor() {
        let sched = CosineLr::new(1e-2, 1e-4, 10, 110);
        assert!((sched.lr_at(0) - 1e-3).abs() < 1e-6);
        assert!((sched.lr_at(9) - 1e-2).abs() < 1e-6);
        assert!((sched.lr_at(10) - 1e-2).abs() < 1e-6);
        // Midpoint of decay (step = 60, progress = 0.5) => average of base_lr and min_lr.
        let mid = 0.5 * (1e-2 + 1e-4);
        assert!((sched.lr_at(60) - mid).abs() < 1e-6);
        assert!((sched.lr_at(110) - 1e-4).abs() < 1e-6);
        assert!((sched.lr_at(500) - 1e-4).abs() < 1e-6);
    }

    #[test]
    fn clip_grad_norm_scales_only_when_exceeding_max_norm() {
        let mut g1 = vec![3.0f32, 0.0];
        let mut g2 = vec![0.0f32, 4.0];
        // Global norm is 5.0; max_norm = 10.0 leaves values unchanged.
        let norm = clip_grad_norm(&mut [&mut g1[..], &mut g2[..]], 10.0);
        assert!((norm - 5.0).abs() < 1e-6);
        assert_eq!(g1, vec![3.0, 0.0]);
        assert_eq!(g2, vec![0.0, 4.0]);

        // Clip to max_norm = 2.5 => scaled by 0.5.
        let norm2 = clip_grad_norm(&mut [&mut g1[..], &mut g2[..]], 2.5);
        assert!((norm2 - 5.0).abs() < 1e-6);
        assert!((g1[0] - 1.5).abs() < 1e-6);
        assert!((g2[1] - 2.0).abs() < 1e-6);
    }
}
