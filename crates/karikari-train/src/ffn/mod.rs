//! The feed-forward part of a block, `project(silu(expand(x)))`, and its gradients.
//!
//! This is where nearly all the arithmetic of the training is, so there is more than one way to do it, and
//! the best that the CPU has is picked at run time:
//!
//! - [`tiles`] multiplies with the matrix unit (AMX) of recent Intel server CPUs.
//! - [`signs`] needs nothing special. It makes use of 1.58-bit weights having only three values.
//!
//! Both take a few frames at a time through all the layers, so that what they work on stays in the cache. And
//! neither keeps the hidden values, by far the largest, for the backward pass, but computes them again. With
//! the products this cheap, that takes less time than writing them to memory and reading them back.

mod signs;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod tiles;

/// The feed-forward layers of a block, with weights `expand[hidden, channels]` and
/// `project[channels, hidden]` that belong to the caller.
#[derive(Debug, Clone)]
pub(crate) enum FeedForward {
    Signs(signs::Layers),
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    Tiles(tiles::Layers),
}

/// Calls a method of the layers in use.
macro_rules! layers {
    ($f:expr, $l:ident => $e:expr) => {
        match $f {
            FeedForward::Signs($l) => $e,
            #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
            FeedForward::Tiles($l) => $e,
        }
    };
}

impl FeedForward {
    /// With `ternary`, the weights have to be `-scale`, 0 or `scale`.
    pub fn new(channels: usize, hidden: usize, ternary: bool) -> Self {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        if let Some(layers) = tiles::Layers::new(channels, hidden) {
            return Self::Tiles(layers);
        }
        Self::Signs(signs::Layers::new(channels, hidden, ternary))
    }

    /// Takes the quantized weights, each with its scale.
    pub fn set_weights(&mut self, expand: (&[f32], f32), project: (&[f32], f32)) {
        layers!(self, l => l.set_weights(expand, project));
    }

    /// `x` and `out` are `[frames, channels]`.
    pub fn forward(&mut self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), out.len());
        layers!(self, l => l.forward(x, out));
    }

    /// The gradient of `x` for that of the output, all `[frames, channels]`. Those of the weights add up
    /// until [`Self::add_grads`].
    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], grad_x: &mut [f32]) {
        assert_eq!(x.len(), grad_out.len());
        assert_eq!(x.len(), grad_x.len());
        layers!(self, l => l.backward(x, grad_out, grad_x));
    }

    /// Adds the gradients of the weights from every [`Self::backward`] so far, and starts again from zero.
    pub fn add_grads(&mut self, expand: &mut [f32], project: &mut [f32]) {
        layers!(self, l => l.add_grads(expand, project));
    }
}

/// `to[b, a] += from[a, b]`, and leaves zeros in `from`, whose rows are `columns` long.
fn take_transposed(from: &mut [f32], columns: usize, to: &mut [f32]) {
    assert_eq!(from.len(), to.len());
    let rows = from.len() / columns;
    for (a, row) in from.chunks_exact_mut(columns).enumerate() {
        for (b, v) in row.iter_mut().enumerate() {
            to[b * rows + a] += std::mem::take(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{Layout, gemm_add, silu, silu_backward};

    fn numbers(count: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..count)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn assert_close(name: &str, own: &[f32], plain: &[f32], tolerance: f32) {
        let size = plain.iter().map(|v| v * v).sum::<f32>().sqrt();
        let error = own.iter().zip(plain).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
        assert!(error <= tolerance * size, "{name}: {error} off, of {size}");
    }

    /// Compares every result with whole matrix products.
    fn check(mut layers: FeedForward, c: usize, h: usize, ternary: bool, tolerance: f32) {
        let quantize =
            |v: &f32| if ternary { (v * 1.6).round().clamp(-1.0, 1.0) * 0.3 } else { *v };
        let expand: Vec<f32> = numbers(h * c, 1).iter().map(quantize).collect();
        let project: Vec<f32> = numbers(c * h, 2).iter().map(quantize).collect();
        layers.set_weights((&expand, 0.3), (&project, 0.3));
        let (mut grad_expand, mut plain_grad_expand) = (vec![0.5f32; h * c], vec![0.5f32; h * c]);
        let (mut grad_project, mut plain_grad_project) = (vec![0.5f32; c * h], vec![0.5f32; c * h]);
        for t in [1, 16, 150] {
            let (x, grad_out) = (numbers(t * c, 3), numbers(t * c, 4));
            let (mut wide, mut active) = (vec![0.0f32; t * h], vec![0.0f32; t * h]);
            let mut plain = vec![0.0f32; t * c];
            use Layout::{Columns, Rows};
            gemm_add(&x, Rows, &expand, Columns, t, c, h, &mut wide);
            silu(&wide, &mut active);
            gemm_add(&active, Rows, &project, Columns, t, h, c, &mut plain);
            let mut out = vec![9.0f32; t * c];
            layers.forward(&x, &mut out);
            assert_close("out", &out, &plain, tolerance);

            let (mut grad_active, mut grad_wide) = (vec![0.0f32; t * h], vec![0.0f32; t * h]);
            plain.fill(0.0);
            gemm_add(&grad_out, Rows, &project, Rows, t, c, h, &mut grad_active);
            silu_backward(&wide, &grad_active, &mut grad_wide);
            gemm_add(&grad_wide, Rows, &expand, Rows, t, h, c, &mut plain);
            gemm_add(&grad_wide, Columns, &x, Rows, h, t, c, &mut plain_grad_expand);
            gemm_add(&grad_out, Columns, &active, Rows, c, t, h, &mut plain_grad_project);
            layers.backward(&x, &grad_out, &mut out);
            assert_close("gradient of x", &out, &plain, tolerance);
        }
        layers.add_grads(&mut grad_expand, &mut grad_project);
        assert_close("gradient of expand", &grad_expand, &plain_grad_expand, tolerance);
        assert_close("gradient of project", &grad_project, &plain_grad_project, tolerance);
    }

    #[test]
    fn signs_match_the_plain_products() {
        for (c, h, ternary) in [(128, 512, true), (5, 7, true), (33, 50, true), (33, 50, false)] {
            check(FeedForward::Signs(signs::Layers::new(c, h, ternary)), c, h, ternary, 1e-5);
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    fn tiles_match_the_plain_products() {
        assert!(tiles::Layers::new(32, 40).is_none() && tiles::Layers::new(40, 32).is_none());
        for (c, h) in [(128, 512), (32, 96)] {
            // Nothing to test on a CPU without them.
            if let Some(layers) = tiles::Layers::new(c, h) {
                // The inputs have 8 bits of precision.
                check(FeedForward::Tiles(layers), c, h, true, 5e-3);
            }
        }
    }
}
