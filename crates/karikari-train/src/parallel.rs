//! Zero-dependency multi-core data-parallel gradient accumulation via `std::thread::scope`.
//!
//! Splits a mini-batch into deterministic contiguous shards across worker threads,
//! computes per-shard losses and gradients independently with zero lock contention,
//! and reduces results in fixed ascending shard order for deterministic reproducibility.

use std::thread;

/// Aggregated result of a data-parallel mini-batch forward/backward pass.
#[derive(Debug, Clone)]
pub struct ParallelGradResult {
    pub loss: f32,
    pub grads: Vec<f32>,
    pub sample_count: usize,
}

/// Returns the default number of worker threads based on host parallelism.
#[optimize(size)]
pub fn default_num_threads() -> usize {
    thread::available_parallelism().map(std::num::NonZeroUsize::get).unwrap_or(1)
}

/// Splits `samples` across up to `num_threads` scoped threads, running
/// `worker_fn(shard, &mut local_grads) -> f32` (which accumulates gradients into
/// `local_grads` and returns the sum of per-sample losses over `shard`).
///
/// Shards are reduced in ascending shard index order (`0..active_threads`).
/// If `average` is `true`, both `loss` and `grads` are divided by `samples.len()`.
#[optimize(speed)]
pub fn accumulate_gradients<T, F>(
    samples: &[T],
    grad_len: usize,
    num_threads: usize,
    average: bool,
    worker_fn: F,
) -> ParallelGradResult
where
    T: Sync,
    F: Fn(&[T], &mut [f32]) -> f32 + Sync,
{
    let n = samples.len();
    if n == 0 {
        return ParallelGradResult { loss: 0.0, grads: vec![0.0; grad_len], sample_count: 0 };
    }

    let active_threads = num_threads.max(1).min(n);

    let (total_loss, mut total_grads) = if active_threads == 1 {
        let mut grads = vec![0.0f32; grad_len];
        let loss = worker_fn(samples, &mut grads) as f64;
        (loss, grads)
    } else {
        let shard_results: Vec<(f32, Vec<f32>)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(active_threads);
            let wf = &worker_fn;
            for tid in 0..active_threads {
                let start = (tid * n) / active_threads;
                let end = ((tid + 1) * n) / active_threads;
                let shard = &samples[start..end];
                handles.push(s.spawn(move || {
                    let mut local_grads = vec![0.0f32; grad_len];
                    let local_loss = wf(shard, &mut local_grads);
                    (local_loss, local_grads)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("data-parallel worker thread panicked"))
                .collect()
        });

        let mut total_loss = 0.0f64;
        let mut total_grads = vec![0.0f32; grad_len];
        // Deterministic ascending shard order reduction.
        for (shard_loss, shard_grads) in shard_results {
            total_loss += shard_loss as f64;
            for i in 0..grad_len {
                total_grads[i] += shard_grads[i];
            }
        }
        (total_loss, total_grads)
    };

    if average {
        let inv_n = 1.0 / (n as f32);
        for g in &mut total_grads {
            *g *= inv_n;
        }
        ParallelGradResult {
            loss: (total_loss / (n as f64)) as f32,
            grads: total_grads,
            sample_count: n,
        }
    } else {
        ParallelGradResult { loss: total_loss as f32, grads: total_grads, sample_count: n }
    }
}

/// Orders a batch so that the equal contiguous shards of [`accumulate_gradients`] hold about the same
/// amount of work: the longest samples are dealt out to the shards back and forth.
pub fn balance<T>(mut batch: Vec<T>, num_threads: usize, size: impl Fn(&T) -> usize) -> Vec<T> {
    let shards = num_threads.clamp(1, batch.len().max(1));
    batch.sort_by_key(|s| std::cmp::Reverse(size(s)));
    let mut dealt: Vec<Vec<T>> = (0..shards).map(|_| Vec::new()).collect();
    for (i, sample) in batch.into_iter().enumerate() {
        let at = i % (2 * shards);
        dealt[at.min(2 * shards - 1 - at)].push(sample);
    }
    dealt.into_iter().flatten().collect()
}

/// Convenience wrapper for stateful per-worker models/scratch buffers (e.g. cloned
/// `LoopedConvNeXtBlock` or `RgLru`), calling `init_worker()` once per thread and
/// `step_sample(&mut state, sample, &mut local_grads) -> f32` for each sample in its shard.
#[optimize(speed)]
pub fn accumulate_sample_gradients<T, S, Init, Step>(
    samples: &[T],
    grad_len: usize,
    num_threads: usize,
    average: bool,
    init_worker: Init,
    step_sample: Step,
) -> ParallelGradResult
where
    T: Sync,
    Init: Fn() -> S + Sync,
    Step: Fn(&mut S, &T, &mut [f32]) -> f32 + Sync,
{
    accumulate_gradients(samples, grad_len, num_threads, average, |shard, local_grads| {
        let mut state = init_worker();
        let mut loss_sum = 0.0f64;
        for sample in shard {
            loss_sum += step_sample(&mut state, sample, local_grads) as f64;
        }
        loss_sum as f32
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conv::DepthwiseConv1d;

    #[test]
    fn parallel_gradient_reduction_matches_single_threaded_and_is_deterministic() {
        let seq_len = 8;
        let channels = 4;
        let kernel_size = 3;
        let base_model = DepthwiseConv1d::new(channels, kernel_size, 77);
        let grad_len = base_model.weight.len() + base_model.bias.len();

        let batch: Vec<(Vec<f32>, Vec<f32>)> = (0..13)
            .map(|b| {
                let x: Vec<f32> = (0..seq_len * channels)
                    .map(|i| (((b * 31 + i * 7) % 19) as f32 - 9.0) * 0.125)
                    .collect();
                let y: Vec<f32> = (0..seq_len * channels)
                    .map(|i| (((b * 13 + i * 5) % 17) as f32 - 8.0) * 0.125)
                    .collect();
                (x, y)
            })
            .collect();

        let run = |threads: usize| {
            accumulate_sample_gradients(
                &batch,
                grad_len,
                threads,
                true,
                || base_model.clone(),
                |model, (x, target), local_grads| {
                    model.zero_grad();
                    let mut pred = vec![0.0f32; x.len()];
                    model.forward(x, seq_len, &mut pred);
                    let mut loss = 0.0f32;
                    let mut grad_out = vec![0.0f32; x.len()];
                    for i in 0..x.len() {
                        let d = pred[i] - target[i];
                        loss += 0.5 * d * d;
                        grad_out[i] = d;
                    }
                    let mut grad_x = vec![0.0f32; x.len()];
                    model.backward(x, &grad_out, seq_len, &mut grad_x);

                    let w_len = model.grad_weight.len();
                    for i in 0..w_len {
                        local_grads[i] += model.grad_weight[i];
                    }
                    for i in 0..model.grad_bias.len() {
                        local_grads[w_len + i] += model.grad_bias[i];
                    }
                    loss
                },
            )
        };

        let single = run(1);
        let multi_a = run(4);
        let multi_b = run(4);

        assert_eq!(single.sample_count, 13);
        assert_eq!(multi_a.sample_count, 13);
        // Repeated multi-threaded runs with the same thread count are bit-for-bit identical.
        assert_eq!(multi_a.loss.to_bits(), multi_b.loss.to_bits());
        assert_eq!(multi_a.grads, multi_b.grads);

        // Multi-threaded result matches single-threaded execution.
        assert!(
            (single.loss - multi_a.loss).abs() < 1e-5,
            "loss mismatch: single={}, multi={}",
            single.loss,
            multi_a.loss
        );
        for i in 0..grad_len {
            assert!(
                (single.grads[i] - multi_a.grads[i]).abs() < 1e-5,
                "grad[{i}] mismatch: single={}, multi={}",
                single.grads[i],
                multi_a.grads[i]
            );
        }
    }

    #[test]
    fn parallel_exact_bitwise_match_on_dyadic_gradients() {
        // Using exact binary fractions (multiples of 0.25) verifies zero lost/duplicated samples.
        let samples: Vec<[f32; 4]> = (0..17)
            .map(|i| {
                let v = ((i % 5) as f32 - 2.0) * 0.25;
                [v, v * 2.0, -v, 0.5]
            })
            .collect();

        let single = accumulate_gradients(&samples, 4, 1, false, |shard, grads| {
            let mut l = 0.0f32;
            for s in shard {
                l += s[3];
                for j in 0..4 {
                    grads[j] += s[j];
                }
            }
            l
        });
        let multi = accumulate_gradients(&samples, 4, 4, false, |shard, grads| {
            let mut l = 0.0f32;
            for s in shard {
                l += s[3];
                for j in 0..4 {
                    grads[j] += s[j];
                }
            }
            l
        });

        assert_eq!(single.loss, multi.loss);
        assert_eq!(single.grads, multi.grads);
    }
}
