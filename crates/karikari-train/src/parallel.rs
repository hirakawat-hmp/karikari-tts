//! Gradients of a mini-batch on several cores, with threads of the standard library.
//!
//! Each sample goes to the next core that is free, the longest first, so that no core waits long for another.
//! The gradients of the samples are kept apart and added up in the order of the batch, so the result does not
//! depend on which core took which sample, nor on how many there are.

use std::sync::RwLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::simd;

/// Returns the default number of worker threads based on host parallelism.
#[optimize(size)]
pub fn default_num_threads() -> usize {
    thread::available_parallelism().map(std::num::NonZeroUsize::get).unwrap_or(1)
}

/// What each core works with, such as a copy of the model and its buffers, kept from step to step.
pub struct Workers<S> {
    states: Vec<S>,
    /// The loss and the gradients of each sample of the batch.
    results: Vec<RwLock<(f32, Vec<f32>)>>,
    mean: Vec<f32>,
}

impl<S: Send> Workers<S> {
    pub fn new(threads: usize, grad_len: usize, state: impl Fn() -> S) -> Self {
        let states = (0..threads.max(1)).map(|_| state()).collect();
        Self { states, results: Vec::new(), mean: vec![0.0; grad_len] }
    }

    /// The mean loss of `samples`, and the mean of their gradients.
    ///
    /// Every core runs `begin` on its state, and then `step` on it for each sample that it takes. That adds
    /// the gradients to a slice of zeros and returns the loss. `size` tells about how long a sample takes.
    pub fn mean_gradients<T: Sync>(
        &mut self,
        samples: &[T],
        size: impl Fn(&T) -> usize,
        begin: impl Fn(&mut S) + Sync,
        step: impl Fn(&mut S, &T, &mut [f32]) -> f32 + Sync,
    ) -> (f32, &mut [f32]) {
        let grad_len = self.mean.len();
        while self.results.len() < samples.len() {
            self.results.push(RwLock::new((0.0, vec![0.0; grad_len])));
        }
        let results = &self.results[..samples.len()];
        let mut order: Vec<usize> = (0..samples.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(size(&samples[i])));
        let next = AtomicUsize::new(0);
        let threads = self.states.len();
        thread::scope(|scope| {
            for state in &mut self.states[..threads.min(samples.len())] {
                scope.spawn(|| {
                    begin(state);
                    while let Some(&i) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let mut result = results[i].write().expect("another worker panicked");
                        let (loss, grads) = &mut *result;
                        grads.fill(0.0);
                        *loss = step(state, &samples[i], grads);
                    }
                });
            }
        });

        let share = grad_len.div_ceil(threads).max(1);
        let scale = 1.0 / samples.len().max(1) as f32;
        thread::scope(|scope| {
            for (at, mean) in self.mean.chunks_mut(share).enumerate() {
                scope.spawn(move || {
                    mean.fill(0.0);
                    for result in results {
                        let result = result.read().expect("a worker panicked");
                        simd::add(mean, &result.1[at * share..][..mean.len()]);
                    }
                    mean.iter_mut().for_each(|g| *g *= scale);
                });
            }
        });
        let loss: f64 = results.iter().map(|r| r.read().expect("a worker panicked").0 as f64).sum();
        ((loss * scale as f64) as f32, &mut self.mean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mean_is_the_same_on_any_number_of_cores() {
        let samples: Vec<usize> = (0..17).collect();
        let run = |threads: usize| {
            let mut workers = Workers::new(threads, 5, || 0.0f32);
            // The second batch is shorter and must not see anything of the first.
            [&samples[..], &samples[..3]].map(|samples| {
                let (loss, grads) = workers.mean_gradients(
                    samples,
                    |&s| s % 5,
                    |factor| *factor = 0.1,
                    |factor, &s, grads| {
                        for (i, g) in grads.iter_mut().enumerate() {
                            *g += *factor * (s * 5 + i) as f32;
                        }
                        s as f32
                    },
                );
                (loss, grads.to_vec())
            })
        };
        let single = run(1);
        assert_eq!((single[0].0, single[1].0), (8.0, 1.0));
        for (i, g) in single[0].1.iter().enumerate() {
            assert!((g - 0.1 * (40 + i) as f32).abs() < 1e-5);
        }
        for threads in [2, 4, 32] {
            assert_eq!(run(threads), single);
        }
    }

    #[test]
    fn an_empty_batch_has_no_gradient() {
        let mut workers = Workers::new(3, 2, || ());
        let (loss, grads) = workers.mean_gradients(&[0u8; 0], |_| 0, |_| (), |_, _, _| 1.0);
        assert_eq!((loss, &*grads), (0.0, &[0.0, 0.0][..]));
    }
}
