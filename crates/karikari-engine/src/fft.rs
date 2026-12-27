//! Pure `#![no_std]` + `alloc` radix-2 complex and real FFT / IFFT.
//!
//! Designed for zero external dependencies and zero per-frame allocations inside
//! the Source-Filter vocoder (`N = 256` and `N = 512`, and any power-of-two size).

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::TAU;
use core::ops::{Add, Mul, Sub};

use crate::math::sincosf;

/// Single-precision complex number.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex {
    pub re: f32,
    pub im: f32,
}

impl Complex {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    /// Constructs `mag * exp(i * phase)`.
    #[inline]
    #[optimize(speed)]
    pub fn from_polar(mag: f32, phase: f32) -> Self {
        let (s, c) = sincosf(phase);
        Self { re: mag * c, im: mag * s }
    }

    #[inline]
    pub const fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    #[inline]
    pub fn norm_sqr(self) -> f32 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self { re: self.re * s, im: self.im * s }
    }
}

impl Add for Complex {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self { re: self.re + rhs.re, im: self.im + rhs.im }
    }
}

impl Sub for Complex {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self { re: self.re - rhs.re, im: self.im - rhs.im }
    }
}

impl Mul for Complex {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self { re: self.re * rhs.re - self.im * rhs.im, im: self.re * rhs.im + self.im * rhs.re }
    }
}

/// Precomputed radix-2 Cooley-Tukey complex FFT / IFFT plan.
pub struct Radix2Fft {
    n: usize,
    bit_rev: Vec<usize>,
    /// Forward twiddles `W_len^k = exp(-i * 2*pi*k / len)` for `k in 0..len/2`, of each stage from
    /// `len = 4` one after another, so that a stage reads them in order.
    twiddles: Vec<Complex>,
}

impl Radix2Fft {
    /// Creates a new complex FFT plan for power-of-two length `n` (`n >= 2`).
    #[optimize(size)]
    pub fn new(n: usize) -> Self {
        assert!(n >= 2 && n.is_power_of_two(), "FFT size must be a power of two >= 2");
        let log_n = n.trailing_zeros();
        let mut bit_rev = vec![0usize; n];
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - log_n);
        }

        let mut twiddles = Vec::with_capacity(n);
        let mut len = 4usize;
        while len <= n {
            for k in 0..len / 2 {
                let (s, c) = sincosf(-TAU * k as f32 / len as f32);
                twiddles.push(Complex::new(c, s));
            }
            len <<= 1;
        }

        Self { n, bit_rev, twiddles }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Computes the in-place forward complex DFT (`X[k] = sum_n x[n] exp(-i 2pi k n / N)`).
    #[optimize(speed)]
    pub fn fft(&self, buf: &mut [Complex]) {
        self.transform::<false>(buf);
    }

    /// Computes the in-place normalized inverse complex DFT
    /// (`x[n] = (1/N) sum_k X[k] exp(+i 2pi k n / N)`).
    #[optimize(speed)]
    pub fn ifft(&self, buf: &mut [Complex]) {
        self.transform::<true>(buf);
        let inv_n = 1.0f32 / (self.n as f32);
        for v in buf.iter_mut() {
            v.re *= inv_n;
            v.im *= inv_n;
        }
    }

    #[optimize(speed)]
    fn transform<const INVERSE: bool>(&self, buf: &mut [Complex]) {
        let n = self.n;
        assert_eq!(buf.len(), n, "FFT buffer length mismatch");

        for (i, &j) in self.bit_rev.iter().enumerate() {
            if i < j {
                buf.swap(i, j);
            }
        }

        for pair in buf.as_chunks_mut::<2>().0 {
            *pair = [pair[0] + pair[1], pair[0] - pair[1]];
        }
        let mut twiddles = &self.twiddles[..];
        let mut half = 2usize;
        while half < n {
            let (stage, rest) = twiddles.split_at(half);
            for block in buf.chunks_exact_mut(2 * half) {
                let (low, high) = block.split_at_mut(half);
                butterflies::<INVERSE>(low, high, stage);
            }
            twiddles = rest;
            half *= 2;
        }
    }
}

#[inline(never)]
#[optimize(speed)]
fn butterflies<const INVERSE: bool>(
    low: &mut [Complex],
    high: &mut [Complex],
    twiddles: &[Complex],
) {
    for ((low, high), w) in low.iter_mut().zip(high).zip(twiddles) {
        let w = if INVERSE { w.conj() } else { *w };
        let (u, v) = (*low, *high * w);
        (*low, *high) = (u + v, u - v);
    }
}

/// Precomputed real-input FFT / IRFFT plan using a half-size complex FFT.
///
/// Supports any power-of-two size `n >= 4` (including `256` and `512`).
pub struct RealFft {
    n: usize,
    half_fft: Radix2Fft,
    /// Unpack twiddles `W_n^k = exp(-i * 2*pi*k / n)` for `k in 0..n/2`.
    unpack_twiddles: Vec<Complex>,
}

impl RealFft {
    /// Creates a real FFT plan for power-of-two length `n` (`n >= 4`).
    #[optimize(size)]
    pub fn new(n: usize) -> Self {
        assert!(n >= 4 && n.is_power_of_two(), "Real FFT size must be a power of two >= 4");
        let m = n / 2;
        let half_fft = Radix2Fft::new(m);
        let mut unpack_twiddles = Vec::with_capacity(m);
        let inv_n = 1.0f32 / (n as f32);
        for k in 0..m {
            let angle = -TAU * (k as f32) * inv_n;
            let (s, c) = sincosf(angle);
            unpack_twiddles.push(Complex::new(c, s));
        }
        Self { n, half_fft, unpack_twiddles }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Number of complex spectrum bins (`n / 2 + 1`).
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.n / 2 + 1
    }

    /// Required complex scratch slice length (`n / 2`).
    #[inline]
    pub fn scratch_len(&self) -> usize {
        self.n / 2
    }

    /// Computes forward real FFT without heap allocation using caller-provided scratch.
    #[optimize(speed)]
    pub fn rfft_with_scratch(
        &self,
        input: &[f32],
        scratch: &mut [Complex],
        output: &mut [Complex],
    ) {
        let m = self.n / 2;
        assert_eq!(input.len(), self.n, "rfft input length mismatch");
        assert_eq!(scratch.len(), m, "rfft scratch length mismatch");
        assert_eq!(output.len(), m + 1, "rfft output length mismatch");

        for k in 0..m {
            scratch[k] = Complex::new(input[2 * k], input[2 * k + 1]);
        }
        self.half_fft.fft(scratch);

        // DC and Nyquist bins.
        let z0 = scratch[0];
        output[0] = Complex::new(z0.re + z0.im, 0.0);
        output[m] = Complex::new(z0.re - z0.im, 0.0);

        for k in 1..m {
            let z1 = scratch[k];
            let z2 = scratch[m - k].conj();
            let even = Complex::new(0.5 * (z1.re + z2.re), 0.5 * (z1.im + z2.im));
            let odd = Complex::new(0.5 * (z1.im - z2.im), -0.5 * (z1.re - z2.re));
            output[k] = even + self.unpack_twiddles[k] * odd;
        }
    }

    /// Computes normalized inverse real FFT without heap allocation using caller-provided scratch.
    #[optimize(speed)]
    pub fn irfft_with_scratch(
        &self,
        spectrum: &[Complex],
        scratch: &mut [Complex],
        output: &mut [f32],
    ) {
        let m = self.n / 2;
        assert_eq!(spectrum.len(), m + 1, "irfft spectrum length mismatch");
        assert_eq!(scratch.len(), m, "irfft scratch length mismatch");
        assert_eq!(output.len(), self.n, "irfft output length mismatch");

        scratch[0] = Complex::new(
            0.5 * (spectrum[0].re + spectrum[m].re),
            0.5 * (spectrum[0].re - spectrum[m].re),
        );

        for k in 1..m {
            let x1 = spectrum[k];
            let x2 = spectrum[m - k].conj();
            let even = Complex::new(0.5 * (x1.re + x2.re), 0.5 * (x1.im + x2.im));
            let diff = Complex::new(0.5 * (x1.re - x2.re), 0.5 * (x1.im - x2.im));
            let odd = self.unpack_twiddles[k].conj() * diff;
            // Z[k] = E[k] + i * O[k]
            scratch[k] = Complex::new(even.re - odd.im, even.im + odd.re);
        }

        self.half_fft.ifft(scratch);
        for k in 0..m {
            output[2 * k] = scratch[k].re;
            output[2 * k + 1] = scratch[k].im;
        }
    }

    /// Convenience allocating forward real FFT.
    #[optimize(size)]
    pub fn rfft(&self, input: &[f32], output: &mut [Complex]) {
        let mut scratch = vec![Complex::ZERO; self.scratch_len()];
        self.rfft_with_scratch(input, &mut scratch, output);
    }

    /// Convenience allocating inverse real FFT.
    #[optimize(size)]
    pub fn irfft(&self, spectrum: &[Complex], output: &mut [f32]) {
        let mut scratch = vec![Complex::ZERO; self.scratch_len()];
        self.irfft_with_scratch(spectrum, &mut scratch, output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{cosf, sinf};

    #[test]
    fn complex_fft_matches_naive_dft() {
        let n = 32;
        let plan = Radix2Fft::new(n);
        let input: Vec<Complex> = (0..n)
            .map(|i| {
                let t = i as f32;
                Complex::new(sinf(t * 0.7) + 0.3 * cosf(t * 1.9), cosf(t * 0.4) - 0.5)
            })
            .collect();

        let mut fast = input.clone();
        plan.fft(&mut fast);

        for (k, &got) in fast.iter().enumerate() {
            let mut sum = Complex::ZERO;
            for (m, &x) in input.iter().enumerate() {
                let angle = -TAU * ((k * m) as f32) / (n as f32);
                let (s, c) = sincosf(angle);
                sum = sum + x * Complex::new(c, s);
            }
            assert!(
                (got.re - sum.re).abs() < 1e-4 && (got.im - sum.im).abs() < 1e-4,
                "bin {k}: fast={got:?}, dft={sum:?}",
            );
        }
    }

    #[test]
    fn complex_fft_roundtrip_and_parseval() {
        for &n in &[256usize, 512usize] {
            let plan = Radix2Fft::new(n);
            let orig: Vec<Complex> = (0..n)
                .map(|i| {
                    let t = (i as f32) * 0.13;
                    Complex::new(sinf(t) * 0.8 + cosf(t * 3.1) * 0.2, cosf(t * 0.7) * 0.5)
                })
                .collect();

            let time_energy: f32 = orig.iter().map(|c| c.norm_sqr()).sum();

            let mut buf = orig.clone();
            plan.fft(&mut buf);

            let freq_energy: f32 = buf.iter().map(|c| c.norm_sqr()).sum::<f32>() / (n as f32);
            let rel_energy_err = (time_energy - freq_energy).abs() / time_energy;
            assert!(
                rel_energy_err < 1e-5,
                "Parseval mismatch for N={n}: time={time_energy}, freq={freq_energy}"
            );

            plan.ifft(&mut buf);
            for (i, (a, b)) in buf.iter().zip(&orig).enumerate() {
                assert!(
                    (a.re - b.re).abs() < 1e-5 && (a.im - b.im).abs() < 1e-5,
                    "round-trip mismatch at N={n}, i={i}: got={a:?}, orig={b:?}"
                );
            }
        }
    }

    #[test]
    fn real_fft_roundtrip_parseval_and_complex_equivalence() {
        for &n in &[256usize, 512usize] {
            let rplan = RealFft::new(n);
            let cplan = Radix2Fft::new(n);

            let signal: Vec<f32> = (0..n)
                .map(|i| {
                    let t = (i as f32) * 0.091;
                    0.7 * sinf(t) + 0.35 * cosf(t * 4.3) - 0.2 * sinf(t * 11.7)
                })
                .collect();

            let mut spec = vec![Complex::ZERO; rplan.spectrum_len()];
            rplan.rfft(&signal, &mut spec);

            // Compare against full complex FFT.
            let mut cbuf: Vec<Complex> = signal.iter().map(|&v| Complex::new(v, 0.0)).collect();
            cplan.fft(&mut cbuf);
            for k in 0..=n / 2 {
                assert!(
                    (spec[k].re - cbuf[k].re).abs() < 1e-4
                        && (spec[k].im - cbuf[k].im).abs() < 1e-4,
                    "rfft vs cfft mismatch at N={n}, k={k}: {:?} vs {:?}",
                    spec[k],
                    cbuf[k]
                );
            }

            // Parseval energy conservation for one-sided real spectrum.
            let time_energy: f32 = signal.iter().map(|&v| v * v).sum();
            let mut freq_sum = spec[0].norm_sqr() + spec[n / 2].norm_sqr();
            for bin in &spec[1..n / 2] {
                freq_sum += 2.0 * bin.norm_sqr();
            }
            let freq_energy = freq_sum / (n as f32);
            let rel_err = (time_energy - freq_energy).abs() / time_energy;
            assert!(
                rel_err < 1e-5,
                "Real Parseval mismatch for N={n}: time={time_energy}, freq={freq_energy}"
            );

            // Round-trip IRFFT.
            let mut recon = vec![0.0f32; n];
            rplan.irfft(&spec, &mut recon);
            for (i, (&got, &want)) in recon.iter().zip(&signal).enumerate() {
                assert!(
                    (got - want).abs() < 1e-5,
                    "irfft round-trip mismatch at N={n}, i={i}: got={got}, want={want}"
                );
            }
        }
    }
}
