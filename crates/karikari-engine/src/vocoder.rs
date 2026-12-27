//! Zero-dependency `#![no_std]` + `alloc` Source-Filter vocoder (`chibi-tts` spec).
//!
//! Synthesizes 24 kHz mono waveforms from 135-dimensional per-frame acoustic parameters:
//! - Harmonic branch (`SYNTH_FFT = 512`, `SYNTH_HOP = 128`, 2 subframes/frame):
//!   band-limited Dirichlet pulse train filtered by liftered causal (80) + anticausal (16)
//!   cepstral response with adjacent-frame midpoint interpolation and per-subframe gain offsets.
//! - Noise branch (`NOISE_FFT = 256`, `NOISE_HOP = 64`, 4 subframes/frame):
//!   deterministic Gaussian white noise (xorshift64* + Box-Muller) filtered by liftered
//!   causal (32) cepstral response with per-subframe gain offsets.

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::{PI, TAU};

use karikari_core::{
    ACOUSTIC_DIM, CEP_ANTI, CEP_CAUSAL, F0_MAX, F0_MIN, HARMONIC_DIM, HARMONIC_LIMIT,
    HARMONIC_STEPS, HOP_LENGTH, NOISE_CEP, NOISE_FFT, NOISE_HOP, NOISE_STEPS, PITCH_REF_HZ,
    SAMPLE_RATE, SYNTH_FFT, SYNTH_HOP,
};

use crate::fft::{Complex, RealFft};
use crate::math::{cosf, exp_lane, expf, ln_lane, lnf, sincos_lane, sqrt_lane};

/// Fixed-point phase accumulator resolution (`1 << 24 = 16,777,216` steps per cycle).
pub const PHASE_STEPS: u32 = 1 << 24;
const PHASE_MASK: u32 = PHASE_STEPS - 1;

/// Default peak ceiling used by [`Vocoder::synthesize`].
pub const DEFAULT_PEAK_LIMIT: f32 = 0.99;

/// Minimum log-magnitude clamp inside [`cepstrum_response`].
const LOG_MAG_MIN: f32 = -14.0;
/// Maximum log-magnitude clamp inside [`cepstrum_response`].
const LOG_MAG_MAX: f32 = 6.0;

/// Converts normalized log-F0 (`ln(f0 / PITCH_REF_HZ)`) into Hz clamped to `[F0_MIN, F0_MAX]`.
#[inline]
#[optimize(speed)]
pub fn decode_log_f0(log_f0: f32) -> f32 {
    if !log_f0.is_finite() {
        return PITCH_REF_HZ;
    }
    let hz = PITCH_REF_HZ * expf(log_f0.clamp(-4.0, 4.0));
    hz.clamp(F0_MIN, F0_MAX)
}

/// Converts fundamental frequency in Hz to normalized log-F0 (`ln(f0 / PITCH_REF_HZ)`).
#[inline]
#[optimize(size)]
pub fn encode_log_f0(f0_hz: f32) -> f32 {
    lnf(f0_hz.clamp(F0_MIN, F0_MAX) / PITCH_REF_HZ)
}

/// Generates a causal cepstral lifter table: `scale[0] = 2.0`,
/// `scale[k] = 1.0 / (1.0 + k / 4.0)` for `k >= 1`.
#[optimize(size)]
pub fn build_causal_lifter(len: usize) -> Vec<f32> {
    let mut lifter = Vec::with_capacity(len);
    for k in 0..len {
        if k == 0 {
            lifter.push(2.0);
        } else {
            lifter.push(1.0 / (1.0 + (k as f32) * 0.25));
        }
    }
    lifter
}

/// Generates an anticausal cepstral lifter table for quefrencies `k = 1..=len`:
/// `scale[i] = 1.0 / (1.0 + (i + 1) / 4.0)`.
#[optimize(size)]
pub fn build_anti_lifter(len: usize) -> Vec<f32> {
    let mut lifter = Vec::with_capacity(len);
    for k in 1..=len {
        lifter.push(1.0 / (1.0 + (k as f32) * 0.25));
    }
    lifter
}

/// Generates a periodic Hann window of length `n`: `0.5 * (1 - cos(2*pi*i / n))`.
#[optimize(size)]
pub fn hann_window(n: usize) -> Vec<f32> {
    let mut win = Vec::with_capacity(n);
    let inv_n = 1.0f32 / (n as f32);
    for i in 0..n {
        win.push(0.5 * (1.0 - cosf(TAU * (i as f32) * inv_n)));
    }
    win
}

/// Generates a band-limited harmonic pulse train with log-domain F0 interpolation,
/// fixed-point phase carry (`PHASE_STEPS = 1 << 24`), closed-form Dirichlet harmonic
/// summation + fractional top-harmonic fade, and `sqrt(2.0 / harmonics)` RMS normalization.
///
/// Frames with `f0_hz <= 0.0` (or non-finite) emit zero samples safely.
#[optimize(speed)]
pub fn pulse_train(f0_hz: &[f32], sample_rate: f32, hop: usize, harmonic_limit: f32) -> Vec<f32> {
    let num_frames = f0_hz.len();
    if num_frames == 0 || hop == 0 || sample_rate <= 0.0 {
        return Vec::new();
    }

    let total_samples = num_frames * hop;
    let mut out = vec![0.0f32; total_samples];
    let inv_sr = 1.0f32 / sample_rate;
    let inv_hop = 1.0f32 / (hop as f32);

    let mut phase_acc: u32 = 0;
    let (mut harmonics, mut phases) = (vec![0.0f32; hop], vec![0u32; hop]);

    for (t, frame) in out.chunks_exact_mut(hop).enumerate() {
        let f0_start = f0_hz[t];
        let f0_end = if t + 1 < num_frames { f0_hz[t + 1] } else { f0_start };

        if !f0_start.is_finite() || f0_start <= 0.0 || harmonic_limit <= 0.0 {
            continue;
        }

        let log_start = lnf(f0_start * inv_sr);
        let log_step = if f0_end.is_finite() && f0_end > 0.0 {
            (lnf(f0_end * inv_sr) - log_start) * inv_hop
        } else {
            0.0
        };

        pulse_steps(log_start, log_step, harmonic_limit, &mut harmonics, &mut phases);
        for phase in &mut phases {
            let step = *phase;
            *phase = phase_acc;
            phase_acc = phase_acc.wrapping_add(step) & PHASE_MASK;
        }
        pulse_frame(&harmonics, &phases, frame);
    }

    out
}

/// The number of harmonics below the limit, and the phase step, of each sample of a frame.
#[inline(never)]
#[optimize(speed)]
fn pulse_steps(
    log_start: f32,
    log_step: f32,
    limit: f32,
    harmonics: &mut [f32],
    steps: &mut [u32],
) {
    for ((h, step), i) in harmonics.iter_mut().zip(steps).zip(0i32..) {
        let freq = exp_lane(log_start + i as f32 * log_step);
        *h = limit / freq;
        // Frequencies stop at half the sample rate, where a step is `2^23`.
        *step = lane_to_u32(freq * PHASE_STEPS as f32);
    }
}

/// The nearest integer to `x`, which is at least 0 and at most `2^23`.
#[inline(always)]
fn lane_to_u32(x: f32) -> u32 {
    let x = if x > 8_388_607.0 { 8_388_607.0 } else { x };
    (x + 8_388_608.0).to_bits() & 0x007f_ffff
}

#[inline(never)]
#[optimize(speed)]
fn pulse_frame(harmonics: &[f32], phases: &[u32], out: &mut [f32]) {
    // Angles are in half steps of the phase, where a cycle has `2^25`, so that the high harmonics
    // wrap around without a rounding error.
    const HALF_STEP: f32 = PI / PHASE_STEPS as f32;
    let cos = |half_steps: u32| {
        let wrapped = (half_steps << 7) as i32 >> 7;
        sincos_lane(wrapped as f32 * HALF_STEP).1
    };
    // Folded into the quarters around 0, because the ratio of two sines near a pulse needs both
    // to be precise relative to their small size.
    let sin = |half_steps: u32| {
        const HALF_CYCLE: i32 = PHASE_STEPS as i32;
        let wrapped = (half_steps << 7) as i32 >> 7;
        let folded = if wrapped > HALF_CYCLE / 2 { HALF_CYCLE - wrapped } else { wrapped };
        let folded = if wrapped < -HALF_CYCLE / 2 { -HALF_CYCLE - wrapped } else { folded };
        sincos_lane(folded as f32 * HALF_STEP).0
    };
    for ((y, &h), &phase) in out.iter_mut().zip(harmonics).zip(phases) {
        let below = if h > 0.5 { h - 0.5 } else { 0.0 };
        // For a whole `h` this can be `h - 1`, and then the fade below adds the last one in full.
        let n = lane_to_u32(below);
        let whole = n as i32 as f32;
        let denom = sin(phase);
        let numer = sin(phase.wrapping_mul(2 * n + 1));
        let top = cos(phase.wrapping_mul(2 * n + 2));
        let near_zero = denom.abs() < 1e-7;
        let dirichlet = 0.5 * (numer / if near_zero { 1.0 } else { denom } - 1.0);
        let dirichlet = if near_zero { whole } else { dirichlet };
        *y = (dirichlet + (h - whole) * top) * sqrt_lane(2.0 / if h > 1.0 { h } else { 1.0 });
    }
}

/// Deterministic `xorshift64*` PRNG for reproducible Box-Muller Gaussian white noise.
struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    #[inline]
    #[optimize(size)]
    fn new(seed: u64) -> Self {
        // Avoid the zero absorbing state when caller passes seed = 0.
        let state = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self { state }
    }

    #[inline]
    #[optimize(speed)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Returns a uniform sample strictly inside `(0.0, 1.0)`.
    #[inline]
    #[optimize(speed)]
    fn next_uniform_open01(&mut self) -> f32 {
        let top24 = (self.next_u64() >> 40) as f32;
        (top24 + 0.5) * (1.0 / 16_777_216.0)
    }
}

/// Generates `len` deterministic zero-mean, unit-variance Gaussian white noise samples
/// using `xorshift64*` and the Box-Muller transform.
#[optimize(speed)]
pub fn gaussian_noise(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = XorShift64Star::new(seed);
    let mut out = vec![0.0f32; len];
    let mut uniform = [0.0f32; 128];
    for block in out.chunks_mut(uniform.len()) {
        for u in &mut uniform {
            *u = rng.next_uniform_open01();
        }
        box_muller(&mut uniform);
        block.copy_from_slice(&uniform[..block.len()]);
    }
    out
}

/// Turns pairs of uniform values into pairs of Gaussian ones.
#[inline(never)]
#[optimize(speed)]
fn box_muller(values: &mut [f32; 128]) {
    let (mut a, mut b) = ([0.0f32; 64], [0.0f32; 64]);
    for (i, pair) in values.as_chunks::<2>().0.iter().enumerate() {
        [a[i], b[i]] = *pair;
    }
    for (a, b) in a.iter_mut().zip(&mut b) {
        let r = sqrt_lane(-2.0 * ln_lane(*a));
        let (s, c) = sincos_lane(TAU * *b);
        (*a, *b) = (r * c, r * s);
    }
    for (i, pair) in values.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        *pair = [a[i], b[i]];
    }
}

/// Replaces each log spectrum bin with its complex exponential.
#[inline(never)]
#[optimize(speed)]
fn to_polar(bins: &mut [Complex]) {
    for bin in bins {
        let re = if bin.re < LOG_MAG_MIN { LOG_MAG_MIN } else { bin.re };
        let mag = exp_lane(if re > LOG_MAG_MAX { LOG_MAG_MAX } else { re });
        let (s, c) = sincos_lane(bin.im);
        *bin = Complex::new(mag * c, mag * s);
    }
}

/// Converts unliftered causal and anticausal cepstra into a complex frequency response
/// `H[0..=fft/2]`.
///
/// Layout in the `fft`-length quefrency buffer:
/// - `causal` at `0..causal.len()`
/// - `anti` reversed at `fft - anti.len()..fft` (so `anti[0]` sits at `fft - 1`, quefrency `-1`)
///
/// After real FFT (`C = re + i*im`), each bin is converted to
/// `Complex::from_polar(expf(re.clamp(-14.0, 6.0)), im)`.
#[optimize(speed)]
pub fn cepstrum_response(
    rfft: &RealFft,
    causal: &[f32],
    anti: &[f32],
    time_buf: &mut [f32],
    fft_scratch: &mut [Complex],
    out_response: &mut [Complex],
) {
    let n = rfft.len();
    debug_assert_eq!(time_buf.len(), n);
    debug_assert!(causal.len() + anti.len() <= n);

    time_buf.fill(0.0);
    time_buf[..causal.len()].copy_from_slice(causal);
    for (i, &v) in anti.iter().enumerate() {
        time_buf[n - 1 - i] = v;
    }

    rfft.rfft_with_scratch(time_buf, fft_scratch, out_response);
    to_polar(out_response);
}

/// Scales `samples` down uniformly if any sample exceeds `peak` in magnitude,
/// and replaces any non-finite samples with `0.0`.
#[optimize(speed)]
pub fn limit_peak(samples: &mut [f32], peak: f32) {
    let mut max_abs = 0.0f32;
    for s in samples.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        } else {
            let a = s.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    if max_abs > peak && peak > 0.0 {
        let scale = peak / max_abs;
        for s in samples.iter_mut() {
            *s *= scale;
        }
    }
}

/// Reusable Source-Filter vocoder holding precomputed FFT plans, Hann windows, and lifters.
pub struct Vocoder {
    harmonic_fft: RealFft,
    noise_fft: RealFft,
    harmonic_window: Vec<f32>,
    noise_window: Vec<f32>,
    causal_lifter: Vec<f32>,
    anti_lifter: Vec<f32>,
    noise_lifter: Vec<f32>,
}

impl Default for Vocoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vocoder {
    /// Constructs a vocoder with precomputed 512/256 real FFT plans, Hann windows, and lifters.
    #[optimize(size)]
    pub fn new() -> Self {
        Self {
            harmonic_fft: RealFft::new(SYNTH_FFT),
            noise_fft: RealFft::new(NOISE_FFT),
            harmonic_window: hann_window(SYNTH_FFT),
            noise_window: hann_window(NOISE_FFT),
            causal_lifter: build_causal_lifter(CEP_CAUSAL),
            anti_lifter: build_anti_lifter(CEP_ANTI),
            noise_lifter: build_causal_lifter(NOISE_CEP),
        }
    }

    /// Synthesizes 24 kHz mono audio from a sequence of 135-dim acoustic frames.
    ///
    /// Frame layout (`ACOUSTIC_DIM = 135`):
    /// - `0..80`: harmonic causal cepstrum
    /// - `80..96`: harmonic anticausal cepstrum
    /// - `96..98`: harmonic subframe log-gain offsets (2 subframes/frame)
    /// - `98..130`: noise causal cepstrum
    /// - `130..134`: noise subframe log-gain offsets (4 subframes/frame)
    /// - `134`: normalized log-F0 (`ln(f0_hz / 200.0)`)
    #[optimize(size)]
    pub fn synthesize(&self, frames: &[[f32; ACOUSTIC_DIM]], seed: u64) -> Vec<f32> {
        if frames.is_empty() {
            return Vec::new();
        }
        let f0_hz: Vec<f32> =
            frames.iter().map(|frame| decode_log_f0(frame[ACOUSTIC_DIM - 1])).collect();
        self.synthesize_with_f0_hz(frames, &f0_hz, seed)
    }

    /// Synthesizes 24 kHz mono audio from a flat row-major slice of length
    /// `num_frames * ACOUSTIC_DIM`.
    #[optimize(size)]
    pub fn synthesize_flat(&self, params: &[f32], num_frames: usize, seed: u64) -> Vec<f32> {
        assert_eq!(
            params.len(),
            num_frames * ACOUSTIC_DIM,
            "flat acoustic parameter buffer length mismatch"
        );
        let mut frames = Vec::with_capacity(num_frames);
        for t in 0..num_frames {
            let mut frame = [0.0f32; ACOUSTIC_DIM];
            frame.copy_from_slice(&params[t * ACOUSTIC_DIM..(t + 1) * ACOUSTIC_DIM]);
            frames.push(frame);
        }
        self.synthesize(&frames, seed)
    }

    /// Synthesizes 24 kHz mono audio using explicit per-frame F0 values in Hz
    /// (`<= 0.0` disables harmonic excitation for that frame).
    #[optimize(speed)]
    pub fn synthesize_with_f0_hz(
        &self,
        frames: &[[f32; ACOUSTIC_DIM]],
        f0_hz: &[f32],
        seed: u64,
    ) -> Vec<f32> {
        let num_frames = frames.len();
        assert_eq!(f0_hz.len(), num_frames, "f0_hz length mismatch");
        if num_frames == 0 {
            return Vec::new();
        }

        let n_samples = num_frames * HOP_LENGTH;
        let pulse = pulse_train(f0_hz, SAMPLE_RATE as f32, HOP_LENGTH, HARMONIC_LIMIT);
        let noise = gaussian_noise(n_samples, seed);

        let mut out = self.filter_harmonic(&pulse, frames);
        let noise_out = self.filter_noise(&noise, frames);

        for (y, n) in out.iter_mut().zip(noise_out.iter()) {
            *y += *n;
        }
        limit_peak(&mut out, DEFAULT_PEAK_LIMIT);
        out
    }

    /// Harmonic centered STFT/ISTFT filter (`SYNTH_FFT = 512`, `SYNTH_HOP = 128`, 4x OLA).
    #[optimize(speed)]
    fn filter_harmonic(&self, excitation: &[f32], frames: &[[f32; ACOUSTIC_DIM]]) -> Vec<f32> {
        let num_frames = frames.len();
        let n_samples = excitation.len();
        let fft = SYNTH_FFT;
        let hop = SYNTH_HOP;
        let half = fft / 2;
        let num_subframes = num_frames * HARMONIC_STEPS;

        // Centered STFT padding: `fft/2` leading zeros + signal + `fft/2` trailing zero pad.
        let padded_len = n_samples + fft;
        let mut padded = vec![0.0f32; padded_len];
        padded[half..half + n_samples].copy_from_slice(excitation);

        let mut ola = vec![0.0f32; padded_len];
        let mut win_norm = vec![0.0f32; padded_len];

        let mut causal = [0.0f32; CEP_CAUSAL];
        let mut anti = [0.0f32; CEP_ANTI];
        let mut cep_buf = vec![0.0f32; fft];
        let mut frame_buf = vec![0.0f32; fft];
        let mut fft_scratch = vec![Complex::ZERO; self.harmonic_fft.scratch_len()];
        let mut resp = vec![Complex::ZERO; self.harmonic_fft.spectrum_len()];
        let mut spec = vec![Complex::ZERO; self.harmonic_fft.spectrum_len()];

        for m in 0..=num_subframes {
            let (t, sub) = if m < num_subframes {
                (m / HARMONIC_STEPS, m % HARMONIC_STEPS)
            } else {
                (num_frames - 1, HARMONIC_STEPS - 1)
            };

            let cur = &frames[t];
            if sub == 0 {
                for k in 0..CEP_CAUSAL {
                    causal[k] = cur[k] * self.causal_lifter[k];
                }
                for k in 0..CEP_ANTI {
                    anti[k] = cur[CEP_CAUSAL + k] * self.anti_lifter[k];
                }
                causal[0] += cur[CEP_CAUSAL + CEP_ANTI];
            } else {
                let next = &frames[(t + 1).min(num_frames - 1)];
                for k in 0..CEP_CAUSAL {
                    causal[k] = 0.5 * (cur[k] + next[k]) * self.causal_lifter[k];
                }
                for k in 0..CEP_ANTI {
                    anti[k] =
                        0.5 * (cur[CEP_CAUSAL + k] + next[CEP_CAUSAL + k]) * self.anti_lifter[k];
                }
                causal[0] += cur[CEP_CAUSAL + CEP_ANTI + 1];
            }

            cepstrum_response(
                &self.harmonic_fft,
                &causal,
                &anti,
                &mut cep_buf,
                &mut fft_scratch,
                &mut resp,
            );

            let offset = m * hop;
            for i in 0..fft {
                frame_buf[i] = padded[offset + i] * self.harmonic_window[i];
            }
            self.harmonic_fft.rfft_with_scratch(&frame_buf, &mut fft_scratch, &mut spec);
            for (s, &h) in spec.iter_mut().zip(resp.iter()) {
                *s = *s * h;
            }
            self.harmonic_fft.irfft_with_scratch(&spec, &mut fft_scratch, &mut frame_buf);

            for i in 0..fft {
                let w = self.harmonic_window[i];
                ola[offset + i] += frame_buf[i] * w;
                win_norm[offset + i] += w * w;
            }
        }

        let mut out = vec![0.0f32; n_samples];
        for i in 0..n_samples {
            let denom = win_norm[half + i];
            out[i] = if denom > 1e-8 { ola[half + i] / denom } else { 0.0 };
        }
        out
    }

    /// Noise centered STFT/ISTFT filter (`NOISE_FFT = 256`, `NOISE_HOP = 64`, 4x OLA).
    #[optimize(speed)]
    fn filter_noise(&self, excitation: &[f32], frames: &[[f32; ACOUSTIC_DIM]]) -> Vec<f32> {
        let num_frames = frames.len();
        let n_samples = excitation.len();
        let fft = NOISE_FFT;
        let hop = NOISE_HOP;
        let half = fft / 2;
        let num_subframes = num_frames * NOISE_STEPS;

        let padded_len = n_samples + fft;
        let mut padded = vec![0.0f32; padded_len];
        padded[half..half + n_samples].copy_from_slice(excitation);

        let mut ola = vec![0.0f32; padded_len];
        let mut win_norm = vec![0.0f32; padded_len];

        let mut causal = [0.0f32; NOISE_CEP];
        let mut cep_buf = vec![0.0f32; fft];
        let mut frame_buf = vec![0.0f32; fft];
        let mut fft_scratch = vec![Complex::ZERO; self.noise_fft.scratch_len()];
        let mut resp = vec![Complex::ZERO; self.noise_fft.spectrum_len()];
        let mut spec = vec![Complex::ZERO; self.noise_fft.spectrum_len()];

        for m in 0..=num_subframes {
            let (t, sub) = if m < num_subframes {
                (m / NOISE_STEPS, m % NOISE_STEPS)
            } else {
                (num_frames - 1, NOISE_STEPS - 1)
            };

            let cur = &frames[t];
            for k in 0..NOISE_CEP {
                causal[k] = cur[HARMONIC_DIM + k] * self.noise_lifter[k];
            }
            causal[0] += cur[HARMONIC_DIM + NOISE_CEP + sub];

            cepstrum_response(
                &self.noise_fft,
                &causal,
                &[],
                &mut cep_buf,
                &mut fft_scratch,
                &mut resp,
            );

            let offset = m * hop;
            for i in 0..fft {
                frame_buf[i] = padded[offset + i] * self.noise_window[i];
            }
            self.noise_fft.rfft_with_scratch(&frame_buf, &mut fft_scratch, &mut spec);
            for (s, &h) in spec.iter_mut().zip(resp.iter()) {
                *s = *s * h;
            }
            self.noise_fft.irfft_with_scratch(&spec, &mut fft_scratch, &mut frame_buf);

            for i in 0..fft {
                let w = self.noise_window[i];
                ola[offset + i] += frame_buf[i] * w;
                win_norm[offset + i] += w * w;
            }
        }

        let mut out = vec![0.0f32; n_samples];
        for i in 0..n_samples {
            let denom = win_norm[half + i];
            out[i] = if denom > 1e-8 { ola[half + i] / denom } else { 0.0 };
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{roundf, sqrtf};

    fn silent_frame(f0_hz: f32) -> [f32; ACOUSTIC_DIM] {
        let mut frame = [0.0f32; ACOUSTIC_DIM];
        // causal_lifter[0] = 2.0 => -7.0 * 2.0 = -14.0 (clamped floor, ~-121 dB)
        frame[0] = -7.0;
        frame[HARMONIC_DIM] = -7.0;
        frame[ACOUSTIC_DIM - 1] = encode_log_f0(f0_hz);
        frame
    }

    fn voiced_vowel_frame(f0_hz: f32) -> [f32; ACOUSTIC_DIM] {
        let mut frame = silent_frame(f0_hz);
        // Audible harmonic energy + vowel-like low-quefrency formant shaping.
        frame[0] = -1.2;
        frame[1] = 0.7;
        frame[2] = 0.5;
        frame[3] = -0.35;
        frame[4] = 0.25;
        frame[CEP_CAUSAL] = 0.1; // slight anticausal phase tilt
        frame
    }

    fn unvoiced_noise_frame() -> [f32; ACOUSTIC_DIM] {
        let mut frame = silent_frame(200.0);
        // Silent harmonic branch; audible fricative-like high-frequency noise branch.
        frame[HARMONIC_DIM] = -1.0;
        frame[HARMONIC_DIM + 1] = -0.6;
        frame[HARMONIC_DIM + 2] = 0.25;
        frame
    }

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
        sqrtf(sum_sq / (samples.len() as f32))
    }

    fn normalized_autocorr(samples: &[f32], lag: usize) -> f32 {
        let n = samples.len() - lag;
        let mut num = 0.0f32;
        let mut e1 = 0.0f32;
        let mut e2 = 0.0f32;
        for i in 0..n {
            let a = samples[i];
            let b = samples[i + lag];
            num += a * b;
            e1 += a * a;
            e2 += b * b;
        }
        let denom = sqrtf(e1 * e2);
        if denom > 1e-12 { num / denom } else { 0.0 }
    }

    #[test]
    fn lifters_match_formula() {
        let causal = build_causal_lifter(CEP_CAUSAL);
        assert_eq!(causal.len(), 80);
        assert_eq!(causal[0], 2.0);
        assert!((causal[1] - 0.8).abs() < 1e-6);
        assert!((causal[4] - 0.5).abs() < 1e-6);

        let noise = build_causal_lifter(NOISE_CEP);
        assert_eq!(noise.len(), 32);
        assert_eq!(noise[0], 2.0);
        assert!((noise[4] - 0.5).abs() < 1e-6);

        let anti = build_anti_lifter(CEP_ANTI);
        assert_eq!(anti.len(), 16);
        assert!((anti[0] - 0.8).abs() < 1e-6);
        assert!((anti[15] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn pulse_train_unit_rms_and_periodicity() {
        let f0 = vec![200.0f32; 20];
        let pt = pulse_train(&f0, SAMPLE_RATE as f32, HOP_LENGTH, HARMONIC_LIMIT);
        assert_eq!(pt.len(), 20 * HOP_LENGTH);
        assert!(pt.iter().all(|v| v.is_finite()));

        // Unit RMS normalization check (expected ~1.0).
        let r = rms(&pt);
        assert!((r - 1.0).abs() < 0.05, "pulse train RMS should be ~1.0, got {r}");

        // 24000 / 200 = 120 samples per pitch period.
        let ac_period = normalized_autocorr(&pt[256..], 120);
        let ac_half = normalized_autocorr(&pt[256..], 60);
        assert!(ac_period > 0.98, "expected strong periodicity at lag 120, got {ac_period}");
        assert!(ac_half < 0.2, "expected low correlation at half-period lag 60, got {ac_half}");
    }

    #[test]
    fn vocoder_handles_empty_1frame_short_and_odd_lengths() {
        let vocoder = Vocoder::new();

        assert!(vocoder.synthesize(&[], 7).is_empty());

        for &len in &[1usize, 2, 3, 5, 7, 13] {
            let frames = vec![voiced_vowel_frame(180.0); len];
            let out = vocoder.synthesize(&frames, 123);
            assert_eq!(out.len(), len * HOP_LENGTH, "length mismatch for {len} frames");
            assert!(out.iter().all(|v| v.is_finite()), "non-finite sample for {len} frames");
            let peak = out.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            assert!(peak <= DEFAULT_PEAK_LIMIT + 1e-6, "peak exceeded limit: {peak}");
        }
    }

    #[test]
    fn vocoder_handles_all_zero_and_silent_frames() {
        let vocoder = Vocoder::new();

        // All-zero raw frames (valid flat all-pass filter at 200 Hz, must be finite & bounded).
        let zeros = vec![[0.0f32; ACOUSTIC_DIM]; 6];
        let out_zero = vocoder.synthesize(&zeros, 99);
        assert_eq!(out_zero.len(), 6 * HOP_LENGTH);
        assert!(out_zero.iter().all(|v| v.is_finite()));
        assert!(out_zero.iter().all(|v| v.abs() <= DEFAULT_PEAK_LIMIT + 1e-6));

        // Explicitly silent frames (log-gain at -14 floor -> ~-121 dB).
        let silent = vec![silent_frame(200.0); 8];
        let out_silent = vocoder.synthesize(&silent, 99);
        assert_eq!(out_silent.len(), 8 * HOP_LENGTH);
        assert!(out_silent.iter().all(|v| v.is_finite()));
        let peak_silent = out_silent.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        assert!(peak_silent < 1e-4, "silent frames should be near zero, got peak={peak_silent}");
    }

    #[test]
    fn vocoder_harmonic_voiced_vowel_has_expected_pitch_periodicity() {
        let vocoder = Vocoder::new();
        let f0_hz = 200.0f32; // exact period = 24000 / 200 = 120 samples
        let frames = vec![voiced_vowel_frame(f0_hz); 24];
        let out = vocoder.synthesize(&frames, 42);

        assert_eq!(out.len(), 24 * HOP_LENGTH);
        assert!(out.iter().all(|v| v.is_finite()));

        // Inspect steady-state interior away from edge zero-padding transients.
        let interior = &out[512..out.len() - 512];
        let level = rms(interior);
        assert!(level > 0.02, "voiced output RMS too low: {level}");

        let ac_period = normalized_autocorr(interior, 120);
        let ac_half = normalized_autocorr(interior, 60);
        assert!(ac_period > 0.85, "expected periodic voiced vowel at lag 120, got ac={ac_period}");
        assert!(
            ac_period > ac_half + 0.5,
            "expected stronger autocorr at period ({ac_period}) than half-period ({ac_half})"
        );
    }

    #[test]
    fn vocoder_noise_only_unvoiced_frame_is_aperiodic() {
        let vocoder = Vocoder::new();
        let frames = vec![unvoiced_noise_frame(); 24];
        let out = vocoder.synthesize(&frames, 777);

        assert_eq!(out.len(), 24 * HOP_LENGTH);
        assert!(out.iter().all(|v| v.is_finite()));

        let interior = &out[512..out.len() - 512];
        let level = rms(interior);
        assert!(level > 0.02, "unvoiced noise RMS too low: {level}");

        let ac_120 = normalized_autocorr(interior, 120).abs();
        assert!(ac_120 < 0.25, "unvoiced noise should be aperiodic at lag 120, got {ac_120}");
    }

    #[test]
    fn vocoder_is_deterministic_for_fixed_seed() {
        let vocoder = Vocoder::new();
        let mut frames = Vec::with_capacity(10);
        for i in 0..10 {
            if i < 4 {
                frames.push(unvoiced_noise_frame());
            } else {
                frames.push(voiced_vowel_frame(160.0 + (i as f32) * 10.0));
            }
        }

        let a = vocoder.synthesize(&frames, 2026);
        let b = vocoder.synthesize(&frames, 2026);
        let c = vocoder.synthesize(&frames, 2027);

        assert_eq!(a, b, "same seed must produce identical waveform");
        assert_ne!(a, c, "different seed must produce different noise realization");
    }

    #[test]
    fn limit_peak_scales_only_when_exceeding_ceiling() {
        let mut quiet = [0.2f32, -0.5, 0.3];
        limit_peak(&mut quiet, DEFAULT_PEAK_LIMIT);
        assert_eq!(quiet, [0.2, -0.5, 0.3]);

        let mut loud = [1.98f32, -0.99, f32::NAN];
        limit_peak(&mut loud, DEFAULT_PEAK_LIMIT);
        assert!((loud[0] - 0.99).abs() < 1e-6);
        assert!((loud[1] + 0.495).abs() < 1e-6);
        assert_eq!(loud[2], 0.0);
    }

    #[test]
    fn pulse_train_adds_up_the_harmonics() {
        // Below, at and between whole numbers of harmonics, and a single partial one.
        for f0 in [60.0f32, 200.0, 333.3, 1000.0, 1.05 * HARMONIC_LIMIT * 24_000.0] {
            let got = pulse_train(&[f0], 24_000.0, 256, HARMONIC_LIMIT);
            let harmonics = f64::from(HARMONIC_LIMIT / (f0 / 24_000.0));
            let step = f64::from(roundf(f0 / 24_000.0 * PHASE_STEPS as f32));
            for (i, &got) in got.iter().enumerate() {
                let theta = core::f64::consts::TAU * i as f64 * step / f64::from(PHASE_STEPS);
                let cos = |k: usize| {
                    f64::from(cosf(((k as f64 * theta) % core::f64::consts::TAU) as f32))
                };
                let whole = harmonics as usize;
                let sum: f64 =
                    (1..=whole).map(cos).sum::<f64>() + (harmonics - whole as f64) * cos(whole + 1);
                let want = sum * f64::from(sqrtf(2.0 / harmonics.max(1.0) as f32));
                assert!((f64::from(got) - want).abs() < 2e-3, "{f0} Hz, {i}: {got}, not {want}");
            }
        }
    }
}
