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
use core::f32::consts::{PI, SQRT_2, TAU};

use karikari_core::{
    ACOUSTIC_DIM, CEP_ANTI, CEP_CAUSAL, F0_MAX, F0_MIN, HARMONIC_DIM, HARMONIC_LIMIT,
    HARMONIC_STEPS, HOP_LENGTH, NOISE_CEP, NOISE_FFT, NOISE_HOP, NOISE_STEPS, PITCH_REF_HZ,
    SAMPLE_RATE, SYNTH_FFT, SYNTH_HOP,
};

use crate::fft::{Complex, RealFft};
use crate::math::{cosf, expf, floorf, lnf, roundf, sincosf, sinf, sqrtf};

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
    let inv_phase_steps = 1.0f32 / (PHASE_STEPS as f32);
    let phase_steps_f = PHASE_STEPS as f32;

    let mut phase_acc: u32 = 0;

    for t in 0..num_frames {
        let f0_start = f0_hz[t];
        let f0_end = if t + 1 < num_frames { f0_hz[t + 1] } else { f0_start };

        if !f0_start.is_finite() || f0_start <= 0.0 {
            continue;
        }

        let log_start = lnf(f0_start);
        let log_step = if f0_end.is_finite() && f0_end > 0.0 {
            (lnf(f0_end) - log_start) * inv_hop
        } else {
            0.0
        };

        let base = t * hop;
        for i in 0..hop {
            let f0 = expf(log_start + (i as f32) * log_step);
            let freq = f0 * inv_sr;
            if freq <= 0.0 || harmonic_limit <= 0.0 {
                continue;
            }

            let phase = (phase_acc as f32) * inv_phase_steps;
            let theta = TAU * phase;

            let harmonics = harmonic_limit / freq;
            let sample = if harmonics >= 1.0 {
                let n = floorf(harmonics);
                let frac = harmonics - n;
                let half_theta = PI * phase;
                let denom = sinf(half_theta);
                let dirichlet = if denom.abs() < 1e-6 {
                    n
                } else {
                    0.5 * (sinf((n + 0.5) * theta) / denom - 1.0)
                };
                let top = frac * cosf((n + 1.0) * theta);
                (dirichlet + top) * sqrtf(2.0 / harmonics)
            } else {
                harmonics * cosf(theta) * SQRT_2
            };

            out[base + i] = sample;

            let step = roundf(freq * phase_steps_f);
            let step_u32 = if step > 0.0 { step as u32 } else { 0 };
            phase_acc = phase_acc.wrapping_add(step_u32) & PHASE_MASK;
        }
    }

    out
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
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        let u1 = rng.next_uniform_open01();
        let u2 = rng.next_uniform_open01();
        let r = sqrtf(-2.0 * lnf(u1));
        let (s, c) = sincosf(TAU * u2);
        out.push(r * c);
        if i + 1 < len {
            out.push(r * s);
        }
        i += 2;
    }
    out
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
    for bin in out_response.iter_mut() {
        let mag = expf(bin.re.clamp(LOG_MAG_MIN, LOG_MAG_MAX));
        *bin = Complex::from_polar(mag, bin.im);
    }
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
}
