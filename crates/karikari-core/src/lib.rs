#![no_std]

extern crate alloc;

pub mod container;
pub mod g2p;
pub mod quant;
pub mod rangecoder;

/// Output audio sampling rate in Hz (matches chibi-tts / Source-Filter vocoder).
pub const SAMPLE_RATE: u32 = 24_000;

/// Hop size in samples per acoustic frame (10.667 ms at 24 kHz; exact chibi-tts spec).
pub const HOP_LENGTH: usize = 256;

/// Harmonic STFT/ISTFT FFT size.
pub const SYNTH_FFT: usize = 512;

/// Harmonic STFT/ISTFT hop size in samples (`HOP_LENGTH / HARMONIC_STEPS`).
pub const SYNTH_HOP: usize = 128;

/// Number of harmonic subframes per acoustic frame.
pub const HARMONIC_STEPS: usize = 2;

/// Noise STFT/ISTFT FFT size.
pub const NOISE_FFT: usize = 256;

/// Noise STFT/ISTFT hop size in samples (`HOP_LENGTH / NOISE_STEPS`).
pub const NOISE_HOP: usize = 64;

/// Number of noise subframes per acoustic frame.
pub const NOISE_STEPS: usize = 4;

/// Number of causal cepstral coefficients for the harmonic filter.
pub const CEP_CAUSAL: usize = 80;

/// Number of anticausal cepstral coefficients for the harmonic filter.
pub const CEP_ANTI: usize = 16;

/// Number of causal cepstral coefficients for the noise filter.
pub const NOISE_CEP: usize = 32;

/// Harmonic parameter dimensionality per frame (`CEP_CAUSAL + CEP_ANTI + HARMONIC_STEPS = 98`).
pub const HARMONIC_DIM: usize = CEP_CAUSAL + CEP_ANTI + HARMONIC_STEPS;

/// Noise parameter dimensionality per frame (`NOISE_CEP + NOISE_STEPS = 36`).
pub const NOISE_DIM: usize = NOISE_CEP + NOISE_STEPS;

/// Dimensionality of per-frame acoustic parameters (`HARMONIC_DIM + NOISE_DIM + 1 = 135`).
pub const ACOUSTIC_DIM: usize = HARMONIC_DIM + NOISE_DIM + 1;

/// Band-limit ratio relative to sample rate for the harmonic pulse train (`< 0.5` Nyquist).
pub const HARMONIC_LIMIT: f32 = 0.47;

/// Minimum supported fundamental frequency F0 in Hz.
pub const F0_MIN: f32 = 50.0;

/// Maximum supported fundamental frequency F0 in Hz.
pub const F0_MAX: f32 = 1100.0;

/// Reference pitch in Hz for normalized log-F0 (`f0_hz = PITCH_REF_HZ * exp(log_f0)`).
pub const PITCH_REF_HZ: f32 = 200.0;

const _: () = {
    assert!(HARMONIC_DIM == 98);
    assert!(NOISE_DIM == 36);
    assert!(ACOUSTIC_DIM == 135);
    assert!(SYNTH_HOP * HARMONIC_STEPS == HOP_LENGTH);
    assert!(NOISE_HOP * NOISE_STEPS == HOP_LENGTH);
};

/// Quantization format tag stored in model containers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum QuantKind {
    /// Raw IEEE-754 f32 weights (debugging / reference).
    F32 = 0,
    /// IEEE-754 f16 weights stored as raw u16 bits (small layers: norms, FiLM, heads).
    F16 = 1,
    /// Symmetric 8-bit signed integer with per-row or per-block scale.
    I8 = 2,
    /// 4-bit signed integer packed 2 weights per byte (baseline comparison).
    I4 = 3,
    /// 1.58-bit ternary ({-1, 0, +1}) packed 5 trits per byte (1.60 bits/weight).
    Ternary5 = 4,
}

impl QuantKind {
    #[optimize(size)]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::I8),
            3 => Some(Self::I4),
            4 => Some(Self::Ternary5),
            _ => None,
        }
    }
}
