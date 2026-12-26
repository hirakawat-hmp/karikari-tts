#![no_std]

extern crate alloc;

pub mod container;
pub mod g2p;
pub mod quant;

/// Output audio sampling rate in Hz (matches chibi-tts / Source-Filter vocoder).
pub const SAMPLE_RATE: u32 = 24_000;

/// Hop size in samples per acoustic frame (10 ms at 24 kHz).
pub const HOP_LENGTH: usize = 240;

/// Dimensionality of per-frame acoustic parameters (chibi-tts compatible layout).
pub const ACOUSTIC_DIM: usize = 135;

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
