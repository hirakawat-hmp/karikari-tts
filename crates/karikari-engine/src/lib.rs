#![no_std]

extern crate alloc;

pub mod acoustic;
pub mod bitlinear;
pub mod duration;
pub mod fft;
pub mod g2p;
pub mod math;
pub mod tts;
pub mod vocoder;
pub mod wav;

pub use acoustic::{AcousticConfig, AcousticError, AcousticModel};
pub use duration::{DurationConfig, DurationError, DurationModel, ExpandedFrames, expand_frames};
pub use karikari_core::{ACOUSTIC_DIM, HOP_LENGTH, SAMPLE_RATE};
pub use tts::{SynthInfo, TtsEngine, TtsError};
