#![no_std]

extern crate alloc;

pub mod bitlinear;
pub mod g2p;
pub mod wav;

pub use karikari_core::{ACOUSTIC_DIM, HOP_LENGTH, SAMPLE_RATE};
