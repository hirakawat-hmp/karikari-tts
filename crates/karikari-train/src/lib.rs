//! Pure-Rust 1D sequence training primitives (zero PyTorch dependency).
//!
//! See `docs/adr/0002-pure-rust-training-engine.md` for architecture and gradient-check rules.

#[macro_use]
pub mod simd;

pub mod ablation;
pub mod conv;
pub mod duration;
pub mod export;
mod ffn;
pub mod forward;
pub mod layers;
pub mod lexicon;
pub mod loss;
pub mod optim;
pub mod parallel;
pub mod rglru;
pub mod safetensors;
pub mod schedule;
pub mod teacher;
pub mod trunk;
