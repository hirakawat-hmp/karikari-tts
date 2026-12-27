//! Experimental GPU training for the acoustic model, on Metal, Vulkan and DirectX 12 through wgpu.
//!
//! `karikari-train` on the CPU stays the reference: `tests/` hold this crate to its gradients. See
//! `docs/adr/0014-wgpu-training-engine.md`.

pub mod engine;
pub mod graph;
pub mod kernels;
pub mod student;
