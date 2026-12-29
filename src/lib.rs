//! # nanoGPT-Rust
//!
//! An educational, from-scratch, CPU-first and GPU-ready Rust implementation of
//! Andrej Karpathy's `nanoGPT`.
//!
//! The codebase is organized into three strict conceptual layers:
//! - [`math`] — Tensors, shapes, compute backends, reverse-mode autograd, ops, and PRNG.
//! - [`neural_network`] — Layers (`Linear`, `Embedding`, `LayerNorm`, `Dropout`),
//!   losses, initialization, `AdamW`, gradient clipping, and cosine LR scheduling.
//! - [`transformer`] — Configurable GPT architecture (`GPTConfig`, `CausalSelfAttention`,
//!   `MLP`, `Block`, `GPT`) and autoregressive text generation.
//!
//! Supporting infrastructure lives in [`data`] (datasets, tokenizers) and [`io`]
//! (TOML/CLI configuration, native checkpoints).

pub mod math;
pub mod neural_network;
pub mod transformer;
pub mod data;
pub mod io;
