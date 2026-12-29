//! Layer 3: Configurable GPT Transformer architecture and autoregressive generation.

pub mod attention;
pub mod block;
pub mod config;
pub mod generate;
pub mod gpt;
pub mod mlp;

pub use attention::CausalSelfAttention;
pub use block::Block;
pub use config::GPTConfig;
pub use generate::GenerateConfig;
pub use gpt::GPT;
pub use mlp::MLP;
