//! Pre-LayerNorm GPT-2 Transformer `Block`.

use crate::math::{Backend, Rng, Tensor};
use crate::neural_network::{LayerNorm, NamedParam, TrainMode};
use crate::transformer::attention::CausalSelfAttention;
use crate::transformer::config::GPTConfig;
use crate::transformer::mlp::MLP;

/// Pre-LayerNorm residual Transformer block:
/// `x = x + attn(ln_1(x))`
/// `x = x + mlp(ln_2(x))`
pub struct Block<B: Backend> {
    pub ln_1: LayerNorm<B>,
    pub attn: CausalSelfAttention<B>,
    pub ln_2: LayerNorm<B>,
    pub mlp: MLP<B>,
}

impl<B: Backend> Block<B> {
    pub fn new(device: &B::Device, config: &GPTConfig, rng: &mut Rng) -> Self {
        let ln_1 = LayerNorm::new(device, config.n_embd, config.bias);
        let attn = CausalSelfAttention::new(device, config, rng);
        let ln_2 = LayerNorm::new(device, config.n_embd, config.bias);
        let mlp = MLP::from_gpt_config(device, config, rng);
        Self {
            ln_1,
            attn,
            ln_2,
            mlp,
        }
    }

    pub fn forward(&self, x: &Tensor<B>, mode: TrainMode, rng: &mut Rng) -> Tensor<B> {
        let attn_out = self.attn.forward(&self.ln_1.forward(x), mode, rng);
        let x = x.add(&attn_out);
        let mlp_out = self.mlp.forward(&self.ln_2.forward(&x), mode, rng);
        x.add(&mlp_out)
    }

    pub fn named_parameters(&self, prefix: &str, out: &mut Vec<NamedParam<B>>) {
        self.ln_1.named_parameters(&format!("{prefix}.ln_1"), out);
        self.attn.named_parameters(&format!("{prefix}.attn"), out);
        self.ln_2.named_parameters(&format!("{prefix}.ln_2"), out);
        self.mlp.named_parameters(&format!("{prefix}.mlp"), out);
    }
}
