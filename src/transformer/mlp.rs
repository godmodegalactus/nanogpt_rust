//! Configurable feed-forward `MLP` supporting arbitrary input, hidden-layer list, and output sizes.

use crate::math::{Backend, Rng, Tensor};
use crate::neural_network::init::residual_proj_std;
use crate::neural_network::{Dropout, Linear, NamedParam, TrainMode};
use crate::transformer::config::GPTConfig;

/// Feed-forward Multi-Layer Perceptron with exact GELU activations between hidden layers.
///
/// Supports arbitrary `(in_dim, hidden_dims, out_dim)`:
/// - Standard GPT-2 (`hidden_dims = [4 * n_embd]`): `c_fc` -> GELU -> `c_proj` -> dropout
/// - Multi-hidden-layer (`hidden_dims = [h0, h1, ...]`): `c_fc` -> GELU -> `c_hidden.0` -> GELU -> ... -> `c_proj` -> dropout
/// - Zero hidden layers (`hidden_dims = []`): `c_proj` -> dropout
pub struct MLP<B: Backend> {
    pub layers: Vec<Linear<B>>,
    pub layer_names: Vec<String>,
    pub dropout: Dropout,
    pub in_dim: usize,
    pub hidden_dims: Vec<usize>,
    pub out_dim: usize,
}

impl<B: Backend> MLP<B> {
    /// Builds an `MLP` with explicit input dimension, hidden layer widths, and output dimension.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &B::Device,
        in_dim: usize,
        hidden_dims: &[usize],
        out_dim: usize,
        use_bias: bool,
        dropout_p: f32,
        proj_std: f32,
        rng: &mut Rng,
    ) -> Self {
        let mut layers = Vec::with_capacity(hidden_dims.len() + 1);
        let mut layer_names = Vec::with_capacity(hidden_dims.len() + 1);

        if hidden_dims.is_empty() {
            layers.push(Linear::new_with_std(
                device, in_dim, out_dim, use_bias, proj_std, rng,
            ));
            layer_names.push("c_proj".to_string());
        } else {
            // First expansion/hidden layer: c_fc (matches GPT-2 naming)
            layers.push(Linear::new(device, in_dim, hidden_dims[0], use_bias, rng));
            layer_names.push("c_fc".to_string());

            // Any additional intermediate hidden layers: c_hidden.{j}
            for j in 0..hidden_dims.len() - 1 {
                layers.push(Linear::new(
                    device,
                    hidden_dims[j],
                    hidden_dims[j + 1],
                    use_bias,
                    rng,
                ));
                layer_names.push(format!("c_hidden.{j}"));
            }

            // Final output projection: c_proj with GPT-2 residual init
            let last_h = *hidden_dims.last().unwrap();
            layers.push(Linear::new_with_std(
                device, last_h, out_dim, use_bias, proj_std, rng,
            ));
            layer_names.push("c_proj".to_string());
        }

        Self {
            layers,
            layer_names,
            dropout: Dropout::new(dropout_p),
            in_dim,
            hidden_dims: hidden_dims.to_vec(),
            out_dim,
        }
    }

    /// Convenience constructor from a [`GPTConfig`] (residual block MLP: `n_embd -> hidden_dims -> n_embd`).
    pub fn from_gpt_config(device: &B::Device, config: &GPTConfig, rng: &mut Rng) -> Self {
        let hidden_dims = config.effective_mlp_hidden_dims();
        Self::new(
            device,
            config.n_embd,
            &hidden_dims,
            config.n_embd,
            config.bias,
            config.dropout,
            residual_proj_std(config.n_layer),
            rng,
        )
    }

    pub fn forward(&self, x: &Tensor<B>, mode: TrainMode, rng: &mut Rng) -> Tensor<B> {
        let last_idx = self.layers.len() - 1;
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h);
            if i < last_idx {
                h = h.gelu();
            }
        }
        self.dropout.forward(&h, mode, rng)
    }

    pub fn named_parameters(&self, prefix: &str, out: &mut Vec<NamedParam<B>>) {
        for (layer, name) in self.layers.iter().zip(self.layer_names.iter()) {
            layer.named_parameters(&format!("{prefix}.{name}"), out);
        }
    }
}
