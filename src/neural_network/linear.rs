//! `Linear` layer with `[out_features, in_features]` weight layout and optional bias.

use crate::math::{ops, Backend, Rng, Tensor};
use crate::neural_network::init::{normal_param, zeros_param, GPT2_INIT_STD};
use crate::neural_network::module::NamedParam;

/// Affine transformation `y = x @ W^T + b`, matching PyTorch `nn.Linear`.
pub struct Linear<B: Backend> {
    pub weight: Tensor<B>,
    pub bias: Option<Tensor<B>>,
    pub in_features: usize,
    pub out_features: usize,
}

impl<B: Backend> Linear<B> {
    /// Creates a `Linear` layer initialized with GPT-2 default $\mathcal{N}(0, 0.02^2)$.
    pub fn new(
        device: &B::Device,
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        rng: &mut Rng,
    ) -> Self {
        Self::new_with_std(device, in_features, out_features, use_bias, GPT2_INIT_STD, rng)
    }

    /// Creates a `Linear` layer with custom normal weight standard deviation (e.g., residual projections).
    pub fn new_with_std(
        device: &B::Device,
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        weight_std: f32,
        rng: &mut Rng,
    ) -> Self {
        let weight = normal_param::<B>(device, [out_features, in_features], 0.0, weight_std, rng);
        let bias = if use_bias {
            Some(zeros_param::<B>(device, [out_features]))
        } else {
            None
        };
        Self {
            weight,
            bias,
            in_features,
            out_features,
        }
    }

    /// Creates a `Linear` layer sharing an existing weight tensor (for weight tying with `Embedding`).
    pub fn from_shared_weight(weight: Tensor<B>, bias: Option<Tensor<B>>) -> Self {
        let dims = weight.dims();
        assert_eq!(dims.len(), 2, "Shared weight must be 2D [out_features, in_features]");
        let (out_features, in_features) = (dims[0], dims[1]);
        if let Some(ref b) = bias {
            assert_eq!(b.dims(), &[out_features]);
        }
        Self {
            weight,
            bias,
            in_features,
            out_features,
        }
    }

    /// Applies `x @ W^T + b` to input of shape `[..., in_features]`.
    pub fn forward(&self, x: &Tensor<B>) -> Tensor<B> {
        ops::linear(x, &self.weight, self.bias.as_ref())
    }

    /// Collects named parameters with the given prefix (e.g. `transformer.h.0.mlp.c_fc`).
    pub fn named_parameters(&self, prefix: &str, out: &mut Vec<NamedParam<B>>) {
        out.push(NamedParam::new(format!("{prefix}.weight"), self.weight.clone()));
        if let Some(ref b) = self.bias {
            out.push(NamedParam::new(format!("{prefix}.bias"), b.clone()));
        }
    }
}
