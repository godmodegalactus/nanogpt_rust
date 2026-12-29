//! `LayerNorm` with optional bias (`eps = 1e-5`), mirroring nanoGPT's custom `LayerNorm`.

use crate::math::{ops, Backend, Tensor};
use crate::neural_network::init::{ones_param, zeros_param};
use crate::neural_network::module::NamedParam;

/// Layer Normalization over the last dimension with optional learned bias.
pub struct LayerNorm<B: Backend> {
    pub weight: Tensor<B>,
    pub bias: Option<Tensor<B>>,
    pub ndim: usize,
    pub eps: f32,
}

impl<B: Backend> LayerNorm<B> {
    pub fn new(device: &B::Device, ndim: usize, use_bias: bool) -> Self {
        let weight = ones_param::<B>(device, [ndim]);
        let bias = if use_bias {
            Some(zeros_param::<B>(device, [ndim]))
        } else {
            None
        };
        Self {
            weight,
            bias,
            ndim,
            eps: 1e-5,
        }
    }

    pub fn forward(&self, x: &Tensor<B>) -> Tensor<B> {
        ops::layer_norm(x, &self.weight, self.bias.as_ref(), self.eps)
    }

    pub fn named_parameters(&self, prefix: &str, out: &mut Vec<NamedParam<B>>) {
        out.push(NamedParam::new(format!("{prefix}.weight"), self.weight.clone()));
        if let Some(ref b) = self.bias {
            out.push(NamedParam::new(format!("{prefix}.bias"), b.clone()));
        }
    }
}
