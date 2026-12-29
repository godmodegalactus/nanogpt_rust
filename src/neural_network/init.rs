//! Deterministic GPT-2 / nanoGPT weight initializers.

use crate::math::{Backend, Rng, Shape, Tensor};

/// Default GPT-2 normal initialization standard deviation.
pub const GPT2_INIT_STD: f32 = 0.02;

/// GPT-2 residual projection scaling: `0.02 / sqrt(2 * n_layer)`.
pub fn residual_proj_std(n_layer: usize) -> f32 {
    GPT2_INIT_STD / ((2 * n_layer) as f32).sqrt()
}

/// Creates a trainable parameter initialized from $\mathcal{N}(\text{mean}, \text{std}^2)$.
pub fn normal_param<B: Backend>(
    device: &B::Device,
    shape: impl Into<Shape>,
    mean: f32,
    std: f32,
    rng: &mut Rng,
) -> Tensor<B> {
    let seed = rng.next_u64();
    Tensor::randn(device, shape, mean, std, seed, true)
}

/// Creates a trainable parameter initialized to all zeros.
pub fn zeros_param<B: Backend>(device: &B::Device, shape: impl Into<Shape>) -> Tensor<B> {
    Tensor::zeros(device, shape, true)
}

/// Creates a trainable parameter initialized to all ones.
pub fn ones_param<B: Backend>(device: &B::Device, shape: impl Into<Shape>) -> Tensor<B> {
    Tensor::ones(device, shape, true)
}
