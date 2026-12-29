//! `Embedding` lookup table with weight-tying and row-cropping support.

use crate::math::{ops, Backend, IntTensor, Rng, Tensor};
use crate::neural_network::init::{normal_param, GPT2_INIT_STD};
use crate::neural_network::module::NamedParam;

/// Lookup table mapping integer token/position IDs to dense vectors.
pub struct Embedding<B: Backend> {
    pub weight: Tensor<B>,
    pub num_embeddings: usize,
    pub embedding_dim: usize,
}

impl<B: Backend> Embedding<B> {
    pub fn new(
        device: &B::Device,
        num_embeddings: usize,
        embedding_dim: usize,
        rng: &mut Rng,
    ) -> Self {
        let weight = normal_param::<B>(
            device,
            [num_embeddings, embedding_dim],
            0.0,
            GPT2_INIT_STD,
            rng,
        );
        Self {
            weight,
            num_embeddings,
            embedding_dim,
        }
    }

    /// Maps indices `[...]` -> `[..., embedding_dim]`.
    pub fn forward(&self, indices: &IntTensor<B>) -> Tensor<B> {
        ops::embedding(&self.weight, indices)
    }

    /// Truncates the embedding table to the first `new_num_embeddings` rows (used by `crop_block_size`).
    pub fn crop_rows(&mut self, new_num_embeddings: usize) {
        assert!(
            new_num_embeddings > 0 && new_num_embeddings <= self.num_embeddings,
            "Cannot crop embedding from {} to {} rows",
            self.num_embeddings,
            new_num_embeddings
        );
        if new_num_embeddings == self.num_embeddings {
            return;
        }
        let sliced = self.weight.with_data(|w| {
            B::slice_axis(
                w,
                &[self.num_embeddings, self.embedding_dim],
                0,
                0,
                new_num_embeddings,
            )
        });
        self.weight = Tensor::from_buffer(
            self.weight.device().clone(),
            [new_num_embeddings, self.embedding_dim],
            sliced,
            true,
        );
        self.num_embeddings = new_num_embeddings;
    }

    pub fn named_parameters(&self, prefix: &str, out: &mut Vec<NamedParam<B>>) {
        out.push(NamedParam::new(format!("{prefix}.weight"), self.weight.clone()));
    }
}
