//! Inverted `Dropout` layer respecting `TrainMode`.

use crate::math::{ops, Backend, Rng, Tensor};
use crate::neural_network::module::TrainMode;

/// Inverted dropout layer: zeroes entries with probability `p` during training and scales by `1 / (1 - p)`.
#[derive(Clone, Copy, Debug)]
pub struct Dropout {
    pub p: f32,
}

impl Dropout {
    pub fn new(p: f32) -> Self {
        assert!((0.0..1.0).contains(&p), "Dropout probability must be in [0, 1)");
        Self { p }
    }

    pub fn forward<B: Backend>(&self, x: &Tensor<B>, mode: TrainMode, rng: &mut Rng) -> Tensor<B> {
        if mode == TrainMode::Eval || self.p == 0.0 {
            return x.clone();
        }
        let seed = rng.next_u64();
        ops::dropout(x, self.p, seed)
    }
}
