//! Cross-entropy loss with `IGNORE_INDEX` support.

use crate::math::{ops, Backend, IntTensor, Tensor};

/// Computes mean cross-entropy loss over logits of shape `[N, V]` (or `[B, T, V]`)
/// and integer targets of shape `[N]` (or `[B, T]`).
///
/// Targets equal to [`crate::math::IGNORE_INDEX`] are excluded from both the loss and gradient.
pub fn cross_entropy_loss<B: Backend>(logits: &Tensor<B>, targets: &IntTensor<B>) -> Tensor<B> {
    let dims = logits.dims();
    match dims.len() {
        2 => {
            let flat_targets = if targets.dims().len() == 1 {
                targets.clone()
            } else {
                targets.reshape(&[targets.numel()])
            };
            ops::cross_entropy(logits, &flat_targets)
        }
        3 => {
            let (b, t, v) = (dims[0], dims[1], dims[2]);
            let flat_logits = logits.reshape(&[b * t, v]);
            let flat_targets = targets.reshape(&[b * t]);
            ops::cross_entropy(&flat_logits, &flat_targets)
        }
        _ => panic!(
            "cross_entropy_loss expects 2D [N, V] or 3D [B, T, V] logits, got {:?}",
            dims
        ),
    }
}
