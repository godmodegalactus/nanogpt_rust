//! Global L2 gradient norm clipping (deduplicating tied parameters by `TensorId`).

use crate::math::Backend;
use crate::neural_network::module::{unique_parameters, NamedParam};

/// Clips the global L2 norm of all unique parameter gradients in-place to `max_norm`.
///
/// Returns the original (pre-clip) global L2 gradient norm.
pub fn clip_grad_norm<B: Backend>(params: &[NamedParam<B>], max_norm: f32) -> f32 {
    let unique = unique_parameters(params);
    let mut total_sq = 0.0f64;
    for p in &unique {
        p.tensor.with_grad(|g_opt| {
            if let Some(g) = g_opt {
                total_sq += B::l2_norm_sq(g) as f64;
            }
        });
    }
    let total_norm = total_sq.sqrt() as f32;
    let clip_coef = max_norm / (total_norm + 1e-6);
    if clip_coef < 1.0 {
        for p in &unique {
            p.tensor.with_grad_mut(|g_opt| {
                if let Some(g) = g_opt.as_mut() {
                    B::scale_inplace(g, clip_coef);
                }
            });
        }
    }
    total_norm
}
