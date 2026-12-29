//! `CausalSelfAttention` with configurable Q/K/V matrix dimensions and MHA/GQA/MQA support.

use crate::math::{ops, Backend, Rng, Tensor};
use crate::neural_network::init::residual_proj_std;
use crate::neural_network::{Dropout, Linear, NamedParam, TrainMode};
use crate::transformer::config::GPTConfig;

/// Multi-head / Grouped-query / Multi-query causal self-attention.
///
/// Matrix dimensions are driven directly by [`GPTConfig`]:
/// - `c_attn`: `[q_dim + k_dim + v_dim, n_embd]` (equals `[3 * n_embd, n_embd]` for GPT-2)
/// - `c_proj`: `[n_embd, n_head * v_head_dim]` (equals `[n_embd, n_embd]` for GPT-2)
pub struct CausalSelfAttention<B: Backend> {
    pub c_attn: Linear<B>,
    pub c_proj: Linear<B>,
    pub attn_dropout_p: f32,
    pub resid_dropout: Dropout,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub q_dim: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub attn_out_dim: usize,
}

impl<B: Backend> CausalSelfAttention<B> {
    pub fn new(device: &B::Device, config: &GPTConfig, rng: &mut Rng) -> Self {
        let n_head = config.n_head;
        let n_kv_head = config.effective_n_kv_head();
        let qk_head_dim = config.effective_qk_head_dim();
        let v_head_dim = config.effective_v_head_dim();
        let q_dim = config.q_proj_dim();
        let k_dim = config.k_proj_dim();
        let v_dim = config.v_proj_dim();
        let attn_out_dim = config.attn_out_in_dim();

        let c_attn = Linear::new(device, config.n_embd, q_dim + k_dim + v_dim, config.bias, rng);
        let c_proj = Linear::new_with_std(
            device,
            attn_out_dim,
            config.n_embd,
            config.bias,
            residual_proj_std(config.n_layer),
            rng,
        );

        Self {
            c_attn,
            c_proj,
            attn_dropout_p: config.dropout,
            resid_dropout: Dropout::new(config.dropout),
            n_head,
            n_kv_head,
            qk_head_dim,
            v_head_dim,
            q_dim,
            k_dim,
            v_dim,
            attn_out_dim,
        }
    }

    /// Forward pass: `[B, T, n_embd]` -> `[B, T, n_embd]`.
    pub fn forward(&self, x: &Tensor<B>, mode: TrainMode, rng: &mut Rng) -> Tensor<B> {
        let dims = x.dims();
        let (b, t) = (dims[0], dims[1]);

        // 1. Fused Q, K, V projection and slicing along the feature dimension
        let qkv = self.c_attn.forward(x);
        let q_flat = qkv.slice_axis(2, 0, self.q_dim);
        let k_flat = qkv.slice_axis(2, self.q_dim, self.k_dim);
        let v_flat = qkv.slice_axis(2, self.q_dim + self.k_dim, self.v_dim);

        // 2. Reshape & transpose to [B, H, T, D]
        let q = q_flat
            .reshape(&[b, t, self.n_head, self.qk_head_dim])
            .permute(&[0, 2, 1, 3]);
        let mut k = k_flat
            .reshape(&[b, t, self.n_kv_head, self.qk_head_dim])
            .permute(&[0, 2, 1, 3]);
        let mut v = v_flat
            .reshape(&[b, t, self.n_kv_head, self.v_head_dim])
            .permute(&[0, 2, 1, 3]);

        // Optional KV head expansion for GQA / MQA
        let kv_repeats = self.n_head / self.n_kv_head;
        if kv_repeats > 1 {
            k = ops::repeat_kv_heads(&k, kv_repeats);
            v = ops::repeat_kv_heads(&v, kv_repeats);
        }

        // 3. Scaled dot-product causal attention (delegated to Backend hook)
        let drop_seed = if mode == TrainMode::Train && self.attn_dropout_p > 0.0 {
            Some(rng.next_u64())
        } else {
            None
        };
        let y = ops::causal_sdpa(&q, &k, &v, self.attn_dropout_p, drop_seed);

        // 4. Re-assemble heads: [B, H_q, T, D_v] -> [B, T, H_q * D_v]
        let y = y.permute(&[0, 2, 1, 3]).reshape(&[b, t, self.attn_out_dim]);

        // 5. Output projection & residual dropout -> [B, T, n_embd]
        let out = self.c_proj.forward(&y);
        self.resid_dropout.forward(&out, mode, rng)
    }

    pub fn named_parameters(&self, prefix: &str, out: &mut Vec<NamedParam<B>>) {
        self.c_attn.named_parameters(&format!("{prefix}.c_attn"), out);
        self.c_proj.named_parameters(&format!("{prefix}.c_proj"), out);
    }
}
