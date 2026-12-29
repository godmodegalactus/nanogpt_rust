//! Compute backend abstraction (CPU today, CUDA/wgpu tomorrow).
//!
//! Higher layers (`neural_network`, `transformer`) are generic over `B: Backend`
//! and never inspect raw host slices directly.

pub mod cpu;

pub use cpu::{CpuBackend, CpuDevice};

/// Default compute backend for Phase 1.
pub type DefaultBackend = CpuBackend;

/// Sentinel target token ID representing PyTorch's `ignore_index = -1`.
pub const IGNORE_INDEX: u32 = u32::MAX;

/// Floating-point data type (Phase 1 uses `F32`; ready for future GPU `BF16`/`F16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
}

/// Saved activations for `Backend::causal_sdpa_forward` / `causal_sdpa_backward`.
#[derive(Clone, Debug)]
pub struct SdpaSaved<B: Backend> {
    /// Post-softmax attention probabilities `[batch_heads, t, t]`.
    pub probs: B::FloatBuffer,
    /// Post-dropout attention weights `[batch_heads, t, t]` (equals `probs` when no dropout).
    pub attn_weights: B::FloatBuffer,
    /// Optional dropout mask when `dropout_p > 0.0` during training.
    pub dropout_mask: Option<B::MaskBuffer>,
}

/// Backend compute contract for all tensor storage and kernel execution.
pub trait Backend: Clone + Send + Sync + 'static {
    type Device: Clone + std::fmt::Debug + Send + Sync + 'static;
    type FloatBuffer: Clone + std::fmt::Debug + Send + Sync + 'static;
    type IntBuffer: Clone + std::fmt::Debug + Send + Sync + 'static;
    type MaskBuffer: Clone + std::fmt::Debug + Send + Sync + 'static;

    fn default_device() -> Self::Device;

    // --- Memory & Host Transfers ---
    fn zeros(device: &Self::Device, len: usize) -> Self::FloatBuffer;
    fn ones(device: &Self::Device, len: usize) -> Self::FloatBuffer;
    fn full(device: &Self::Device, len: usize, val: f32) -> Self::FloatBuffer;
    fn from_slice(device: &Self::Device, data: &[f32]) -> Self::FloatBuffer;
    fn to_vec(buf: &Self::FloatBuffer) -> Vec<f32>;
    fn from_int_slice(device: &Self::Device, data: &[u32]) -> Self::IntBuffer;
    fn int_to_vec(buf: &Self::IntBuffer) -> Vec<u32>;
    fn len(buf: &Self::FloatBuffer) -> usize;

    // --- Random Generation (Deterministic via seed) ---
    fn randn(device: &Self::Device, len: usize, mean: f32, std: f32, seed: u64) -> Self::FloatBuffer;

    // --- Elementwise & Broadcast Ops ---
    fn add(a: &Self::FloatBuffer, b: &Self::FloatBuffer) -> Self::FloatBuffer;
    fn add_inplace(dst: &mut Self::FloatBuffer, src: &Self::FloatBuffer);
    fn sub(a: &Self::FloatBuffer, b: &Self::FloatBuffer) -> Self::FloatBuffer;
    fn mul(a: &Self::FloatBuffer, b: &Self::FloatBuffer) -> Self::FloatBuffer;
    fn scale(a: &Self::FloatBuffer, scalar: f32) -> Self::FloatBuffer;
    fn scale_inplace(dst: &mut Self::FloatBuffer, scalar: f32);
    fn add_broadcast(
        a: &Self::FloatBuffer,
        a_shape: &[usize],
        b: &Self::FloatBuffer,
        b_shape: &[usize],
        out_shape: &[usize],
    ) -> Self::FloatBuffer;
    fn sum_to_shape(
        buf: &Self::FloatBuffer,
        in_shape: &[usize],
        out_shape: &[usize],
    ) -> Self::FloatBuffer;

    // --- Reductions ---
    fn sum_all(a: &Self::FloatBuffer) -> f32;
    fn l2_norm_sq(a: &Self::FloatBuffer) -> f32;

    // --- Linear Algebra ---
    /// Batched GEMM: `C[b] = op(A[b]) @ op(B[b])`.
    /// - If `!trans_a`: A is `(batch, m, k)`, else `(batch, k, m)`.
    /// - If `!trans_b`: B is `(batch, k, n)`, else `(batch, n, k)`.
    /// - Output C is `(batch, m, n)`.
    #[allow(clippy::too_many_arguments)]
    fn batched_matmul(
        a: &Self::FloatBuffer,
        trans_a: bool,
        b: &Self::FloatBuffer,
        trans_b: bool,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Self::FloatBuffer;

    // --- Layout & Indexing ---
    fn permute(buf: &Self::FloatBuffer, shape: &[usize], axes: &[usize]) -> Self::FloatBuffer;
    fn slice_axis(
        buf: &Self::FloatBuffer,
        shape: &[usize],
        axis: usize,
        start: usize,
        len: usize,
    ) -> Self::FloatBuffer;
    fn slice_axis_backward(
        grad_out: &Self::FloatBuffer,
        in_shape: &[usize],
        axis: usize,
        start: usize,
        len: usize,
    ) -> Self::FloatBuffer;
    fn split_last_dim(
        buf: &Self::FloatBuffer,
        outer: usize,
        total_last: usize,
        chunks: usize,
    ) -> Vec<Self::FloatBuffer>;
    fn concat_last_dim(
        bufs: &[&Self::FloatBuffer],
        outer: usize,
        chunk_size: usize,
    ) -> Self::FloatBuffer;
    /// Repeat axis 1 (`n_kv_head`) by `repeats` for GQA/MQA:
    /// `(b, n_kv_head, t, d)` -> `(b, n_kv_head * repeats, t, d)`.
    fn repeat_kv_heads(
        buf: &Self::FloatBuffer,
        b: usize,
        n_kv_head: usize,
        t: usize,
        d: usize,
        repeats: usize,
    ) -> Self::FloatBuffer;
    fn repeat_kv_heads_backward(
        grad_out: &Self::FloatBuffer,
        b: usize,
        n_kv_head: usize,
        t: usize,
        d: usize,
        repeats: usize,
    ) -> Self::FloatBuffer;

    // --- Fused Neural Primitives ---
    fn causal_mask_fill(
        buf: &Self::FloatBuffer,
        batch_heads: usize,
        t: usize,
        fill: f32,
    ) -> Self::FloatBuffer;
    fn causal_mask_backward(
        grad_out: &Self::FloatBuffer,
        batch_heads: usize,
        t: usize,
    ) -> Self::FloatBuffer;

    fn embedding_forward(
        weight: &Self::FloatBuffer,
        vocab: usize,
        embd: usize,
        indices: &Self::IntBuffer,
    ) -> Self::FloatBuffer;
    fn embedding_backward(
        grad_out: &Self::FloatBuffer,
        vocab: usize,
        embd: usize,
        indices: &Self::IntBuffer,
    ) -> Self::FloatBuffer;

    fn gelu_forward(x: &Self::FloatBuffer) -> Self::FloatBuffer;
    fn gelu_backward(x: &Self::FloatBuffer, grad_out: &Self::FloatBuffer) -> Self::FloatBuffer;

    fn softmax_forward(x: &Self::FloatBuffer, rows: usize, cols: usize) -> Self::FloatBuffer;
    fn softmax_backward(
        probs: &Self::FloatBuffer,
        grad_out: &Self::FloatBuffer,
        rows: usize,
        cols: usize,
    ) -> Self::FloatBuffer;

    /// Returns `(output, mean, rstd)` where `mean` and `rstd` have length `rows`.
    fn layer_norm_forward(
        x: &Self::FloatBuffer,
        weight: &Self::FloatBuffer,
        bias: Option<&Self::FloatBuffer>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> (Self::FloatBuffer, Self::FloatBuffer, Self::FloatBuffer);

    /// Returns `(grad_x, grad_weight, grad_bias)`.
    #[allow(clippy::too_many_arguments)]
    fn layer_norm_backward(
        x: &Self::FloatBuffer,
        weight: &Self::FloatBuffer,
        mean: &Self::FloatBuffer,
        rstd: &Self::FloatBuffer,
        grad_out: &Self::FloatBuffer,
        rows: usize,
        cols: usize,
        has_bias: bool,
    ) -> (
        Self::FloatBuffer,
        Self::FloatBuffer,
        Option<Self::FloatBuffer>,
    );

    /// Fused Cross-Entropy over `(rows, vocab)`. Returns `(mean_loss, valid_count)`.
    fn cross_entropy_forward(
        logits: &Self::FloatBuffer,
        targets: &Self::IntBuffer,
        rows: usize,
        vocab: usize,
    ) -> (f32, usize);
    fn cross_entropy_backward(
        logits: &Self::FloatBuffer,
        targets: &Self::IntBuffer,
        rows: usize,
        vocab: usize,
        grad_loss: f32,
        valid_count: usize,
    ) -> Self::FloatBuffer;

    /// Inverted dropout: returns `(output, mask)`.
    fn dropout_forward(
        x: &Self::FloatBuffer,
        p: f32,
        seed: u64,
    ) -> (Self::FloatBuffer, Self::MaskBuffer);
    fn dropout_backward(
        grad_out: &Self::FloatBuffer,
        mask: &Self::MaskBuffer,
        p: f32,
    ) -> Self::FloatBuffer;

    // --- Fused Optimizer Kernel ---
    #[allow(clippy::too_many_arguments)]
    fn adamw_step(
        param: &mut Self::FloatBuffer,
        grad: &Self::FloatBuffer,
        m: &mut Self::FloatBuffer,
        v: &mut Self::FloatBuffer,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: u64,
    );

    // --- High-Level Attention Hook (Default = Primitive Composition; Future GPU = FlashAttention) ---
    #[allow(clippy::too_many_arguments)]
    fn causal_sdpa_forward(
        q: &Self::FloatBuffer,
        k: &Self::FloatBuffer,
        v: &Self::FloatBuffer,
        batch_heads: usize,
        t: usize,
        d_qk: usize,
        d_v: usize,
        dropout_p: f32,
        dropout_seed: Option<u64>,
    ) -> (Self::FloatBuffer, SdpaSaved<Self>) {
        let scale = 1.0f32 / (d_qk as f32).sqrt();
        let raw_scores = Self::batched_matmul(q, false, k, true, batch_heads, t, d_qk, t);
        let scaled = Self::scale(&raw_scores, scale);
        let masked = Self::causal_mask_fill(&scaled, batch_heads, t, f32::NEG_INFINITY);
        let probs = Self::softmax_forward(&masked, batch_heads * t, t);

        let (attn_weights, dropout_mask) = if dropout_p > 0.0 {
            if let Some(seed) = dropout_seed {
                let (dropped, mask) = Self::dropout_forward(&probs, dropout_p, seed);
                (dropped, Some(mask))
            } else {
                (probs.clone(), None)
            }
        } else {
            (probs.clone(), None)
        };

        let out = Self::batched_matmul(&attn_weights, false, v, false, batch_heads, t, t, d_v);
        (
            out,
            SdpaSaved {
                probs,
                attn_weights,
                dropout_mask,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn causal_sdpa_backward(
        q: &Self::FloatBuffer,
        k: &Self::FloatBuffer,
        v: &Self::FloatBuffer,
        saved: &SdpaSaved<Self>,
        grad_out: &Self::FloatBuffer,
        batch_heads: usize,
        t: usize,
        d_qk: usize,
        d_v: usize,
        dropout_p: f32,
    ) -> (Self::FloatBuffer, Self::FloatBuffer, Self::FloatBuffer) {
        let scale = 1.0f32 / (d_qk as f32).sqrt();

        // out = attn_weights @ V
        let grad_attn_weights =
            Self::batched_matmul(grad_out, false, v, true, batch_heads, t, d_v, t);
        let grad_v = Self::batched_matmul(
            &saved.attn_weights,
            true,
            grad_out,
            false,
            batch_heads,
            t,
            t,
            d_v,
        );

        let grad_probs = if let Some(mask) = &saved.dropout_mask {
            Self::dropout_backward(&grad_attn_weights, mask, dropout_p)
        } else {
            grad_attn_weights
        };

        let grad_masked = Self::softmax_backward(&saved.probs, &grad_probs, batch_heads * t, t);
        let grad_scaled = Self::causal_mask_backward(&grad_masked, batch_heads, t);
        let grad_scores = Self::scale(&grad_scaled, scale);

        // raw_scores = Q @ K^T
        let grad_q = Self::batched_matmul(&grad_scores, false, k, false, batch_heads, t, t, d_qk);
        let grad_k = Self::batched_matmul(&grad_scores, true, q, false, batch_heads, t, t, d_qk);

        (grad_q, grad_k, grad_v)
    }
}
