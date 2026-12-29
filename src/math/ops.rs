//! Differentiable mathematical primitive operations (`forward` + `GradFn` wiring).

use crate::math::autograd::GradFn;
use crate::math::backend::Backend;
use crate::math::shape::{broadcast_shapes, Shape};
use crate::math::tensor::{IntTensor, Tensor};

/// Elementwise addition of two identically shaped tensors.
pub fn add<B: Backend>(a: &Tensor<B>, b: &Tensor<B>) -> Tensor<B> {
    assert_eq!(
        a.dims(),
        b.dims(),
        "add shape mismatch: {:?} vs {:?}",
        a.dims(),
        b.dims()
    );
    let data = a.with_data(|ad| b.with_data(|bd| B::add(ad, bd)));
    let req = a.requires_grad() || b.requires_grad();
    Tensor::from_op(
        a.device().clone(),
        a.shape().clone(),
        data,
        req,
        Some(GradFn::Add {
            a: a.clone(),
            b: b.clone(),
        }),
    )
}

/// Elementwise subtraction `a - b`.
pub fn sub<B: Backend>(a: &Tensor<B>, b: &Tensor<B>) -> Tensor<B> {
    assert_eq!(
        a.dims(),
        b.dims(),
        "sub shape mismatch: {:?} vs {:?}",
        a.dims(),
        b.dims()
    );
    let data = a.with_data(|ad| b.with_data(|bd| B::sub(ad, bd)));
    let req = a.requires_grad() || b.requires_grad();
    Tensor::from_op(
        a.device().clone(),
        a.shape().clone(),
        data,
        req,
        Some(GradFn::Sub {
            a: a.clone(),
            b: b.clone(),
        }),
    )
}

/// Elementwise multiplication `a * b`.
pub fn mul<B: Backend>(a: &Tensor<B>, b: &Tensor<B>) -> Tensor<B> {
    assert_eq!(
        a.dims(),
        b.dims(),
        "mul shape mismatch: {:?} vs {:?}",
        a.dims(),
        b.dims()
    );
    let data = a.with_data(|ad| b.with_data(|bd| B::mul(ad, bd)));
    let req = a.requires_grad() || b.requires_grad();
    Tensor::from_op(
        a.device().clone(),
        a.shape().clone(),
        data,
        req,
        Some(GradFn::Mul {
            a: a.clone(),
            b: b.clone(),
        }),
    )
}

/// Scalar multiplication `a * scalar`.
pub fn scale<B: Backend>(a: &Tensor<B>, scalar: f32) -> Tensor<B> {
    let data = a.with_data(|ad| B::scale(ad, scalar));
    Tensor::from_op(
        a.device().clone(),
        a.shape().clone(),
        data,
        a.requires_grad(),
        Some(GradFn::Scale {
            a: a.clone(),
            scalar,
        }),
    )
}

/// Broadcast elementwise addition `a + b` following NumPy/PyTorch broadcasting rules.
pub fn add_broadcast<B: Backend>(a: &Tensor<B>, b: &Tensor<B>) -> Tensor<B> {
    let out_shape = broadcast_shapes(a.dims(), b.dims()).expect("Incompatible broadcast shapes");
    let data = a.with_data(|ad| {
        b.with_data(|bd| B::add_broadcast(ad, a.dims(), bd, b.dims(), out_shape.dims()))
    });
    let req = a.requires_grad() || b.requires_grad();
    Tensor::from_op(
        a.device().clone(),
        out_shape.clone(),
        data,
        req,
        Some(GradFn::AddBroadcast {
            a: a.clone(),
            b: b.clone(),
            out_shape,
        }),
    )
}

/// Sums all elements into a scalar tensor of shape `[]`.
pub fn sum_all<B: Backend>(input: &Tensor<B>) -> Tensor<B> {
    let total = input.with_data(|d| B::sum_all(d));
    let data = B::from_slice(input.device(), &[total]);
    Tensor::from_op(
        input.device().clone(),
        Shape::scalar(),
        data,
        input.requires_grad(),
        Some(GradFn::SumAll {
            input: input.clone(),
        }),
    )
}

/// Reshapes a contiguous tensor without changing element order.
pub fn reshape<B: Backend>(input: &Tensor<B>, target: &[usize]) -> Tensor<B> {
    let new_shape = input
        .shape()
        .validate_reshape(target)
        .expect("Invalid reshape");
    let data = input.with_data(|d| d.clone());
    Tensor::from_op(
        input.device().clone(),
        new_shape,
        data,
        input.requires_grad(),
        Some(GradFn::Reshape {
            input: input.clone(),
        }),
    )
}

/// Permutes tensor axes into a materialized contiguous tensor.
pub fn permute<B: Backend>(input: &Tensor<B>, axes: &[usize]) -> Tensor<B> {
    let out_shape = input
        .shape()
        .validate_permute(axes)
        .expect("Invalid permute");
    let data = input.with_data(|d| B::permute(d, input.dims(), axes));
    Tensor::from_op(
        input.device().clone(),
        out_shape.clone(),
        data,
        input.requires_grad(),
        Some(GradFn::Permute {
            input: input.clone(),
            axes: axes.to_vec(),
            out_shape,
        }),
    )
}

/// Slices `[start .. start + len]` along `axis`.
pub fn slice_axis<B: Backend>(
    input: &Tensor<B>,
    axis: usize,
    start: usize,
    len: usize,
) -> Tensor<B> {
    let out_shape = input
        .shape()
        .validate_slice(axis, start, len)
        .expect("Invalid slice_axis");
    let data = input.with_data(|d| B::slice_axis(d, input.dims(), axis, start, len));
    Tensor::from_op(
        input.device().clone(),
        out_shape,
        data,
        input.requires_grad(),
        Some(GradFn::SliceAxis {
            input: input.clone(),
            axis,
            start,
            len,
        }),
    )
}

/// Repeats KV heads along axis 1 for Grouped-Query / Multi-Query Attention.
/// Input: `[B, n_kv_head, T, D]` -> Output: `[B, n_kv_head * repeats, T, D]`.
pub fn repeat_kv_heads<B: Backend>(input: &Tensor<B>, repeats: usize) -> Tensor<B> {
    assert_eq!(input.rank(), 4, "repeat_kv_heads expects 4D tensor [B, H_kv, T, D]");
    if repeats == 1 {
        return input.clone();
    }
    let dims = input.dims();
    let (b, n_kv_head, t, d) = (dims[0], dims[1], dims[2], dims[3]);
    let data = input.with_data(|buf| B::repeat_kv_heads(buf, b, n_kv_head, t, d, repeats));
    Tensor::from_op(
        input.device().clone(),
        Shape::new(vec![b, n_kv_head * repeats, t, d]),
        data,
        input.requires_grad(),
        Some(GradFn::RepeatKvHeads {
            input: input.clone(),
            b,
            n_kv_head,
            t,
            d,
            repeats,
        }),
    )
}

/// 2D or batched matrix multiplication `A @ B` where leading batch dimensions match.
pub fn matmul<B: Backend>(a: &Tensor<B>, b: &Tensor<B>) -> Tensor<B> {
    let a_dims = a.dims();
    let b_dims = b.dims();
    assert!(a_dims.len() >= 2 && b_dims.len() >= 2, "matmul requires >= 2D tensors");
    assert_eq!(
        a_dims.len(),
        b_dims.len(),
        "matmul rank mismatch: {:?} vs {:?}",
        a_dims,
        b_dims
    );
    let r = a_dims.len();
    assert_eq!(
        &a_dims[..r - 2],
        &b_dims[..r - 2],
        "matmul batch dims mismatch: {:?} vs {:?}",
        a_dims,
        b_dims
    );
    let m = a_dims[r - 2];
    let k = a_dims[r - 1];
    let k2 = b_dims[r - 2];
    let n = b_dims[r - 1];
    assert_eq!(k, k2, "matmul inner dim mismatch: {:?} @ {:?}", a_dims, b_dims);

    let batch: usize = a_dims[..r - 2].iter().copied().product();
    let mut out_dims = a_dims[..r - 2].to_vec();
    out_dims.push(m);
    out_dims.push(n);

    let data = a.with_data(|ad| {
        b.with_data(|bd| B::batched_matmul(ad, false, bd, false, batch, m, k, n))
    });
    let req = a.requires_grad() || b.requires_grad();
    Tensor::from_op(
        a.device().clone(),
        Shape::new(out_dims),
        data,
        req,
        Some(GradFn::MatMul {
            a: a.clone(),
            b: b.clone(),
            batch,
            m,
            k,
            n,
        }),
    )
}

/// Fused affine projection `X @ W^T + b` over arbitrary leading dimensions `[..., in_features]`.
pub fn linear<B: Backend>(
    input: &Tensor<B>,
    weight: &Tensor<B>,
    bias: Option<&Tensor<B>>,
) -> Tensor<B> {
    let in_dims = input.dims();
    let w_dims = weight.dims();
    assert!(in_dims.len() >= 2, "linear input must have rank >= 2");
    assert_eq!(w_dims.len(), 2, "linear weight must be 2D [out, in]");
    let in_features = *in_dims.last().unwrap();
    let out_features = w_dims[0];
    assert_eq!(
        in_features, w_dims[1],
        "linear input last dim {} != weight in_features {}",
        in_features, w_dims[1]
    );
    if let Some(b) = bias {
        assert_eq!(b.dims(), &[out_features], "linear bias shape mismatch");
    }

    let n_rows: usize = in_dims[..in_dims.len() - 1].iter().copied().product();
    let mut out_dims = in_dims[..in_dims.len() - 1].to_vec();
    out_dims.push(out_features);

    let mut data = input.with_data(|xd| {
        weight.with_data(|wd| {
            B::batched_matmul(xd, false, wd, true, 1, n_rows, in_features, out_features)
        })
    });
    if let Some(b) = bias {
        data = b.with_data(|bd| {
            B::add_broadcast(
                &data,
                &[n_rows, out_features],
                bd,
                &[out_features],
                &[n_rows, out_features],
            )
        });
    }

    let req = input.requires_grad()
        || weight.requires_grad()
        || bias.is_some_and(|b| b.requires_grad());
    Tensor::from_op(
        input.device().clone(),
        Shape::new(out_dims),
        data,
        req,
        Some(GradFn::Linear {
            input: input.clone(),
            weight: weight.clone(),
            bias: bias.cloned(),
            n_rows,
            in_features,
            out_features,
        }),
    )
}

/// Embedding table lookup: `weight[indices]` mapping `[...]` -> `[..., embd]`.
pub fn embedding<B: Backend>(weight: &Tensor<B>, indices: &IntTensor<B>) -> Tensor<B> {
    let w_dims = weight.dims();
    assert_eq!(w_dims.len(), 2, "embedding weight must be 2D [vocab, embd]");
    let (vocab, embd) = (w_dims[0], w_dims[1]);

    let mut out_dims = indices.dims().to_vec();
    out_dims.push(embd);

    let data = weight.with_data(|wd| B::embedding_forward(wd, vocab, embd, indices.buffer()));
    Tensor::from_op(
        weight.device().clone(),
        Shape::new(out_dims),
        data,
        weight.requires_grad(),
        Some(GradFn::Embedding {
            weight: weight.clone(),
            indices: indices.clone(),
            vocab,
            embd,
        }),
    )
}

/// Exact Gaussian Error Linear Unit (PyTorch `nn.GELU()`).
pub fn gelu<B: Backend>(input: &Tensor<B>) -> Tensor<B> {
    let data = input.with_data(|xd| B::gelu_forward(xd));
    Tensor::from_op(
        input.device().clone(),
        input.shape().clone(),
        data,
        input.requires_grad(),
        Some(GradFn::Gelu {
            input: input.clone(),
        }),
    )
}

/// Numerically stable Softmax over the last dimension.
pub fn softmax<B: Backend>(input: &Tensor<B>) -> Tensor<B> {
    assert!(input.rank() >= 1, "softmax requires rank >= 1");
    let cols = *input.dims().last().unwrap();
    let rows = input.numel() / cols;
    let probs = input.with_data(|xd| B::softmax_forward(xd, rows, cols));
    Tensor::from_op(
        input.device().clone(),
        input.shape().clone(),
        probs.clone(),
        input.requires_grad(),
        Some(GradFn::Softmax {
            input: input.clone(),
            probs,
            rows,
            cols,
        }),
    )
}

/// LayerNorm over the last dimension with optional bias.
pub fn layer_norm<B: Backend>(
    x: &Tensor<B>,
    weight: &Tensor<B>,
    bias: Option<&Tensor<B>>,
    eps: f32,
) -> Tensor<B> {
    assert!(x.rank() >= 1, "layer_norm requires rank >= 1");
    let cols = *x.dims().last().unwrap();
    assert_eq!(weight.dims(), &[cols], "layer_norm weight shape mismatch");
    if let Some(b) = bias {
        assert_eq!(b.dims(), &[cols], "layer_norm bias shape mismatch");
    }
    let rows = x.numel() / cols;

    let (out, mean, rstd) = x.with_data(|xd| {
        weight.with_data(|wd| match bias {
            Some(b) => b.with_data(|bd| B::layer_norm_forward(xd, wd, Some(bd), rows, cols, eps)),
            None => B::layer_norm_forward(xd, wd, None, rows, cols, eps),
        })
    });

    let req = x.requires_grad()
        || weight.requires_grad()
        || bias.is_some_and(|b| b.requires_grad());
    Tensor::from_op(
        x.device().clone(),
        x.shape().clone(),
        out,
        req,
        Some(GradFn::LayerNorm {
            x: x.clone(),
            weight: weight.clone(),
            bias: bias.cloned(),
            mean,
            rstd,
            rows,
            cols,
        }),
    )
}

/// Fused cross-entropy loss over `[rows, vocab]` logits and `[rows]` targets.
pub fn cross_entropy<B: Backend>(logits: &Tensor<B>, targets: &IntTensor<B>) -> Tensor<B> {
    let l_dims = logits.dims();
    assert_eq!(l_dims.len(), 2, "cross_entropy expects 2D logits [N, V]");
    let (rows, vocab) = (l_dims[0], l_dims[1]);
    assert_eq!(
        targets.numel(),
        rows,
        "cross_entropy targets len {} != logits rows {}",
        targets.numel(),
        rows
    );

    let (loss_val, valid_count) =
        logits.with_data(|ld| B::cross_entropy_forward(ld, targets.buffer(), rows, vocab));
    let data = B::from_slice(logits.device(), &[loss_val]);
    Tensor::from_op(
        logits.device().clone(),
        Shape::scalar(),
        data,
        logits.requires_grad(),
        Some(GradFn::CrossEntropy {
            logits: logits.clone(),
            targets: targets.clone(),
            rows,
            vocab,
            valid_count,
        }),
    )
}

/// Inverted dropout with probability `p` and deterministic seed.
pub fn dropout<B: Backend>(input: &Tensor<B>, p: f32, seed: u64) -> Tensor<B> {
    if p == 0.0 {
        return input.clone();
    }
    let (out, mask) = input.with_data(|xd| B::dropout_forward(xd, p, seed));
    Tensor::from_op(
        input.device().clone(),
        input.shape().clone(),
        out,
        input.requires_grad(),
        Some(GradFn::Dropout {
            input: input.clone(),
            mask,
            p,
        }),
    )
}

/// Upper-triangular causal mask setting `j > i` to `-inf`.
pub fn causal_mask<B: Backend>(input: &Tensor<B>) -> Tensor<B> {
    let dims = input.dims();
    assert!(dims.len() >= 2, "causal_mask expects rank >= 2");
    let t = dims[dims.len() - 1];
    assert_eq!(dims[dims.len() - 2], t, "causal_mask requires square trailing dims [..., T, T]");
    let batch_heads: usize = dims[..dims.len() - 2].iter().copied().product();
    let data = input.with_data(|d| B::causal_mask_fill(d, batch_heads, t, f32::NEG_INFINITY));
    Tensor::from_op(
        input.device().clone(),
        input.shape().clone(),
        data,
        input.requires_grad(),
        Some(GradFn::CausalMask {
            input: input.clone(),
            batch_heads,
            t,
        }),
    )
}

/// Scaled dot-product causal attention delegated to `Backend::causal_sdpa_forward/backward`.
///
/// Supports arbitrary independent `d_qk` and `d_v`:
/// - `q`: `[B, H, T, D_qk]`
/// - `k`: `[B, H, T, D_qk]`
/// - `v`: `[B, H, T, D_v]`
/// - returns `[B, H, T, D_v]`.
pub fn causal_sdpa<B: Backend>(
    q: &Tensor<B>,
    k: &Tensor<B>,
    v: &Tensor<B>,
    dropout_p: f32,
    dropout_seed: Option<u64>,
) -> Tensor<B> {
    let qd = q.dims();
    let kd = k.dims();
    let vd = v.dims();
    assert_eq!(qd.len(), 4, "causal_sdpa expects 4D Q [B, H, T, D_qk]");
    assert_eq!(kd, qd, "causal_sdpa K shape {:?} must match Q shape {:?}", kd, qd);
    assert_eq!(vd.len(), 4, "causal_sdpa expects 4D V [B, H, T, D_v]");
    assert_eq!(
        &vd[..3],
        &qd[..3],
        "causal_sdpa V leading dims {:?} must match Q {:?}",
        &vd[..3],
        &qd[..3]
    );

    let (b, h, t, d_qk) = (qd[0], qd[1], qd[2], qd[3]);
    let d_v = vd[3];
    let batch_heads = b * h;

    let (out, saved) = q.with_data(|qb| {
        k.with_data(|kb| {
            v.with_data(|vb| {
                B::causal_sdpa_forward(qb, kb, vb, batch_heads, t, d_qk, d_v, dropout_p, dropout_seed)
            })
        })
    });

    let req = q.requires_grad() || k.requires_grad() || v.requires_grad();
    Tensor::from_op(
        q.device().clone(),
        Shape::new(vec![b, h, t, d_v]),
        out,
        req,
        Some(GradFn::CausalSdpa {
            q: q.clone(),
            k: k.clone(),
            v: v.clone(),
            saved,
            batch_heads,
            t,
            d_qk,
            d_v,
            dropout_p,
        }),
    )
}
