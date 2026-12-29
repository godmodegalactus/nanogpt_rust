//! Reverse-mode automatic differentiation engine (DAG construction, topological sort, `no_grad`).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use crate::math::backend::{Backend, SdpaSaved};
use crate::math::shape::{invert_permutation, Shape};
use crate::math::tensor::{IntTensor, Tensor, TensorId};

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Returns whether autograd graph recording is currently active on this thread.
#[inline]
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|c| c.get())
}

struct NoGradGuard {
    prev: bool,
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|c| c.set(self.prev));
    }
}

/// Executes `f` with gradient tracking disabled (panic-safe RAII guard).
pub fn no_grad<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    let prev = GRAD_ENABLED.with(|c| {
        let old = c.get();
        c.set(false);
        old
    });
    let _guard = NoGradGuard { prev };
    f()
}

/// Differentiable backward closures stored on non-leaf computation graph nodes.
pub(crate) enum GradFn<B: Backend> {
    Add {
        a: Tensor<B>,
        b: Tensor<B>,
    },
    Sub {
        a: Tensor<B>,
        b: Tensor<B>,
    },
    Mul {
        a: Tensor<B>,
        b: Tensor<B>,
    },
    Scale {
        a: Tensor<B>,
        scalar: f32,
    },
    AddBroadcast {
        a: Tensor<B>,
        b: Tensor<B>,
        out_shape: Shape,
    },
    SumAll {
        input: Tensor<B>,
    },
    Reshape {
        input: Tensor<B>,
    },
    Permute {
        input: Tensor<B>,
        axes: Vec<usize>,
        out_shape: Shape,
    },
    SliceAxis {
        input: Tensor<B>,
        axis: usize,
        start: usize,
        len: usize,
    },
    RepeatKvHeads {
        input: Tensor<B>,
        b: usize,
        n_kv_head: usize,
        t: usize,
        d: usize,
        repeats: usize,
    },
    MatMul {
        a: Tensor<B>,
        b: Tensor<B>,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    },
    Linear {
        input: Tensor<B>,
        weight: Tensor<B>,
        bias: Option<Tensor<B>>,
        n_rows: usize,
        in_features: usize,
        out_features: usize,
    },
    Embedding {
        weight: Tensor<B>,
        indices: IntTensor<B>,
        vocab: usize,
        embd: usize,
    },
    Gelu {
        input: Tensor<B>,
    },
    Softmax {
        input: Tensor<B>,
        probs: B::FloatBuffer,
        rows: usize,
        cols: usize,
    },
    LayerNorm {
        x: Tensor<B>,
        weight: Tensor<B>,
        bias: Option<Tensor<B>>,
        mean: B::FloatBuffer,
        rstd: B::FloatBuffer,
        rows: usize,
        cols: usize,
    },
    CrossEntropy {
        logits: Tensor<B>,
        targets: IntTensor<B>,
        rows: usize,
        vocab: usize,
        valid_count: usize,
    },
    Dropout {
        input: Tensor<B>,
        mask: B::MaskBuffer,
        p: f32,
    },
    CausalMask {
        input: Tensor<B>,
        batch_heads: usize,
        t: usize,
    },
    CausalSdpa {
        q: Tensor<B>,
        k: Tensor<B>,
        v: Tensor<B>,
        saved: SdpaSaved<B>,
        batch_heads: usize,
        t: usize,
        d_qk: usize,
        d_v: usize,
        dropout_p: f32,
    },
}

impl<B: Backend> GradFn<B> {
    fn visit_inputs(&self, mut f: impl FnMut(&Tensor<B>)) {
        match self {
            GradFn::Add { a, b }
            | GradFn::Sub { a, b }
            | GradFn::Mul { a, b }
            | GradFn::AddBroadcast { a, b, .. }
            | GradFn::MatMul { a, b, .. } => {
                f(a);
                f(b);
            }
            GradFn::Scale { a, .. } => f(a),
            GradFn::SumAll { input }
            | GradFn::Reshape { input }
            | GradFn::Permute { input, .. }
            | GradFn::SliceAxis { input, .. }
            | GradFn::RepeatKvHeads { input, .. }
            | GradFn::Gelu { input }
            | GradFn::Softmax { input, .. }
            | GradFn::Dropout { input, .. }
            | GradFn::CausalMask { input, .. } => f(input),
            GradFn::Linear {
                input,
                weight,
                bias,
                ..
            } => {
                f(input);
                f(weight);
                if let Some(b) = bias {
                    f(b);
                }
            }
            GradFn::Embedding { weight, .. } => f(weight),
            GradFn::LayerNorm {
                x, weight, bias, ..
            } => {
                f(x);
                f(weight);
                if let Some(b) = bias {
                    f(b);
                }
            }
            GradFn::CrossEntropy { logits, .. } => f(logits),
            GradFn::CausalSdpa { q, k, v, .. } => {
                f(q);
                f(k);
                f(v);
            }
        }
    }

    fn backward(&self, grad_out: &B::FloatBuffer) -> Vec<(Tensor<B>, B::FloatBuffer)> {
        match self {
            GradFn::Add { a, b } => {
                let mut res = Vec::with_capacity(2);
                if a.requires_grad() {
                    res.push((a.clone(), grad_out.clone()));
                }
                if b.requires_grad() {
                    res.push((b.clone(), grad_out.clone()));
                }
                res
            }
            GradFn::Sub { a, b } => {
                let mut res = Vec::with_capacity(2);
                if a.requires_grad() {
                    res.push((a.clone(), grad_out.clone()));
                }
                if b.requires_grad() {
                    res.push((b.clone(), B::scale(grad_out, -1.0)));
                }
                res
            }
            GradFn::Mul { a, b } => {
                let mut res = Vec::with_capacity(2);
                if a.requires_grad() {
                    let ga = b.with_data(|bd| B::mul(grad_out, bd));
                    res.push((a.clone(), ga));
                }
                if b.requires_grad() {
                    let gb = a.with_data(|ad| B::mul(grad_out, ad));
                    res.push((b.clone(), gb));
                }
                res
            }
            GradFn::Scale { a, scalar } => {
                if a.requires_grad() {
                    vec![(a.clone(), B::scale(grad_out, *scalar))]
                } else {
                    Vec::new()
                }
            }
            GradFn::AddBroadcast { a, b, out_shape } => {
                let mut res = Vec::with_capacity(2);
                if a.requires_grad() {
                    let ga = B::sum_to_shape(grad_out, out_shape.dims(), a.dims());
                    res.push((a.clone(), ga));
                }
                if b.requires_grad() {
                    let gb = B::sum_to_shape(grad_out, out_shape.dims(), b.dims());
                    res.push((b.clone(), gb));
                }
                res
            }
            GradFn::SumAll { input } => {
                if input.requires_grad() {
                    let g = B::to_vec(grad_out)[0];
                    vec![(input.clone(), B::full(input.device(), input.numel(), g))]
                } else {
                    Vec::new()
                }
            }
            GradFn::Reshape { input } => {
                if input.requires_grad() {
                    vec![(input.clone(), grad_out.clone())]
                } else {
                    Vec::new()
                }
            }
            GradFn::Permute {
                input,
                axes,
                out_shape,
            } => {
                if input.requires_grad() {
                    let inv = invert_permutation(axes);
                    let gi = B::permute(grad_out, out_shape.dims(), &inv);
                    vec![(input.clone(), gi)]
                } else {
                    Vec::new()
                }
            }
            GradFn::SliceAxis {
                input,
                axis,
                start,
                len,
            } => {
                if input.requires_grad() {
                    let gi = B::slice_axis_backward(grad_out, input.dims(), *axis, *start, *len);
                    vec![(input.clone(), gi)]
                } else {
                    Vec::new()
                }
            }
            GradFn::RepeatKvHeads {
                input,
                b,
                n_kv_head,
                t,
                d,
                repeats,
            } => {
                if input.requires_grad() {
                    let gi =
                        B::repeat_kv_heads_backward(grad_out, *b, *n_kv_head, *t, *d, *repeats);
                    vec![(input.clone(), gi)]
                } else {
                    Vec::new()
                }
            }
            GradFn::MatMul {
                a,
                b,
                batch,
                m,
                k,
                n,
            } => {
                let mut res = Vec::with_capacity(2);
                if a.requires_grad() {
                    let ga = b.with_data(|bd| {
                        B::batched_matmul(grad_out, false, bd, true, *batch, *m, *n, *k)
                    });
                    res.push((a.clone(), ga));
                }
                if b.requires_grad() {
                    let gb = a.with_data(|ad| {
                        B::batched_matmul(ad, true, grad_out, false, *batch, *k, *m, *n)
                    });
                    res.push((b.clone(), gb));
                }
                res
            }
            GradFn::Linear {
                input,
                weight,
                bias,
                n_rows,
                in_features,
                out_features,
            } => {
                let mut res = Vec::with_capacity(3);
                if input.requires_grad() {
                    // dX = G @ W : (N, out) @ (out, in) -> (N, in)
                    let gx = weight.with_data(|wd| {
                        B::batched_matmul(grad_out, false, wd, false, 1, *n_rows, *out_features, *in_features)
                    });
                    res.push((input.clone(), gx));
                }
                if weight.requires_grad() {
                    // dW = G^T @ X : (out, N) @ (N, in) -> (out, in)
                    let gw = input.with_data(|xd| {
                        B::batched_matmul(grad_out, true, xd, false, 1, *out_features, *n_rows, *in_features)
                    });
                    res.push((weight.clone(), gw));
                }
                if let Some(b) = bias
                    && b.requires_grad()
                {
                    let gb = B::sum_to_shape(grad_out, &[*n_rows, *out_features], &[*out_features]);
                    res.push((b.clone(), gb));
                }
                res
            }
            GradFn::Embedding {
                weight,
                indices,
                vocab,
                embd,
            } => {
                if weight.requires_grad() {
                    let gw = B::embedding_backward(grad_out, *vocab, *embd, indices.buffer());
                    vec![(weight.clone(), gw)]
                } else {
                    Vec::new()
                }
            }
            GradFn::Gelu { input } => {
                if input.requires_grad() {
                    let gx = input.with_data(|xd| B::gelu_backward(xd, grad_out));
                    vec![(input.clone(), gx)]
                } else {
                    Vec::new()
                }
            }
            GradFn::Softmax {
                input,
                probs,
                rows,
                cols,
            } => {
                if input.requires_grad() {
                    let gx = B::softmax_backward(probs, grad_out, *rows, *cols);
                    vec![(input.clone(), gx)]
                } else {
                    Vec::new()
                }
            }
            GradFn::LayerNorm {
                x,
                weight,
                bias,
                mean,
                rstd,
                rows,
                cols,
            } => {
                let has_bias = bias.is_some();
                let (gx, gw, gb) = x.with_data(|xd| {
                    weight.with_data(|wd| {
                        B::layer_norm_backward(xd, wd, mean, rstd, grad_out, *rows, *cols, has_bias)
                    })
                });
                let mut res = Vec::with_capacity(3);
                if x.requires_grad() {
                    res.push((x.clone(), gx));
                }
                if weight.requires_grad() {
                    res.push((weight.clone(), gw));
                }
                if let (Some(b), Some(gb_buf)) = (bias, gb)
                    && b.requires_grad()
                {
                    res.push((b.clone(), gb_buf));
                }
                res
            }
            GradFn::CrossEntropy {
                logits,
                targets,
                rows,
                vocab,
                valid_count,
            } => {
                if logits.requires_grad() {
                    let grad_loss = B::to_vec(grad_out)[0];
                    let gl = B::cross_entropy_backward(
                        &logits.inner.data.read().unwrap(),
                        targets.buffer(),
                        *rows,
                        *vocab,
                        grad_loss,
                        *valid_count,
                    );
                    vec![(logits.clone(), gl)]
                } else {
                    Vec::new()
                }
            }
            GradFn::Dropout { input, mask, p } => {
                if input.requires_grad() {
                    let gx = B::dropout_backward(grad_out, mask, *p);
                    vec![(input.clone(), gx)]
                } else {
                    Vec::new()
                }
            }
            GradFn::CausalMask {
                input,
                batch_heads,
                t,
            } => {
                if input.requires_grad() {
                    let gx = B::causal_mask_backward(grad_out, *batch_heads, *t);
                    vec![(input.clone(), gx)]
                } else {
                    Vec::new()
                }
            }
            GradFn::CausalSdpa {
                q,
                k,
                v,
                saved,
                batch_heads,
                t,
                d_qk,
                d_v,
                dropout_p,
            } => {
                let (gq, gk, gv) = q.with_data(|qd| {
                    k.with_data(|kd| {
                        v.with_data(|vd| {
                            B::causal_sdpa_backward(
                                qd,
                                kd,
                                vd,
                                saved,
                                grad_out,
                                *batch_heads,
                                *t,
                                *d_qk,
                                *d_v,
                                *dropout_p,
                            )
                        })
                    })
                });
                let mut res = Vec::with_capacity(3);
                if q.requires_grad() {
                    res.push((q.clone(), gq));
                }
                if k.requires_grad() {
                    res.push((k.clone(), gk));
                }
                if v.requires_grad() {
                    res.push((v.clone(), gv));
                }
                res
            }
        }
    }
}

/// Runs reverse-mode automatic differentiation from scalar `root`,
/// accumulating gradients into all reachable leaf tensors.
pub fn backward<B: Backend>(root: &Tensor<B>) {
    assert_eq!(
        root.numel(),
        1,
        "backward() can only be called on a scalar (1-element) tensor, got shape {:?}",
        root.dims()
    );
    if !root.requires_grad() {
        return;
    }

    // 1. Build post-order topological ordering via iterative DFS (avoids stack overflow on deep graphs)
    let mut visited = HashSet::<TensorId>::new();
    let mut topo = Vec::<Tensor<B>>::new();
    let mut stack: Vec<(Tensor<B>, bool)> = vec![(root.clone(), false)];

    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            topo.push(node);
            continue;
        }
        if !visited.insert(node.id()) {
            continue;
        }
        stack.push((node.clone(), true));
        if let Some(grad_fn) = &node.inner.grad_fn {
            grad_fn.visit_inputs(|parent| {
                if parent.requires_grad() && !visited.contains(&parent.id()) {
                    stack.push((parent.clone(), false));
                }
            });
        }
    }

    // 2. Reverse-mode gradient propagation
    let mut grads = HashMap::<TensorId, B::FloatBuffer>::new();
    grads.insert(root.id(), B::ones(root.device(), 1));

    for node in topo.into_iter().rev() {
        let Some(grad_out) = grads.remove(&node.id()) else {
            continue;
        };

        if node.is_leaf() {
            let mut slot = node.inner.grad.write().unwrap();
            match slot.as_mut() {
                Some(existing) => B::add_inplace(existing, &grad_out),
                None => *slot = Some(grad_out),
            }
            continue;
        }

        if let Some(grad_fn) = &node.inner.grad_fn {
            for (parent, parent_grad) in grad_fn.backward(&grad_out) {
                if !parent.requires_grad() {
                    continue;
                }
                match grads.get_mut(&parent.id()) {
                    Some(existing) => B::add_inplace(existing, &parent_grad),
                    None => {
                        grads.insert(parent.id(), parent_grad);
                    }
                }
            }
        }
    }
}
