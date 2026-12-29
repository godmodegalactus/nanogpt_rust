# Specification 01: `src/math/` — Tensors, Backends, Autograd & Mathematical Ops

`src/math/` provides the entire numerical foundation of the project: tensor storage, shape/broadcasting rules, the `Backend` compute abstraction (CPU today, GPU tomorrow), reverse-mode automatic differentiation, all differentiable primitive ops, and deterministic random number generation.

---

## 1. Module Structure

| File | Responsibility |
| --- | --- |
| `src/math/shape.rs` | `Shape`, row-major strides, broadcasting rules, axis normalization, view/reshape validation |
| `src/math/backend/mod.rs` | `Backend` trait, `Device` handle, `DType` enum, opaque buffer associated types |
| `src/math/backend/cpu.rs` | `CpuBackend` implementation (cache-blocked GEMM, `rayon` parallel kernels, fused primitives) |
| `src/math/tensor.rs` | `Tensor<B>`, `IntTensor<B>`, parameter IDs, convenience math methods, `to_vec()` |
| `src/math/autograd.rs` | Computation graph DAG nodes, `GradFn`, topological sort, `backward()`, `no_grad()` guard |
| `src/math/ops.rs` | Forward & backward definitions for every differentiable operation |
| `src/math/rng.rs` | Deterministic seeded PRNG (`Philox` / `SplitMix64 + Xoshiro256++`), Normal, Uniform, Multinomial |

---

## 2. Shapes, Memory Layout & Broadcasting (`shape.rs`)

### 2.1 Row-Major Contiguous Layout
- All tensors use **row-major (C-contiguous)** memory order by default.
- For a shape $S = [d_0, d_1, \dots, d_{r-1}]$:
  - Total elements: $\text{numel}(S) = \prod_{k=0}^{r-1} d_k$ (scalar shape `[]` has `numel = 1`).
  - Contiguous strides: $\text{stride}_{r-1} = 1$, $\text{stride}_k = \text{stride}_{k+1} \cdot d_{k+1}$.
- To keep both CPU and future GPU kernels clean and predictable, non-contiguous layout changes (`transpose`, `permute`, `slice`, `split`) produce materialized contiguous buffers via explicit backend kernels. (A future optimization can add strided views if needed without changing the public API.)

### 2.2 NumPy/PyTorch Broadcasting Rules
Two shapes $A$ and $B$ are broadcast-compatible if, when right-aligned (padding the shorter shape on the left with `1`s), for every dimension $k$:
$$a_k = b_k \quad \text{or} \quad a_k = 1 \quad \text{or} \quad b_k = 1$$
- Resulting dimension: $\max(a_k, b_k)$.
- **Backward rule for broadcasting**: If input $X$ of shape $S_X$ was broadcast to output shape $S_Y$, its incoming gradient $\frac{\partial L}{\partial Y}$ of shape $S_Y$ must be reduced back to $S_X$ via `sum_to_shape(grad_y, S_X)`:
  - Sum over all leading dimensions added during right-alignment.
  - Sum (keeping dim = 1) over every axis where $S_{X,k} = 1$ and $S_{Y,k} > 1$.

---

## 3. Compute Backend Abstraction (`backend/mod.rs`)

### 3.1 Core Invariant
Higher layers (`neural_network`, `transformer`) are generic over `B: Backend` (with a convenient type alias `pub type DefaultBackend = CpuBackend;`). They **never** access raw host slices directly; all computation dispatches through `Backend` methods operating on opaque `B::FloatBuffer` and `B::IntBuffer`.

### 3.2 `Backend` Trait Contract

```rust
pub trait Backend: Clone + Send + Sync + 'static {
    type Device: Clone + Debug + Send + Sync + 'static;
    type FloatBuffer: Clone + Debug + Send + Sync + 'static;
    type IntBuffer: Clone + Debug + Send + Sync + 'static;
    type MaskBuffer: Clone + Debug + Send + Sync + 'static; // Dropout binary mask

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
        a: &Self::FloatBuffer, a_shape: &[usize],
        b: &Self::FloatBuffer, b_shape: &[usize],
        out_shape: &[usize],
    ) -> Self::FloatBuffer;
    fn sum_to_shape(
        buf: &Self::FloatBuffer, in_shape: &[usize], out_shape: &[usize]
    ) -> Self::FloatBuffer;

    // --- Reductions ---
    fn sum_all(a: &Self::FloatBuffer) -> f32;
    fn l2_norm_sq(a: &Self::FloatBuffer) -> f32;

    // --- Linear Algebra ---
    /// Batched GEMM: C[b] = op(A[b]) @ op(B[b])
    /// batch_size = product of leading batch dims (1 for 2D matmul).
    /// If trans_a == false: A is (batch, M, K), else (batch, K, M).
    /// If trans_b == false: B is (batch, K, N), else (batch, N, K).
    /// Output C is (batch, M, N).
    fn batched_matmul(
        a: &Self::FloatBuffer, trans_a: bool,
        b: &Self::FloatBuffer, trans_b: bool,
        batch: usize, m: usize, k: usize, n: usize,
    ) -> Self::FloatBuffer;

    // --- Layout & Indexing ---
    fn permute(buf: &Self::FloatBuffer, shape: &[usize], axes: &[usize]) -> Self::FloatBuffer;
    fn slice_axis(
        buf: &Self::FloatBuffer, shape: &[usize], axis: usize, start: usize, len: usize
    ) -> Self::FloatBuffer;
    fn slice_axis_backward(
        grad_out: &Self::FloatBuffer, in_shape: &[usize], axis: usize, start: usize, len: usize
    ) -> Self::FloatBuffer;
    fn split_last_dim(
        buf: &Self::FloatBuffer, outer: usize, total_last: usize, chunks: usize
    ) -> Vec<Self::FloatBuffer>;
    fn concat_last_dim(
        bufs: &[&Self::FloatBuffer], outer: usize, chunk_size: usize
    ) -> Self::FloatBuffer;
    /// Repeat axis 1 (`n_kv_head`) by `repeats` for Grouped-Query / Multi-Query Attention.
    /// Input shape: `(b, n_kv_head, t, d)` -> Output shape: `(b, n_kv_head * repeats, t, d)`.
    fn repeat_kv_heads(
        buf: &Self::FloatBuffer, b: usize, n_kv_head: usize, t: usize, d: usize, repeats: usize
    ) -> Self::FloatBuffer;
    fn repeat_kv_heads_backward(
        grad_out: &Self::FloatBuffer, b: usize, n_kv_head: usize, t: usize, d: usize, repeats: usize
    ) -> Self::FloatBuffer;

    // --- Fused Neural Primitives (Forward & Backward) ---
    fn causal_mask_fill(buf: &Self::FloatBuffer, batch_heads: usize, t: usize, fill: f32) -> Self::FloatBuffer;
    fn causal_mask_backward(grad_out: &Self::FloatBuffer, batch_heads: usize, t: usize) -> Self::FloatBuffer;

    fn embedding_forward(
        weight: &Self::FloatBuffer, vocab: usize, embd: usize, indices: &Self::IntBuffer
    ) -> Self::FloatBuffer;
    fn embedding_backward(
        grad_out: &Self::FloatBuffer, vocab: usize, embd: usize, indices: &Self::IntBuffer
    ) -> Self::FloatBuffer;

    fn gelu_forward(x: &Self::FloatBuffer) -> Self::FloatBuffer;
    fn gelu_backward(x: &Self::FloatBuffer, grad_out: &Self::FloatBuffer) -> Self::FloatBuffer;

    fn softmax_forward(x: &Self::FloatBuffer, rows: usize, cols: usize) -> Self::FloatBuffer;
    fn softmax_backward(
        probs: &Self::FloatBuffer, grad_out: &Self::FloatBuffer, rows: usize, cols: usize
    ) -> Self::FloatBuffer;

    /// Returns (output, mean, rstd) where mean and rstd have shape (rows,).
    fn layer_norm_forward(
        x: &Self::FloatBuffer,
        weight: &Self::FloatBuffer,
        bias: Option<&Self::FloatBuffer>,
        rows: usize, cols: usize, eps: f32,
    ) -> (Self::FloatBuffer, Self::FloatBuffer, Self::FloatBuffer);

    /// Returns (grad_x, grad_weight, grad_bias).
    fn layer_norm_backward(
        x: &Self::FloatBuffer,
        weight: &Self::FloatBuffer,
        mean: &Self::FloatBuffer,
        rstd: &Self::FloatBuffer,
        grad_out: &Self::FloatBuffer,
        rows: usize, cols: usize, has_bias: bool,
    ) -> (Self::FloatBuffer, Self::FloatBuffer, Option<Self::FloatBuffer>);

    /// Fused Cross-Entropy over (rows, vocab). Targets with value u32::MAX (representing -1) are ignored.
    /// Returns (scalar_mean_loss, valid_count).
    fn cross_entropy_forward(
        logits: &Self::FloatBuffer, targets: &Self::IntBuffer, rows: usize, vocab: usize
    ) -> (f32, usize);
    fn cross_entropy_backward(
        logits: &Self::FloatBuffer, targets: &Self::IntBuffer,
        rows: usize, vocab: usize, grad_loss: f32, valid_count: usize
    ) -> Self::FloatBuffer;

    /// Inverted dropout: returns (output, mask).
    fn dropout_forward(
        x: &Self::FloatBuffer, p: f32, seed: u64
    ) -> (Self::FloatBuffer, Self::MaskBuffer);
    fn dropout_backward(
        grad_out: &Self::FloatBuffer, mask: &Self::MaskBuffer, p: f32
    ) -> Self::FloatBuffer;

    // --- Fused Optimizer Kernel ---
    fn adamw_step(
        param: &mut Self::FloatBuffer,
        grad: &Self::FloatBuffer,
        m: &mut Self::FloatBuffer,
        v: &mut Self::FloatBuffer,
        lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32, step: u64,
    );

    // --- High-Level Override Hook (Default = Primitive Attention; Future GPU = FlashAttention) ---
    fn causal_sdpa_forward(...) -> ... { /* default implementation via batched_matmul + mask + softmax */ }
}
```

> **Note on `ignore_index`**: PyTorch `nanoGPT` uses `ignore_index = -1` on `int64` targets. In Rust, token IDs are stored as `u32` (matching `u16` datasets up to 65,535 and supporting larger vocabs cleanly), and we define `pub const IGNORE_INDEX: u32 = u32::MAX;` (mapping `-1_i64` to `IGNORE_INDEX` at the boundary).

---

## 4. Tensor & Reverse-Mode Autograd Engine (`tensor.rs`, `autograd.rs`)

### 4.1 `Tensor<B>` Structure
A `Tensor<B>` is a lightweight, cheaply cloneable handle (`Clone` increments an `Arc` refcount — critical for weight tying and fan-out residual connections!):

```rust
pub type TensorId = u64; // Globally unique monotonic ID per allocated TensorNode

pub struct Tensor<B: Backend> {
    inner: Arc<TensorNode<B>>,
}

struct TensorNode<B: Backend> {
    id: TensorId,
    device: B::Device,
    shape: Shape,
    data: RwLock<B::FloatBuffer>,          // Mutable only for in-place parameter updates / init
    grad: RwLock<Option<B::FloatBuffer>>,  // Accumulated gradient (always populated for leaf params)
    requires_grad: bool,
    is_leaf: bool,
    grad_fn: Option<GradFn<B>>,            // None for leaves or tensors created in no_grad mode
}
```

### 4.2 Why `TensorId` + `Arc<TensorNode<B>>` Solves Everything Cleanly
1. **Residual Connections (`x + attn(ln_1(x))`)**: Cloning `x` creates a second `Tensor<B>` pointing to the exact same `TensorNode` (`TensorId`). During `backward()`, gradients from both the skip path and the attention path accumulate into `x`'s single `grad` slot.
2. **Weight Tying (`wte.weight` and `lm_head.weight`)**: Both layers hold clones of the exact same leaf `Tensor<B>`. They have the same `TensorId`, so:
   - Gradients from `lm_head` and `wte` automatically add together.
   - `get_num_params()`, `configure_optimizers()`, and `clip_grad_norm()` deduplicate by `TensorId` so the tied tensor is never double-counted or updated twice by `AdamW`!
3. **Deterministic Memory Cleanup**: Because forward graphs are strictly DAGs (acyclic), dropping `loss` after `loss.backward()` frees every intermediate `TensorNode` and its activation buffers immediately.

### 4.3 `no_grad` Guard
A thread-local flag `GRAD_ENABLED: Cell<bool>` (default `true`) controls whether operations record `grad_fn`:
```rust
pub fn no_grad<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
```
Inside `no_grad(|| ...)`, all outputs have `requires_grad = false` and `grad_fn = None`. Uses RAII drop-guard so panics still restore the previous state.

### 4.4 `backward()` Algorithm
Calling `loss.backward()` on a scalar tensor (`loss.numel() == 1`):
1. Build a post-order DFS topological ordering `topo: Vec<Tensor<B>>` of all reachable nodes with `requires_grad == true`, tracked by `HashSet<TensorId>`.
2. Initialize a temporary map `grads: HashMap<TensorId, B::FloatBuffer>` with `grads[loss.id] = B::ones(device, 1)`.
3. Iterate `node` in `topo.into_iter().rev()`:
   - Remove `grad_out` for `node.id` from `grads`.
   - If `node.is_leaf`: accumulate `grad_out` into `node.grad` (`None => Some(grad_out)`, `Some(g) => B::add_inplace(g, &grad_out)`). This naturally supports **gradient accumulation across micro-steps**!
   - If `let Some(grad_fn) = &node.grad_fn`: compute `(parent_tensor, grad_parent)` pairs and accumulate each into `grads[parent.id]`.
4. Drop `grads` — all non-leaf intermediate gradients are freed immediately.

---

## 5. Exact Mathematical Equations for Every Operation (`ops.rs`)

Let $G = \frac{\partial L}{\partial Y}$ denote the upstream gradient with respect to an operation's output $Y$.

### 5.1 Linear Algebra: `matmul(A, B)` & `linear(X, W, b)`
- **2D / Batched MatMul**: $Y = A B$ where $A \in \mathbb{R}^{\dots \times M \times K}$, $B \in \mathbb{R}^{\dots \times K \times N}$, $Y \in \mathbb{R}^{\dots \times M \times N}$.
  - $\frac{\partial L}{\partial A} = G B^\top$ (`batched_matmul(G, false, B, true)`)
  - $\frac{\partial L}{\partial B} = A^\top G$ (`batched_matmul(A, true, G, false)`)
- **Linear with Transposed Weight** ($X \in \mathbb{R}^{N \times C_{\text{in}}}$, $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}$, optional $b \in \mathbb{R}^{C_{\text{out}}}$, where $N = B \cdot T$):
  - Forward: $Y = X W^\top + b$ (`batched_matmul(X, false, W, true)` + broadcast $b$)
  - Backward:
    - $\frac{\partial L}{\partial X} = G W$ (`batched_matmul(G, false, W, false)`)
    - $\frac{\partial L}{\partial W} = G^\top X$ (`batched_matmul(G, true, X, false)`)
    - $\frac{\partial L}{\partial b} = \sum_{n=1}^{N} G_{n,:}$ (sum over all leading dims)

### 5.2 GELU (Exact Gaussian Error Linear Unit — PyTorch `nn.GELU()`)
- Forward:
  $$y = \frac{1}{2} x \left(1 + \operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right) = x \cdot \Phi(x)$$
- Backward:
  $$\frac{dy}{dx} = \Phi(x) + x \cdot \phi(x) = \frac{1}{2}\left(1 + \operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right) + \frac{x}{\sqrt{2\pi}} e^{-x^2 / 2}$$
  $$\frac{\partial L}{\partial x} = G \odot \frac{dy}{dx}$$
- Pure-Rust `erff` implementation (Abramowitz & Stegun 7.1.26 or Cody rational approximation accurate to $< 1.5 \times 10^{-7}$ in `f32`, zero external `libm` dependency).

### 5.3 Softmax (Last Dimension)
For each row $x \in \mathbb{R}^K$:
- Forward (numerically stable):
  $$m = \max_j x_j, \qquad p_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}$$
- Backward (using saved $p$):
  $$s = \sum_j G_j p_j, \qquad \frac{\partial L}{\partial x_i} = p_i (G_i - s)$$

### 5.4 LayerNorm (Last Dimension, Optional Bias)
For each row $x \in \mathbb{R}^C$ with weight $\gamma \in \mathbb{R}^C$, optional bias $\beta \in \mathbb{R}^C$, and $\epsilon = 10^{-5}$:
- Forward:
  $$\mu = \frac{1}{C} \sum_{i=1}^C x_i, \qquad \sigma^2 = \frac{1}{C} \sum_{i=1}^C (x_i - \mu)^2, \qquad r = \frac{1}{\sqrt{\sigma^2 + \epsilon}}$$
  $$\hat{x}_i = (x_i - \mu) r, \qquad y_i = \gamma_i \hat{x}_i + \beta_i$$
  Saves $(x, \mu, r)$ for backward.
- Backward (summed over all rows $n = 1 \dots N$ for $\gamma, \beta$):
  $$\frac{\partial L}{\partial \gamma_i} = \sum_{n=1}^N G_{n,i} \hat{x}_{n,i}, \qquad \frac{\partial L}{\partial \beta_i} = \sum_{n=1}^N G_{n,i}$$
  For each row $n$, let $u_i = G_{n,i} \gamma_i$:
  $$\frac{\partial L}{\partial x_{n,i}} = r_n \left( u_i - \frac{1}{C}\sum_{j=1}^C u_j - \hat{x}_{n,i} \cdot \frac{1}{C}\sum_{j=1}^C u_j \hat{x}_{n,j} \right)$$

### 5.5 Fused Cross-Entropy Loss (`ignore_index`)
Given logits $Z \in \mathbb{R}^{N \times V}$ and targets $t \in \{0, \dots, V-1, \text{IGNORE\_INDEX}\}^N$:
- Let $\mathcal{V} = \{n \mid t_n \neq \text{IGNORE\_INDEX}\}$ and $M = |\mathcal{V}|$.
- Forward (using log-sum-exp trick per row $n \in \mathcal{V}$):
  $$m_n = \max_j Z_{n,j}, \qquad \ell_n = -\left(Z_{n, t_n} - m_n - \ln \sum_{j=1}^V e^{Z_{n,j} - m_n}\right)$$
  $$L = \frac{1}{M} \sum_{n \in \mathcal{V}} \ell_n \quad (\text{or } 0 \text{ if } M = 0)$$
- Backward (given upstream scalar $g = \frac{\partial \mathcal{J}}{\partial L}$, normally $1.0$ or $1/\text{grad\_accum}$):
  - For $n \notin \mathcal{V}$: $\frac{\partial \mathcal{J}}{\partial Z_{n,j}} = 0$.
  - For $n \in \mathcal{V}$:
    $$p_{n,j} = \operatorname{softmax}(Z_n)_j, \qquad \frac{\partial \mathcal{J}}{\partial Z_{n,j}} = \frac{g}{M} \left(p_{n,j} - \mathbb{1}[j = t_n]\right)$$

### 5.6 Embedding Lookup
Given weight table $W \in \mathbb{R}^{V \times C}$ and indices $I \in \{0, \dots, V-1\}^{B \times T}$:
- Forward: $Y_{b,t,:} = W_{I_{b,t}, :}$
- Backward (scatter-add):
  $$\frac{\partial L}{\partial W_{v,:}} = \sum_{b,t : I_{b,t} = v} G_{b,t,:}$$

### 5.7 Inverted Dropout
Given drop probability $p \in [0, 1)$ and scale $s = \frac{1}{1 - p}$:
- Train mode forward: draw $m_i \sim \text{Bernoulli}(1 - p)$; $y_i = s \cdot m_i \cdot x_i$.
- Train mode backward: $\frac{\partial L}{\partial x_i} = s \cdot m_i \cdot G_i$.
- Eval mode (or $p = 0$): identity no-op (no mask allocated).

### 5.8 Causal Mask Fill
Given attention scores $A \in \mathbb{R}^{B \times H \times T \times T}$:
- Forward: $Y_{b,h,i,j} = -\infty$ for $j > i$, else $A_{b,h,i,j}$.
- Backward: $\frac{\partial L}{\partial A_{b,h,i,j}} = 0$ for $j > i$, else $G_{b,h,i,j}$.

---

## 6. Deterministic PRNG (`rng.rs`)

- **Algorithm**: `Xoshiro256++` seeded via `SplitMix64(seed)` — pure Rust, fast, high statistical quality, 100% deterministic across platforms.
- **Distributions**:
  - `next_u64()`, `gen_range_usize(upper)` (unbiased Lemire / rejection sampling for batch indices)
  - `next_f32_unit()` in $[0, 1)$
  - `next_normal_f32(mean, std)` via Box-Muller transform
  - `sample_multinomial(probs: &[f32]) -> usize` (CDF scan with floating-point guard clamping to last non-zero index)
- **Thread-safe seed derivation for parallel kernels** (e.g., `dropout_forward`, `randn`): per-block counter/hash seed derived from `(base_seed, chunk_idx)` so results are deterministic regardless of `rayon` thread scheduling!

---

## 7. CPU Backend Performance Strategy (`backend/cpu.rs`)

Although starting on CPU, training must be fast enough to make experimenting enjoyable (e.g., training `shakespeare_char` in seconds/minutes on multi-core x86_64):
1. **Cache-Blocked Auto-Vectorized GEMM (`sgemm`)**:
   - Tile dimensions tuned for L1/L2 cache (e.g. `MC = 64, KC = 256, NC = 64` or `MR = 8, NR = 8` micro-kernel register blocking).
   - Inner loop uses `i-k-j` ordering over contiguous slices so LLVM automatically emits AVX2/AVX-512 FMA instructions (`vfmadd231ps`).
   - Outer batch and `M`-tile loops parallelized with `rayon::par_iter`.
   - Zero heap allocations for transpose in `trans_a`/`trans_b` via packed tile buffers.
2. **Row-Parallel Fused Kernels**:
   - `softmax`, `layer_norm`, `cross_entropy`, `gelu`, `adamw_step` parallelize across rows / parameter chunks with `rayon` when `numel >= PARALLEL_THRESHOLD` (e.g., `4096`), avoiding thread-pool overhead on tiny tensors.
3. **Optional `native` CPU flags**:
   - Document `RUSTFLAGS="-C target-cpu=native"` (or `.cargo/config.toml`) to unlock AVX-512 / FMA on the host processor.
