# Specification 02: `src/neural_network/` — Layers, Losses, Optimizers & Schedules

`src/neural_network/` builds standard deep-learning abstractions on top of `src/math/`. Every component mirrors PyTorch's `torch.nn` and `torch.optim` semantics as used in `/home/galactus/ai/nanoGPT`, while remaining completely backend-agnostic (`B: Backend`).

---

## 1. Module Structure

| File | Responsibility |
| --- | --- |
| `src/neural_network/module.rs` | `Parameter<B>`, `NamedParam<B>`, `StateDict<B>`, `TrainMode`, `Module<B>` helper conventions |
| `src/neural_network/init.rs` | Weight initialization helpers (`normal`, `zeros`, `ones`, GPT-2 residual scaling) |
| `src/neural_network/linear.rs` | `Linear<B>` with `(out_features, in_features)` weight layout and optional bias |
| `src/neural_network/embedding.rs` | `Embedding<B>` lookup table with shared-parameter weight-tying support |
| `src/neural_network/layer_norm.rs` | `LayerNorm<B>` with optional bias (`eps = 1e-5`), matching nanoGPT `LayerNorm` |
| `src/neural_network/dropout.rs` | `Dropout` (inverted dropout respecting train/eval mode) |
| `src/neural_network/loss.rs` | `cross_entropy_loss` with `ignore_index` |
| `src/neural_network/optimizer.rs` | `AdamW<B>` with decoupled weight decay and per-group decay config |
| `src/neural_network/grad.rs` | `clip_grad_norm` (global L2 norm clipping with tied-weight deduplication) |
| `src/neural_network/lr_scheduler.rs` | `CosineLrScheduler` (linear warmup + cosine decay to `min_lr`) |

---

## 2. Parameters, Modules & State Dictionaries (`module.rs`)

### 2.1 `Parameter<B>`
A `Parameter<B>` is a named, trainable leaf `Tensor<B>` (`requires_grad = true`, `is_leaf = true`):
```rust
pub struct NamedParam<B: Backend> {
    pub name: String,
    pub tensor: Tensor<B>,
}
```
- **Unique parameter traversal**: Helper `unique_parameters(named: &[NamedParam<B>]) -> Vec<NamedParam<B>>` deduplicates by `tensor.id()`, preserving the first occurrence's canonical name (e.g., `transformer.wte.weight` when tied with `lm_head.weight`).
- **StateDict**: Ordered map `BTreeMap<String, TensorData>` (where `TensorData { shape: Vec<usize>, data: Vec<f32> }`) for backend-independent checkpoint save/load and pretrained weight import.
  - Loading a `StateDict` validates every key name and exact tensor shape before copying into device buffers.

### 2.2 Training vs. Evaluation Mode (`TrainMode`)
```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainMode {
    Train,
    Eval,
}
```
- Passed cleanly or stored via `set_mode(TrainMode)` on modules (like `model.train()` / `model.eval()` in PyTorch).
- Controls `Dropout` behavior (active in `Train`, identity in `Eval`).

---

## 3. Weight Initialization (`init.rs`)

Faithfully implements GPT-2 / `nanoGPT` initialization:

| Layer / Parameter | Distribution | Formula |
| --- | --- | --- |
| `Linear.weight` (default) | $\mathcal{N}(0, 0.02^2)$ | `mean = 0.0, std = 0.02` |
| `Linear.bias` (if enabled) | Constant $0$ | `0.0` |
| `Embedding.weight` (`wte`, `wpe`) | $\mathcal{N}(0, 0.02^2)$ | `mean = 0.0, std = 0.02` |
| `LayerNorm.weight` | Constant $1$ | `1.0` |
| `LayerNorm.bias` (if enabled) | Constant $0$ | `0.0` |
| Residual projections (`*.c_proj.weight`) | $\mathcal{N}\!\left(0, \left(\frac{0.02}{\sqrt{2 \cdot n_{\text{layer}}}}\right)^2\right)$ | GPT-2 residual depth scaling |

All initializers consume an explicit `&mut Rng` so model initialization is 100% reproducible given a seed.

---

## 4. Neural Network Layers

### 4.1 `Linear<B>` (`linear.rs`)
```rust
pub struct Linear<B: Backend> {
    pub weight: Tensor<B>,         // shape: [out_features, in_features]
    pub bias: Option<Tensor<B>>,   // shape: [out_features]
}
```
- **Weight Shape Choice**: Stores `[out_features, in_features]` (identical to PyTorch `nn.Linear`).
  - Allows exact weight tying with `Embedding` (`[vocab_size, n_embd]`) without transposition.
  - Matches PyTorch checkpoint shapes 1-to-1.
- **Forward**:
  - Input `x` of shape `[..., in_features]` (commonly `[B, T, C]` or `[N, C]`).
  - Flattens leading dims to `[N, in_features]`, calls fused `linear_op(x, weight, bias)` computing $X W^\top + b$, and reshapes back to `[..., out_features]`.
- **Constructor for Weight Tying**:
  - `Linear::from_shared_weight(weight: Tensor<B>, bias: Option<Tensor<B>>)` creates `lm_head` directly sharing `wte.weight`.

### 4.2 `Embedding<B>` (`embedding.rs`)
```rust
pub struct Embedding<B: Backend> {
    pub weight: Tensor<B>, // shape: [num_embeddings, embedding_dim]
}
```
- **Forward**:
  - Input `idx: &IntTensor<B>` of shape `[...]` (e.g., `[B, T]` for tokens, `[T]` for positions).
  - Bounds-checks indices (`< num_embeddings`) in debug / backend validation.
  - Output shape: `[..., embedding_dim]`.
- **Slice/Crop**:
  - `crop_rows(new_num_embeddings: usize)` creates a truncated parameter tensor `[new_num_embeddings, embedding_dim]` (used by `GPT::crop_block_size`).

### 4.3 `LayerNorm<B>` (`layer_norm.rs`)
```rust
pub struct LayerNorm<B: Backend> {
    pub weight: Tensor<B>,        // shape: [ndim], init = 1.0
    pub bias: Option<Tensor<B>>,  // shape: [ndim], init = 0.0 (optional!)
    pub eps: f32,                 // 1e-5
}
```
- Mirrors nanoGPT's custom `LayerNorm(ndim, bias)` class which supports `bias = false`.
- **Forward**: Input `[..., ndim]` -> Output `[..., ndim]` via `ops::layer_norm`.

### 4.4 `Dropout` (`dropout.rs`)
```rust
pub struct Dropout {
    pub p: f32,
}
```
- **Forward**: `forward(&self, x: &Tensor<B>, mode: TrainMode, rng: &mut Rng) -> Tensor<B>`.
  - If `mode == TrainMode::Eval || self.p == 0.0`: returns `x.clone()` (zero-copy).
  - Else: draws a deterministic `u64` seed from `rng` and calls `ops::dropout(x, self.p, seed)`.

### 4.5 Cross-Entropy Loss (`loss.rs`)
- `cross_entropy_loss(logits: &Tensor<B>, targets: &IntTensor<B>) -> Tensor<B>`
  - Expects `logits` of shape `[N, V]` (or `[B, T, V]` reshaped to `[B*T, V]`) and `targets` of shape `[N]` (or `[B, T]`).
  - Ignores positions equal to `IGNORE_INDEX`.
  - Returns scalar `Tensor<B>` of shape `[]` (`numel = 1`) holding the mean loss over valid targets.

---

## 5. Optimization & Training Utilities

### 5.1 `AdamW<B>` (`optimizer.rs`)

Implements decoupled weight decay AdamW (Loshchilov & Hutter 2019), identical to `torch.optim.AdamW`:

#### Parameter Groups (nanoGPT Rule)
- Every unique trainable parameter tensor is assigned to one of two groups:
  - **Decay group** (`weight_decay = config.weight_decay`): all tensors with `ndim >= 2` (Linear weights + Embedding weights).
  - **No-decay group** (`weight_decay = 0.0`): all tensors with `ndim < 2` (all biases + LayerNorm weights).
- Logs counts on construction, matching `model.py`:
  - `num decayed parameter tensors: X, with Y parameters`
  - `num non-decayed parameter tensors: X, with Y parameters`

#### Per-Step Update Equations
At optimization step $t \ge 1$ (1-indexed), for each parameter $\theta$ with gradient $g$, learning rate $\eta$, weight decay $\lambda$, betas $(\beta_1, \beta_2)$, and $\epsilon = 10^{-8}$:
1. Decoupled weight decay:
   $$\theta \leftarrow \theta - \eta \lambda \theta$$
2. Exponential moving averages:
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g$$
   $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g^2$$
3. Bias-corrected estimates:
   $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
4. Parameter update:
   $$\theta \leftarrow \theta - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

#### Optimizer State & Methods
- `set_lr(&mut self, lr: f32)` — updated every iteration by the LR scheduler.
- `step(&mut self)` — increments `step += 1` and invokes `B::adamw_step` for each parameter with a present gradient.
- `zero_grad(&mut self)` — sets `param.grad = None` (equivalent to `zero_grad(set_to_none=True)` to free gradient memory immediately).
- `state_dict()` / `load_state_dict()` — serializes `step` and per-parameter `(m, v)` buffers keyed by canonical parameter name so resumed training continues smoothly without Adam warmup spikes!

### 5.2 Global Gradient Norm Clipping (`grad.rs`)
Implements `clip_grad_norm(params: &[NamedParam<B>], max_norm: f32) -> f32`:
1. Deduplicate `params` by `TensorId`.
2. Compute total global L2 norm:
   $$\|g\|_2 = \sqrt{\sum_{p \in \text{unique}} \text{B::l2\_norm\_sq}(p.\text{grad})}$$
3. Compute clip coefficient:
   $$c = \frac{\text{max\_norm}}{\|g\|_2 + 10^{-6}}$$
4. If $c < 1.0$: scale every unique parameter's gradient in-place by $c$ via `B::scale_inplace`.
5. Return original $\|g\|_2$ (useful for health logging).

### 5.3 Learning Rate Scheduler (`lr_scheduler.rs`)
Exact translation of `get_lr(it)` from `/home/galactus/ai/nanoGPT/train.py`:

```rust
pub struct CosineLrScheduler {
    pub learning_rate: f32,
    pub min_lr: f32,
    pub warmup_iters: usize,
    pub lr_decay_iters: usize,
    pub decay_lr: bool,
}
```
For iteration `it` (0-indexed):
- If `!decay_lr`: return `learning_rate`.
- If `it < warmup_iters`:
  $$\text{lr}(it) = \text{learning\_rate} \cdot \frac{it + 1}{\text{warmup\_iters} + 1}$$
- If `it > lr_decay_iters`:
  $$\text{lr}(it) = \text{min\_lr}$$
- Otherwise (`warmup_iters <= it <= lr_decay_iters`):
  $$r = \frac{it - \text{warmup\_iters}}{\text{lr\_decay\_iters} - \text{warmup\_iters}} \in [0, 1]$$
  $$\text{lr}(it) = \text{min\_lr} + \frac{1}{2}\left(1 + \cos(\pi r)\right)(\text{learning\_rate} - \text{min\_lr})$$
  (Edge case guard: if `lr_decay_iters == warmup_iters`, return `min_lr`.)
