# Specification 03: `src/transformer/` — GPT Architecture & Generation

`src/transformer/` implements the decoder-only GPT-2 architecture exactly as defined in `/home/galactus/ai/nanoGPT/model.py`, decomposed cleanly so each architectural component lives in its own readable file.

---

## 1. Module Structure

| File | nanoGPT Equivalent | Responsibility |
| --- | --- | --- |
| `src/transformer/config.rs` | `GPTConfig` + presets | Hyperparameters, validation, `gpt2` / `gpt2-medium` / `gpt2-large` / `gpt2-xl` presets |
| `src/transformer/attention.rs` | `CausalSelfAttention` | Fused QKV projection, multi-head reshape, scaled causal dot-product attention, output projection |
| `src/transformer/mlp.rs` | `MLP` | 4x expansion linear, exact GELU, contraction linear, dropout |
| `src/transformer/block.rs` | `Block` | Pre-LayerNorm residual transformer block |
| `src/transformer/gpt.rs` | `GPT` | Embeddings, weight-tied LM head, forward, init, parameter count, `crop_block_size`, `estimate_mfu`, `configure_optimizers` |
| `src/transformer/generate.rs` | `GPT.generate` | Autoregressive text generation with context cropping, temperature, top-k, multinomial sampling |

---

## 2. `GPTConfig` (`config.rs`)

All key architectural dimensions—embedding size, input/output sizes, Q/K/V projection matrix sizes, head counts, and MLP hidden layer widths/depths—are explicitly configurable while defaulting to exact GPT-2 parity when optional fields are omitted (`None`):

```rust
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GPTConfig {
    // --- Input & Output Sizes ---
    pub block_size: usize,                   // default: 1024 (max input sequence length T)
    pub vocab_size: usize,                   // default: 50304 (input vocabulary size; 50257 padded to multiple of 64)
    pub input_embd_dim: Option<usize>,       // default: None (= n_embd); if != n_embd, adds embd_in_proj(input_embd_dim -> n_embd)
    pub output_size: Option<usize>,          // default: None (= vocab_size); output dimension of lm_head
    pub tie_weights: Option<bool>,           // default: None (auto: true iff input_embd_dim == n_embd && output_size == vocab_size)

    // --- Core Transformer Size ---
    pub n_layer: usize,                      // default: 12 (number of transformer blocks)
    pub n_embd: usize,                       // default: 768 (residual stream / hidden dimension C)

    // --- Attention Q, K, V Matrix Sizes ---
    pub n_head: usize,                       // default: 12 (number of Q heads H_q)
    pub n_kv_head: Option<usize>,            // default: None (= n_head); K/V heads H_kv (supports MHA, GQA, MQA)
    pub head_dim: Option<usize>,             // default: None (= n_embd / n_head); base per-head dimension
    pub qk_head_dim: Option<usize>,          // default: None (= head_dim); per-head Q & K dot-product dim D_qk
    pub v_head_dim: Option<usize>,           // default: None (= head_dim); per-head V dim D_v

    // --- MLP Hidden Layers ---
    pub mlp_hidden_dims: Option<Vec<usize>>, // default: None (= [4 * n_embd]); supports 0, 1, or multiple hidden layers

    // --- Regularization & Biases ---
    pub dropout: f32,                        // default: 0.0
    pub bias: bool,                          // default: true (true for GPT-2 parity; false faster)
}
```

### Derived Effective Dimensions

| Parameter / Matrix | Formula | Standard GPT-2 Default |
| --- | --- | --- |
| Token & Pos Embeddings (`wte`, `wpe`) | `[vocab_size, D_in]`, `[block_size, D_in]` where `D_in = input_embd_dim.unwrap_or(n_embd)` | `[vocab_size, n_embd]` |
| Optional Input Projection (`embd_in_proj`) | `[n_embd, D_in]` (present only when `D_in != n_embd`) | Absent |
| $W_Q$ Projection Slice | `[H_q * D_qk, n_embd]` | `[n_embd, n_embd]` |
| $W_K$ Projection Slice | `[H_kv * D_qk, n_embd]` | `[n_embd, n_embd]` |
| $W_V$ Projection Slice | `[H_kv * D_v, n_embd]` | `[n_embd, n_embd]` |
| Fused `c_attn` Weight | `[H_q * D_qk + H_kv * D_qk + H_kv * D_v, n_embd]` | `[3 * n_embd, n_embd]` |
| Attention `c_proj` Weight | `[n_embd, H_q * D_v]` | `[n_embd, n_embd]` |
| MLP Layers | `n_embd -> h_0 -> ... -> h_{k-1} -> n_embd` (`[h_0, ...] = mlp_hidden_dims.unwrap_or([4 * n_embd])`) | `n_embd -> 4*n_embd -> n_embd` |
| Output Head (`lm_head`) | `[output_size.unwrap_or(vocab_size), n_embd]` (tied with `wte` when `tie_weights` resolves true) | `[vocab_size, n_embd]` (tied) |

### Validation Invariants
- `block_size > 0 && vocab_size > 0 && n_layer > 0 && n_embd > 0 && n_head > 0`
- `D_in > 0 && D_out > 0 && D_qk > 0 && D_v > 0`
- `H_kv > 0 && H_q % H_kv == 0`
- If `head_dim` is `None` and either `qk_head_dim` or `v_head_dim` is `None`, then `n_embd % n_head == 0`
- Every width in `mlp_hidden_dims` is `> 0`
- `0.0 <= dropout && dropout < 1.0`
- If `tie_weights == Some(true)`, then `D_in == n_embd && D_out == vocab_size`

### Built-in Presets

| Preset | `n_layer` | `n_head` | `n_embd` | `vocab_size` | `block_size` | `bias` | Approx. Non-Emb Params |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gpt2` | 12 | 12 | 768 | 50257 | 1024 | `true` | 124M |
| `gpt2-medium` | 24 | 16 | 1024 | 50257 | 1024 | `true` | 350M |
| `gpt2-large` | 36 | 20 | 1280 | 50257 | 1024 | `true` | 774M |
| `gpt2-xl` | 48 | 25 | 1600 | 50257 | 1024 | `true` | 1558M |
| `shakespeare_char_cpu` | 4 | 4 | 128 | 65 | 64 | `false` | ~0.8M |

---

## 3. `CausalSelfAttention<B>` (`attention.rs`)

### Submodules
Let $C = n_{\text{embd}}$, $H_q = n_{\text{head}}$, $H_{kv} = n_{\text{kv\_head}}$, $D_{qk} = \text{qk\_head\_dim}$, $D_v = \text{v\_head\_dim}$:
- `q_dim = H_q * D_qk`, `k_dim = H_kv * D_qk`, `v_dim = H_kv * D_v`, `attn_out_dim = H_q * D_v`.
- `c_attn: Linear<B>` — `in = C`, `out = q_dim + k_dim + v_dim`, `bias = config.bias` (equals `3 * C` for standard GPT-2)
- `c_proj: Linear<B>` — `in = attn_out_dim`, `out = C`, `bias = config.bias` *(scaled residual init)*
- `attn_dropout: Dropout` — `p = config.dropout`
- `resid_dropout: Dropout` — `p = config.dropout`

### Forward Dataflow & Exact Tensor Shapes
Let $B$ = batch size, $T$ = sequence length, $G = H_q / H_{kv}$ (KV head repeat factor):

1. **Fused QKV Projection & Slice**:
   - `qkv = c_attn(x)` $\to [B, T, q_{\text{dim}} + k_{\text{dim}} + v_{\text{dim}}]$
   - Slice along last axis into:
     - $Q_{\text{flat}}: [B, T, H_q \cdot D_{qk}]$
     - $K_{\text{flat}}: [B, T, H_{kv} \cdot D_{qk}]$
     - $V_{\text{flat}}: [B, T, H_{kv} \cdot D_v]$
2. **Multi-Head Reshape & Transpose**:
   - $Q \to [B, H_q, T, D_{qk}]$, $K \to [B, H_{kv}, T, D_{qk}]$, $V \to [B, H_{kv}, T, D_v]$.
   - If $G > 1$ (GQA/MQA): repeat $K$ and $V$ along axis 1 by $G$ via `repeat_kv_heads` $\to [B, H_q, T, D_{qk}]$ and $[B, H_q, T, D_v]$.
3. **Scaled Dot-Product Causal Attention** (delegated via `Backend::causal_sdpa` default or FlashAttention override):
   - Attention scores:
     $$A = \frac{1}{\sqrt{D_{qk}}} (Q K^\top) \quad \text{shape } [B, H_q, T, T]$$
   - Causal mask (prevent attending to future tokens $j > i$):
     $$A_{:,:,i,j} = -\infty \quad \forall j > i$$
   - Attention weights:
     $$P = \text{attn\_dropout}(\text{softmax}(A, \text{dim}=-1)) \quad \text{shape } [B, H_q, T, T]$$
   - Weighted value aggregation:
     $$Y = P V \quad \text{shape } [B, H_q, T, D_v]$$
4. **Re-assemble Heads**:
   - Permute $Y$ axes `(0, 2, 1, 3)` $\to [B, T, H_q, D_v]$ and reshape $\to [B, T, H_q \cdot D_v]$.
5. **Output Projection & Residual Dropout**:
   $$\text{out} = \text{resid\_dropout}(\text{c\_proj}(Y)) \quad \text{shape } [B, T, C]$$

---

## 4. `MLP<B>` (`mlp.rs`)

Configurable multi-layer perceptron supporting arbitrary input dimension, hidden layer list, and output dimension (`MLP::new(in_dim, &hidden_dims, out_dim, bias, dropout, ...)`).

### Submodules
Given `hidden_dims = [h_0, h_1, ..., h_{k-1}]` (default `[4 * n_embd]`):
- Standard 1-hidden-layer (`k == 1`, exact GPT-2 state_dict parity):
  - `c_fc: Linear<B>` — `in = in_dim`, `out = h_0`
  - `c_proj: Linear<B>` — `in = h_0`, `out = out_dim` *(scaled residual init)*
- Multi-hidden-layer (`k >= 2`):
  - `c_fc: Linear<B>` — `in = in_dim`, `out = h_0`
  - `c_hidden.{j}: Linear<B>` — `in = h_j`, `out = h_{j+1}` for $j = 0 \dots k-2$
  - `c_proj: Linear<B>` — `in = h_{k-1}`, `out = out_dim` *(scaled residual init)*
- Zero hidden layers (`k == 0`):
  - `c_proj: Linear<B>` — `in = in_dim`, `out = out_dim` *(scaled residual init)*
- `dropout: Dropout` — `p = config.dropout`

### Forward Dataflow
$$x \xrightarrow{\text{c\_fc}} \text{GELU} \xrightarrow{\text{c\_hidden.0}} \text{GELU} \cdots \xrightarrow{\text{c\_proj}} [B, T, \text{out\_dim}] \xrightarrow{\text{dropout}} [B, T, \text{out\_dim}]$$

---

## 5. `Block<B>` (`block.rs`)

Pre-LayerNorm Transformer block (GPT-2 style):

```mermaid
flowchart LR
    X["x (B, T, C)"] --> LN1["ln_1"] --> ATTN["CausalSelfAttention"] --> ADD1["+"]
    X --> ADD1
    ADD1 --> X1["x'"] --> LN2["ln_2"] --> MLP["MLP"] --> ADD2["+"]
    X1 --> ADD2
    ADD2 --> OUT["out (B, T, C)"]
```

- `ln_1: LayerNorm<B>`
- `attn: CausalSelfAttention<B>`
- `ln_2: LayerNorm<B>`
- `mlp: MLP<B>`
- Forward:
  ```rust
  let x = x.add(&self.attn.forward(&self.ln_1.forward(x), mode, rng));
  let x = x.add(&self.mlp.forward(&self.ln_2.forward(&x), mode, rng));
  ```

---

## 6. `GPT<B>` (`gpt.rs`)

### Submodules & Canonical `StateDict` Key Names
Exact parity with `/home/galactus/ai/nanoGPT/model.py` (and HuggingFace `GPT2LMHeadModel` after Conv1D transpose):

| Canonical Key | Shape | Notes |
| --- | --- | --- |
| `transformer.wte.weight` | `[vocab_size, D_in]` | Tied with `lm_head.weight` when `tie_weights` is active |
| `transformer.wpe.weight` | `[block_size, D_in]` | Learned positional embeddings |
| `transformer.embd_in_proj.weight` | `[n_embd, D_in]` | Optional: present only when `input_embd_dim != n_embd` |
| `transformer.embd_in_proj.bias` | `[n_embd]` | Optional (`input_embd_dim != n_embd && config.bias`) |
| `transformer.h.{i}.ln_1.weight` | `[n_embd]` | LayerNorm scale |
| `transformer.h.{i}.ln_1.bias` | `[n_embd]` | Present only when `config.bias == true` |
| `transformer.h.{i}.attn.c_attn.weight` | `[q_dim + k_dim + v_dim, n_embd]` | Fused QKV projection (`[3 * n_embd, n_embd]` default) |
| `transformer.h.{i}.attn.c_attn.bias` | `[q_dim + k_dim + v_dim]` | Optional (`config.bias`) |
| `transformer.h.{i}.attn.c_proj.weight` | `[n_embd, H_q * D_v]` | Scaled init: `0.02 / sqrt(2 * n_layer)` |
| `transformer.h.{i}.attn.c_proj.bias` | `[n_embd]` | Optional (`config.bias`) |
| `transformer.h.{i}.ln_2.weight` | `[n_embd]` | LayerNorm scale |
| `transformer.h.{i}.ln_2.bias` | `[n_embd]` | Optional (`config.bias`) |
| `transformer.h.{i}.mlp.c_fc.weight` | `[h_0, n_embd]` | First MLP hidden layer (`4 * n_embd` default; omitted if `mlp_hidden_dims = []`) |
| `transformer.h.{i}.mlp.c_fc.bias` | `[h_0]` | Optional (`config.bias`) |
| `transformer.h.{i}.mlp.c_hidden.{j}.weight` | `[h_{j+1}, h_j]` | Additional MLP hidden layers when `mlp_hidden_dims.len() > 1` |
| `transformer.h.{i}.mlp.c_hidden.{j}.bias` | `[h_{j+1}]` | Optional (`config.bias`) |
| `transformer.h.{i}.mlp.c_proj.weight` | `[n_embd, h_last]` | Scaled init: `0.02 / sqrt(2 * n_layer)` |
| `transformer.h.{i}.mlp.c_proj.bias` | `[n_embd]` | Optional (`config.bias`) |
| `transformer.ln_f.weight` | `[n_embd]` | Final LayerNorm scale |
| `transformer.ln_f.bias` | `[n_embd]` | Optional (`config.bias`) |
| `lm_head.weight` | `[D_out, n_embd]` | Same `Tensor<B>` handle as `transformer.wte.weight` when tied, else independent |

### Weight Tying Contract
- Construct `wte = Embedding::new(vocab_size, n_embd, ...)`.
- Construct `lm_head = Linear::from_shared_weight(wte.weight.clone(), None)`.
- Both share the exact same underlying `TensorNode<B>`, so gradients accumulate seamlessly and checkpoints store `transformer.wte.weight` as canonical (and bind `lm_head.weight` to the same tensor on load).

### Forward Pass (`GPT::forward`)
```rust
pub fn forward(
    &self,
    idx: &IntTensor<B>,              // shape: [B, T]
    targets: Option<&IntTensor<B>>,  // shape: [B, T]
    rng: &mut Rng,
) -> (Tensor<B>, Option<Tensor<B>>)
```
1. Extract `(B, T)` from `idx.shape()`. Assert `T <= self.config.block_size`.
2. Build position indices `pos = [0, 1, ..., T-1]` of shape `[T]`.
3. `tok_emb = self.wte.forward(idx)` (`[B, T, C]`), `pos_emb = self.wpe.forward(&pos)` (`[T, C]`).
4. `x = self.drop.forward(&tok_emb.add_broadcast(&pos_emb), self.mode, rng)`.
5. For each `block` in `&self.h`: `x = block.forward(&x, self.mode, rng)`.
6. `x = self.ln_f.forward(&x)`.
7. Branch on `targets`:
   - `Some(tgt)`:
     - `logits = self.lm_head.forward(&x)` (`[B, T, V]`)
     - `loss = cross_entropy_loss(&logits.reshape(&[B * T, V]), &tgt.reshape(&[B * T]))`
     - return `(logits, Some(loss))`
   - `None` (inference mini-optimization):
     - Slice last position: `x_last = x.slice_axis(1, T - 1, 1)` (`[B, 1, C]`)
     - `logits = self.lm_head.forward(&x_last)` (`[B, 1, V]`)
     - return `(logits, None)`

### Helper Methods
- `get_num_params(&self, non_embedding: bool) -> usize`:
  - Sum unique `p.numel()` (deduplicated by `TensorId`).
  - If `non_embedding`, subtract `self.wpe.weight.numel()` (keeps `wte.weight` since it doubles as `lm_head.weight`).
- `crop_block_size(&mut self, block_size: usize)`:
  - Assert `block_size <= self.config.block_size`.
  - Truncate `wpe.weight` to `[block_size, n_embd]` and update `self.config.block_size`.
- `configure_optimizers(&self, weight_decay: f32, lr: f32, betas: (f32, f32)) -> AdamW<B>`:
  - Splits unique parameters into 2D+ (weight decay) and <2D (no decay).
- `estimate_mfu(&self, fwdbwd_per_iter: usize, dt_secs: f64) -> f64`:
  - Generalized PaLM Appendix B formula (reduces identically to $6N + 12 L H Q T$ when $D_{qk} = D_v = Q$):
    $$N = \text{get\_num\_params}(\text{true})$$
    $$\text{flops\_per\_token} = 6N + 6 \cdot n_{\text{layer}} \cdot H_q \cdot (D_{qk} + D_v) \cdot \text{block\_size}$$
    $$\text{flops\_achieved} = \frac{\text{flops\_per\_token} \cdot \text{block\_size} \cdot \text{fwdbwd\_per\_iter}}{dt}$$
    $$\text{mfu} = \frac{\text{flops\_achieved}}{312 \times 10^{12}}$$
  - Also expose `estimate_flops_per_iter` so CPU logs can display both GFLOP/s and tokens/sec clearly alongside MFU.

---

## 7. Autoregressive Generation (`generate.rs`)

```rust
pub struct GenerateConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,       // default: 0.8 (> 0.0)
    pub top_k: Option<usize>,   // default: Some(200)
}
```

Executed inside `math::autograd::no_grad` with model in `TrainMode::Eval`:
1. Maintain `tokens: Vec<Vec<u32>>` (shape `[B, current_len]`).
2. Repeat `max_new_tokens` times:
   - Crop each sequence to the last `min(current_len, config.block_size)` tokens $\to$ `idx_cond`.
   - `(logits, _) = model.forward(&idx_cond, None, rng)` $\to$ `[B, 1, V]`.
   - Copy last-step logits to host (`B * V` floats — tiny!) and for each batch item:
     - Divide logits by `temperature`.
     - If `Some(k) = top_k`: let $k' = \min(k, V)$; find the $k'$-th largest value $v_{\text{thresh}}$ (via `select_nth_unstable_by` in $O(V)$ average time!) and set all entries $< v_{\text{thresh}}$ to $-\infty$.
     - Apply numerically stable softmax $\to$ probability vector `probs`.
     - Sample `next_tok = rng.sample_multinomial(&probs) as u32`.
     - Append `next_tok` to `tokens[b]`.
3. Return `tokens`.

*(Future optimization hook for Phase 3/GPU: optional KV-cache struct passed to `CausalSelfAttention` for $O(T)$ per-token decoding instead of $O(T^2)$ full recomputation, keeping the default non-cached path identical to `nanoGPT`.)*
