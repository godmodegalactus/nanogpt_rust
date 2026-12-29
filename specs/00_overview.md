# nanoGPT-Rust — System Overview & Architecture Specification

This specification defines the Rust reimplementation of [`/home/galactus/ai/nanoGPT`](file:///home/galactus/ai/nanoGPT) in `/home/galactus/ai/nanogpt_rust`.

## 1. Goals & Design Philosophy

1. **Educational Clarity ("Easy to Look Up How It Works")**
   - Code is strictly organized into three conceptual layers so any concept can be looked up directly by domain:
     - `src/math/` — Tensors, shapes, compute backends, reverse-mode autograd, linear algebra, math ops, and PRNG.
     - `src/neural_network/` — Deep learning abstractions (`Module`, `Parameter`), layers (`Linear`, `Embedding`, `LayerNorm`, `Dropout`), losses (`CrossEntropy`), optimizers (`AdamW`), gradient clipping, initialization, and LR scheduling.
     - `src/transformer/` — GPT-specific architecture (`GPTConfig`, `CausalSelfAttention`, `MLP`, `Block`, `GPT`, autoregressive generation, MFU estimation).
   - No opaque third-party ML frameworks (`torch`, `candle`, `burn`). Every forward and backward formula is written explicitly in Rust and cross-checked with numerical finite-difference gradient tests.
2. **Faithful Parity with `nanoGPT`**
   - Reproduces the exact model architecture, weight initialization, weight tying, optional bias in `Linear`/`LayerNorm`, AdamW parameter-group weight decay split, cosine LR schedule with warmup, gradient accumulation, gradient clipping, top-k temperature sampling, and `u16` binary dataset format of `/home/galactus/ai/nanoGPT`.
   - Binary datasets (`train.bin`, `val.bin`) are wire-compatible with Python `nanoGPT`.
   - Parameter naming matches PyTorch `state_dict` keys so pretrained OpenAI/HuggingFace GPT-2 weights can be imported cleanly.
3. **CPU-First, GPU-Ready Architecture**
   - Initial implementation runs on multi-core CPU (`CpuBackend` with cache-blocked SIMD-friendly GEMM + `rayon` parallelism).
   - All tensor storage and kernel execution sit behind a strict `Backend` trait (`src/math/backend/`). Neither `src/neural_network/` nor `src/transformer/` ever accesses raw CPU slices (`&[f32]`), enabling future drop-in `CudaBackend` or `WgpuBackend` implementations with zero changes to model or training code.

---

## 2. Repository & Module Layout

```text
nanogpt_rust/
├── Cargo.toml
├── specs/                              # Design & mathematical specifications
│   ├── 00_overview.md                  # This document
│   ├── 01_math.md                      # Tensor, Backend trait, Autograd, Ops, RNG, CPU kernels
│   ├── 02_neural_network.md            # Module, Layers, Loss, Init, AdamW, GradClip, Scheduler
│   ├── 03_transformer.md               # GPTConfig, CausalSelfAttention, MLP, Block, GPT, Generate
│   ├── 04_training_and_io.md           # Data, Tokenizers, CLI/TOML Config, Train/Sample/Bench, Checkpoints
│   └── 05_gpu_roadmap.md               # CPU -> GPU migration contract, CUDA/wgpu, FlashAttention, Mixed Precision
├── configs/                            # TOML equivalents of nanoGPT/config/*.py
│   ├── train_shakespeare_char.toml
│   ├── train_shakespeare_char_cpu.toml
│   ├── train_gpt2.toml
│   ├── finetune_shakespeare.toml
│   └── eval_gpt2.toml
├── src/
│   ├── lib.rs                          # Public crate exports: math, neural_network, transformer, data, io
│   ├── math/                           # LAYER 1: Mathematical Engine & Compute Backends
│   │   ├── mod.rs
│   │   ├── backend/
│   │   │   ├── mod.rs                  # Backend trait, Device, DType
│   │   │   └── cpu.rs                  # CpuBackend (parallel cache-blocked GEMM, fused CPU kernels)
│   │   ├── shape.rs                    # Shape, strides, broadcasting, axis validation
│   │   ├── tensor.rs                   # Tensor<B> user-facing handle & convenience methods
│   │   ├── autograd.rs                 # Reverse-mode DAG, topological sort, backward(), no_grad()
│   │   ├── ops.rs                      # Differentiable math ops (forward + GradFn definitions)
│   │   └── rng.rs                      # Deterministic seeded PRNG (Normal, Uniform, Multinomial)
│   ├── neural_network/                 # LAYER 2: Neural Network Building Blocks
│   │   ├── mod.rs
│   │   ├── module.rs                   # Module<B> trait, Parameter<B>, StateDict, TrainMode
│   │   ├── init.rs                     # Weight initialization (Normal, scaled residual, zeros, ones)
│   │   ├── linear.rs                   # Linear(in_features, out_features, bias)
│   │   ├── embedding.rs                # Embedding(num_embeddings, embedding_dim) + weight tying
│   │   ├── layer_norm.rs               # LayerNorm(ndim, bias, eps=1e-5)
│   │   ├── dropout.rs                  # Inverted Dropout(p)
│   │   ├── loss.rs                     # CrossEntropyLoss(ignore_index)
│   │   ├── optimizer.rs                # AdamW with decoupled weight decay & param groups
│   │   ├── grad.rs                     # Global L2 gradient norm clipping
│   │   └── lr_scheduler.rs             # Linear warmup + cosine decay LR schedule
│   ├── transformer/                    # LAYER 3: GPT Transformer Architecture
│   │   ├── mod.rs
│   │   ├── config.rs                   # GPTConfig & GPT-2 model presets
│   │   ├── attention.rs                # CausalSelfAttention (QKV, multi-head, causal mask, proj)
│   │   ├── mlp.rs                      # Feed-forward MLP (4x expansion, GELU, projection, dropout)
│   │   ├── block.rs                    # Pre-LN Transformer Block
│   │   ├── gpt.rs                      # Full GPT model, weight tying, forward, crop_block_size, MFU
│   │   └── generate.rs                 # Autoregressive sampling (temperature, top-k, multinomial)
│   ├── data/                           # SUPPORT: Dataset I/O & Tokenization
│   │   ├── mod.rs
│   │   ├── dataset.rs                  # Memory-mapped u16/u32 token stream & random batch sampler
│   │   ├── tokenizer.rs                # Tokenizer trait, CharTokenizer, AnyTokenizer
│   │   ├── sentencepiece.rs            # Pure-Rust Google SentencePiece BPE (Gemma/PaLM split_digits + math + .model/tokenizer.json)
│   │   └── prepare.rs                  # Dataset preparation utilities (SentencePiece default, Char optional)
│   ├── io/                             # SUPPORT: Config, Checkpoints, Pretrained Imports
│   │   ├── mod.rs
│   │   ├── config.rs                   # TrainConfig, SampleConfig, BenchConfig, TOML + CLI overrides
│   │   ├── checkpoint.rs               # Model + Optimizer + Training state serialization
│   │   └── pretrained.rs               # HuggingFace/OpenAI GPT-2 safetensors importer
│   └── bin/                            # Executables mirroring nanoGPT scripts
│       ├── prepare.rs                  # Mirrors data/*/prepare.py
│       ├── train.rs                    # Mirrors train.py
│       ├── sample.rs                   # Mirrors sample.py
│       └── bench.rs                    # Mirrors bench.py
└── tests/
    ├── math_gradcheck.rs               # Finite-difference checks for every op in math/
    ├── nn_layers.rs                    # Layer forward/backward, weight tying, AdamW, LR schedule
    ├── transformer_gpt.rs              # GPT shapes, causal leakage test, overfit-single-batch test
    └── parity_reference.rs             # Optional numeric parity check against PyTorch nanoGPT
```

---

## 3. Strict Layer Dependency Rules

Dependencies flow strictly downward so each layer can be understood in isolation:

```mermaid
flowchart TD
    BIN["bin/ (train, sample, bench, prepare)"]
    IO["io/ & data/"]
    TR["transformer/ (GPT, Block, CausalSelfAttention, MLP)"]
    NN["neural_network/ (Linear, Embedding, LayerNorm, AdamW, Loss)"]
    MATH["math/ (Tensor, Autograd, Ops, Backend Trait)"]
    CPU["math/backend/cpu.rs"]
    GPU["math/backend/cuda.rs | wgpu.rs (Future)"]

    BIN --> IO
    BIN --> TR
    BIN --> NN
    IO --> TR
    IO --> NN
    TR --> NN
    TR --> MATH
    NN --> MATH
    MATH --> CPU
    MATH -.-> GPU
```

| Layer | Allowed Dependencies | Forbidden Dependencies |
| --- | --- | --- |
| `math` | Rust `std`, `rayon` (inside `cpu.rs`), `half` (future) | `neural_network`, `transformer`, `data`, `io` |
| `neural_network` | `math` | `transformer`, `data`, `io`, raw CPU slices |
| `transformer` | `neural_network`, `math` | `data`, `io`, raw CPU slices |
| `data`, `io` | `transformer`, `neural_network`, `math`, serialization/mmap crates | Direct backend internals |
| `bin/*` | All crate modules | Direct backend internals |

---

## 4. Dependency Policy

Keep external crates minimal, focused strictly on systems plumbing (never ML math):

| Crate | Purpose | Required in Core Math? |
| --- | --- | --- |
| `rayon` | Multi-core CPU parallelism inside `CpuBackend` | Only `cpu.rs` (optional feature, on by default) |
| `memmap2` | Zero-copy memory-mapped `train.bin` / `val.bin` | No (`data/` only) |
| `serde`, `serde_json`, `toml` | Config files, `meta.json`, checkpoint metadata | No (`io/` & `data/` only) |
| `bytemuck` | Safe zero-copy byte casting for checkpoints / `u16` bins | No (`io/` & `data/` only) |
| `safetensors` (optional) | Loading HuggingFace GPT-2 pretrained checkpoints | No (`io/pretrained.rs` only) |

> **Zero hidden ML dependencies**: Matmul, autograd, LayerNorm, GELU, Softmax, CrossEntropy, Dropout, AdamW, and PRNG are all implemented cleanly in our own codebase.

---

## 5. Parity Matrix with `/home/galactus/ai/nanoGPT`

| nanoGPT Component | Rust Equivalent | Phase |
| --- | --- | --- |
| `model.py`: `LayerNorm` (optional bias) | `src/neural_network/layer_norm.rs` | Phase 1 (CPU) |
| `model.py`: `CausalSelfAttention` | `src/transformer/attention.rs` | Phase 1 (CPU) |
| `model.py`: `MLP` | `src/transformer/mlp.rs` | Phase 1 (CPU) |
| `model.py`: `Block` | `src/transformer/block.rs` | Phase 1 (CPU) |
| `model.py`: `GPTConfig`, `GPT` (weight tying, init, forward, crop, MFU, generate) | `src/transformer/{config,gpt,generate}.rs` | Phase 1 (CPU) |
| `train.py`: AdamW (2D decay / 1D no-decay), grad clip, cosine LR, grad accum, eval, checkpoints | `src/neural_network/{optimizer,grad,lr_scheduler}.rs`, `src/bin/train.rs` | Phase 1 (CPU) |
| `sample.py`: Prompting, temperature, top-k, multinomial sampling | `src/bin/sample.rs` | Phase 1 (CPU) |
| `bench.py`: Burn-in + timed forward/backward/step benchmark | `src/bin/bench.rs` | Phase 1 (CPU) |
| `data/shakespeare_char/prepare.py` | `src/data/prepare.rs`, `src/bin/prepare.rs` | Phase 1 (CPU) |
| `configurator.py` + `config/*.py` | `src/io/config.rs` + `configs/*.toml` + `--key=value` CLI | Phase 1 (CPU) |
| `model.py`: `GPT.from_pretrained('gpt2*')` + GPT-2 BPE | `src/io/pretrained.rs`, `src/data/tokenizer.rs` | Phase 2 (Pretrained / BPE) |
| `train.py`: CUDA/MPS, `bf16`/`fp16` autocast, `GradScaler`, FlashAttention | `src/math/backend/{cuda,wgpu}.rs` | Phase 3 (GPU) |
| `train.py`: Distributed Data Parallel (DDP) | `Backend::all_reduce_sum` + multi-rank launcher | Phase 4 (Multi-GPU) |

---

## 6. Verification & Correctness Strategy

1. **Analytical vs. Numerical Gradient Checks (`tests/math_gradcheck.rs`)**
   - Every differentiable op in `src/math/` is verified via central finite differences:
     $$\frac{\partial L}{\partial x_i} \approx \frac{L(x + \epsilon e_i) - L(x - \epsilon e_i)}{2\epsilon}$$
     using $\epsilon = 10^{-3}$ (or `f64` reference check) with relative/absolute error tolerance $< 10^{-3}$.
2. **Causal Mask Leakage Test**
   - Perturb token $x_{t_1}$ at position $t_1 > t_0$ and assert logits at all positions $t \le t_0$ are bit-for-bit identical.
3. **Weight-Tying Gradient Accumulation Test**
   - Verify `wte.weight` and `lm_head.weight` share the same parameter ID, are counted once in `get_num_params()` and `clip_grad_norm()`, and receive the sum of both embedding and LM-head gradients.
4. **Tiny Overfit Test**
   - Train a tiny GPT (2 layers, 2 heads, 32 embd) on a single batch for ~50 steps and assert loss drops smoothly toward $0$.
5. **End-to-End Shakespeare CPU Run**
   - Prepare `shakespeare_char`, run CPU training (`n_layer=4, n_head=4, n_embd=128, block_size=64`), confirm validation loss decreases matching nanoGPT's CPU benchmark trajectory (~1.8–1.9), checkpoint/resume produces continuous loss, and `sample` generates coherent Shakespeare-like text.
