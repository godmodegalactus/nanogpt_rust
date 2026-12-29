# Specification 05: CPU → GPU Migration Roadmap

This specification ensures that starting on CPU never paints the codebase into a corner. By upholding the `Backend` trait boundary from day one, adding GPU training later becomes a localized backend implementation rather than a rewrite.

---

## 1. Architectural Invariants Enforced on Day One

To guarantee a clean drop-in GPU migration, the codebase enforces five non-negotiable rules from Phase 1:

1. **Opaque Device Buffers**
   - `Tensor<B>` holds `B::FloatBuffer`, never `Vec<f32>`.
   - `IntTensor<B>` holds `B::IntBuffer`, never `Vec<u32>`.
   - `Dropout` holds `B::MaskBuffer` on device so backward never round-trips masks through the host.
2. **Explicit Host ↔ Device Sync Points**
   - Host readback (`B::to_vec`, `B::sum_all`, `B::l2_norm_sq`) is only called at explicit scalar/logging/checkpoint/sampling boundaries — never inside layer forward or backward inner loops.
3. **Coarse-Grained Fused Backend Primitives**
   - `LayerNorm`, `Softmax`, `GELU`, `CrossEntropy`, `Embedding`, `Dropout`, `CausalMask`, `BatchedMatMul`, and `AdamW` are single `Backend` methods, matching how real GPU kernels are launched (minimizing kernel launch overhead and global VRAM traffic).
4. **Device-Resident Optimizer & Gradient Clipping**
   - `AdamW` stores `m` and `v` as `B::FloatBuffer` on the same device as `param` and updates in-place via `B::adamw_step`.
   - `clip_grad_norm` reduces squared norms on device (`l2_norm_sq`) and scales gradients in-place (`scale_inplace`).
5. **High-Level Attention Hook**
   - `CausalSelfAttention` calls `Backend::causal_sdpa_forward/backward`, whose default trait implementation expands to standard primitives (`batched_matmul` + `causal_mask_fill` + `softmax` + `dropout` + `batched_matmul`). A GPU backend can override this single method with FlashAttention without touching `src/transformer/attention.rs`.

---

## 2. Candidate GPU Backends

Adding a GPU backend means creating a new module under `src/math/backend/` behind a Cargo feature flag (`--features cuda` or `--features wgpu`):

| Backend | Crate / Stack | Target Hardware | Strengths |
| --- | --- | --- | --- |
| `CudaBackend` (`src/math/backend/cuda.rs`) | `cudarc` + cuBLAS (`cublasSgemmStridedBatched` / `cublasGemmEx`) + custom `.cu` / PTX kernels | NVIDIA GPUs | Maximum speed, Tensor Cores (`BF16`/`TF32`), native FlashAttention |
| `WgpuBackend` (`src/math/backend/wgpu.rs`) | `wgpu` + WGSL compute shaders | NVIDIA, AMD, Intel, Apple Silicon (Vulkan/Metal/DX12) | Pure Rust, portable across vendors, no CUDA toolkit required |

Both implement the exact same `math::backend::Backend` trait and can be verified against `CpuBackend` using the exact same test suite (`tests/math_gradcheck.rs`, `tests/nn_layers.rs`, `tests/transformer_gpt.rs`)!

---

## 3. Kernel Mapping: CPU → GPU

| `Backend` Primitive | `CpuBackend` (Phase 1) | `CudaBackend` (Phase 3) | `WgpuBackend` (Phase 3) |
| --- | --- | --- | --- |
| `batched_matmul` | Cache-blocked `i-k-j` SGEMM + `rayon` | `cublasSgemmStridedBatched` / `cublasGemmEx` | Tiled WGSL workgroup shared-memory GEMM |
| `layer_norm_fwd/bwd` | Row-parallel `rayon` 2-pass | Warp-shuffle reduction kernel (1 block/row) | Workgroup tree reduction compute shader |
| `softmax_fwd/bwd` | Row-parallel `rayon` | Online warp-reduce softmax kernel | Workgroup max + sum compute shader |
| `cross_entropy_fwd/bwd` | Row-parallel `rayon` | Fused log-sum-exp + NLL + grad kernel | Fused WGSL shader |
| `gelu_fwd/bwd` | Elementwise `rayon` | 1D grid-stride elementwise kernel | 1D compute shader |
| `embedding_fwd/bwd` | Gather / row scatter-add | Gather kernel / `atomicAdd` scatter kernel | Gather / atomic scatter shader |
| `dropout_fwd/bwd` | Counter-seeded Xoshiro | Philox4x32-10 stateless GPU PRNG | Philox4x32-10 WGSL PRNG |
| `adamw_step` | Chunk-parallel `rayon` | Fused single-pass AdamW kernel | Fused WGSL AdamW shader |
| `causal_sdpa` | Default primitive composition | FlashAttention-2 CUDA kernel | Tiled FlashAttention WGSL shader |

---

## 4. Mixed Precision (`BF16` / `FP16`) & Async Prefetching Plan

### 4.1 `DType` & Autocast
- Phase 1 computes in `DType::F32`.
- Phase 3 extends `Backend` with precision-aware storage or a `FloatElem` / `DType` parameter:
  - **BF16** (recommended on Ampere+ GPUs): master weights in `F32`, GEMM & attention in `BF16`, reductions (`LayerNorm`, `Softmax`, `CrossEntropy`, `AdamW`) accumulated in `F32`. No `GradScaler` needed.
  - **FP16**: adds `GradScaler` in `src/neural_network/grad.rs` (`scale`, `unscale_`, `inf/nan` detection, dynamic backoff) mirroring `torch.cuda.amp.GradScaler`.

### 4.2 Async Data Prefetching
- `train.rs` already prefetches the next `(X, Y)` batch right after launching forward and before backward.
- On GPU, `TokenDataset` can allocate pinned host buffers and enqueue async H2D copies on a dedicated copy stream so CPU batch sampling overlaps completely with GPU compute.

---

## 5. Multi-GPU / DDP Readiness (Phase 4)

To mirror `nanoGPT`'s Distributed Data Parallel (`DDP`) gradient sync:
- Add an optional `Communicator` trait (`all_reduce_sum(&self, buf: &mut B::FloatBuffer)`) in `src/math/backend/`.
- Inside `train.rs`, after the last gradient-accumulation micro-step (and before `clip_grad_norm` and `optimizer.step()`), call `comm.all_reduce_mean(param.grad)` for each unique parameter — matching `nanoGPT`'s `require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)` behavior with zero model code changes.

---

## 6. Phased Implementation Plan

1. **Phase 1 — Core CPU Implementation (Full End-to-End Parity)**
   - Implement `src/math/` (`shape`, `rng`, `backend/mod`, `backend/cpu`, `tensor`, `autograd`, `ops`) + finite-difference gradient check suite.
   - Implement `src/neural_network/` (`module`, `init`, `linear`, `embedding`, `layer_norm`, `dropout`, `loss`, `optimizer`, `grad`, `lr_scheduler`) + unit tests.
   - Implement `src/transformer/` (`config`, `attention`, `mlp`, `block`, `gpt`, `generate`) + causal mask, weight tying, and single-batch overfit tests.
   - Implement `src/data/`, `src/io/`, `configs/`, and `src/bin/{prepare,train,sample,bench}.rs`.
   - Validate with an end-to-end `shakespeare_char` CPU training, checkpoint resume, sampling, and benchmarking run.
2. **Phase 2 — GPT-2 BPE & Pretrained Weight Loading**
   - Implement `Gpt2BpeTokenizer` and `io/pretrained.rs` (`safetensors` import with Conv1D transpose).
   - Validate zero-shot loss & text generation on pretrained `gpt2` (124M).
3. **Phase 3 — GPU Backend (`CudaBackend` and/or `WgpuBackend`)**
   - Implement `Backend` trait for GPU, verify numerical parity against `CpuBackend` across the entire test suite, add mixed precision (`BF16`/`FP16`) and FlashAttention override.
4. **Phase 4 — Multi-GPU DDP**
   - Add `Communicator` (`NCCL` / collective all-reduce) and multi-rank training launcher.
