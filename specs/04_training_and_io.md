# Specification 04: Data Pipeline, Tokenizers, Training Loop, Checkpointing & CLI

This specification covers the supporting infrastructure (`src/data/`, `src/io/`, `src/bin/`) that connects the `math`, `neural_network`, and `transformer` layers into usable tools mirroring `prepare.py`, `train.py`, `sample.py`, and `bench.py`.

---

## 1. Dataset Format & Memory-Mapped DataLoader (`src/data/dataset.rs`)

### 1.1 Wire Format (Compatible with Python `nanoGPT` + 256k Gemma Vocabs)
- Token streams are stored as flat, headerless little-endian integer arrays:
  - `data/<dataset>/train.bin`
  - `data/<dataset>/val.bin`
- Uses `u16` LE by default whenever `vocab_size <= 65535` (100% wire-compatible with Python `nanoGPT`), and automatically switches to `u32` LE (`token_dtype = "u32"` in `meta.json`) for large pretrained vocabularies such as Google Gemma (256,000 tokens).

### 1.2 `TokenDataset` & `get_batch`
```rust
pub struct TokenDataset {
    mmap: Mmap,       // Memory-mapped read-only file
    len: usize,       // Number of u16 tokens (mmap.len() / 2)
}
```
- `get_batch(&self, batch_size: usize, block_size: usize, rng: &mut Rng) -> (Vec<u32>, Vec<u32>)`:
  - Validates `self.len > block_size`.
  - Draws `batch_size` random offsets $i \in [0, \text{len} - \text{block\_size})$.
  - Reads little-endian `u16` slices `data[i .. i + block_size]` $\to$ `X` and `data[i + 1 .. i + 1 + block_size]` $\to$ `Y`, widening to `u32` for `IntTensor<B>`.
  - Uploads `(X, Y)` to `device` via `B::from_int_slice`.

---

## 2. Tokenizers (`src/data/tokenizer.rs`)

```rust
pub trait Tokenizer {
    fn vocab_size(&self) -> usize;
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    fn decode(&self, tokens: &[u32]) -> Result<String>;
}
```

### 2.1 `GoogleSentencePieceTokenizer` (Default — Gemma / PaLM-Style Math-Aware BPE)
Pure-Rust implementation (`src/data/sentencepiece.rs`) of Google's Gemma/PaLM SentencePiece BPE tokenizer:
- **Special tokens**: `<pad>=0`, `<eos>=1`, `<bos>=2`, `<unk>=3`.
- **SentencePiece whitespace marker**: replaces ASCII spaces with `▁` (U+2581) with lossless decoding (`add_dummy_prefix = false` by default, matching Gemma).
- **Byte fallback (`byte_fallback = true`)**: reserves `<0x00>`..`<0xFF>` so any valid UTF-8 string round-trips losslessly with zero `<unk>` loss.
- **Math-aware tokenization (PaLM / Gemma design)**:
  - **`split_digits = true`**: every digit `0`–`9` is always emitted as its own single token (never merged into multi-digit chunks like `"123"`), enabling consistent place-value arithmetic learning.
  - **`math_aware = true`**: arithmetic operators (`+`, `-`, `*`, `/`, `=`, `^`, `%`, `<`, `>`, `(`, `)`, `[`, `]`, `{`, `}`, `.`, `,`, `\`) and common Unicode math symbols (`×`, `÷`, `±`, `≤`, `≥`, `≠`, `≈`, `√`, `π`, `∑`, `∫`, `∞`, Greek symbols, arrows) are seeded as standalone protected tokens and never merged with adjacent digits or letters.
- **Trainable & Pretrained Loader**:
  - Trainable directly on any corpus via `GoogleSentencePieceTokenizer::train(text, cfg)` (word-frequency BPE, deterministic, saved into `meta.json`).
  - Also loads official Google SentencePiece binary `.model` (zero-dep Protobuf `ModelProto` parser) and HuggingFace Gemma `tokenizer.json` files.

### 2.2 `CharTokenizer` (Optional Legacy Mode)
- Builds sorted unique `char` vocabulary from raw text (`input.txt`), matching `data/shakespeare_char/prepare.py` (`--tokenizer=char`).
- Metadata stored in `data/<dataset>/meta.json`:
  ```json
  {
    "tokenizer_type": "char",
    "vocab_size": 65,
    "token_dtype": "u16",
    "itos": ["\n", " ", "!", "..."]
  }
  ```
- `AnyTokenizer::from_meta_file` dispatches automatically between `google_sentencepiece` and `char`.

---

## 3. Configuration & CLI Overrides (`src/io/config.rs`)

Replaces Python's `exec(open('configurator.py').read())` with a clean, type-safe, zero-magic equivalent:

### Usage Pattern (mirrors `nanoGPT`)
```bash
# Config file + --key=value overrides
cargo run --release --bin train -- configs/train_shakespeare_char_cpu.toml --batch_size=12 --max_iters=500

# Sampling
cargo run --release --bin sample -- --out_dir=out-shakespeare-char --start="\n" --num_samples=5 --max_new_tokens=200

# Prompt from file
cargo run --release --bin sample -- --out_dir=out-shakespeare-char --start=FILE:prompt.txt

# Benchmarking
cargo run --release --bin bench -- --real_data=false --batch_size=8 --block_size=128
```

### Resolution Order
1. Built-in defaults (identical to `train.py` / `sample.py` / `bench.py`, except default `device = "cpu"`, `dtype = "float32"` until GPU backends are added).
2. Positional `.toml` config file(s), applied left-to-right.
3. `--key=value` CLI flags, validated against known field names and types (unknown key or bad type fails fast with a clear error message, just like `configurator.py`).

### `TrainConfig` Fields
| Group | Fields |
| --- | --- |
| I/O | `out_dir`, `eval_interval`, `log_interval`, `eval_iters`, `eval_only`, `always_save_checkpoint`, `init_from` (`scratch` \| `resume` \| `gpt2*`) |
| Data | `dataset`, `data_dir` (optional override), `gradient_accumulation_steps`, `batch_size`, `block_size` |
| Model | `n_layer`, `n_head`, `n_kv_head`, `n_embd`, `input_embd_dim`, `output_size`, `tie_weights`, `head_dim`, `qk_head_dim`, `v_head_dim`, `mlp_hidden_dims`, `dropout`, `bias` |
| Optimizer | `learning_rate`, `max_iters`, `weight_decay`, `beta1`, `beta2`, `grad_clip` |
| LR Schedule | `decay_lr`, `warmup_iters`, `lr_decay_iters`, `min_lr` |
| System | `seed` (default `1337`), `device` (`cpu`, future `cuda` / `wgpu`), `num_threads` (optional rayon override) |

---

## 4. Checkpoint Format & Pretrained Weights (`src/io/checkpoint.rs`, `pretrained.rs`)

### 4.1 Native Checkpoint Format (`<out_dir>/ckpt.ngpt`)
Self-contained, versioned, endian-safe binary file (no pickle security issues!):
```text
[Magic: 8 bytes "NGPTCKPT"]
[Version: u32 LE (= 1)]
[Header JSON Length: u64 LE]
[Header JSON (UTF-8): {
    model_args: GPTConfig,
    train_config: TrainConfig,
    iter_num: usize,
    best_val_loss: f32,
    optimizer_step: u64,
    tensors: [
        { name: "model:transformer.wte.weight", shape: [V, C], dtype: "f32", offset: u64, nbytes: u64 },
        { name: "optim_m:transformer.wte.weight", shape: [V, C], dtype: "f32", offset: u64, nbytes: u64 },
        { name: "optim_v:transformer.wte.weight", shape: [V, C], dtype: "f32", offset: u64, nbytes: u64 },
        ...
    ]
}]
[64-byte alignment padding]
[Contiguous raw f32 LE tensor payload bytes]
```
- **Atomic writes**: Write to `ckpt.ngpt.tmp` then rename to `ckpt.ngpt` so interrupted training never corrupts the last good checkpoint.
- **Resume behavior** (`init_from = "resume"`):
  - Forces structural `model_args` (`n_layer`, `n_head`, `n_embd`, `block_size`, `bias`, `vocab_size`) from the checkpoint, allows `dropout` and training hyperparameters from CLI/config.
  - Restores model weights, AdamW `(m, v, step)`, `iter_num`, and `best_val_loss`.
  - Applies `crop_block_size` if requested `block_size < model.config.block_size`.

### 4.2 Pretrained GPT-2 Importer (`pretrained.rs` — Phase 2)
- Loads HuggingFace `model.safetensors` for `gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`.
- Enforces `vocab_size = 50257`, `block_size = 1024`, `bias = true` (with optional `dropout` override).
- Automatically transposes the 4 OpenAI `Conv1D` weight matrices per block (`attn.c_attn.weight`, `attn.c_proj.weight`, `mlp.c_fc.weight`, `mlp.c_proj.weight`), exactly mirroring `GPT.from_pretrained` in `model.py`.
- Verifies exact key count and shapes before finalizing model load.

---

## 5. Executables (`src/bin/`)

### 5.1 `bin/prepare.rs`
- Prepares tokenized datasets from a text file (e.g., `data/shakespeare_char/input.txt`):
  - Defaults to `--tokenizer=sentencepiece` (Google Gemma/PaLM-style math-aware BPE with configurable `--vocab_size`, `--split_digits`, `--math_aware`, or `--tokenizer_model=<path to .model or tokenizer.json>`). Also supports `--tokenizer=char`.
  - Splits 90% train / 10% val (identical split point `int(n * 0.9)`).
  - Writes `train.bin`, `val.bin` (`u16` LE for `vocab_size <= 65535`, `u32` LE for larger vocabs like 256k Gemma), and `meta.json`.
  - Prints dataset stats (character count, tokenizer type, vocab size, token dtype, train/val token counts).

### 5.2 `bin/train.rs`
Exact loop structure of `/home/galactus/ai/nanoGPT/train.py`:
1. Parse config + CLI overrides; initialize `Rng::seed_from_u64(seed)` and `rayon` thread pool.
2. Open `train.bin` and `val.bin` via `TokenDataset`; read `vocab_size` from `meta.json` if present (else default `50304`).
3. Initialize `GPT<B>` from `scratch`, `resume`, or `gpt2*`; apply `crop_block_size` if needed.
4. Build `AdamW<B>` via `model.configure_optimizers(...)`; restore optimizer state if resuming.
5. Prefetch first `(X, Y)` batch.
6. Loop for `iter_num = iter_num ..= max_iters`:
   - Compute `lr = scheduler.get_lr(iter_num)` and call `optimizer.set_lr(lr)`.
   - If `iter_num % eval_interval == 0`:
     - Run `estimate_loss()` in `TrainMode::Eval` + `no_grad()` over `eval_iters` batches for `train` and `val`.
     - Print `step {iter_num}: train loss {train:.4}, val loss {val:.4}`.
     - If `val_loss < best_val_loss || always_save_checkpoint`: update `best_val_loss` and save checkpoint when `iter_num > 0`.
   - If `iter_num == 0 && eval_only`: break.
   - Gradient accumulation loop (`0..gradient_accumulation_steps`):
     - `(_, Some(loss)) = model.forward(&x, Some(&y), &mut rng)`
     - `scaled_loss = loss.scale(1.0 / gradient_accumulation_steps as f32)`
     - Fetch next `(X, Y)` batch
     - `scaled_loss.backward()`
   - If `grad_clip > 0.0`: `clip_grad_norm(&model.named_parameters(), grad_clip)`.
   - `optimizer.step()`; `optimizer.zero_grad()`.
   - Measure wall time `dt`; if `iter_num % log_interval == 0`, log `iter`, `loss`, `time (ms)`, `tok/s`, `GFLOP/s`, and `mfu`.

### 5.3 `bin/sample.rs`
- Loads model from checkpoint (`init_from = "resume"`, `out_dir`) or pretrained GPT-2.
- Loads `CharTokenizer` from `meta.json` (using dataset recorded in checkpoint config) or falls back to GPT-2 BPE.
- Reads prompt from `--start` (or file if prefixed with `FILE:`).
- Runs `num_samples` generations with `max_new_tokens`, `temperature`, `top_k`, printing each decoded sample separated by `---------------`.

### 5.4 `bin/bench.rs`
- Mirrors `bench.py`: supports `real_data = true` or fixed synthetic random batch (`real_data = false`).
- Runs a 2-stage benchmark (burn-in stage + timed measurement stage) of forward + backward + `AdamW` step.
- Reports average `ms/iter`, `tokens/sec`, `GFLOP/s`, and `MFU %`.
