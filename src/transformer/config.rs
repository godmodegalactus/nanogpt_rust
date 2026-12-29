//! `GPTConfig` with fully configurable embedding, Q/K/V, MLP hidden-layer, and input/output dimensions.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Architectural configuration for [`crate::transformer::GPT`].
///
/// Every major matrix size is configurable:
/// - **Input / Output**: `block_size`, `vocab_size`, `input_embd_dim`, `output_size`, `tie_weights`
/// - **Model Core**: `n_layer`, `n_embd`
/// - **Attention Q/K/V Matrices**: `n_head`, `n_kv_head`, `head_dim`, `qk_head_dim`, `v_head_dim`
/// - **MLP Hidden Layers**: `mlp_hidden_dims` (supports 0, 1, or multiple hidden layers)
///
/// Leaving optional fields as `None` produces exact GPT-2 / `nanoGPT` defaults.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GPTConfig {
    // --- Input & Output Dimensions ---
    /// Maximum sequence context length `T`.
    pub block_size: usize,
    /// Input token vocabulary size (rows in `wte`).
    pub vocab_size: usize,
    /// Embedding table width for `wte` and `wpe`. Defaults to `n_embd`.
    /// When different from `n_embd`, an `embd_in_proj` linear layer projects `input_embd_dim -> n_embd`.
    pub input_embd_dim: Option<usize>,
    /// Output projection (`lm_head`) dimension. Defaults to `vocab_size`.
    pub output_size: Option<usize>,
    /// Whether to tie `wte.weight` and `lm_head.weight`.
    /// `None` automatically ties when `input_embd_dim == n_embd` and `output_size == vocab_size`.
    pub tie_weights: Option<bool>,

    // --- Core Transformer Size ---
    /// Number of stacked Transformer blocks.
    pub n_layer: usize,
    /// Transformer residual stream / hidden dimension `C`.
    pub n_embd: usize,

    // --- Attention (Q, K, V Matrix Sizes) ---
    /// Number of Query attention heads `H_q`.
    pub n_head: usize,
    /// Number of Key/Value attention heads `H_kv`. Defaults to `n_head`.
    /// Supports MHA (`H_kv == H_q`), GQA (`H_q % H_kv == 0`), and MQA (`H_kv == 1`).
    pub n_kv_head: Option<usize>,
    /// Default per-head dimension for Q, K, and V. Defaults to `n_embd / n_head`.
    pub head_dim: Option<usize>,
    /// Per-head dimension of Q and K matrices (`D_qk`). Defaults to `head_dim`.
    /// Sets `W_Q` output width to `n_head * qk_head_dim` and `W_K` output width to `n_kv_head * qk_head_dim`.
    pub qk_head_dim: Option<usize>,
    /// Per-head dimension of V matrix (`D_v`). Defaults to `head_dim`.
    /// Sets `W_V` output width to `n_kv_head * v_head_dim` and `c_proj` input width to `n_head * v_head_dim`.
    pub v_head_dim: Option<usize>,

    // --- MLP Hidden Layers ---
    /// Hidden layer widths for each block's MLP.
    /// `None` defaults to `[4 * n_embd]` (exact GPT-2).
    /// Supports arbitrary widths and multiple hidden layers, e.g. `Some(vec![512, 256])`.
    pub mlp_hidden_dims: Option<Vec<usize>>,

    // --- Regularization & Biases ---
    pub dropout: f32,
    pub bias: bool,
}

impl Default for GPTConfig {
    fn default() -> Self {
        Self {
            block_size: 1024,
            vocab_size: 50304,
            input_embd_dim: None,
            output_size: None,
            tie_weights: None,
            n_layer: 12,
            n_embd: 768,
            n_head: 12,
            n_kv_head: None,
            head_dim: None,
            qk_head_dim: None,
            v_head_dim: None,
            mlp_hidden_dims: None,
            dropout: 0.0,
            bias: true,
        }
    }
}

impl GPTConfig {
    /// Returns a named GPT preset (`gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`, `shakespeare_char_cpu`).
    pub fn from_preset(name: &str) -> Result<Self, String> {
        match name {
            "gpt2" => Ok(Self {
                n_layer: 12,
                n_head: 12,
                n_embd: 768,
                vocab_size: 50257,
                block_size: 1024,
                bias: true,
                ..Self::default()
            }),
            "gpt2-medium" => Ok(Self {
                n_layer: 24,
                n_head: 16,
                n_embd: 1024,
                vocab_size: 50257,
                block_size: 1024,
                bias: true,
                ..Self::default()
            }),
            "gpt2-large" => Ok(Self {
                n_layer: 36,
                n_head: 20,
                n_embd: 1280,
                vocab_size: 50257,
                block_size: 1024,
                bias: true,
                ..Self::default()
            }),
            "gpt2-xl" => Ok(Self {
                n_layer: 48,
                n_head: 25,
                n_embd: 1600,
                vocab_size: 50257,
                block_size: 1024,
                bias: true,
                ..Self::default()
            }),
            "shakespeare_char_cpu" => Ok(Self {
                n_layer: 4,
                n_head: 4,
                n_embd: 128,
                vocab_size: 65,
                block_size: 64,
                dropout: 0.0,
                bias: false,
                ..Self::default()
            }),
            other => Err(format!("Unknown GPT preset: '{other}'")),
        }
    }

    pub fn effective_input_embd_dim(&self) -> usize {
        self.input_embd_dim.unwrap_or(self.n_embd)
    }

    pub fn effective_output_size(&self) -> usize {
        self.output_size.unwrap_or(self.vocab_size)
    }

    pub fn effective_n_kv_head(&self) -> usize {
        self.n_kv_head.unwrap_or(self.n_head)
    }

    pub fn effective_head_dim(&self) -> usize {
        self.head_dim.unwrap_or_else(|| self.n_embd / self.n_head)
    }

    pub fn effective_qk_head_dim(&self) -> usize {
        self.qk_head_dim.unwrap_or_else(|| self.effective_head_dim())
    }

    pub fn effective_v_head_dim(&self) -> usize {
        self.v_head_dim.unwrap_or_else(|| self.effective_head_dim())
    }

    /// Total width of the Query projection matrix `W_Q` (`H_q * D_qk`).
    pub fn q_proj_dim(&self) -> usize {
        self.n_head * self.effective_qk_head_dim()
    }

    /// Total width of the Key projection matrix `W_K` (`H_kv * D_qk`).
    pub fn k_proj_dim(&self) -> usize {
        self.effective_n_kv_head() * self.effective_qk_head_dim()
    }

    /// Total width of the Value projection matrix `W_V` (`H_kv * D_v`).
    pub fn v_proj_dim(&self) -> usize {
        self.effective_n_kv_head() * self.effective_v_head_dim()
    }

    /// Input width of the attention output projection `c_proj` (`H_q * D_v`).
    pub fn attn_out_in_dim(&self) -> usize {
        self.n_head * self.effective_v_head_dim()
    }

    /// Effective hidden layer widths for each block's MLP.
    pub fn effective_mlp_hidden_dims(&self) -> Vec<usize> {
        self.mlp_hidden_dims
            .clone()
            .unwrap_or_else(|| vec![4 * self.n_embd])
    }

    /// Whether `wte.weight` and `lm_head.weight` are tied.
    pub fn effective_tie_weights(&self) -> bool {
        let can_tie = self.effective_input_embd_dim() == self.n_embd
            && self.effective_output_size() == self.vocab_size;
        self.tie_weights.unwrap_or(can_tie)
    }

    /// Validates all architectural invariants and returns descriptive errors on mismatch.
    pub fn validate(&self) -> Result<(), String> {
        if self.block_size == 0 {
            return Err("block_size must be > 0".into());
        }
        if self.vocab_size == 0 {
            return Err("vocab_size must be > 0".into());
        }
        if self.n_layer == 0 {
            return Err("n_layer must be > 0".into());
        }
        if self.n_embd == 0 {
            return Err("n_embd must be > 0".into());
        }
        if self.n_head == 0 {
            return Err("n_head must be > 0".into());
        }
        if self.effective_input_embd_dim() == 0 {
            return Err("input_embd_dim must be > 0".into());
        }
        if self.effective_output_size() == 0 {
            return Err("output_size must be > 0".into());
        }
        let n_kv = self.effective_n_kv_head();
        if n_kv == 0 || !self.n_head.is_multiple_of(n_kv) {
            return Err(format!(
                "n_head ({}) must be a positive multiple of n_kv_head ({})",
                self.n_head, n_kv
            ));
        }
        let needs_default_head_dim =
            self.head_dim.is_none() && (self.qk_head_dim.is_none() || self.v_head_dim.is_none());
        if needs_default_head_dim && !self.n_embd.is_multiple_of(self.n_head) {
            return Err(format!(
                "n_embd ({}) must be divisible by n_head ({}) when head_dim / qk_head_dim / v_head_dim is not explicitly set",
                self.n_embd, self.n_head
            ));
        }
        if self.effective_qk_head_dim() == 0 {
            return Err("qk_head_dim must be > 0".into());
        }
        if self.effective_v_head_dim() == 0 {
            return Err("v_head_dim must be > 0".into());
        }
        for (idx, &h) in self.effective_mlp_hidden_dims().iter().enumerate() {
            if h == 0 {
                return Err(format!("mlp_hidden_dims[{idx}] must be > 0"));
            }
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return Err(format!("dropout ({}) must be in [0.0, 1.0)", self.dropout));
        }
        if self.tie_weights == Some(true)
            && (self.effective_input_embd_dim() != self.n_embd
                || self.effective_output_size() != self.vocab_size)
        {
            return Err(format!(
                "Cannot tie weights when input_embd_dim ({}) != n_embd ({}) or output_size ({}) != vocab_size ({})",
                self.effective_input_embd_dim(),
                self.n_embd,
                self.effective_output_size(),
                self.vocab_size
            ));
        }
        Ok(())
    }
}

impl fmt::Display for GPTConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GPTConfig(layers={}, n_embd={}, in_embd={}, vocab={}->out={}, block={}, \
             heads={}/{} [Q={}, K={}, V={}, d_qk={}, d_v={}], mlp={:?}, tie={}, bias={}, dropout={})",
            self.n_layer,
            self.n_embd,
            self.effective_input_embd_dim(),
            self.vocab_size,
            self.effective_output_size(),
            self.block_size,
            self.n_head,
            self.effective_n_kv_head(),
            self.q_proj_dim(),
            self.k_proj_dim(),
            self.v_proj_dim(),
            self.effective_qk_head_dim(),
            self.effective_v_head_dim(),
            self.effective_mlp_hidden_dims(),
            self.effective_tie_weights(),
            self.bias,
            self.dropout
        )
    }
}
