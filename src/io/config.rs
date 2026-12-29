//! Type-safe TOML + `--key=value` CLI configuration mirroring `nanoGPT/configurator.py`.

use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::transformer::GPTConfig;

/// Full training configuration with explicit controls for all model dimensions,
/// optimizer settings, LR schedule, data, and I/O.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainConfig {
    // --- I/O ---
    pub out_dir: String,
    pub eval_interval: usize,
    pub log_interval: usize,
    pub eval_iters: usize,
    pub eval_only: bool,
    pub always_save_checkpoint: bool,
    pub init_from: String, // "scratch" | "resume"

    // --- Data ---
    pub dataset: String,
    pub data_dir: Option<String>,
    pub gradient_accumulation_steps: usize,
    pub batch_size: usize,
    pub block_size: usize,

    // --- Configurable Model Architecture Sizes ---
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: Option<usize>,
    pub n_embd: usize,
    pub input_embd_dim: Option<usize>,
    pub output_size: Option<usize>,
    pub tie_weights: Option<bool>,
    pub head_dim: Option<usize>,
    pub qk_head_dim: Option<usize>,
    pub v_head_dim: Option<usize>,
    pub mlp_hidden_dims: Option<Vec<usize>>,
    pub dropout: f32,
    pub bias: bool,

    // --- Optimizer ---
    pub learning_rate: f32,
    pub max_iters: usize,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub grad_clip: f32,

    // --- LR Schedule ---
    pub decay_lr: bool,
    pub warmup_iters: usize,
    pub lr_decay_iters: usize,
    pub min_lr: f32,

    // --- System ---
    pub seed: u64,
    pub device: String,
    pub num_threads: Option<usize>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            out_dir: "out".to_string(),
            eval_interval: 2000,
            log_interval: 1,
            eval_iters: 200,
            eval_only: false,
            always_save_checkpoint: true,
            init_from: "scratch".to_string(),

            dataset: "shakespeare_char".to_string(),
            data_dir: None,
            gradient_accumulation_steps: 1,
            batch_size: 12,
            block_size: 1024,

            n_layer: 12,
            n_head: 12,
            n_kv_head: None,
            n_embd: 768,
            input_embd_dim: None,
            output_size: None,
            tie_weights: None,
            head_dim: None,
            qk_head_dim: None,
            v_head_dim: None,
            mlp_hidden_dims: None,
            dropout: 0.0,
            bias: false,

            learning_rate: 6e-4,
            max_iters: 600_000,
            weight_decay: 1e-1,
            beta1: 0.9,
            beta2: 0.95,
            grad_clip: 1.0,

            decay_lr: true,
            warmup_iters: 2000,
            lr_decay_iters: 600_000,
            min_lr: 6e-5,

            seed: 1337,
            device: "cpu".to_string(),
            num_threads: None,
        }
    }
}

impl TrainConfig {
    /// Resolves the directory containing `train.bin`, `val.bin`, and optional `meta.json`.
    pub fn resolved_data_dir(&self) -> PathBuf {
        match &self.data_dir {
            Some(d) => PathBuf::from(d),
            None => PathBuf::from("data").join(&self.dataset),
        }
    }

    /// Converts training model hyperparameters + dataset `vocab_size` into a [`GPTConfig`].
    pub fn to_gpt_config(&self, vocab_size: usize) -> GPTConfig {
        GPTConfig {
            block_size: self.block_size,
            vocab_size,
            input_embd_dim: self.input_embd_dim,
            output_size: self.output_size,
            tie_weights: self.tie_weights,
            n_layer: self.n_layer,
            n_embd: self.n_embd,
            n_head: self.n_head,
            n_kv_head: self.n_kv_head,
            head_dim: self.head_dim,
            qk_head_dim: self.qk_head_dim,
            v_head_dim: self.v_head_dim,
            mlp_hidden_dims: self.mlp_hidden_dims.clone(),
            dropout: self.dropout,
            bias: self.bias,
        }
    }

    /// Loads defaults, applies positional `.toml` config files left-to-right, then `--key=value` CLI flags.
    pub fn from_args(args: &[String]) -> Result<Self, String> {
        let mut table = toml::Value::try_from(Self::default())
            .map_err(|e| format!("Internal default config error: {e}"))?;

        let mut overrides: Vec<(String, String)> = Vec::new();
        for arg in args {
            if let Some(rest) = arg.strip_prefix("--") {
                let (k, v) = rest.split_once('=').ok_or_else(|| {
                    format!("CLI flag '{arg}' must use --key=value format")
                })?;
                overrides.push((k.to_string(), v.to_string()));
            } else {
                let content = fs::read_to_string(arg)
                    .map_err(|e| format!("Failed to read config file '{arg}': {e}"))?;
                let file_val: toml::Value = toml::from_str(&content)
                    .map_err(|e| format!("Failed to parse TOML config '{arg}': {e}"))?;
                merge_toml_tables(&mut table, &file_val)?;
            }
        }

        let mut cfg: Self = table
            .try_into()
            .map_err(|e| format!("Invalid config field in TOML: {e}"))?;

        for (k, v) in overrides {
            cfg.apply_override(&k, &v)?;
        }
        Ok(cfg)
    }

    fn apply_override(&mut self, key: &str, val: &str) -> Result<(), String> {
        match key {
            "out_dir" => self.out_dir = val.to_string(),
            "eval_interval" => self.eval_interval = parse_usize(key, val)?,
            "log_interval" => self.log_interval = parse_usize(key, val)?,
            "eval_iters" => self.eval_iters = parse_usize(key, val)?,
            "eval_only" => self.eval_only = parse_bool(key, val)?,
            "always_save_checkpoint" => self.always_save_checkpoint = parse_bool(key, val)?,
            "init_from" => self.init_from = val.to_string(),

            "dataset" => self.dataset = val.to_string(),
            "data_dir" => self.data_dir = parse_opt_string(val),
            "gradient_accumulation_steps" => {
                self.gradient_accumulation_steps = parse_usize(key, val)?
            }
            "batch_size" => self.batch_size = parse_usize(key, val)?,
            "block_size" => self.block_size = parse_usize(key, val)?,

            "n_layer" => self.n_layer = parse_usize(key, val)?,
            "n_head" => self.n_head = parse_usize(key, val)?,
            "n_kv_head" => self.n_kv_head = parse_opt_usize(key, val)?,
            "n_embd" => self.n_embd = parse_usize(key, val)?,
            "input_embd_dim" => self.input_embd_dim = parse_opt_usize(key, val)?,
            "output_size" => self.output_size = parse_opt_usize(key, val)?,
            "tie_weights" => self.tie_weights = parse_opt_bool(key, val)?,
            "head_dim" => self.head_dim = parse_opt_usize(key, val)?,
            "qk_head_dim" => self.qk_head_dim = parse_opt_usize(key, val)?,
            "v_head_dim" => self.v_head_dim = parse_opt_usize(key, val)?,
            "mlp_hidden_dims" => self.mlp_hidden_dims = parse_opt_vec_usize(key, val)?,
            "dropout" => self.dropout = parse_f32(key, val)?,
            "bias" => self.bias = parse_bool(key, val)?,

            "learning_rate" => self.learning_rate = parse_f32(key, val)?,
            "max_iters" => self.max_iters = parse_usize(key, val)?,
            "weight_decay" => self.weight_decay = parse_f32(key, val)?,
            "beta1" => self.beta1 = parse_f32(key, val)?,
            "beta2" => self.beta2 = parse_f32(key, val)?,
            "grad_clip" => self.grad_clip = parse_f32(key, val)?,

            "decay_lr" => self.decay_lr = parse_bool(key, val)?,
            "warmup_iters" => self.warmup_iters = parse_usize(key, val)?,
            "lr_decay_iters" => self.lr_decay_iters = parse_usize(key, val)?,
            "min_lr" => self.min_lr = parse_f32(key, val)?,

            "seed" => self.seed = parse_u64(key, val)?,
            "device" => self.device = val.to_string(),
            "num_threads" => self.num_threads = parse_opt_usize(key, val)?,
            unknown => return Err(format!("Unknown TrainConfig parameter: '--{unknown}'")),
        }
        Ok(())
    }
}

/// Configuration for `bin/sample.rs` mirroring `nanoGPT/sample.py`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SampleConfig {
    pub init_from: String,
    pub out_dir: String,
    pub start: String,
    pub num_samples: usize,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub seed: u64,
    pub device: String,
    pub data_dir: Option<String>,
    /// Optional explicit Google SentencePiece `.model` / `tokenizer.json` override.
    pub tokenizer_model: Option<String>,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            init_from: "resume".to_string(),
            out_dir: "out".to_string(),
            start: "\n".to_string(),
            num_samples: 10,
            max_new_tokens: 500,
            temperature: 0.8,
            top_k: Some(200),
            seed: 1337,
            device: "cpu".to_string(),
            data_dir: None,
            tokenizer_model: None,
        }
    }
}

impl SampleConfig {
    pub fn from_args(args: &[String]) -> Result<Self, String> {
        let mut table = toml::Value::try_from(Self::default())
            .map_err(|e| format!("Internal default config error: {e}"))?;
        let mut overrides = Vec::new();
        for arg in args {
            if let Some(rest) = arg.strip_prefix("--") {
                let (k, v) = rest
                    .split_once('=')
                    .ok_or_else(|| format!("CLI flag '{arg}' must use --key=value format"))?;
                overrides.push((k.to_string(), v.to_string()));
            } else {
                let content = fs::read_to_string(arg)
                    .map_err(|e| format!("Failed to read config file '{arg}': {e}"))?;
                let file_val: toml::Value = toml::from_str(&content)
                    .map_err(|e| format!("Failed to parse TOML config '{arg}': {e}"))?;
                merge_toml_tables(&mut table, &file_val)?;
            }
        }
        let mut cfg: Self = table
            .try_into()
            .map_err(|e| format!("Invalid SampleConfig in TOML: {e}"))?;
        for (k, v) in overrides {
            match k.as_str() {
                "init_from" => cfg.init_from = v,
                "out_dir" => cfg.out_dir = v,
                "start" => cfg.start = unescape_cli_string(&v),
                "num_samples" => cfg.num_samples = parse_usize(&k, &v)?,
                "max_new_tokens" => cfg.max_new_tokens = parse_usize(&k, &v)?,
                "temperature" => cfg.temperature = parse_f32(&k, &v)?,
                "top_k" => cfg.top_k = parse_opt_usize(&k, &v)?,
                "seed" => cfg.seed = parse_u64(&k, &v)?,
                "device" => cfg.device = v,
                "data_dir" => cfg.data_dir = parse_opt_string(&v),
                "tokenizer_model" => cfg.tokenizer_model = parse_opt_string(&v),
                unknown => return Err(format!("Unknown SampleConfig parameter: '--{unknown}'")),
            }
        }
        Ok(cfg)
    }
}

/// Configuration for `bin/bench.rs` mirroring `nanoGPT/bench.py`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct BenchConfig {
    pub batch_size: usize,
    pub block_size: usize,
    pub bias: bool,
    pub real_data: bool,
    pub dataset: String,
    pub data_dir: Option<String>,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: Option<usize>,
    pub n_embd: usize,
    pub input_embd_dim: Option<usize>,
    pub output_size: Option<usize>,
    pub tie_weights: Option<bool>,
    pub head_dim: Option<usize>,
    pub qk_head_dim: Option<usize>,
    pub v_head_dim: Option<usize>,
    pub mlp_hidden_dims: Option<Vec<usize>>,
    pub vocab_size: usize,
    pub burnin_steps: usize,
    pub bench_steps: usize,
    pub seed: u64,
    pub num_threads: Option<usize>,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            batch_size: 12,
            block_size: 128,
            bias: false,
            real_data: false,
            dataset: "shakespeare_char".to_string(),
            data_dir: None,
            n_layer: 4,
            n_head: 4,
            n_kv_head: None,
            n_embd: 128,
            input_embd_dim: None,
            output_size: None,
            tie_weights: None,
            head_dim: None,
            qk_head_dim: None,
            v_head_dim: None,
            mlp_hidden_dims: None,
            vocab_size: 65,
            burnin_steps: 5,
            bench_steps: 10,
            seed: 1337,
            num_threads: None,
        }
    }
}

impl BenchConfig {
    pub fn to_gpt_config(&self, vocab_size: usize) -> GPTConfig {
        GPTConfig {
            block_size: self.block_size,
            vocab_size,
            input_embd_dim: self.input_embd_dim,
            output_size: self.output_size,
            tie_weights: self.tie_weights,
            n_layer: self.n_layer,
            n_embd: self.n_embd,
            n_head: self.n_head,
            n_kv_head: self.n_kv_head,
            head_dim: self.head_dim,
            qk_head_dim: self.qk_head_dim,
            v_head_dim: self.v_head_dim,
            mlp_hidden_dims: self.mlp_hidden_dims.clone(),
            dropout: 0.0,
            bias: self.bias,
        }
    }

    pub fn from_args(args: &[String]) -> Result<Self, String> {
        let mut table = toml::Value::try_from(Self::default())
            .map_err(|e| format!("Internal default config error: {e}"))?;
        let mut overrides = Vec::new();
        for arg in args {
            if let Some(rest) = arg.strip_prefix("--") {
                let (k, v) = rest
                    .split_once('=')
                    .ok_or_else(|| format!("CLI flag '{arg}' must use --key=value format"))?;
                overrides.push((k.to_string(), v.to_string()));
            } else {
                let content = fs::read_to_string(arg)
                    .map_err(|e| format!("Failed to read config file '{arg}': {e}"))?;
                let file_val: toml::Value = toml::from_str(&content)
                    .map_err(|e| format!("Failed to parse TOML config '{arg}': {e}"))?;
                merge_toml_tables(&mut table, &file_val)?;
            }
        }
        let mut cfg: Self = table
            .try_into()
            .map_err(|e| format!("Invalid BenchConfig in TOML: {e}"))?;
        for (k, v) in overrides {
            match k.as_str() {
                "batch_size" => cfg.batch_size = parse_usize(&k, &v)?,
                "block_size" => cfg.block_size = parse_usize(&k, &v)?,
                "bias" => cfg.bias = parse_bool(&k, &v)?,
                "real_data" => cfg.real_data = parse_bool(&k, &v)?,
                "dataset" => cfg.dataset = v,
                "data_dir" => cfg.data_dir = parse_opt_string(&v),
                "n_layer" => cfg.n_layer = parse_usize(&k, &v)?,
                "n_head" => cfg.n_head = parse_usize(&k, &v)?,
                "n_kv_head" => cfg.n_kv_head = parse_opt_usize(&k, &v)?,
                "n_embd" => cfg.n_embd = parse_usize(&k, &v)?,
                "input_embd_dim" => cfg.input_embd_dim = parse_opt_usize(&k, &v)?,
                "output_size" => cfg.output_size = parse_opt_usize(&k, &v)?,
                "tie_weights" => cfg.tie_weights = parse_opt_bool(&k, &v)?,
                "head_dim" => cfg.head_dim = parse_opt_usize(&k, &v)?,
                "qk_head_dim" => cfg.qk_head_dim = parse_opt_usize(&k, &v)?,
                "v_head_dim" => cfg.v_head_dim = parse_opt_usize(&k, &v)?,
                "mlp_hidden_dims" => cfg.mlp_hidden_dims = parse_opt_vec_usize(&k, &v)?,
                "vocab_size" => cfg.vocab_size = parse_usize(&k, &v)?,
                "burnin_steps" => cfg.burnin_steps = parse_usize(&k, &v)?,
                "bench_steps" => cfg.bench_steps = parse_usize(&k, &v)?,
                "seed" => cfg.seed = parse_u64(&k, &v)?,
                "num_threads" => cfg.num_threads = parse_opt_usize(&k, &v)?,
                unknown => return Err(format!("Unknown BenchConfig parameter: '--{unknown}'")),
            }
        }
        Ok(cfg)
    }
}

fn merge_toml_tables(dst: &mut toml::Value, src: &toml::Value) -> Result<(), String> {
    let (Some(d), Some(s)) = (dst.as_table_mut(), src.as_table()) else {
        return Err("Config file must be a TOML key-value table".into());
    };
    for (k, v) in s {
        d.insert(k.clone(), v.clone());
    }
    Ok(())
}

fn is_none_literal(val: &str) -> bool {
    matches!(val.trim().to_ascii_lowercase().as_str(), "none" | "null" | "")
}

fn parse_usize(key: &str, val: &str) -> Result<usize, String> {
    val.trim()
        .parse::<usize>()
        .map_err(|_| format!("Invalid usize for '--{key}': '{val}'"))
}

fn parse_u64(key: &str, val: &str) -> Result<u64, String> {
    val.trim()
        .parse::<u64>()
        .map_err(|_| format!("Invalid u64 for '--{key}': '{val}'"))
}

fn parse_f32(key: &str, val: &str) -> Result<f32, String> {
    val.trim()
        .parse::<f32>()
        .map_err(|_| format!("Invalid f32 for '--{key}': '{val}'"))
}

fn parse_bool(key: &str, val: &str) -> Result<bool, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        _ => Err(format!("Invalid bool for '--{key}': '{val}' (expected true/false)")),
    }
}

fn parse_opt_string(val: &str) -> Option<String> {
    if is_none_literal(val) {
        None
    } else {
        Some(val.to_string())
    }
}

fn parse_opt_usize(key: &str, val: &str) -> Result<Option<usize>, String> {
    if is_none_literal(val) {
        Ok(None)
    } else {
        Ok(Some(parse_usize(key, val)?))
    }
}

fn parse_opt_bool(key: &str, val: &str) -> Result<Option<bool>, String> {
    if is_none_literal(val) {
        Ok(None)
    } else {
        Ok(Some(parse_bool(key, val)?))
    }
}

fn parse_opt_vec_usize(key: &str, val: &str) -> Result<Option<Vec<usize>>, String> {
    if is_none_literal(val) {
        return Ok(None);
    }
    let trimmed = val.trim().trim_start_matches('[').trim_end_matches(']').trim();
    if trimmed.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        out.push(parse_usize(key, p)?);
    }
    Ok(Some(out))
}

fn unescape_cli_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}
