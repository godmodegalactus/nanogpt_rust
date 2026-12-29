//! Full `GPT` decoder-only Transformer model with configurable dimensions, weight tying, and MFU estimation.

use crate::math::{Backend, IntTensor, Rng, Tensor};
use crate::neural_network::{
    cross_entropy_loss, export_state_dict, load_state_dict, unique_parameters, AdamW, AdamWConfig,
    Dropout, Embedding, LayerNorm, Linear, NamedParam, StateDict, TrainMode,
};
use crate::transformer::block::Block;
use crate::transformer::config::GPTConfig;

/// Full GPT language model matching `/home/galactus/ai/nanoGPT/model.py`
/// with full configurability for embedding, Q/K/V, MLP hidden-layer, and input/output dimensions.
pub struct GPT<B: Backend> {
    pub config: GPTConfig,
    pub device: B::Device,
    pub wte: Embedding<B>,
    pub wpe: Embedding<B>,
    /// Optional projection when `input_embd_dim != n_embd`.
    pub embd_in_proj: Option<Linear<B>>,
    pub drop: Dropout,
    pub h: Vec<Block<B>>,
    pub ln_f: LayerNorm<B>,
    pub lm_head: Linear<B>,
    pub mode: TrainMode,
}

impl<B: Backend> GPT<B> {
    /// Initializes a new `GPT` model from `config` using deterministic `rng`.
    pub fn new(device: B::Device, config: GPTConfig, rng: &mut Rng) -> Result<Self, String> {
        config.validate()?;

        let in_embd_dim = config.effective_input_embd_dim();
        let out_size = config.effective_output_size();
        let tie_weights = config.effective_tie_weights();

        let wte = Embedding::new(&device, config.vocab_size, in_embd_dim, rng);
        let wpe = Embedding::new(&device, config.block_size, in_embd_dim, rng);
        let embd_in_proj = if in_embd_dim != config.n_embd {
            Some(Linear::new(&device, in_embd_dim, config.n_embd, config.bias, rng))
        } else {
            None
        };
        let drop = Dropout::new(config.dropout);

        let mut h = Vec::with_capacity(config.n_layer);
        for _ in 0..config.n_layer {
            h.push(Block::new(&device, &config, rng));
        }

        let ln_f = LayerNorm::new(&device, config.n_embd, config.bias);
        let lm_head = if tie_weights {
            Linear::from_shared_weight(wte.weight.clone(), None)
        } else {
            Linear::new(&device, config.n_embd, out_size, false, rng)
        };

        Ok(Self {
            config,
            device,
            wte,
            wpe,
            embd_in_proj,
            drop,
            h,
            ln_f,
            lm_head,
            mode: TrainMode::Train,
        })
    }

    pub fn set_mode(&mut self, mode: TrainMode) {
        self.mode = mode;
    }

    /// Forward pass:
    /// - `idx`: token indices `[B, T]` with `T <= config.block_size`
    /// - `targets`: optional target token IDs `[B, T]`
    ///
    /// When `targets` is `Some`, computes logits `[B, T, out_size]` and scalar cross-entropy loss.
    /// When `targets` is `None` (inference), only projects the last token position `[B, 1, out_size]`.
    pub fn forward(
        &self,
        idx: &IntTensor<B>,
        targets: Option<&IntTensor<B>>,
        rng: &mut Rng,
    ) -> (Tensor<B>, Option<Tensor<B>>) {
        let dims = idx.dims();
        assert_eq!(dims.len(), 2, "GPT::forward expects 2D idx [B, T], got {:?}", dims);
        let (b, t) = (dims[0], dims[1]);
        assert!(
            t > 0 && t <= self.config.block_size,
            "Sequence length {} exceeds block_size {}",
            t,
            self.config.block_size
        );

        let pos_ids: Vec<u32> = (0..t as u32).collect();
        let pos = IntTensor::<B>::from_slice(&self.device, &pos_ids, [t]);

        let tok_emb = self.wte.forward(idx); // [B, T, in_embd_dim]
        let pos_emb = self.wpe.forward(&pos); // [T, in_embd_dim]
        let mut x = tok_emb.add_broadcast(&pos_emb);
        if let Some(ref proj) = self.embd_in_proj {
            x = proj.forward(&x); // [B, T, n_embd]
        }
        x = self.drop.forward(&x, self.mode, rng);

        for block in &self.h {
            x = block.forward(&x, self.mode, rng);
        }
        x = self.ln_f.forward(&x);

        if let Some(tgt) = targets {
            let logits = self.lm_head.forward(&x); // [B, T, out_size]
            let out_size = self.config.effective_output_size();
            let loss = cross_entropy_loss(&logits.reshape(&[b * t, out_size]), &tgt.reshape(&[b * t]));
            (logits, Some(loss))
        } else {
            let x_last = x.slice_axis(1, t - 1, 1); // [B, 1, n_embd]
            let logits = self.lm_head.forward(&x_last); // [B, 1, out_size]
            (logits, None)
        }
    }

    /// Collects all named parameters in canonical GPT-2 `state_dict` order.
    pub fn named_parameters(&self) -> Vec<NamedParam<B>> {
        let mut params = Vec::new();
        self.wte.named_parameters("transformer.wte", &mut params);
        self.wpe.named_parameters("transformer.wpe", &mut params);
        if let Some(ref proj) = self.embd_in_proj {
            proj.named_parameters("transformer.embd_in_proj", &mut params);
        }
        for (i, block) in self.h.iter().enumerate() {
            block.named_parameters(&format!("transformer.h.{i}"), &mut params);
        }
        self.ln_f.named_parameters("transformer.ln_f", &mut params);
        self.lm_head.named_parameters("lm_head", &mut params);
        params
    }

    /// Counts unique parameters. When `non_embedding` is true, excludes positional embeddings
    /// (and excludes `wte` only if weights are untied, matching nanoGPT's convention).
    pub fn get_num_params(&self, non_embedding: bool) -> usize {
        let unique = unique_parameters(&self.named_parameters());
        let mut n: usize = unique.iter().map(|p| p.tensor.numel()).sum();
        if non_embedding {
            n -= self.wpe.weight.numel();
            if !self.config.effective_tie_weights() {
                n -= self.wte.weight.numel();
            }
        }
        n
    }

    /// Reduces `block_size` by cropping positional embeddings (`wpe`).
    pub fn crop_block_size(&mut self, block_size: usize) {
        assert!(
            block_size > 0 && block_size <= self.config.block_size,
            "Cannot crop block_size from {} to {}",
            self.config.block_size,
            block_size
        );
        self.wpe.crop_rows(block_size);
        self.config.block_size = block_size;
    }

    /// Configures `AdamW` with nanoGPT's 2D-decay / 1D-no-decay parameter split.
    pub fn configure_optimizers(
        &self,
        weight_decay: f32,
        learning_rate: f32,
        betas: (f32, f32),
    ) -> AdamW<B> {
        let params = self.named_parameters();
        AdamW::new(
            &params,
            AdamWConfig {
                lr: learning_rate,
                beta1: betas.0,
                beta2: betas.1,
                eps: 1e-8,
                weight_decay,
            },
        )
    }

    /// Exports unique model parameters into a host [`StateDict`].
    pub fn state_dict(&self) -> StateDict {
        export_state_dict(&self.named_parameters())
    }

    /// Loads model parameters from a [`StateDict`], validating names and shapes.
    pub fn load_state_dict(&self, state_dict: &StateDict) -> Result<(), String> {
        load_state_dict(&self.named_parameters(), state_dict)
    }

    /// Estimates FLOPs per training iteration (forward + backward) using the generalized PaLM formula.
    pub fn estimate_flops_per_iter(&self, fwdbwd_per_iter: usize) -> f64 {
        let n = self.get_num_params(true) as f64;
        let l = self.config.n_layer as f64;
        let h_q = self.config.n_head as f64;
        let d_qk = self.config.effective_qk_head_dim() as f64;
        let d_v = self.config.effective_v_head_dim() as f64;
        let t = self.config.block_size as f64;
        let flops_per_token = 6.0 * n + 6.0 * l * h_q * (d_qk + d_v) * t;
        flops_per_token * t * (fwdbwd_per_iter as f64)
    }

    /// Estimates Model FLOPs Utilization (MFU) relative to an A100 bfloat16 peak (312 TFLOP/s).
    pub fn estimate_mfu(&self, fwdbwd_per_iter: usize, dt_secs: f64) -> f64 {
        if dt_secs <= 0.0 {
            return 0.0;
        }
        let flops_achieved = self.estimate_flops_per_iter(fwdbwd_per_iter) / dt_secs;
        let flops_promised = 312e12;
        flops_achieved / flops_promised
    }
}
