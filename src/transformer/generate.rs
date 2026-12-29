//! Autoregressive text generation with context cropping, temperature, top-k, and multinomial sampling.

use crate::math::{no_grad, Backend, IntTensor, Rng};
use crate::neural_network::TrainMode;
use crate::transformer::gpt::GPT;

/// Sampling parameters for [`GPT::generate`].
#[derive(Clone, Copy, Debug)]
pub struct GenerateConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: Option<usize>,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 100,
            temperature: 0.8,
            top_k: Some(200),
        }
    }
}

impl<B: Backend> GPT<B> {
    /// Generates `gen_cfg.max_new_tokens` autoregressive tokens for each prompt sequence in `prompts`.
    ///
    /// Executes inside [`no_grad`] with the model temporarily switched to [`TrainMode::Eval`].
    pub fn generate(
        &mut self,
        prompts: &[Vec<u32>],
        gen_cfg: GenerateConfig,
        rng: &mut Rng,
    ) -> Vec<Vec<u32>> {
        assert!(!prompts.is_empty(), "generate() requires at least one prompt");
        assert!(
            gen_cfg.temperature > 0.0,
            "temperature must be > 0.0, got {}",
            gen_cfg.temperature
        );
        let init_len = prompts[0].len();
        assert!(init_len > 0, "Prompt sequences must be non-empty");
        for p in prompts {
            assert_eq!(
                p.len(),
                init_len,
                "All prompts in a batch must have the same length"
            );
        }

        let prev_mode = self.mode;
        self.set_mode(TrainMode::Eval);

        let batch_size = prompts.len();
        let out_size = self.config.effective_output_size();
        let block_size = self.config.block_size;
        let mut tokens: Vec<Vec<u32>> = prompts.to_vec();

        no_grad(|| {
            for _ in 0..gen_cfg.max_new_tokens {
                let cur_len = tokens[0].len();
                let cond_len = cur_len.min(block_size);
                let mut cond_flat = Vec::with_capacity(batch_size * cond_len);
                for seq in &tokens {
                    cond_flat.extend_from_slice(&seq[cur_len - cond_len..]);
                }
                let idx_cond =
                    IntTensor::<B>::from_slice(&self.device, &cond_flat, [batch_size, cond_len]);

                let (logits_tensor, _) = self.forward(&idx_cond, None, rng);
                let logits_host = logits_tensor.to_vec(); // [B, 1, out_size]

                for (b, seq) in tokens.iter_mut().enumerate() {
                    let row_raw = &logits_host[b * out_size..(b + 1) * out_size];
                    let mut scaled: Vec<f32> =
                        row_raw.iter().map(|&v| v / gen_cfg.temperature).collect();

                    // Optional O(V) top-k filtering
                    if let Some(k) = gen_cfg.top_k {
                        let k_eff = k.min(out_size);
                        if k_eff > 0 && k_eff < out_size {
                            let mut scratch = scaled.clone();
                            let kth_idx = out_size - k_eff;
                            let (_, thresh_ref, _) =
                                scratch.select_nth_unstable_by(kth_idx, |a, b| a.total_cmp(b));
                            let thresh = *thresh_ref;
                            for v in &mut scaled {
                                if *v < thresh {
                                    *v = f32::NEG_INFINITY;
                                }
                            }
                        }
                    }

                    // Numerically stable softmax -> probabilities
                    let mut max_val = f32::NEG_INFINITY;
                    for &v in &scaled {
                        if v > max_val {
                            max_val = v;
                        }
                    }
                    let mut probs = vec![0.0f32; out_size];
                    let mut sum = 0.0f64;
                    for (p, &v) in probs.iter_mut().zip(scaled.iter()) {
                        let e = if v.is_finite() {
                            ((v - max_val) as f64).exp()
                        } else {
                            0.0
                        };
                        *p = e as f32;
                        sum += e;
                    }
                    if sum > 0.0 {
                        let inv = (1.0 / sum) as f32;
                        for p in &mut probs {
                            *p *= inv;
                        }
                    }

                    let next_tok = rng.sample_multinomial(&probs) as u32;
                    seq.push(next_tok);
                }
            }
        });

        self.set_mode(prev_mode);
        tokens
    }
}
