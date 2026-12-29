//! Linear warmup + cosine decay learning rate schedule matching `nanoGPT/train.py`.

/// Learning rate schedule with linear warmup followed by cosine decay down to `min_lr`.
#[derive(Clone, Copy, Debug)]
pub struct CosineLrScheduler {
    pub learning_rate: f32,
    pub min_lr: f32,
    pub warmup_iters: usize,
    pub lr_decay_iters: usize,
    pub decay_lr: bool,
}

impl CosineLrScheduler {
    /// Computes the learning rate at 0-indexed iteration `it`.
    pub fn get_lr(&self, it: usize) -> f32 {
        if !self.decay_lr {
            return self.learning_rate;
        }
        // 1) Linear warmup for warmup_iters steps
        if it < self.warmup_iters {
            return self.learning_rate * ((it + 1) as f32) / ((self.warmup_iters + 1) as f32);
        }
        // 2) After lr_decay_iters, stay at min_lr
        if it > self.lr_decay_iters {
            return self.min_lr;
        }
        // 3) Cosine decay between warmup_iters and lr_decay_iters
        if self.lr_decay_iters <= self.warmup_iters {
            return self.min_lr;
        }
        let decay_ratio =
            ((it - self.warmup_iters) as f64) / ((self.lr_decay_iters - self.warmup_iters) as f64);
        let coeff = 0.5 * (1.0 + (std::f64::consts::PI * decay_ratio).cos());
        (self.min_lr as f64 + coeff * ((self.learning_rate - self.min_lr) as f64)) as f32
    }
}
