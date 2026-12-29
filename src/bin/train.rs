//! Main training executable mirroring `nanoGPT/train.py`.
//!
//! Usage:
//!   cargo run --release --bin train -- configs/train_shakespeare_char_cpu.toml --max_iters=200

use std::env;
use std::path::Path;
use std::process;
use std::time::Instant;

use nanogpt_rust::data::{read_dataset_meta, TokenDataset, TokenDtype};
use nanogpt_rust::io::{load_checkpoint, save_checkpoint, TrainConfig};
use nanogpt_rust::math::{no_grad, Backend, DefaultBackend, Rng};
use nanogpt_rust::neural_network::{clip_grad_norm, CosineLrScheduler, TrainMode};
use nanogpt_rust::transformer::GPT;

fn estimate_loss<B: Backend>(
    model: &mut GPT<B>,
    train_data: &TokenDataset,
    val_data: &TokenDataset,
    batch_size: usize,
    block_size: usize,
    eval_iters: usize,
    rng: &mut Rng,
) -> (f32, f32) {
    let prev_mode = model.mode;
    model.set_mode(TrainMode::Eval);

    let eval_split = |model: &GPT<B>, data: &TokenDataset, rng: &mut Rng| -> f32 {
        let mut total = 0.0f64;
        no_grad(|| {
            for _ in 0..eval_iters {
                let (x, y) = data.get_batch_tensors::<B>(&model.device, batch_size, block_size, rng);
                let (_, loss) = model.forward(&x, Some(&y), rng);
                total += loss.unwrap().item() as f64;
            }
        });
        (total / eval_iters.max(1) as f64) as f32
    };

    let train_loss = eval_split(model, train_data, rng);
    let val_loss = eval_split(model, val_data, rng);

    model.set_mode(prev_mode);
    (train_loss, val_loss)
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let cfg = TrainConfig::from_args(&args)?;

    #[cfg(feature = "parallel")]
    if let Some(threads) = cfg.num_threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .map_err(|e| format!("Failed to configure rayon thread pool: {e}"))?;
    }

    let mut rng = Rng::seed_from_u64(cfg.seed);
    let device = DefaultBackend::default_device();

    let data_dir = cfg.resolved_data_dir();
    let meta_info = read_dataset_meta(data_dir.join("meta.json"))?;
    let token_dtype = meta_info
        .as_ref()
        .map_or(TokenDtype::U16, |m| m.token_dtype);
    let meta_vocab_size = meta_info.as_ref().map(|m| m.vocab_size);
    let train_data = TokenDataset::open_with_dtype(data_dir.join("train.bin"), token_dtype)?;
    let val_data = TokenDataset::open_with_dtype(data_dir.join("val.bin"), token_dtype)?;

    let tokens_per_iter = cfg.gradient_accumulation_steps * cfg.batch_size * cfg.block_size;
    println!("tokens per iteration will be: {tokens_per_iter}");

    let mut iter_num: usize = 0;
    let mut best_val_loss: f32 = 1e9;

    let (mut model, mut optimizer) = match cfg.init_from.as_str() {
        "scratch" => {
            let vocab_size = match meta_vocab_size {
                Some(v) => {
                    println!("found vocab_size = {v} (inside {}/meta.json)", data_dir.display());
                    v
                }
                None => {
                    println!("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)");
                    50304
                }
            };
            println!("Initializing a new model from scratch");
            let gpt_cfg = cfg.to_gpt_config(vocab_size);
            println!("  {gpt_cfg}");
            let model = GPT::<DefaultBackend>::new(device, gpt_cfg, &mut rng)?;
            let optimizer = model.configure_optimizers(
                cfg.weight_decay,
                cfg.learning_rate,
                (cfg.beta1, cfg.beta2),
            );
            (model, optimizer)
        }
        "resume" => {
            let ckpt_path = Path::new(&cfg.out_dir).join("ckpt.ngpt");
            println!("Resuming training from {}", ckpt_path.display());
            let ckpt = load_checkpoint(&ckpt_path)?;
            let mut gpt_cfg = ckpt.header.model_args.clone();
            gpt_cfg.dropout = cfg.dropout;
            println!("  {gpt_cfg}");
            let mut model = GPT::<DefaultBackend>::new(device, gpt_cfg, &mut rng)?;
            model.load_state_dict(&ckpt.model_state)?;
            if cfg.block_size < model.config.block_size {
                println!("Cropping model block_size to {}", cfg.block_size);
                model.crop_block_size(cfg.block_size);
            }
            iter_num = ckpt.header.iter_num;
            best_val_loss = ckpt.header.best_val_loss;
            let mut optimizer = model.configure_optimizers(
                cfg.weight_decay,
                cfg.learning_rate,
                (cfg.beta1, cfg.beta2),
            );
            // If block_size was cropped, wpe moment shape changed, so only restore optimizer if shapes match
            if let Err(e) = optimizer.load_state_dict(&ckpt.optimizer_state) {
                eprintln!("Warning: starting with fresh optimizer state ({e})");
            }
            (model, optimizer)
        }
        other => {
            return Err(format!(
                "Unsupported init_from='{other}' in Phase 1 (expected 'scratch' or 'resume')"
            ));
        }
    };

    let n_params = model.get_num_params(true);
    println!("number of parameters: {:.2}M ({n_params})", n_params as f64 / 1e6);
    let (nd_t, nd_p, nnd_t, nnd_p) = optimizer.decay_summary();
    println!("num decayed parameter tensors: {nd_t}, with {nd_p} parameters");
    println!("num non-decayed parameter tensors: {nnd_t}, with {nnd_p} parameters");

    let scheduler = CosineLrScheduler {
        learning_rate: cfg.learning_rate,
        min_lr: cfg.min_lr,
        warmup_iters: cfg.warmup_iters,
        lr_decay_iters: cfg.lr_decay_iters,
        decay_lr: cfg.decay_lr,
    };

    let block_size = model.config.block_size;
    let ckpt_path = Path::new(&cfg.out_dir).join("ckpt.ngpt");

    // Prefetch very first batch
    let (mut x, mut y) =
        train_data.get_batch_tensors::<DefaultBackend>(&model.device, cfg.batch_size, block_size, &mut rng);

    let mut local_iter_num: usize = 0;
    let mut running_mfu: f64 = -1.0;

    while iter_num <= cfg.max_iters {
        let lr = scheduler.get_lr(iter_num);
        optimizer.set_lr(lr);

        // Periodic evaluation & checkpointing
        if cfg.eval_interval > 0 && iter_num.is_multiple_of(cfg.eval_interval) {
            let (train_loss, val_loss) = estimate_loss(
                &mut model,
                &train_data,
                &val_data,
                cfg.batch_size,
                block_size,
                cfg.eval_iters,
                &mut rng,
            );
            println!("step {iter_num}: train loss {train_loss:.4}, val loss {val_loss:.4}");
            if val_loss < best_val_loss || cfg.always_save_checkpoint {
                if val_loss < best_val_loss {
                    best_val_loss = val_loss;
                }
                if iter_num > 0 {
                    println!("saving checkpoint to {}", ckpt_path.display());
                    save_checkpoint(
                        &ckpt_path,
                        &model.config,
                        &cfg,
                        iter_num,
                        best_val_loss,
                        &model.state_dict(),
                        &optimizer.state_dict(),
                    )?;
                }
            }
        }

        if iter_num == 0 && cfg.eval_only {
            break;
        }

        let t0 = Instant::now();
        model.set_mode(TrainMode::Train);

        // Forward + backward with gradient accumulation
        let grad_accum = cfg.gradient_accumulation_steps.max(1);
        let inv_accum = 1.0 / (grad_accum as f32);
        let mut accum_loss = 0.0f64;

        for _micro in 0..grad_accum {
            let (_, loss_opt) = model.forward(&x, Some(&y), &mut rng);
            let loss = loss_opt.unwrap();
            accum_loss += (loss.item() as f64) * (inv_accum as f64);
            let scaled_loss = if grad_accum > 1 {
                loss.scale(inv_accum)
            } else {
                loss
            };

            // Prefetch next batch while keeping loop structure GPU-prefetch ready
            let (nx, ny) = train_data.get_batch_tensors::<DefaultBackend>(
                &model.device,
                cfg.batch_size,
                block_size,
                &mut rng,
            );
            x = nx;
            y = ny;

            scaled_loss.backward();
        }

        if cfg.grad_clip > 0.0 {
            clip_grad_norm(&model.named_parameters(), cfg.grad_clip);
        }

        optimizer.step();
        optimizer.zero_grad();

        let dt = t0.elapsed().as_secs_f64();
        if cfg.log_interval > 0 && iter_num.is_multiple_of(cfg.log_interval) {
            if local_iter_num >= 5 {
                let mfu = model.estimate_mfu(cfg.batch_size * grad_accum, dt);
                running_mfu = if running_mfu < 0.0 {
                    mfu
                } else {
                    0.9 * running_mfu + 0.1 * mfu
                };
            }
            let tok_per_sec = (tokens_per_iter as f64) / dt.max(1e-9);
            let gflops = (model.estimate_flops_per_iter(cfg.batch_size * grad_accum) / dt.max(1e-9)) / 1e9;
            println!(
                "iter {iter_num}: loss {accum_loss:.4}, time {:.2}ms, lr {lr:.6}, {:.0} tok/s, {:.2} GFLOP/s, mfu {:.2}%",
                dt * 1000.0,
                tok_per_sec,
                gflops,
                running_mfu * 100.0
            );
        }

        iter_num += 1;
        local_iter_num += 1;
    }

    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Training error: {e}");
        process::exit(1);
    }
}
