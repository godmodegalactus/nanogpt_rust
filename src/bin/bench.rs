//! Forward/backward/step benchmark CLI mirroring `nanoGPT/bench.py`.
//!
//! Usage:
//!   cargo run --release --bin bench -- --real_data=false --batch_size=12 --block_size=128

use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use nanogpt_rust::data::{read_dataset_meta, TokenDataset, TokenDtype};
use nanogpt_rust::io::BenchConfig;
use nanogpt_rust::math::{Backend, DefaultBackend, IntTensor, Rng};
use nanogpt_rust::neural_network::TrainMode;
use nanogpt_rust::transformer::GPT;

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let cfg = BenchConfig::from_args(&args)?;

    #[cfg(feature = "parallel")]
    if let Some(threads) = cfg.num_threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .map_err(|e| format!("Failed to configure rayon thread pool: {e}"))?;
    }

    let mut rng = Rng::seed_from_u64(cfg.seed);
    let device = DefaultBackend::default_device();

    let (real_dataset, vocab_size) = if cfg.real_data {
        let data_dir = match &cfg.data_dir {
            Some(d) => PathBuf::from(d),
            None => PathBuf::from("data").join(&cfg.dataset),
        };
        let meta = read_dataset_meta(data_dir.join("meta.json"))?;
        let dtype = meta.as_ref().map_or(TokenDtype::U16, |m| m.token_dtype);
        let ds = TokenDataset::open_with_dtype(data_dir.join("train.bin"), dtype)?;
        let v = meta.map_or(cfg.vocab_size, |m| m.vocab_size);
        (Some(ds), v)
    } else {
        (None, cfg.vocab_size)
    };

    let gpt_cfg = cfg.to_gpt_config(vocab_size);
    println!("Benchmarking {gpt_cfg}");
    let mut model = GPT::<DefaultBackend>::new(device, gpt_cfg, &mut rng)?;
    model.set_mode(TrainMode::Train);
    let n_params = model.get_num_params(true);
    println!("number of parameters: {:.2}M ({n_params})", n_params as f64 / 1e6);

    let mut optimizer = model.configure_optimizers(1e-1, 1e-4, (0.9, 0.95));

    // Fixed synthetic batch when real_data == false
    let synthetic_batch = if real_dataset.is_none() {
        let total = cfg.batch_size * cfg.block_size;
        let x_vec: Vec<u32> = (0..total).map(|_| rng.gen_range_usize(vocab_size) as u32).collect();
        let y_vec: Vec<u32> = (0..total).map(|_| rng.gen_range_usize(vocab_size) as u32).collect();
        let x = IntTensor::<DefaultBackend>::from_slice(&device, &x_vec, [cfg.batch_size, cfg.block_size]);
        let y = IntTensor::<DefaultBackend>::from_slice(&device, &y_vec, [cfg.batch_size, cfg.block_size]);
        Some((x, y))
    } else {
        None
    };

    for (stage, steps) in [("burnin", cfg.burnin_steps), ("bench", cfg.bench_steps)] {
        let t0 = Instant::now();
        for k in 0..steps {
            let (x, y) = if let Some(ref ds) = real_dataset {
                ds.get_batch_tensors::<DefaultBackend>(&device, cfg.batch_size, cfg.block_size, &mut rng)
            } else {
                synthetic_batch.as_ref().unwrap().clone()
            };

            let (_, loss_opt) = model.forward(&x, Some(&y), &mut rng);
            let loss = loss_opt.unwrap();
            let lossf = loss.item();
            loss.backward();
            optimizer.step();
            optimizer.zero_grad();
            println!("{stage} {k}/{steps} loss: {lossf:.4}");
        }
        let dt = t0.elapsed().as_secs_f64();
        if stage == "bench" && steps > 0 {
            let dt_per_iter = dt / (steps as f64);
            let tokens_per_sec = ((cfg.batch_size * cfg.block_size) as f64) / dt_per_iter.max(1e-9);
            let gflops = (model.estimate_flops_per_iter(cfg.batch_size) / dt_per_iter.max(1e-9)) / 1e9;
            let mfu = model.estimate_mfu(cfg.batch_size, dt_per_iter);
            println!(
                "time per iteration: {:.2}ms, {:.0} tok/s, {:.2} GFLOP/s, MFU: {:.2}%",
                dt_per_iter * 1000.0,
                tokens_per_sec,
                gflops,
                mfu * 100.0
            );
        }
    }

    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Benchmark error: {e}");
        process::exit(1);
    }
}
