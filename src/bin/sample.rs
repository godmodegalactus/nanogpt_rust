//! Autoregressive text sampling CLI mirroring `nanoGPT/sample.py`.
//!
//! Usage:
//!   cargo run --release --bin sample -- --out_dir=out-shakespeare-char-cpu --start="\n" --num_samples=3 --max_new_tokens=200

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use nanogpt_rust::data::{AnyTokenizer, GoogleSentencePieceTokenizer, Tokenizer};
use nanogpt_rust::io::{load_checkpoint, SampleConfig};
use nanogpt_rust::math::{Backend, DefaultBackend, Rng};
use nanogpt_rust::transformer::{GenerateConfig, GPT};

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let cfg = SampleConfig::from_args(&args)?;

    if cfg.init_from != "resume" {
        return Err(format!(
            "Unsupported init_from='{}' in Phase 1 (expected 'resume')",
            cfg.init_from
        ));
    }

    let ckpt_path = Path::new(&cfg.out_dir).join("ckpt.ngpt");
    let ckpt = load_checkpoint(&ckpt_path)?;

    let mut rng = Rng::seed_from_u64(cfg.seed);
    let device = DefaultBackend::default_device();
    let mut model = GPT::<DefaultBackend>::new(device, ckpt.header.model_args.clone(), &mut rng)?;
    model.load_state_dict(&ckpt.model_state)?;

    let tokenizer = if let Some(ref model_path) = cfg.tokenizer_model {
        AnyTokenizer::GoogleSentencePiece(Box::new(
            GoogleSentencePieceTokenizer::from_model_file(model_path)?,
        ))
    } else {
        let data_dir = match &cfg.data_dir {
            Some(d) => PathBuf::from(d),
            None => ckpt.header.train_config.resolved_data_dir(),
        };
        let meta_path = data_dir.join("meta.json");
        AnyTokenizer::from_meta_file(&meta_path)?
    };

    let prompt_text = if let Some(file_path) = cfg.start.strip_prefix("FILE:") {
        fs::read_to_string(file_path)
            .map_err(|e| format!("Failed to read prompt file '{file_path}': {e}"))?
    } else {
        cfg.start.clone()
    };

    let prompt_ids = tokenizer.encode(&prompt_text)?;
    let gen_cfg = GenerateConfig {
        max_new_tokens: cfg.max_new_tokens,
        temperature: cfg.temperature,
        top_k: cfg.top_k,
    };

    for _ in 0..cfg.num_samples {
        let outputs = model.generate(std::slice::from_ref(&prompt_ids), gen_cfg, &mut rng);
        let decoded = tokenizer.decode(&outputs[0])?;
        println!("{decoded}");
        println!("---------------");
    }

    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Sampling error: {e}");
        process::exit(1);
    }
}
