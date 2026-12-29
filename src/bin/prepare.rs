//! Dataset preparation CLI defaulting to Google's math-aware SentencePiece BPE tokenizer.
//!
//! Usage:
//!   # Default: train math-aware Google SentencePiece BPE on input text
//!   cargo run --release --bin prepare -- --input=data/shakespeare_char/input.txt --out_dir=data/shakespeare_char --vocab_size=1024
//!
//!   # Load an official Google SentencePiece .model or HuggingFace Gemma tokenizer.json
//!   cargo run --release --bin prepare -- --input=data/math/input.txt --out_dir=data/math --tokenizer_model=/path/to/tokenizer.model
//!
//!   # Legacy character-level tokenizer
//!   cargo run --release --bin prepare -- --dataset=shakespeare_char --tokenizer=char

use std::env;
use std::path::PathBuf;
use std::process;

use nanogpt_rust::data::{prepare_dataset, PrepareTokenizer, SentencePieceConfig};

fn parse_bool(flag: &str, v: &str) -> bool {
    match v.trim().to_ascii_lowercase().as_str() {
        "true" | "1" => true,
        "false" | "0" => false,
        _ => {
            eprintln!("Error: invalid bool for '--{flag}': '{v}'");
            process::exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut dataset = "shakespeare_char".to_string();
    let mut input_override: Option<PathBuf> = None;
    let mut out_override: Option<PathBuf> = None;
    let mut tokenizer_kind = "sentencepiece".to_string();
    let mut tokenizer_model: Option<PathBuf> = None;
    let mut sp_cfg = SentencePieceConfig::default();

    for arg in &args {
        if let Some(rest) = arg.strip_prefix("--") {
            let Some((k, v)) = rest.split_once('=') else {
                eprintln!("Error: flag '{arg}' must use --key=value format");
                process::exit(1);
            };
            match k {
                "dataset" => dataset = v.to_string(),
                "input" => input_override = Some(PathBuf::from(v)),
                "out_dir" => out_override = Some(PathBuf::from(v)),
                "tokenizer" => tokenizer_kind = v.to_ascii_lowercase(),
                "tokenizer_model" => tokenizer_model = Some(PathBuf::from(v)),
                "vocab_size" => {
                    sp_cfg.vocab_size = v.parse().unwrap_or_else(|_| {
                        eprintln!("Error: invalid usize for '--vocab_size': '{v}'");
                        process::exit(1);
                    });
                }
                "split_digits" => sp_cfg.split_digits = parse_bool("split_digits", v),
                "math_aware" => sp_cfg.math_aware = parse_bool("math_aware", v),
                "byte_fallback" => sp_cfg.byte_fallback = parse_bool("byte_fallback", v),
                "add_dummy_prefix" => sp_cfg.add_dummy_prefix = parse_bool("add_dummy_prefix", v),
                "min_pair_freq" => {
                    sp_cfg.min_pair_freq = v.parse().unwrap_or_else(|_| {
                        eprintln!("Error: invalid usize for '--min_pair_freq': '{v}'");
                        process::exit(1);
                    });
                }
                other => {
                    eprintln!("Error: unknown flag '--{other}'");
                    process::exit(1);
                }
            }
        } else {
            eprintln!("Error: unexpected positional argument '{arg}'");
            process::exit(1);
        }
    }

    let out_dir = out_override.unwrap_or_else(|| PathBuf::from("data").join(&dataset));
    let input_path = input_override.unwrap_or_else(|| out_dir.join("input.txt"));

    let choice = if let Some(model_path) = tokenizer_model {
        PrepareTokenizer::GoogleSentencePieceFromFile(model_path)
    } else {
        match tokenizer_kind.as_str() {
            "sentencepiece" | "google" | "google_sentencepiece" | "gemma" | "sp" => {
                PrepareTokenizer::GoogleSentencePiece(sp_cfg)
            }
            "char" => PrepareTokenizer::Char,
            other => {
                eprintln!(
                    "Error: unknown --tokenizer='{other}' (expected 'sentencepiece' or 'char')"
                );
                process::exit(1);
            }
        }
    };

    match prepare_dataset(&input_path, &out_dir, choice) {
        Ok(stats) => {
            println!("Prepared dataset in {}", out_dir.display());
            println!("  tokenizer: {}", stats.tokenizer_type);
            println!("  length of dataset in characters: {}", stats.total_chars);
            println!(
                "  vocab size: {} (token_dtype: {:?})",
                stats.vocab_size, stats.token_dtype
            );
            println!("  train has {} tokens", stats.train_tokens);
            println!("  val has {} tokens", stats.val_tokens);
        }
        Err(e) => {
            eprintln!("Preparation failed: {e}");
            process::exit(1);
        }
    }
}
