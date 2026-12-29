//! Dataset preparation utilities supporting Google SentencePiece BPE (default) and Char tokenizers.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::data::dataset::TokenDtype;
use crate::data::sentencepiece::{GoogleSentencePieceTokenizer, SentencePieceConfig};
use crate::data::tokenizer::{AnyTokenizer, CharTokenizer, Tokenizer};

/// Selects which tokenizer `prepare_dataset` uses.
#[derive(Clone, Debug)]
pub enum PrepareTokenizer {
    /// Train a math-aware Google SentencePiece BPE tokenizer on the input corpus (default).
    GoogleSentencePiece(SentencePieceConfig),
    /// Load a pretrained Google SentencePiece `.model` or HuggingFace Gemma `tokenizer.json`.
    GoogleSentencePieceFromFile(PathBuf),
    /// Legacy character-level tokenizer matching `nanoGPT/data/shakespeare_char/prepare.py`.
    Char,
}

impl Default for PrepareTokenizer {
    fn default() -> Self {
        Self::GoogleSentencePiece(SentencePieceConfig::default())
    }
}

/// Summary statistics returned after preparing a tokenized dataset.
#[derive(Clone, Debug)]
pub struct PrepareStats {
    pub total_chars: usize,
    pub tokenizer_type: String,
    pub vocab_size: usize,
    pub token_dtype: TokenDtype,
    pub train_tokens: usize,
    pub val_tokens: usize,
}

fn write_token_bin(path: &Path, ids: &[u32], dtype: TokenDtype) -> Result<(), String> {
    let file =
        File::create(path).map_err(|e| format!("Failed to create '{}': {e}", path.display()))?;
    let mut writer = BufWriter::new(file);
    match dtype {
        TokenDtype::U16 => {
            for &id in ids {
                let val = u16::try_from(id)
                    .map_err(|_| format!("Token ID {id} exceeds u16::MAX (65535)"))?;
                writer
                    .write_all(&val.to_le_bytes())
                    .map_err(|e| format!("Write failed for '{}': {e}", path.display()))?;
            }
        }
        TokenDtype::U32 => {
            for &id in ids {
                writer
                    .write_all(&id.to_le_bytes())
                    .map_err(|e| format!("Write failed for '{}': {e}", path.display()))?;
            }
        }
    }
    writer
        .flush()
        .map_err(|e| format!("Flush failed for '{}': {e}", path.display()))
}

/// Prepares `train.bin`, `val.bin` (90%/10% text split), and `meta.json` using `tokenizer_choice`.
pub fn prepare_dataset(
    input_path: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    tokenizer_choice: PrepareTokenizer,
) -> Result<PrepareStats, String> {
    let input_path = input_path.as_ref();
    let out_dir = out_dir.as_ref();

    let text = fs::read_to_string(input_path)
        .map_err(|e| format!("Failed to read input text '{}': {e}", input_path.display()))?;

    // Split text on character boundary at 90% / 10% so BPE tokenizer trains ONLY on train split
    // (or full corpus for char vocab parity).
    let total_chars = text.chars().count();
    let split_char_idx = ((total_chars as f64) * 0.9) as usize;
    let split_byte_idx = text
        .char_indices()
        .nth(split_char_idx)
        .map_or(text.len(), |(b, _)| b);
    let train_text = &text[..split_byte_idx];
    let val_text = &text[split_byte_idx..];

    let tokenizer = match tokenizer_choice {
        PrepareTokenizer::GoogleSentencePiece(sp_cfg) => AnyTokenizer::GoogleSentencePiece(
            Box::new(GoogleSentencePieceTokenizer::train(train_text, sp_cfg)),
        ),
        PrepareTokenizer::GoogleSentencePieceFromFile(model_path) => {
            AnyTokenizer::GoogleSentencePiece(Box::new(
                GoogleSentencePieceTokenizer::from_model_file(model_path)?,
            ))
        }
        PrepareTokenizer::Char => AnyTokenizer::Char(CharTokenizer::from_text(&text)),
    };

    let train_ids = tokenizer.encode(train_text)?;
    let val_ids = tokenizer.encode(val_text)?;
    let vocab_size = tokenizer.vocab_size();
    let token_dtype = TokenDtype::for_vocab_size(vocab_size);

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create output dir '{}': {e}", out_dir.display()))?;

    write_token_bin(&out_dir.join("train.bin"), &train_ids, token_dtype)?;
    write_token_bin(&out_dir.join("val.bin"), &val_ids, token_dtype)?;
    tokenizer.save_meta_file(out_dir.join("meta.json"))?;

    Ok(PrepareStats {
        total_chars,
        tokenizer_type: tokenizer.tokenizer_type().to_string(),
        vocab_size,
        token_dtype,
        train_tokens: train_ids.len(),
        val_tokens: val_ids.len(),
    })
}

/// Convenience helper for preparing a legacy character-level dataset.
pub fn prepare_char_dataset(
    input_path: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
) -> Result<PrepareStats, String> {
    prepare_dataset(input_path, out_dir, PrepareTokenizer::Char)
}
