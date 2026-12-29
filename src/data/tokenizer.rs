//! Tokenizers: common [`Tokenizer`] trait, [`AnyTokenizer`] dispatcher, and [`CharTokenizer`].
//!
//! Default tokenizer is [`GoogleSentencePieceTokenizer`] (`src/data/sentencepiece.rs`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::data::dataset::TokenDtype;
use crate::data::sentencepiece::{GoogleSentencePieceTokenizer, SentencePieceMetaJson};

/// Common interface for Google SentencePiece BPE and character-level tokenizers.
pub trait Tokenizer {
    fn vocab_size(&self) -> usize;
    fn encode(&self, text: &str) -> Result<Vec<u32>, String>;
    fn decode(&self, tokens: &[u32]) -> Result<String, String>;
}

/// Lightweight header shared by all `meta.json` formats so `train`/`bench` can inspect
/// `vocab_size` and `token_dtype` without deserializing the full vocabulary table.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetMetaInfo {
    pub tokenizer_type: String,
    pub vocab_size: usize,
    #[serde(default)]
    pub token_dtype: TokenDtype,
}

/// Reads lightweight dataset metadata (`tokenizer_type`, `vocab_size`, `token_dtype`) from `meta.json` if present.
pub fn read_dataset_meta(path: impl AsRef<Path>) -> Result<Option<DatasetMetaInfo>, String> {
    let path_ref = path.as_ref();
    if !path_ref.exists() {
        return Ok(None);
    }
    let content = fs::read_to_string(path_ref)
        .map_err(|e| format!("Failed to read '{}': {e}", path_ref.display()))?;
    let info: DatasetMetaInfo = serde_json::from_str(&content)
        .map_err(|e| format!("Failed to parse '{}': {e}", path_ref.display()))?;
    Ok(Some(info))
}

/// Serializable `meta.json` schema for [`CharTokenizer`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CharMetaJson {
    pub tokenizer_type: String,
    pub vocab_size: usize,
    #[serde(default)]
    pub token_dtype: TokenDtype,
    pub itos: Vec<String>,
}

/// Deterministic character-level tokenizer with sorted unique vocabulary.
#[derive(Clone, Debug)]
pub struct CharTokenizer {
    itos: Vec<char>,
    stoi: HashMap<char, u32>,
}

impl CharTokenizer {
    /// Builds a `CharTokenizer` from raw corpus text (`sorted(list(set(text)))`).
    pub fn from_text(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        let mut stoi = HashMap::with_capacity(chars.len());
        for (i, &c) in chars.iter().enumerate() {
            stoi.insert(c, i as u32);
        }
        Self { itos: chars, stoi }
    }

    /// Loads `CharTokenizer` from a `meta.json` file.
    pub fn from_meta_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let content = fs::read_to_string(path_ref)
            .map_err(|e| format!("Failed to read meta file '{}': {e}", path_ref.display()))?;
        let meta: CharMetaJson = serde_json::from_str(&content)
            .map_err(|e| format!("Failed to parse '{}': {e}", path_ref.display()))?;
        Self::from_meta_json(meta)
    }

    pub fn from_meta_json(meta: CharMetaJson) -> Result<Self, String> {
        if meta.tokenizer_type != "char" {
            return Err(format!(
                "Expected tokenizer_type 'char', got '{}'",
                meta.tokenizer_type
            ));
        }
        let mut itos = Vec::with_capacity(meta.itos.len());
        let mut stoi = HashMap::with_capacity(meta.itos.len());
        for (i, s) in meta.itos.iter().enumerate() {
            let mut cs = s.chars();
            let c = cs
                .next()
                .ok_or_else(|| format!("Empty char entry at index {i} in meta.json"))?;
            if cs.next().is_some() {
                return Err(format!(
                    "Multi-char entry '{s}' at index {i} in char meta.json"
                ));
            }
            itos.push(c);
            stoi.insert(c, i as u32);
        }
        Ok(Self { itos, stoi })
    }

    /// Writes `meta.json` to `path`.
    pub fn save_meta_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let meta = CharMetaJson {
            tokenizer_type: "char".to_string(),
            vocab_size: self.itos.len(),
            token_dtype: TokenDtype::for_vocab_size(self.itos.len()),
            itos: self.itos.iter().map(|c| c.to_string()).collect(),
        };
        let json = serde_json::to_string_pretty(&meta)
            .map_err(|e| format!("Failed to serialize meta.json: {e}"))?;
        fs::write(path.as_ref(), json)
            .map_err(|e| format!("Failed to write '{}': {e}", path.as_ref().display()))
    }

    /// Reads `vocab_size` from `meta.json` if the file exists.
    pub fn read_vocab_size_from_meta(path: impl AsRef<Path>) -> Result<Option<usize>, String> {
        Ok(read_dataset_meta(path)?.map(|m| m.vocab_size))
    }
}

impl Tokenizer for CharTokenizer {
    fn vocab_size(&self) -> usize {
        self.itos.len()
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut ids = Vec::with_capacity(text.len());
        for c in text.chars() {
            let &id = self.stoi.get(&c).ok_or_else(|| {
                format!("Character {:?} is not in CharTokenizer vocabulary", c)
            })?;
            ids.push(id);
        }
        Ok(ids)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        let mut out = String::with_capacity(tokens.len());
        for &tok in tokens {
            let idx = tok as usize;
            let &c = self.itos.get(idx).ok_or_else(|| {
                format!(
                    "Token ID {} out of bounds for CharTokenizer vocab_size {}",
                    tok,
                    self.itos.len()
                )
            })?;
            out.push(c);
        }
        Ok(out)
    }
}

/// Polymorphic tokenizer automatically dispatched from `meta.json`.
#[derive(Clone, Debug)]
pub enum AnyTokenizer {
    GoogleSentencePiece(Box<GoogleSentencePieceTokenizer>),
    Char(CharTokenizer),
}

impl AnyTokenizer {
    /// Loads either a `google_sentencepiece` or `char` tokenizer from `meta.json`.
    pub fn from_meta_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let content = fs::read_to_string(path_ref)
            .map_err(|e| format!("Failed to read meta file '{}': {e}", path_ref.display()))?;
        let header: DatasetMetaInfo = serde_json::from_str(&content)
            .map_err(|e| format!("Failed to parse meta header '{}': {e}", path_ref.display()))?;

        match header.tokenizer_type.as_str() {
            "google_sentencepiece" => {
                let meta: SentencePieceMetaJson = serde_json::from_str(&content)
                    .map_err(|e| format!("Failed to parse SentencePiece meta.json: {e}"))?;
                Ok(Self::GoogleSentencePiece(Box::new(
                    GoogleSentencePieceTokenizer::from_meta_json(meta)?,
                )))
            }
            "char" => {
                let meta: CharMetaJson = serde_json::from_str(&content)
                    .map_err(|e| format!("Failed to parse char meta.json: {e}"))?;
                Ok(Self::Char(CharTokenizer::from_meta_json(meta)?))
            }
            other => Err(format!("Unsupported tokenizer_type '{other}' in meta.json")),
        }
    }

    pub fn save_meta_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        match self {
            Self::GoogleSentencePiece(sp) => sp.save_meta_file(path),
            Self::Char(ch) => ch.save_meta_file(path),
        }
    }

    pub fn tokenizer_type(&self) -> &'static str {
        match self {
            Self::GoogleSentencePiece(_) => "google_sentencepiece",
            Self::Char(_) => "char",
        }
    }
}

impl Tokenizer for AnyTokenizer {
    fn vocab_size(&self) -> usize {
        match self {
            Self::GoogleSentencePiece(sp) => sp.vocab_size(),
            Self::Char(ch) => ch.vocab_size(),
        }
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        match self {
            Self::GoogleSentencePiece(sp) => sp.encode(text),
            Self::Char(ch) => ch.encode(text),
        }
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        match self {
            Self::GoogleSentencePiece(sp) => sp.decode(tokens),
            Self::Char(ch) => ch.decode(tokens),
        }
    }
}
