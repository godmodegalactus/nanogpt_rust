//! Pure-Rust Google SentencePiece BPE tokenizer (Gemma / PaLM-style) with math-aware tokenization.
//!
//! Features:
//! - SentencePiece whitespace metasymbol `▁` (U+2581) with lossless encoding/decoding.
//! - PaLM / Gemma **single-digit splitting (`split_digits = true`)**: every digit `0`–`9` is always
//!   emitted as its own token (never merged into multi-digit chunks), enabling consistent arithmetic.
//! - **Math-aware operator isolation (`math_aware = true`)**: ASCII and Unicode math operators and
//!   delimiters (`+`, `-`, `*`, `/`, `=`, `^`, `(`, `)`, `×`, `÷`, `≤`, `≥`, `√`, `π`, `∑`, `∫`, ...)
//!   are protected as standalone tokens and never glued onto digits or identifiers.
//! - **Byte fallback (`<0x00>`..`<0xFF>`)**: 100% lossless round-trip for any valid UTF-8 text.
//! - **Trainable** on any corpus via fast word-frequency BPE, AND capable of loading official
//!   Google SentencePiece binary `.model` (zero-dep Protobuf wire decoder) or HuggingFace Gemma
//!   `tokenizer.json` files.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::data::dataset::TokenDtype;
use crate::data::tokenizer::Tokenizer;

/// SentencePiece whitespace metasymbol (`▁`, U+2581).
pub const SPIECE_UNDERLINE: char = '\u{2581}';

/// ASCII and Unicode math operators/symbols protected when `math_aware == true`.
pub const MATH_SYMBOLS: &[char] = &[
    '+', '-', '*', '/', '=', '^', '%', '<', '>', '(', ')', '[', ']', '{', '}', '.', ',', ':', ';',
    '!', '|', '\\', '?', '~', '&', '×', '÷', '±', '≤', '≥', '≠', '≈', '√', 'π', '∑', '∫', '∞',
    '∂', '∇', 'Δ', 'α', 'β', 'γ', 'θ', 'λ', 'σ', '∈', '∉', '⊂', '∪', '∩', '→', '⇒', '⇔', '∀', '∃',
];

/// Returns `true` if `c` is a protected math operator, delimiter, or math Unicode symbol.
#[inline]
pub fn is_math_symbol(c: char) -> bool {
    MATH_SYMBOLS.contains(&c)
}

/// Piece classification matching Google's `sentencepiece_model.proto` `SentencePiece.Type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PieceType {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

impl PieceType {
    fn from_proto_i32(v: i32) -> Self {
        match v {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Normal,
        }
    }
}

/// A single vocabulary piece with its SentencePiece score and type.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SentencePiece {
    pub piece: String,
    pub score: f32,
    pub piece_type: PieceType,
}

/// Configuration for training / running [`GoogleSentencePieceTokenizer`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SentencePieceConfig {
    /// Target vocabulary size when training from scratch.
    pub vocab_size: usize,
    /// PaLM/Gemma math rule: always emit every ASCII digit `0`–`9` as a single token.
    pub split_digits: bool,
    /// Protect arithmetic & Unicode math operators/delimiters as standalone tokens.
    pub math_aware: bool,
    /// Reserve `<0x00>`..`<0xFF>` byte fallback tokens for 100% lossless UTF-8 coverage.
    pub byte_fallback: bool,
    /// Prepend a leading `▁` to non-empty inputs (Gemma uses `false`; T5/LLaMA use `true`).
    pub add_dummy_prefix: bool,
    /// Minimum adjacent pair frequency required to learn a BPE merge during training.
    pub min_pair_freq: usize,
}

impl Default for SentencePieceConfig {
    fn default() -> Self {
        Self {
            vocab_size: 1024,
            split_digits: true,
            math_aware: true,
            byte_fallback: true,
            add_dummy_prefix: false,
            min_pair_freq: 2,
        }
    }
}

/// Special token IDs (Gemma SentencePiece defaults: `<pad>=0, <eos>=1, <bos>=2, <unk>=3`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SpecialTokenIds {
    pub pad_id: u32,
    pub eos_id: u32,
    pub bos_id: u32,
    pub unk_id: u32,
}

impl Default for SpecialTokenIds {
    fn default() -> Self {
        Self {
            pad_id: 0,
            eos_id: 1,
            bos_id: 2,
            unk_id: 3,
        }
    }
}

/// Serializable `meta.json` representation for [`GoogleSentencePieceTokenizer`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SentencePieceMetaJson {
    pub tokenizer_type: String,
    pub vocab_size: usize,
    pub token_dtype: TokenDtype,
    pub config: SentencePieceConfig,
    pub special_ids: SpecialTokenIds,
    pub pieces: Vec<SentencePiece>,
    /// Ordered BPE merge pairs `(left_id, right_id)` -> merged piece.
    #[serde(default)]
    pub merges: Vec<(u32, u32)>,
}

/// Google Gemma / PaLM-style SentencePiece BPE tokenizer with math-aware tokenization.
#[derive(Clone, Debug)]
pub struct GoogleSentencePieceTokenizer {
    pub config: SentencePieceConfig,
    pub special_ids: SpecialTokenIds,
    pieces: Vec<SentencePiece>,
    piece_to_id: HashMap<String, u32>,
    /// Explicit merge table `(left_id, right_id) -> (rank, merged_id)` when available.
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    merges: Vec<(u32, u32)>,
    /// Lookup for `<0x00>`..`<0xFF>` byte-fallback token IDs.
    byte_token_ids: [Option<u32>; 256],
    /// Reverse lookup: token ID -> raw byte if it is a byte-fallback token.
    id_to_byte: HashMap<u32, u8>,
    /// Special/control token strings sorted longest-first for greedy matching during encode.
    special_pieces: Vec<(String, u32)>,
}

enum SpanPart {
    Mergeable(String),
    Atomic(String),
    RawBytes(Vec<u8>),
}

#[derive(Clone, Debug)]
struct BpeNode {
    id: u32,
    text: String,
    prev: Option<usize>,
    next: Option<usize>,
    alive: bool,
}

#[derive(Clone, Copy, Debug)]
struct MergeCandidate {
    priority: f64,
    left_idx: usize,
    right_idx: usize,
    left_id: u32,
    right_id: u32,
    merged_id: u32,
}

impl PartialEq for MergeCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.priority.to_bits() == other.priority.to_bits() && self.left_idx == other.left_idx
    }
}
impl Eq for MergeCandidate {}

impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MergeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap: higher priority first; tie-break by leftmost position (smaller left_idx first).
        self.priority
            .total_cmp(&other.priority)
            .then_with(|| other.left_idx.cmp(&self.left_idx))
    }
}

/// Parses a SentencePiece byte-fallback piece string like `"<0x0A>"` -> `Some(0x0A)`.
fn parse_byte_piece(s: &str) -> Option<u8> {
    if s.len() == 6 && s.starts_with("<0x") && s.ends_with('>') {
        u8::from_str_radix(&s[3..5], 16).ok()
    } else {
        None
    }
}

impl GoogleSentencePieceTokenizer {
    /// Constructs a tokenizer from pieces, optional explicit merges, special IDs, and config.
    pub fn from_parts(
        pieces: Vec<SentencePiece>,
        merges: Vec<(u32, u32)>,
        special_ids: SpecialTokenIds,
        config: SentencePieceConfig,
    ) -> Self {
        let mut piece_to_id = HashMap::with_capacity(pieces.len());
        let mut byte_token_ids = [None; 256];
        let mut id_to_byte = HashMap::new();
        let mut special_pieces = Vec::new();

        for (idx, sp) in pieces.iter().enumerate() {
            let id = idx as u32;
            piece_to_id.entry(sp.piece.clone()).or_insert(id);

            if sp.piece_type == PieceType::Byte || parse_byte_piece(&sp.piece).is_some() {
                if let Some(b) = parse_byte_piece(&sp.piece) {
                    byte_token_ids[b as usize] = Some(id);
                    id_to_byte.insert(id, b);
                }
            } else if matches!(
                sp.piece_type,
                PieceType::Control | PieceType::Unknown | PieceType::UserDefined
            ) && !sp.piece.is_empty()
            {
                special_pieces.push((sp.piece.clone(), id));
            }
        }
        // Longest special token first for greedy matching
        special_pieces.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, &(a, b)) in merges.iter().enumerate() {
            if let (Some(pa), Some(pb)) = (pieces.get(a as usize), pieces.get(b as usize)) {
                let merged = format!("{}{}", pa.piece, pb.piece);
                if let Some(&merged_id) = piece_to_id.get(&merged) {
                    merge_ranks.entry((a, b)).or_insert((rank, merged_id));
                }
            }
        }

        Self {
            config,
            special_ids,
            pieces,
            piece_to_id,
            merge_ranks,
            merges,
            byte_token_ids,
            id_to_byte,
            special_pieces,
        }
    }

    /// Trains a Google Gemma/PaLM-style math-aware SentencePiece BPE tokenizer on `text`.
    pub fn train(text: &str, mut config: SentencePieceConfig) -> Self {
        let special_ids = SpecialTokenIds::default();
        let mut pieces: Vec<SentencePiece> = Vec::with_capacity(config.vocab_size.max(320));
        let mut piece_to_id: HashMap<String, u32> = HashMap::new();

        fn push_piece(
            pieces: &mut Vec<SentencePiece>,
            piece_to_id: &mut HashMap<String, u32>,
            s: String,
            score: f32,
            piece_type: PieceType,
        ) -> u32 {
            if let Some(&existing) = piece_to_id.get(&s) {
                return existing;
            }
            let id = pieces.len() as u32;
            piece_to_id.insert(s.clone(), id);
            pieces.push(SentencePiece {
                piece: s,
                score,
                piece_type,
            });
            id
        }

        // 1. Gemma special tokens (IDs 0..=3)
        push_piece(&mut pieces, &mut piece_to_id, "<pad>".to_string(), 0.0, PieceType::Control);
        push_piece(&mut pieces, &mut piece_to_id, "<eos>".to_string(), 0.0, PieceType::Control);
        push_piece(&mut pieces, &mut piece_to_id, "<bos>".to_string(), 0.0, PieceType::Control);
        push_piece(&mut pieces, &mut piece_to_id, "<unk>".to_string(), 0.0, PieceType::Unknown);

        // 2. Byte fallback tokens <0x00>..<0xFF> (IDs 4..=259)
        let mut byte_ids = [0u32; 256];
        if config.byte_fallback {
            for (b, slot) in byte_ids.iter_mut().enumerate() {
                *slot = push_piece(
                    &mut pieces,
                    &mut piece_to_id,
                    format!("<0x{b:02X}>"),
                    0.0,
                    PieceType::Byte,
                );
            }
        }

        // 3. Single digits 0-9 (always present for PaLM/Gemma arithmetic tokenization)
        for d in '0'..='9' {
            push_piece(&mut pieces, &mut piece_to_id, d.to_string(), 0.0, PieceType::Normal);
        }

        // 4. SentencePiece whitespace metasymbol and control whitespace
        push_piece(
            &mut pieces,
            &mut piece_to_id,
            SPIECE_UNDERLINE.to_string(),
            0.0,
            PieceType::Normal,
        );
        push_piece(&mut pieces, &mut piece_to_id, "\n".to_string(), 0.0, PieceType::Normal);
        push_piece(&mut pieces, &mut piece_to_id, "\t".to_string(), 0.0, PieceType::Normal);

        // 5. Protected math operators & Unicode math symbols
        if config.math_aware {
            for &sym in MATH_SYMBOLS {
                push_piece(&mut pieces, &mut piece_to_id, sym.to_string(), 0.0, PieceType::Normal);
            }
        }

        // 6. Seed frequent single characters from training corpus (respecting vocab_size cap)
        let mut char_counts: HashMap<char, usize> = HashMap::new();
        for c in text.chars() {
            if c != ' ' && c != SPIECE_UNDERLINE {
                *char_counts.entry(c).or_insert(0) += 1;
            }
        }
        let mut sorted_chars: Vec<(char, usize)> = char_counts.into_iter().collect();
        sorted_chars.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Ensure vocab_size is at least the mandatory base vocabulary size
        let min_base = pieces.len();
        if config.vocab_size < min_base {
            config.vocab_size = min_base;
        }
        for (c, _) in sorted_chars {
            if pieces.len() >= config.vocab_size {
                break;
            }
            push_piece(&mut pieces, &mut piece_to_id, c.to_string(), 0.0, PieceType::Normal);
        }

        // 7. Pre-segment training text into word-frequency table (digits & math symbols are atomic!)
        let segments = segment_span(
            text,
            config.split_digits,
            config.math_aware,
            config.add_dummy_prefix,
        );
        let mut word_count_map: HashMap<Vec<u32>, usize> = HashMap::new();
        for seg in segments {
            if let SpanPart::Mergeable(w) = seg {
                let mut ids = Vec::with_capacity(w.len());
                for c in w.chars() {
                    let cs = c.to_string();
                    if let Some(&id) = piece_to_id.get(&cs) {
                        ids.push(id);
                    } else if config.byte_fallback {
                        let mut buf = [0u8; 4];
                        for &b in c.encode_utf8(&mut buf).as_bytes() {
                            ids.push(byte_ids[b as usize]);
                        }
                    } else {
                        ids.push(special_ids.unk_id);
                    }
                }
                if ids.len() >= 2 {
                    *word_count_map.entry(ids).or_insert(0) += 1;
                }
            }
        }

        let mut word_freqs: Vec<(Vec<u32>, usize)> = word_count_map.into_iter().collect();
        let mut merges: Vec<(u32, u32)> = Vec::new();
        let mut pair_counts: HashMap<(u32, u32), usize> = HashMap::new();

        // 8. Iterative BPE merge learning
        while pieces.len() < config.vocab_size {
            pair_counts.clear();
            for (word, freq) in &word_freqs {
                for pair in word.windows(2) {
                    *pair_counts.entry((pair[0], pair[1])).or_insert(0) += *freq;
                }
            }

            let mut best_pair: Option<((u32, u32), usize)> = None;
            for (&pair, &freq) in &pair_counts {
                if freq < config.min_pair_freq {
                    continue;
                }
                let better = match best_pair {
                    None => true,
                    Some((bp, bf)) => freq > bf || (freq == bf && pair < bp),
                };
                if better {
                    best_pair = Some((pair, freq));
                }
            }

            let Some(((a, b), _freq)) = best_pair else {
                break;
            };

            let merged_str = format!("{}{}", pieces[a as usize].piece, pieces[b as usize].piece);
            let merge_rank = merges.len();
            let new_id = push_piece(
                &mut pieces,
                &mut piece_to_id,
                merged_str,
                -(merge_rank as f32),
                PieceType::Normal,
            );
            merges.push((a, b));

            // Apply merge `(a, b) -> new_id` across all unique words
            for (word, _) in &mut word_freqs {
                if word.len() < 2 {
                    continue;
                }
                let mut i = 0;
                let mut write = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                        word[write] = new_id;
                        i += 2;
                    } else {
                        word[write] = word[i];
                        i += 1;
                    }
                    write += 1;
                }
                word.truncate(write);
            }
        }

        config.vocab_size = pieces.len();
        Self::from_parts(pieces, merges, special_ids, config)
    }

    /// Loads an official Google SentencePiece binary `.model` file (Protobuf `ModelProto`)
    /// or a HuggingFace Gemma `tokenizer.json` file, auto-detecting by extension.
    pub fn from_model_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_ref = path.as_ref();
        if path_ref.extension().and_then(|e| e.to_str()) == Some("json") {
            Self::from_hf_tokenizer_json(path_ref)
        } else {
            Self::from_sentencepiece_model_file(path_ref)
        }
    }

    /// Loads a binary Google SentencePiece `.model` file (`ModelProto` protobuf wire format).
    pub fn from_sentencepiece_model_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref).map_err(|e| {
            format!(
                "Failed to read SentencePiece model '{}': {e}",
                path_ref.display()
            )
        })?;
        Self::from_sentencepiece_model_bytes(&bytes)
    }

    /// Parses a binary Google SentencePiece `ModelProto` buffer directly in pure Rust.
    pub fn from_sentencepiece_model_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut pieces = Vec::new();
        let mut config = SentencePieceConfig {
            vocab_size: 0,
            split_digits: true,
            math_aware: true,
            byte_fallback: true,
            add_dummy_prefix: false,
            min_pair_freq: 2,
        };
        let mut special_ids = SpecialTokenIds::default();

        let mut pos = 0usize;
        while pos < bytes.len() {
            let (field_num, wire_type) = pb_read_tag(bytes, &mut pos)?;
            match (field_num, wire_type) {
                // ModelProto.pieces = 1 (embedded message)
                (1, 2) => {
                    let sub = pb_read_bytes(bytes, &mut pos)?;
                    pieces.push(parse_sentence_piece_proto(sub)?);
                }
                // ModelProto.trainer_spec = 2 (embedded message)
                (2, 2) => {
                    let sub = pb_read_bytes(bytes, &mut pos)?;
                    parse_trainer_spec_proto(sub, &mut config, &mut special_ids)?;
                }
                // ModelProto.normalizer_spec = 3 (embedded message)
                (3, 2) => {
                    let sub = pb_read_bytes(bytes, &mut pos)?;
                    parse_normalizer_spec_proto(sub, &mut config)?;
                }
                _ => pb_skip_field(bytes, &mut pos, wire_type)?,
            }
        }

        if pieces.is_empty() {
            return Err("SentencePiece .model contains zero pieces".into());
        }
        config.vocab_size = pieces.len();
        Ok(Self::from_parts(pieces, Vec::new(), special_ids, config))
    }

    /// Loads a HuggingFace Gemma / SentencePiece `tokenizer.json` file.
    pub fn from_hf_tokenizer_json(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let content = fs::read_to_string(path_ref)
            .map_err(|e| format!("Failed to read '{}': {e}", path_ref.display()))?;
        let root: serde_json::Value = serde_json::from_str(&content)
            .map_err(|e| format!("Failed to parse '{}': {e}", path_ref.display()))?;

        let model = root
            .get("model")
            .ok_or_else(|| "Missing 'model' field in tokenizer.json".to_string())?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "Missing 'model.vocab' object in tokenizer.json".to_string())?;

        let mut max_id = 0usize;
        for val in vocab_obj.values() {
            if let Some(id) = val.as_u64() {
                max_id = max_id.max(id as usize);
            }
        }

        let mut special_set: HashMap<u32, String> = HashMap::new();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                if let (Some(id), Some(content)) = (
                    item.get("id").and_then(|v| v.as_u64()),
                    item.get("content").and_then(|v| v.as_str()),
                ) {
                    max_id = max_id.max(id as usize);
                    if item
                        .get("special")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false)
                    {
                        special_set.insert(id as u32, content.to_string());
                    }
                }
            }
        }

        let vocab_len = max_id + 1;
        let mut pieces = vec![
            SentencePiece {
                piece: String::new(),
                score: 0.0,
                piece_type: PieceType::Unused,
            };
            vocab_len
        ];

        for (piece_str, val) in vocab_obj {
            let id = val
                .as_u64()
                .ok_or_else(|| format!("Non-integer token id for '{piece_str}'"))?
                as usize;
            let ptype = if parse_byte_piece(piece_str).is_some() {
                PieceType::Byte
            } else if piece_str == "<unk>" {
                PieceType::Unknown
            } else if special_set.contains_key(&(id as u32)) {
                PieceType::Control
            } else {
                PieceType::Normal
            };
            pieces[id] = SentencePiece {
                piece: piece_str.clone(),
                score: 0.0,
                piece_type: ptype,
            };
        }
        for (id, content) in &special_set {
            let idx = *id as usize;
            if pieces[idx].piece.is_empty() {
                pieces[idx] = SentencePiece {
                    piece: content.clone(),
                    score: 0.0,
                    piece_type: PieceType::Control,
                };
            }
        }

        let piece_lookup: HashMap<String, u32> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.piece.clone(), i as u32))
            .collect();

        let mut merges = Vec::new();
        if let Some(merge_arr) = model.get("merges").and_then(|v| v.as_array()) {
            for (rank, entry) in merge_arr.iter().enumerate() {
                let pair = if let Some(s) = entry.as_str() {
                    s.split_once(' ')
                } else if let Some(arr) = entry.as_array()
                    && arr.len() == 2
                {
                    match (arr[0].as_str(), arr[1].as_str()) {
                        (Some(a), Some(b)) => Some((a, b)),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((a_str, b_str)) = pair
                    && let (Some(&a_id), Some(&b_id)) =
                        (piece_lookup.get(a_str), piece_lookup.get(b_str))
                {
                    merges.push((a_id, b_id));
                    let merged_str = format!("{a_str}{b_str}");
                    if let Some(&mid) = piece_lookup.get(merged_str.as_str()) {
                        pieces[mid as usize].score = -(rank as f32);
                    }
                }
            }
        }

        let special_ids = SpecialTokenIds {
            pad_id: piece_lookup.get("<pad>").copied().unwrap_or(0),
            eos_id: piece_lookup.get("<eos>").copied().unwrap_or(1),
            bos_id: piece_lookup.get("<bos>").copied().unwrap_or(2),
            unk_id: piece_lookup.get("<unk>").copied().unwrap_or(3),
        };
        let byte_fallback = model
            .get("byte_fallback")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let config = SentencePieceConfig {
            vocab_size: pieces.len(),
            split_digits: true,
            math_aware: true,
            byte_fallback,
            add_dummy_prefix: false,
            min_pair_freq: 2,
        };

        Ok(Self::from_parts(pieces, merges, special_ids, config))
    }

    /// Exports to serializable `meta.json` structure.
    pub fn to_meta_json(&self) -> SentencePieceMetaJson {
        let token_dtype = TokenDtype::for_vocab_size(self.pieces.len());
        SentencePieceMetaJson {
            tokenizer_type: "google_sentencepiece".to_string(),
            vocab_size: self.pieces.len(),
            token_dtype,
            config: self.config.clone(),
            special_ids: self.special_ids,
            pieces: self.pieces.clone(),
            merges: self.merges.clone(),
        }
    }

    /// Reconstructs from a deserialized [`SentencePieceMetaJson`].
    pub fn from_meta_json(meta: SentencePieceMetaJson) -> Result<Self, String> {
        if meta.tokenizer_type != "google_sentencepiece" {
            return Err(format!(
                "Expected tokenizer_type 'google_sentencepiece', got '{}'",
                meta.tokenizer_type
            ));
        }
        Ok(Self::from_parts(
            meta.pieces,
            meta.merges,
            meta.special_ids,
            meta.config,
        ))
    }

    /// Saves this tokenizer to a `meta.json` file.
    pub fn save_meta_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let json = serde_json::to_string_pretty(&self.to_meta_json())
            .map_err(|e| format!("Failed to serialize SentencePiece meta.json: {e}"))?;
        fs::write(path.as_ref(), json)
            .map_err(|e| format!("Failed to write '{}': {e}", path.as_ref().display()))
    }

    /// Returns the raw piece string for a token ID (useful for inspecting math tokenization).
    pub fn id_to_piece(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(|p| p.piece.as_str())
    }

    /// Returns the token ID for an exact piece string.
    pub fn piece_to_id(&self, piece: &str) -> Option<u32> {
        self.piece_to_id.get(piece).copied()
    }

    /// Encodes text into piece strings (handy for debugging/verifying digit & math splitting).
    pub fn tokenize_to_pieces(&self, text: &str) -> Result<Vec<String>, String> {
        let ids = self.encode(text)?;
        Ok(ids
            .into_iter()
            .map(|id| self.id_to_piece(id).unwrap_or("<unk>").to_string())
            .collect())
    }

    /// Encodes text with optional `<bos>` prefix and `<eos>` suffix.
    pub fn encode_with_special(
        &self,
        text: &str,
        add_bos: bool,
        add_eos: bool,
    ) -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.special_ids.bos_id);
        }
        out.extend(self.encode(text)?);
        if add_eos {
            out.push(self.special_ids.eos_id);
        }
        Ok(out)
    }

    fn emit_bytes(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if self.config.byte_fallback {
            for &b in bytes {
                if let Some(id) = self.byte_token_ids[b as usize] {
                    out.push(id);
                } else {
                    out.push(self.special_ids.unk_id);
                }
            }
        } else {
            out.push(self.special_ids.unk_id);
        }
    }

    fn encode_atomic(&self, s: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.piece_to_id.get(s) {
            out.push(id);
        } else {
            self.emit_bytes(s.as_bytes(), out);
        }
    }

    fn lookup_merge(&self, left: &BpeNode, right: &BpeNode) -> Option<(f64, u32)> {
        if !self.merge_ranks.is_empty() {
            return self
                .merge_ranks
                .get(&(left.id, right.id))
                .map(|&(rank, mid)| (-(rank as f64), mid));
        }
        let merged = format!("{}{}", left.text, right.text);
        let &mid = self.piece_to_id.get(&merged)?;
        let sp = &self.pieces[mid as usize];
        if sp.piece_type == PieceType::Normal {
            Some((sp.score as f64, mid))
        } else {
            None
        }
    }

    fn encode_mergeable(&self, segment: &str, out: &mut Vec<u32>) {
        let mut nodes: Vec<BpeNode> = Vec::with_capacity(segment.len());
        for c in segment.chars() {
            let cs = c.to_string();
            if let Some(&id) = self.piece_to_id.get(&cs) {
                nodes.push(BpeNode {
                    id,
                    text: cs,
                    prev: None,
                    next: None,
                    alive: true,
                });
            } else if self.config.byte_fallback {
                let mut buf = [0u8; 4];
                for &b in c.encode_utf8(&mut buf).as_bytes() {
                    if let Some(bid) = self.byte_token_ids[b as usize] {
                        nodes.push(BpeNode {
                            id: bid,
                            text: self.pieces[bid as usize].piece.clone(),
                            prev: None,
                            next: None,
                            alive: true,
                        });
                    } else {
                        nodes.push(BpeNode {
                            id: self.special_ids.unk_id,
                            text: "<unk>".to_string(),
                            prev: None,
                            next: None,
                            alive: true,
                        });
                    }
                }
            } else {
                nodes.push(BpeNode {
                    id: self.special_ids.unk_id,
                    text: "<unk>".to_string(),
                    prev: None,
                    next: None,
                    alive: true,
                });
            }
        }

        if nodes.len() <= 1 {
            for n in nodes {
                out.push(n.id);
            }
            return;
        }

        for i in 0..nodes.len() {
            nodes[i].prev = if i > 0 { Some(i - 1) } else { None };
            nodes[i].next = if i + 1 < nodes.len() {
                Some(i + 1)
            } else {
                None
            };
        }

        let mut heap = BinaryHeap::<MergeCandidate>::new();
        for i in 0..nodes.len() - 1 {
            if let Some((priority, merged_id)) = self.lookup_merge(&nodes[i], &nodes[i + 1]) {
                heap.push(MergeCandidate {
                    priority,
                    left_idx: i,
                    right_idx: i + 1,
                    left_id: nodes[i].id,
                    right_id: nodes[i + 1].id,
                    merged_id,
                });
            }
        }

        while let Some(cand) = heap.pop() {
            let l = cand.left_idx;
            let r = cand.right_idx;
            if !nodes[l].alive
                || !nodes[r].alive
                || nodes[l].next != Some(r)
                || nodes[l].id != cand.left_id
                || nodes[r].id != cand.right_id
            {
                continue;
            }

            let right_next = nodes[r].next;
            let merged_text = self.pieces[cand.merged_id as usize].piece.clone();
            nodes[l].id = cand.merged_id;
            nodes[l].text = merged_text;
            nodes[l].next = right_next;
            nodes[r].alive = false;

            if let Some(rn) = right_next {
                nodes[rn].prev = Some(l);
            }

            if let Some(lp) = nodes[l].prev
                && let Some((priority, merged_id)) = self.lookup_merge(&nodes[lp], &nodes[l])
            {
                heap.push(MergeCandidate {
                    priority,
                    left_idx: lp,
                    right_idx: l,
                    left_id: nodes[lp].id,
                    right_id: nodes[l].id,
                    merged_id,
                });
            }
            if let Some(rn) = nodes[l].next
                && let Some((priority, merged_id)) = self.lookup_merge(&nodes[l], &nodes[rn])
            {
                heap.push(MergeCandidate {
                    priority,
                    left_idx: l,
                    right_idx: rn,
                    left_id: nodes[l].id,
                    right_id: nodes[rn].id,
                    merged_id,
                });
            }
        }

        let mut cur = Some(0usize);
        while let Some(idx) = cur {
            if nodes[idx].alive {
                out.push(nodes[idx].id);
            }
            cur = nodes[idx].next;
        }
    }

    fn encode_plain_span(&self, span: &str, out: &mut Vec<u32>) {
        if span.is_empty() {
            return;
        }
        let parts = segment_span(
            span,
            self.config.split_digits,
            self.config.math_aware,
            self.config.add_dummy_prefix,
        );
        for part in parts {
            match part {
                SpanPart::Mergeable(s) => self.encode_mergeable(&s, out),
                SpanPart::Atomic(s) => self.encode_atomic(&s, out),
                SpanPart::RawBytes(bytes) => self.emit_bytes(&bytes, out),
            }
        }
    }
}

impl Tokenizer for GoogleSentencePieceTokenizer {
    fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut out = Vec::with_capacity(text.len());
        let mut pos = 0usize;
        let mut plain_start = 0usize;

        while pos < text.len() {
            let rem = &text[pos..];
            let mut matched_special: Option<(usize, u32)> = None;
            for (sp_str, sp_id) in &self.special_pieces {
                if rem.starts_with(sp_str.as_str()) {
                    matched_special = Some((sp_str.len(), *sp_id));
                    break;
                }
            }

            if let Some((sp_len, sp_id)) = matched_special {
                if plain_start < pos {
                    self.encode_plain_span(&text[plain_start..pos], &mut out);
                }
                out.push(sp_id);
                pos += sp_len;
                plain_start = pos;
            } else {
                let ch_len = rem.chars().next().map_or(1, char::len_utf8);
                pos += ch_len;
            }
        }

        if plain_start < text.len() {
            self.encode_plain_span(&text[plain_start..], &mut out);
        }

        Ok(out)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        let mut out_bytes = Vec::with_capacity(tokens.len() * 2);
        let mut first_emitted = false;

        for &tok in tokens {
            let idx = tok as usize;
            let sp = self.pieces.get(idx).ok_or_else(|| {
                format!(
                    "Token ID {} out of bounds for GoogleSentencePieceTokenizer vocab_size {}",
                    tok,
                    self.pieces.len()
                )
            })?;

            if let Some(&b) = self.id_to_byte.get(&tok) {
                out_bytes.push(b);
                first_emitted = true;
                continue;
            }

            match sp.piece_type {
                PieceType::Control | PieceType::Unused => continue,
                PieceType::Unknown => {
                    out_bytes.extend_from_slice(sp.piece.as_bytes());
                    first_emitted = true;
                }
                PieceType::Normal | PieceType::UserDefined | PieceType::Byte => {
                    let mut piece_str = sp.piece.as_str();
                    if self.config.add_dummy_prefix
                        && !first_emitted
                        && let Some(stripped) = piece_str.strip_prefix(SPIECE_UNDERLINE)
                    {
                        piece_str = stripped;
                    }
                    for c in piece_str.chars() {
                        if c == SPIECE_UNDERLINE {
                            out_bytes.push(b' ');
                        } else {
                            let mut buf = [0u8; 4];
                            out_bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                    first_emitted = true;
                }
            }
        }

        Ok(String::from_utf8_lossy(&out_bytes).into_owned())
    }
}

/// Pre-segments text into word-level mergeable spans and atomic tokens (digits, math ops, newlines).
fn segment_span(
    text: &str,
    split_digits: bool,
    math_aware: bool,
    add_dummy_prefix: bool,
) -> Vec<SpanPart> {
    let mut parts = Vec::new();
    let mut cur_word = String::new();

    let is_atomic_char = |c: char| -> bool {
        c == ' '
            || c == SPIECE_UNDERLINE
            || c == '\n'
            || c == '\r'
            || c == '\t'
            || (split_digits && c.is_ascii_digit())
            || (math_aware && is_math_symbol(c))
    };

    let mut chars = text.chars().peekable();
    if add_dummy_prefix
        && let Some(&first) = chars.peek()
        && !is_atomic_char(first)
    {
        cur_word.push(SPIECE_UNDERLINE);
    }

    while let Some(c) = chars.next() {
        if c == SPIECE_UNDERLINE {
            if !cur_word.is_empty() {
                parts.push(SpanPart::Mergeable(std::mem::take(&mut cur_word)));
            }
            let mut buf = [0u8; 4];
            parts.push(SpanPart::RawBytes(
                c.encode_utf8(&mut buf).as_bytes().to_vec(),
            ));
        } else if c == ' ' {
            if !cur_word.is_empty() {
                parts.push(SpanPart::Mergeable(std::mem::take(&mut cur_word)));
            }
            if let Some(&next) = chars.peek()
                && !is_atomic_char(next)
            {
                cur_word.push(SPIECE_UNDERLINE);
            } else {
                parts.push(SpanPart::Atomic(SPIECE_UNDERLINE.to_string()));
            }
        } else if is_atomic_char(c) {
            if !cur_word.is_empty() {
                parts.push(SpanPart::Mergeable(std::mem::take(&mut cur_word)));
            }
            parts.push(SpanPart::Atomic(c.to_string()));
        } else {
            cur_word.push(c);
        }
    }

    if !cur_word.is_empty() {
        parts.push(SpanPart::Mergeable(cur_word));
    }

    parts
}

// ============================================================================
// Minimal zero-dependency Protobuf wire reader for Google SentencePiece .model
// ============================================================================

fn pb_read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err("Unexpected EOF while reading protobuf varint".into());
        }
        let b = buf[*pos];
        *pos += 1;
        result |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 64 {
            return Err("Protobuf varint overflow".into());
        }
    }
}

fn pb_read_tag(buf: &[u8], pos: &mut usize) -> Result<(u32, u8), String> {
    let tag = pb_read_varint(buf, pos)?;
    Ok(((tag >> 3) as u32, (tag & 0x07) as u8))
}

fn pb_read_bytes<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a [u8], String> {
    let len = pb_read_varint(buf, pos)? as usize;
    if *pos + len > buf.len() {
        return Err("Unexpected EOF while reading protobuf length-delimited field".into());
    }
    let slice = &buf[*pos..*pos + len];
    *pos += len;
    Ok(slice)
}

fn pb_read_f32(buf: &[u8], pos: &mut usize) -> Result<f32, String> {
    if *pos + 4 > buf.len() {
        return Err("Unexpected EOF while reading protobuf fixed32".into());
    }
    let arr = [buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]];
    *pos += 4;
    Ok(f32::from_le_bytes(arr))
}

fn pb_skip_field(buf: &[u8], pos: &mut usize, wire_type: u8) -> Result<(), String> {
    match wire_type {
        0 => {
            let _ = pb_read_varint(buf, pos)?;
            Ok(())
        }
        1 => {
            if *pos + 8 > buf.len() {
                return Err("Unexpected EOF skipping fixed64".into());
            }
            *pos += 8;
            Ok(())
        }
        2 => {
            let _ = pb_read_bytes(buf, pos)?;
            Ok(())
        }
        5 => {
            if *pos + 4 > buf.len() {
                return Err("Unexpected EOF skipping fixed32".into());
            }
            *pos += 4;
            Ok(())
        }
        other => Err(format!("Unsupported protobuf wire type {other}")),
    }
}

fn parse_sentence_piece_proto(buf: &[u8]) -> Result<SentencePiece, String> {
    let mut piece = String::new();
    let mut score = 0.0f32;
    let mut piece_type = PieceType::Normal;
    let mut pos = 0usize;

    while pos < buf.len() {
        let (field_num, wire_type) = pb_read_tag(buf, &mut pos)?;
        match (field_num, wire_type) {
            (1, 2) => {
                let b = pb_read_bytes(buf, &mut pos)?;
                piece = String::from_utf8_lossy(b).into_owned();
            }
            (2, 5) => {
                score = pb_read_f32(buf, &mut pos)?;
            }
            (3, 0) => {
                piece_type = PieceType::from_proto_i32(pb_read_varint(buf, &mut pos)? as i32);
            }
            _ => pb_skip_field(buf, &mut pos, wire_type)?,
        }
    }

    Ok(SentencePiece {
        piece,
        score,
        piece_type,
    })
}

fn parse_trainer_spec_proto(
    buf: &[u8],
    config: &mut SentencePieceConfig,
    special_ids: &mut SpecialTokenIds,
) -> Result<(), String> {
    let mut pos = 0usize;
    while pos < buf.len() {
        let (field_num, wire_type) = pb_read_tag(buf, &mut pos)?;
        match (field_num, wire_type) {
            (25, 0) => config.split_digits = pb_read_varint(buf, &mut pos)? != 0,
            (35, 0) => config.byte_fallback = pb_read_varint(buf, &mut pos)? != 0,
            (40, 0) => {
                let v = pb_read_varint(buf, &mut pos)? as i32;
                if v >= 0 {
                    special_ids.unk_id = v as u32;
                }
            }
            (41, 0) => {
                let v = pb_read_varint(buf, &mut pos)? as i32;
                if v >= 0 {
                    special_ids.bos_id = v as u32;
                }
            }
            (42, 0) => {
                let v = pb_read_varint(buf, &mut pos)? as i32;
                if v >= 0 {
                    special_ids.eos_id = v as u32;
                }
            }
            (43, 0) => {
                let v = pb_read_varint(buf, &mut pos)? as i32;
                if v >= 0 {
                    special_ids.pad_id = v as u32;
                }
            }
            _ => pb_skip_field(buf, &mut pos, wire_type)?,
        }
    }
    Ok(())
}

fn parse_normalizer_spec_proto(
    buf: &[u8],
    config: &mut SentencePieceConfig,
) -> Result<(), String> {
    let mut pos = 0usize;
    while pos < buf.len() {
        let (field_num, wire_type) = pb_read_tag(buf, &mut pos)?;
        match (field_num, wire_type) {
            (3, 0) => config.add_dummy_prefix = pb_read_varint(buf, &mut pos)? != 0,
            _ => pb_skip_field(buf, &mut pos, wire_type)?,
        }
    }
    Ok(())
}
