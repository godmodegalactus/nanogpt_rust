//! Dataset memory-mapping, batch sampling, tokenization, and dataset preparation.

pub mod dataset;
pub mod prepare;
pub mod sentencepiece;
pub mod tokenizer;

pub use dataset::{TokenDataset, TokenDtype};
pub use prepare::{prepare_char_dataset, prepare_dataset, PrepareStats, PrepareTokenizer};
pub use sentencepiece::{
    is_math_symbol, GoogleSentencePieceTokenizer, PieceType, SentencePiece, SentencePieceConfig,
    SpecialTokenIds, MATH_SYMBOLS, SPIECE_UNDERLINE,
};
pub use tokenizer::{read_dataset_meta, AnyTokenizer, CharTokenizer, DatasetMetaInfo, Tokenizer};
