//! Zero-copy memory-mapped `u16` / `u32` token dataset.
//!
//! Uses little-endian `u16` by default (100% wire-compatible with Python `nanoGPT`),
//! and supports `u32` for large pretrained vocabularies (e.g., 256k Google Gemma SentencePiece).

use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::math::{Backend, IntTensor, Rng};

/// On-disk integer element width for `train.bin` / `val.bin`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TokenDtype {
    #[default]
    U16,
    U32,
}

impl TokenDtype {
    pub fn for_vocab_size(vocab_size: usize) -> Self {
        if vocab_size <= (u16::MAX as usize) + 1 {
            Self::U16
        } else {
            Self::U32
        }
    }

    pub fn byte_width(self) -> usize {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }
}

/// Read-only memory-mapped stream of little-endian `u16` or `u32` token IDs (`train.bin` / `val.bin`).
pub struct TokenDataset {
    mmap: Mmap,
    len: usize,
    dtype: TokenDtype,
}

impl TokenDataset {
    /// Opens a flat headerless `u16` little-endian token file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        Self::open_with_dtype(path, TokenDtype::U16)
    }

    /// Opens a flat headerless token file using the specified [`TokenDtype`].
    pub fn open_with_dtype(path: impl AsRef<Path>, dtype: TokenDtype) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .map_err(|e| format!("Failed to open dataset '{}': {e}", path_ref.display()))?;
        let byte_len = file
            .metadata()
            .map_err(|e| format!("Failed to read metadata for '{}': {e}", path_ref.display()))?
            .len() as usize;
        let width = dtype.byte_width();
        if !byte_len.is_multiple_of(width) {
            return Err(format!(
                "Dataset '{}' has byte length {} not divisible by {} ({:?})",
                path_ref.display(),
                byte_len,
                width,
                dtype
            ));
        }
        // SAFETY: The file is opened read-only and never mutated while mapped during training.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("Failed to mmap '{}': {e}", path_ref.display()))?;
        Ok(Self {
            mmap,
            len: byte_len / width,
            dtype,
        })
    }

    /// Number of tokens in this split.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn dtype(&self) -> TokenDtype {
        self.dtype
    }

    #[inline]
    fn get_token(&self, index: usize) -> u32 {
        match self.dtype {
            TokenDtype::U16 => {
                let off = index * 2;
                u16::from_le_bytes([self.mmap[off], self.mmap[off + 1]]) as u32
            }
            TokenDtype::U32 => {
                let off = index * 4;
                u32::from_le_bytes([
                    self.mmap[off],
                    self.mmap[off + 1],
                    self.mmap[off + 2],
                    self.mmap[off + 3],
                ])
            }
        }
    }

    /// Samples `batch_size` random `(X, Y)` token windows of length `block_size`,
    /// where `Y` is shifted right by 1 token relative to `X`.
    pub fn get_batch(
        &self,
        batch_size: usize,
        block_size: usize,
        rng: &mut Rng,
    ) -> (Vec<u32>, Vec<u32>) {
        assert!(
            self.len > block_size,
            "Dataset length ({}) must be strictly greater than block_size ({})",
            self.len,
            block_size
        );
        let max_start = self.len - block_size;
        let mut x = Vec::with_capacity(batch_size * block_size);
        let mut y = Vec::with_capacity(batch_size * block_size);
        for _ in 0..batch_size {
            let start = rng.gen_range_usize(max_start);
            for t in 0..block_size {
                x.push(self.get_token(start + t));
                y.push(self.get_token(start + t + 1));
            }
        }
        (x, y)
    }

    /// Samples a random batch and uploads `(X, Y)` directly to `device` as `[B, T]` `IntTensor<B>`.
    pub fn get_batch_tensors<B: Backend>(
        &self,
        device: &B::Device,
        batch_size: usize,
        block_size: usize,
        rng: &mut Rng,
    ) -> (IntTensor<B>, IntTensor<B>) {
        let (x_vec, y_vec) = self.get_batch(batch_size, block_size, rng);
        let x = IntTensor::<B>::from_slice(device, &x_vec, [batch_size, block_size]);
        let y = IntTensor::<B>::from_slice(device, &y_vec, [batch_size, block_size]);
        (x, y)
    }
}
