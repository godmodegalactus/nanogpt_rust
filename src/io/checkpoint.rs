//! Self-contained, versioned, atomic binary checkpoint serialization (`ckpt.ngpt`).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::io::config::TrainConfig;
use crate::neural_network::{OptimizerState, StateDict, TensorData};
use crate::transformer::GPTConfig;

const MAGIC: &[u8; 8] = b"NGPTCKPT";
const VERSION: u32 = 1;
const ALIGN: u64 = 64;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub offset: u64,
    pub nbytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointHeader {
    pub model_args: GPTConfig,
    pub train_config: TrainConfig,
    pub iter_num: usize,
    pub best_val_loss: f32,
    pub optimizer_step: u64,
    pub tensors: Vec<TensorEntry>,
}

/// Complete deserialized checkpoint payload.
pub struct LoadedCheckpoint {
    pub header: CheckpointHeader,
    pub model_state: StateDict,
    pub optimizer_state: OptimizerState,
}

/// Atomically writes a checkpoint (`ckpt.ngpt.tmp` -> rename) containing model weights,
/// AdamW `(m, v)` moments, config, `iter_num`, and `best_val_loss`.
#[allow(clippy::too_many_arguments)]
pub fn save_checkpoint(
    path: impl AsRef<Path>,
    model_args: &GPTConfig,
    train_config: &TrainConfig,
    iter_num: usize,
    best_val_loss: f32,
    model_state: &StateDict,
    optimizer_state: &OptimizerState,
) -> Result<(), String> {
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create checkpoint dir '{}': {e}", parent.display()))?;
    }

    let mut entries = Vec::new();
    let mut payloads: Vec<&[f32]> = Vec::new();
    let mut cursor = 0u64;

    for (name, td) in model_state {
        let nbytes = (td.data.len() * 4) as u64;
        entries.push(TensorEntry {
            name: format!("model:{name}"),
            shape: td.shape.clone(),
            dtype: "f32".to_string(),
            offset: cursor,
            nbytes,
        });
        payloads.push(&td.data);
        cursor += nbytes;
    }

    for (name, (m_td, v_td)) in &optimizer_state.moments {
        let m_bytes = (m_td.data.len() * 4) as u64;
        entries.push(TensorEntry {
            name: format!("optim_m:{name}"),
            shape: m_td.shape.clone(),
            dtype: "f32".to_string(),
            offset: cursor,
            nbytes: m_bytes,
        });
        payloads.push(&m_td.data);
        cursor += m_bytes;

        let v_bytes = (v_td.data.len() * 4) as u64;
        entries.push(TensorEntry {
            name: format!("optim_v:{name}"),
            shape: v_td.shape.clone(),
            dtype: "f32".to_string(),
            offset: cursor,
            nbytes: v_bytes,
        });
        payloads.push(&v_td.data);
        cursor += v_bytes;
    }

    let header = CheckpointHeader {
        model_args: model_args.clone(),
        train_config: train_config.clone(),
        iter_num,
        best_val_loss,
        optimizer_step: optimizer_state.step,
        tensors: entries,
    };

    let header_bytes = serde_json::to_vec(&header)
        .map_err(|e| format!("Failed to serialize checkpoint header: {e}"))?;
    let prefix_len = 8u64 + 4 + 8 + header_bytes.len() as u64;
    let pad_len = ((ALIGN - (prefix_len % ALIGN)) % ALIGN) as usize;

    let tmp_path = path.with_extension("ngpt.tmp");
    {
        let file = File::create(&tmp_path)
            .map_err(|e| format!("Failed to create temp checkpoint '{}': {e}", tmp_path.display()))?;
        let mut w = BufWriter::new(file);
        w.write_all(MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&header_bytes).map_err(|e| e.to_string())?;
        if pad_len > 0 {
            w.write_all(&vec![0u8; pad_len]).map_err(|e| e.to_string())?;
        }
        for slice in payloads {
            for &val in slice {
                w.write_all(&val.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    fs::rename(&tmp_path, path)
        .map_err(|e| format!("Failed to rename checkpoint to '{}': {e}", path.display()))?;
    Ok(())
}

/// Loads a checkpoint saved by [`save_checkpoint`].
pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<LoadedCheckpoint, String> {
    let path = path.as_ref();
    let file = File::open(path)
        .map_err(|e| format!("Failed to open checkpoint '{}': {e}", path.display()))?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| format!("Failed to read checkpoint magic: {e}"))?;
    if &magic != MAGIC {
        return Err(format!("Invalid checkpoint magic in '{}'", path.display()));
    }

    let mut ver_bytes = [0u8; 4];
    r.read_exact(&mut ver_bytes)
        .map_err(|e| format!("Failed to read checkpoint version: {e}"))?;
    let version = u32::from_le_bytes(ver_bytes);
    if version != VERSION {
        return Err(format!("Unsupported checkpoint version {version} (expected {VERSION})"));
    }

    let mut len_bytes = [0u8; 8];
    r.read_exact(&mut len_bytes)
        .map_err(|e| format!("Failed to read header length: {e}"))?;
    let header_len = u64::from_le_bytes(len_bytes) as usize;

    let mut header_buf = vec![0u8; header_len];
    r.read_exact(&mut header_buf)
        .map_err(|e| format!("Failed to read checkpoint header: {e}"))?;
    let header: CheckpointHeader = serde_json::from_slice(&header_buf)
        .map_err(|e| format!("Failed to parse checkpoint header JSON: {e}"))?;

    let prefix_len = 8u64 + 4 + 8 + header_len as u64;
    let data_base = prefix_len + ((ALIGN - (prefix_len % ALIGN)) % ALIGN);

    let mut model_state = StateDict::new();
    let mut optim_m: BTreeMap<String, TensorData> = BTreeMap::new();
    let mut optim_v: BTreeMap<String, TensorData> = BTreeMap::new();

    for entry in &header.tensors {
        if entry.dtype != "f32" {
            return Err(format!("Unsupported tensor dtype '{}'", entry.dtype));
        }
        let numel: usize = entry.shape.iter().copied().product();
        if entry.nbytes != (numel * 4) as u64 {
            return Err(format!(
                "Byte size mismatch for '{}': nbytes={} vs shape={:?}",
                entry.name, entry.nbytes, entry.shape
            ));
        }
        r.seek(SeekFrom::Start(data_base + entry.offset))
            .map_err(|e| format!("Seek error reading '{}': {e}", entry.name))?;
        let mut raw = vec![0u8; entry.nbytes as usize];
        r.read_exact(&mut raw)
            .map_err(|e| format!("Read error for '{}': {e}", entry.name))?;
        let mut floats = Vec::with_capacity(numel);
        let (chunks, _) = raw.as_chunks::<4>();
        for &chunk in chunks {
            floats.push(f32::from_le_bytes(chunk));
        }
        let td = TensorData::new(entry.shape.clone(), floats);

        if let Some(name) = entry.name.strip_prefix("model:") {
            model_state.insert(name.to_string(), td);
        } else if let Some(name) = entry.name.strip_prefix("optim_m:") {
            optim_m.insert(name.to_string(), td);
        } else if let Some(name) = entry.name.strip_prefix("optim_v:") {
            optim_v.insert(name.to_string(), td);
        }
    }

    let mut moments = BTreeMap::new();
    for (name, m_td) in optim_m {
        if let Some(v_td) = optim_v.remove(&name) {
            moments.insert(name, (m_td, v_td));
        }
    }

    let optimizer_state = OptimizerState {
        step: header.optimizer_step,
        moments,
    };

    Ok(LoadedCheckpoint {
        header,
        model_state,
        optimizer_state,
    })
}
