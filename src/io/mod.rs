//! Configuration parsing (TOML + `--key=value` CLI overrides) and native checkpoint I/O.

pub mod checkpoint;
pub mod config;

pub use checkpoint::{load_checkpoint, save_checkpoint, CheckpointHeader, LoadedCheckpoint};
pub use config::{BenchConfig, SampleConfig, TrainConfig};
