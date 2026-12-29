//! Layer 2: Backend-agnostic neural network layers, losses, initialization,
//! optimizer (`AdamW`), gradient clipping, and learning rate scheduling.

pub mod dropout;
pub mod embedding;
pub mod grad;
pub mod init;
pub mod layer_norm;
pub mod linear;
pub mod loss;
pub mod lr_scheduler;
pub mod module;
pub mod optimizer;

pub use dropout::Dropout;
pub use embedding::Embedding;
pub use grad::clip_grad_norm;
pub use layer_norm::LayerNorm;
pub use linear::Linear;
pub use loss::cross_entropy_loss;
pub use lr_scheduler::CosineLrScheduler;
pub use module::{
    export_state_dict, load_state_dict, unique_parameters, NamedParam, StateDict, TensorData,
    TrainMode,
};
pub use optimizer::{AdamW, AdamWConfig, OptimizerState};
