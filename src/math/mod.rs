//! Layer 1: Mathematical engine, compute backends, tensors, autograd, and PRNG.

pub mod autograd;
pub mod backend;
pub mod ops;
pub mod rng;
pub mod shape;
pub mod tensor;

pub use autograd::no_grad;
pub use backend::{Backend, CpuBackend, CpuDevice, DType, DefaultBackend, IGNORE_INDEX};
pub use rng::Rng;
pub use shape::Shape;
pub use tensor::{IntTensor, Tensor, TensorId};
