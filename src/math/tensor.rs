//! User-facing `Tensor<B>` and `IntTensor<B>` handles backed by `Arc<TensorNode<B>>`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::math::autograd::{self, is_grad_enabled, GradFn};
use crate::math::backend::Backend;
use crate::math::ops;
use crate::math::shape::Shape;

/// Globally unique monotonic identifier for a tensor node.
///
/// Shared across `Clone`s of the same `Tensor<B>` — which naturally supports
/// residual skip-connections and weight tying (`wte.weight` == `lm_head.weight`).
pub type TensorId = u64;

static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> TensorId {
    NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed)
}

pub(crate) struct TensorNode<B: Backend> {
    pub(crate) id: TensorId,
    pub(crate) device: B::Device,
    pub(crate) shape: Shape,
    pub(crate) data: RwLock<B::FloatBuffer>,
    pub(crate) grad: RwLock<Option<B::FloatBuffer>>,
    pub(crate) requires_grad: bool,
    pub(crate) is_leaf: bool,
    pub(crate) grad_fn: Option<GradFn<B>>,
}

/// Differentiable floating-point tensor handle.
///
/// Cloning a `Tensor<B>` is cheap (`Arc::clone`) and preserves the same [`TensorId`].
pub struct Tensor<B: Backend> {
    pub(crate) inner: Arc<TensorNode<B>>,
}

impl<B: Backend> Clone for Tensor<B> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<B: Backend> std::fmt::Debug for Tensor<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("id", &self.inner.id)
            .field("shape", &self.inner.shape)
            .field("requires_grad", &self.inner.requires_grad)
            .field("is_leaf", &self.inner.is_leaf)
            .finish()
    }
}

impl<B: Backend> Tensor<B> {
    /// Creates a new leaf tensor from a backend buffer.
    pub fn from_buffer(
        device: B::Device,
        shape: impl Into<Shape>,
        data: B::FloatBuffer,
        requires_grad: bool,
    ) -> Self {
        let shape = shape.into();
        assert_eq!(
            B::len(&data),
            shape.numel(),
            "Buffer length {} does not match shape {:?} ({} elements)",
            B::len(&data),
            shape.dims(),
            shape.numel()
        );
        Self {
            inner: Arc::new(TensorNode {
                id: next_id(),
                device,
                shape,
                data: RwLock::new(data),
                grad: RwLock::new(None),
                requires_grad,
                is_leaf: true,
                grad_fn: None,
            }),
        }
    }

    /// Creates a non-leaf tensor produced by a differentiable operation.
    pub(crate) fn from_op(
        device: B::Device,
        shape: Shape,
        data: B::FloatBuffer,
        any_input_requires_grad: bool,
        grad_fn: Option<GradFn<B>>,
    ) -> Self {
        let track = any_input_requires_grad && is_grad_enabled() && grad_fn.is_some();
        Self {
            inner: Arc::new(TensorNode {
                id: next_id(),
                device,
                shape,
                data: RwLock::new(data),
                grad: RwLock::new(None),
                requires_grad: track,
                is_leaf: !track,
                grad_fn: if track { grad_fn } else { None },
            }),
        }
    }

    /// Creates a leaf tensor from a host `f32` slice.
    pub fn from_slice(
        device: &B::Device,
        data: &[f32],
        shape: impl Into<Shape>,
        requires_grad: bool,
    ) -> Self {
        let buf = B::from_slice(device, data);
        Self::from_buffer(device.clone(), shape, buf, requires_grad)
    }

    /// Creates a leaf tensor filled with zeros.
    pub fn zeros(device: &B::Device, shape: impl Into<Shape>, requires_grad: bool) -> Self {
        let shape = shape.into();
        let buf = B::zeros(device, shape.numel());
        Self::from_buffer(device.clone(), shape, buf, requires_grad)
    }

    /// Creates a leaf tensor filled with ones.
    pub fn ones(device: &B::Device, shape: impl Into<Shape>, requires_grad: bool) -> Self {
        let shape = shape.into();
        let buf = B::ones(device, shape.numel());
        Self::from_buffer(device.clone(), shape, buf, requires_grad)
    }

    /// Creates a leaf tensor filled with a constant value.
    pub fn full(
        device: &B::Device,
        shape: impl Into<Shape>,
        val: f32,
        requires_grad: bool,
    ) -> Self {
        let shape = shape.into();
        let buf = B::full(device, shape.numel(), val);
        Self::from_buffer(device.clone(), shape, buf, requires_grad)
    }

    /// Creates a leaf tensor initialized from $\mathcal{N}(\text{mean}, \text{std}^2)$.
    pub fn randn(
        device: &B::Device,
        shape: impl Into<Shape>,
        mean: f32,
        std: f32,
        seed: u64,
        requires_grad: bool,
    ) -> Self {
        let shape = shape.into();
        let buf = B::randn(device, shape.numel(), mean, std, seed);
        Self::from_buffer(device.clone(), shape, buf, requires_grad)
    }

    pub fn id(&self) -> TensorId {
        self.inner.id
    }

    pub fn device(&self) -> &B::Device {
        &self.inner.device
    }

    pub fn shape(&self) -> &Shape {
        &self.inner.shape
    }

    pub fn dims(&self) -> &[usize] {
        self.inner.shape.dims()
    }

    pub fn rank(&self) -> usize {
        self.inner.shape.rank()
    }

    pub fn numel(&self) -> usize {
        self.inner.shape.numel()
    }

    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad
    }

    pub fn is_leaf(&self) -> bool {
        self.inner.is_leaf
    }

    /// Copies the tensor's values to a host `Vec<f32>`.
    pub fn to_vec(&self) -> Vec<f32> {
        let guard = self.inner.data.read().unwrap();
        B::to_vec(&guard)
    }

    /// Extracts the single scalar value from a 1-element tensor.
    pub fn item(&self) -> f32 {
        assert_eq!(self.numel(), 1, "item() requires a 1-element tensor");
        self.to_vec()[0]
    }

    /// Copies the accumulated gradient to a host `Vec<f32>`, if present.
    pub fn grad_to_vec(&self) -> Option<Vec<f32>> {
        let guard = self.inner.grad.read().unwrap();
        guard.as_ref().map(|g| B::to_vec(g))
    }

    /// Returns `true` if a gradient buffer is currently stored on this tensor.
    pub fn has_grad(&self) -> bool {
        self.inner.grad.read().unwrap().is_some()
    }

    /// Frees the stored gradient buffer (`set_to_none = true` semantics).
    pub fn zero_grad(&self) {
        *self.inner.grad.write().unwrap() = None;
    }

    /// Replaces the tensor's underlying values from a host slice (for loading checkpoints/init).
    pub fn copy_from_slice(&self, data: &[f32]) {
        assert_eq!(
            data.len(),
            self.numel(),
            "copy_from_slice length {} != tensor numel {}",
            data.len(),
            self.numel()
        );
        let buf = B::from_slice(&self.inner.device, data);
        *self.inner.data.write().unwrap() = buf;
    }

    /// Runs a closure with read access to the underlying backend buffer.
    pub fn with_data<R>(&self, f: impl FnOnce(&B::FloatBuffer) -> R) -> R {
        let guard = self.inner.data.read().unwrap();
        f(&guard)
    }

    /// Runs a closure with mutable access to the underlying backend buffer.
    pub fn with_data_mut<R>(&self, f: impl FnOnce(&mut B::FloatBuffer) -> R) -> R {
        let mut guard = self.inner.data.write().unwrap();
        f(&mut guard)
    }

    /// Runs a closure with read access to the optional gradient buffer.
    pub fn with_grad<R>(&self, f: impl FnOnce(Option<&B::FloatBuffer>) -> R) -> R {
        let guard = self.inner.grad.read().unwrap();
        f(guard.as_ref())
    }

    /// Runs a closure with mutable access to the optional gradient buffer.
    pub fn with_grad_mut<R>(&self, f: impl FnOnce(&mut Option<B::FloatBuffer>) -> R) -> R {
        let mut guard = self.inner.grad.write().unwrap();
        f(&mut guard)
    }

    /// Returns a detached copy with `requires_grad = false`.
    pub fn detach(&self) -> Self {
        let buf = self.inner.data.read().unwrap().clone();
        Self::from_buffer(self.inner.device.clone(), self.inner.shape.clone(), buf, false)
    }

    /// Triggers reverse-mode automatic differentiation starting from this scalar tensor.
    pub fn backward(&self) {
        autograd::backward(self);
    }

    // --- Convenience Math Ops ---

    pub fn add(&self, other: &Self) -> Self {
        ops::add(self, other)
    }

    pub fn sub(&self, other: &Self) -> Self {
        ops::sub(self, other)
    }

    pub fn mul(&self, other: &Self) -> Self {
        ops::mul(self, other)
    }

    pub fn scale(&self, scalar: f32) -> Self {
        ops::scale(self, scalar)
    }

    pub fn add_broadcast(&self, other: &Self) -> Self {
        ops::add_broadcast(self, other)
    }

    pub fn reshape(&self, target: &[usize]) -> Self {
        ops::reshape(self, target)
    }

    pub fn permute(&self, axes: &[usize]) -> Self {
        ops::permute(self, axes)
    }

    pub fn slice_axis(&self, axis: usize, start: usize, len: usize) -> Self {
        ops::slice_axis(self, axis, start, len)
    }

    pub fn matmul(&self, other: &Self) -> Self {
        ops::matmul(self, other)
    }

    pub fn gelu(&self) -> Self {
        ops::gelu(self)
    }

    pub fn softmax(&self) -> Self {
        ops::softmax(self)
    }

    pub fn sum_all(&self) -> Self {
        ops::sum_all(self)
    }
}

/// Non-differentiable integer tensor (used for token IDs, position indices, and targets).
#[derive(Clone, Debug)]
pub struct IntTensor<B: Backend> {
    device: B::Device,
    shape: Shape,
    data: Arc<B::IntBuffer>,
}

impl<B: Backend> IntTensor<B> {
    pub fn from_buffer(
        device: B::Device,
        shape: impl Into<Shape>,
        data: B::IntBuffer,
    ) -> Self {
        Self {
            device,
            shape: shape.into(),
            data: Arc::new(data),
        }
    }

    pub fn from_slice(device: &B::Device, data: &[u32], shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        assert_eq!(
            data.len(),
            shape.numel(),
            "IntTensor data len {} != shape {:?} ({})",
            data.len(),
            shape.dims(),
            shape.numel()
        );
        let buf = B::from_int_slice(device, data);
        Self {
            device: device.clone(),
            shape,
            data: Arc::new(buf),
        }
    }

    pub fn device(&self) -> &B::Device {
        &self.device
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    pub fn buffer(&self) -> &B::IntBuffer {
        &self.data
    }

    pub fn to_vec(&self) -> Vec<u32> {
        B::int_to_vec(&self.data)
    }

    pub fn reshape(&self, target: &[usize]) -> Self {
        let new_shape = self
            .shape
            .validate_reshape(target)
            .expect("Invalid IntTensor reshape");
        Self {
            device: self.device.clone(),
            shape: new_shape,
            data: Arc::clone(&self.data),
        }
    }
}
