//! Tensor shapes, row-major strides, broadcasting, and layout validation.

use std::fmt;

/// Row-major (C-contiguous) tensor shape.
///
/// A scalar tensor has shape `[]` (`rank() == 0`, `numel() == 1`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Shape(Vec<usize>);

impl Shape {
    pub fn new(dims: Vec<usize>) -> Self {
        Self(dims)
    }

    pub fn scalar() -> Self {
        Self(Vec::new())
    }

    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    pub fn rank(&self) -> usize {
        self.0.len()
    }

    pub fn numel(&self) -> usize {
        self.0.iter().copied().product::<usize>()
    }

    pub fn dim(&self, axis: usize) -> usize {
        self.0[axis]
    }

    /// Computes contiguous row-major strides for this shape.
    pub fn strides(&self) -> Vec<usize> {
        compute_strides(&self.0)
    }

    /// Validates that `target` has the same element count as `self`.
    pub fn validate_reshape(&self, target: &[usize]) -> Result<Shape, String> {
        let target_numel: usize = target.iter().copied().product();
        let src_numel = self.numel();
        if src_numel != target_numel {
            return Err(format!(
                "Cannot reshape tensor of shape {:?} ({} elements) into {:?} ({} elements)",
                self.0, src_numel, target, target_numel
            ));
        }
        Ok(Shape::new(target.to_vec()))
    }

    /// Validates permutation `axes` and returns the permuted shape.
    pub fn validate_permute(&self, axes: &[usize]) -> Result<Shape, String> {
        let r = self.rank();
        if axes.len() != r {
            return Err(format!(
                "Permute axes {:?} length does not match tensor rank {}",
                axes, r
            ));
        }
        let mut seen = vec![false; r];
        let mut out = Vec::with_capacity(r);
        for &ax in axes {
            if ax >= r || seen[ax] {
                return Err(format!(
                    "Invalid permute axes {:?} for shape {:?}",
                    axes, self.0
                ));
            }
            seen[ax] = true;
            out.push(self.0[ax]);
        }
        Ok(Shape::new(out))
    }

    /// Validates slicing `[start .. start + len]` along `axis`.
    pub fn validate_slice(&self, axis: usize, start: usize, len: usize) -> Result<Shape, String> {
        if axis >= self.rank() {
            return Err(format!(
                "Slice axis {} out of bounds for shape {:?}",
                axis, self.0
            ));
        }
        if start + len > self.0[axis] {
            return Err(format!(
                "Slice [{}..{}] out of bounds for axis {} of size {} in shape {:?}",
                start,
                start + len,
                axis,
                self.0[axis],
                self.0
            ));
        }
        let mut out = self.0.clone();
        out[axis] = len;
        Ok(Shape::new(out))
    }
}

impl From<Vec<usize>> for Shape {
    fn from(v: Vec<usize>) -> Self {
        Self(v)
    }
}

impl From<&[usize]> for Shape {
    fn from(s: &[usize]) -> Self {
        Self(s.to_vec())
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(arr: [usize; N]) -> Self {
        Self(arr.to_vec())
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

/// Computes row-major strides for an arbitrary slice of dimensions.
pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Computes NumPy/PyTorch broadcast shape for two input shapes.
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Shape, String> {
    let out_rank = a.len().max(b.len());
    let mut out = vec![0usize; out_rank];
    for i in 0..out_rank {
        let da = if i < out_rank - a.len() {
            1
        } else {
            a[i - (out_rank - a.len())]
        };
        let db = if i < out_rank - b.len() {
            1
        } else {
            b[i - (out_rank - b.len())]
        };
        if da == db {
            out[i] = da;
        } else if da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            return Err(format!(
                "Shapes {:?} and {:?} are not broadcast-compatible",
                a, b
            ));
        }
    }
    Ok(Shape::new(out))
}

/// Computes the inverse permutation of `axes`.
pub fn invert_permutation(axes: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; axes.len()];
    for (out_idx, &in_idx) in axes.iter().enumerate() {
        inv[in_idx] = out_idx;
    }
    inv
}
