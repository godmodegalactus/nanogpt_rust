//! Module conventions: named parameters, deduplication for tied weights, `StateDict`, and `TrainMode`.

use std::collections::{BTreeMap, HashSet};

use crate::math::{Backend, Tensor, TensorId};

/// Controls training vs. evaluation behavior (e.g., whether Dropout is active).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainMode {
    Train,
    Eval,
}

/// A named trainable leaf tensor.
#[derive(Clone, Debug)]
pub struct NamedParam<B: Backend> {
    pub name: String,
    pub tensor: Tensor<B>,
}

impl<B: Backend> NamedParam<B> {
    pub fn new(name: impl Into<String>, tensor: Tensor<B>) -> Self {
        Self {
            name: name.into(),
            tensor,
        }
    }
}

/// Backend-independent host tensor representation used for checkpoints and weight import.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl TensorData {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
        assert_eq!(shape.iter().copied().product::<usize>(), data.len());
        Self { shape, data }
    }
}

/// Ordered map of canonical parameter name -> host tensor data.
pub type StateDict = BTreeMap<String, TensorData>;

/// Deduplicates parameters by [`TensorId`], preserving the first canonical name.
///
/// Essential for weight tying (`transformer.wte.weight` and `lm_head.weight` share one `TensorId`).
pub fn unique_parameters<B: Backend>(params: &[NamedParam<B>]) -> Vec<NamedParam<B>> {
    let mut seen = HashSet::<TensorId>::new();
    let mut unique = Vec::with_capacity(params.len());
    for p in params {
        if seen.insert(p.tensor.id()) {
            unique.push(p.clone());
        }
    }
    unique
}

/// Exports unique model parameters into a backend-independent [`StateDict`].
pub fn export_state_dict<B: Backend>(params: &[NamedParam<B>]) -> StateDict {
    let mut sd = StateDict::new();
    for p in unique_parameters(params) {
        sd.insert(
            p.name,
            TensorData {
                shape: p.tensor.dims().to_vec(),
                data: p.tensor.to_vec(),
            },
        );
    }
    sd
}

/// Validates and loads all unique parameters from a [`StateDict`] into device tensors.
pub fn load_state_dict<B: Backend>(
    params: &[NamedParam<B>],
    state_dict: &StateDict,
) -> Result<(), String> {
    let unique = unique_parameters(params);
    for p in &unique {
        let Some(td) = state_dict.get(&p.name) else {
            return Err(format!("Missing parameter '{}' in state_dict", p.name));
        };
        if td.shape.as_slice() != p.tensor.dims() {
            return Err(format!(
                "Shape mismatch for '{}': expected {:?}, got {:?}",
                p.name,
                p.tensor.dims(),
                td.shape
            ));
        }
    }
    for p in &unique {
        let td = &state_dict[&p.name];
        p.tensor.copy_from_slice(&td.data);
    }
    Ok(())
}
