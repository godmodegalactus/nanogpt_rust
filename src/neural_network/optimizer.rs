//! `AdamW` optimizer with decoupled weight decay and nanoGPT's 2D-decay / 1D-no-decay split.

use std::collections::BTreeMap;

use crate::math::{Backend, Tensor};
use crate::neural_network::module::{unique_parameters, NamedParam, TensorData};

/// Configuration for [`AdamW`].
#[derive(Clone, Copy, Debug)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 6e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.1,
        }
    }
}

/// Serializable optimizer state for seamless checkpoint/resume.
#[derive(Clone, Debug)]
pub struct OptimizerState {
    pub step: u64,
    /// Map of canonical parameter name -> `(m, v)` moment tensors.
    pub moments: BTreeMap<String, (TensorData, TensorData)>,
}

struct ParamState<B: Backend> {
    name: String,
    tensor: Tensor<B>,
    weight_decay: f32,
    m: B::FloatBuffer,
    v: B::FloatBuffer,
}

/// Decoupled weight-decay AdamW optimizer (Loshchilov & Hutter 2019).
pub struct AdamW<B: Backend> {
    params: Vec<ParamState<B>>,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub step_count: u64,
    decay_tensor_count: usize,
    decay_param_count: usize,
    nodecay_tensor_count: usize,
    nodecay_param_count: usize,
}

impl<B: Backend> AdamW<B> {
    /// Builds `AdamW` from model parameters, deduplicating tied weights by `TensorId`
    /// and splitting 2D+ tensors (weight decay) from <2D tensors (no weight decay).
    pub fn new(named_params: &[NamedParam<B>], config: AdamWConfig) -> Self {
        let unique = unique_parameters(named_params);
        let mut params = Vec::with_capacity(unique.len());
        let mut decay_tensor_count = 0usize;
        let mut decay_param_count = 0usize;
        let mut nodecay_tensor_count = 0usize;
        let mut nodecay_param_count = 0usize;

        for p in unique {
            let numel = p.tensor.numel();
            let wd = if p.tensor.rank() >= 2 {
                decay_tensor_count += 1;
                decay_param_count += numel;
                config.weight_decay
            } else {
                nodecay_tensor_count += 1;
                nodecay_param_count += numel;
                0.0
            };
            let device = p.tensor.device();
            let m = B::zeros(device, numel);
            let v = B::zeros(device, numel);
            params.push(ParamState {
                name: p.name,
                tensor: p.tensor,
                weight_decay: wd,
                m,
                v,
            });
        }

        Self {
            params,
            lr: config.lr,
            beta1: config.beta1,
            beta2: config.beta2,
            eps: config.eps,
            step_count: 0,
            decay_tensor_count,
            decay_param_count,
            nodecay_tensor_count,
            nodecay_param_count,
        }
    }

    pub fn decay_summary(&self) -> (usize, usize, usize, usize) {
        (
            self.decay_tensor_count,
            self.decay_param_count,
            self.nodecay_tensor_count,
            self.nodecay_param_count,
        )
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }

    /// Performs one AdamW update step across all parameters with accumulated gradients.
    pub fn step(&mut self) {
        self.step_count += 1;
        let step = self.step_count;
        for ps in &mut self.params {
            let lr = self.lr;
            let beta1 = self.beta1;
            let beta2 = self.beta2;
            let eps = self.eps;
            let wd = ps.weight_decay;
            let m = &mut ps.m;
            let v = &mut ps.v;
            ps.tensor.with_grad(|grad_opt| {
                if let Some(grad) = grad_opt {
                    ps.tensor.with_data_mut(|param_data| {
                        B::adamw_step(param_data, grad, m, v, lr, beta1, beta2, eps, wd, step);
                    });
                }
            });
        }
    }

    /// Frees all parameter gradients (`set_to_none = true`).
    pub fn zero_grad(&mut self) {
        for ps in &self.params {
            ps.tensor.zero_grad();
        }
    }

    /// Exports optimizer step and `(m, v)` buffers to host memory for checkpointing.
    pub fn state_dict(&self) -> OptimizerState {
        let mut moments = BTreeMap::new();
        for ps in &self.params {
            let shape = ps.tensor.dims().to_vec();
            let m_td = TensorData {
                shape: shape.clone(),
                data: B::to_vec(&ps.m),
            };
            let v_td = TensorData {
                shape,
                data: B::to_vec(&ps.v),
            };
            moments.insert(ps.name.clone(), (m_td, v_td));
        }
        OptimizerState {
            step: self.step_count,
            moments,
        }
    }

    /// Restores optimizer step and `(m, v)` buffers from a checkpoint.
    pub fn load_state_dict(&mut self, state: &OptimizerState) -> Result<(), String> {
        for ps in &self.params {
            let Some((m_td, v_td)) = state.moments.get(&ps.name) else {
                return Err(format!("Missing optimizer state for '{}'", ps.name));
            };
            if m_td.shape.as_slice() != ps.tensor.dims() || v_td.shape.as_slice() != ps.tensor.dims()
            {
                return Err(format!(
                    "Optimizer moment shape mismatch for '{}': expected {:?}",
                    ps.name,
                    ps.tensor.dims()
                ));
            }
        }
        self.step_count = state.step;
        for ps in &mut self.params {
            let (m_td, v_td) = &state.moments[&ps.name];
            let device = ps.tensor.device();
            ps.m = B::from_slice(device, &m_td.data);
            ps.v = B::from_slice(device, &v_td.data);
        }
        Ok(())
    }
}
