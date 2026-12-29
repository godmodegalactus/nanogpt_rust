//! Central finite-difference gradient checks for every differentiable op in `src/math/ops.rs`.

use nanogpt_rust::math::{no_grad, ops, Backend, CpuBackend, IntTensor, Rng, Tensor, IGNORE_INDEX};

type B = CpuBackend;

const EPS: f32 = 1e-3;
const ATOL: f32 = 2e-3;
const RTOL: f32 = 3e-2;

/// Generates deterministic random data in `[-0.8, 0.8]` for stable finite-difference checks.
fn rand_data(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..len)
        .map(|_| (rng.next_f32_unit() * 2.0 - 1.0) * 0.8)
        .collect()
}

/// Checks analytical gradient of scalar `loss_fn(x)` against central finite differences.
fn check_grad<F>(init_data: &[f32], shape: &[usize], mut loss_fn: F)
where
    F: FnMut(&Tensor<B>) -> Tensor<B>,
{
    let dev = B::default_device();
    let x = Tensor::<B>::from_slice(&dev, init_data, shape, true);
    let loss = loss_fn(&x);
    loss.backward();
    let analytical = x.grad_to_vec().expect("Expected analytical gradient on leaf");

    let mut perturbed = init_data.to_vec();
    for i in 0..init_data.len() {
        let orig = perturbed[i];

        perturbed[i] = orig + EPS;
        let xp = Tensor::<B>::from_slice(&dev, &perturbed, shape, false);
        let lp = no_grad(|| loss_fn(&xp).item());

        perturbed[i] = orig - EPS;
        let xm = Tensor::<B>::from_slice(&dev, &perturbed, shape, false);
        let lm = no_grad(|| loss_fn(&xm).item());

        perturbed[i] = orig;

        let numerical = (lp - lm) / (2.0 * EPS);
        let diff = (analytical[i] - numerical).abs();
        let tol = ATOL + RTOL * numerical.abs().max(analytical[i].abs());
        assert!(
            diff <= tol,
            "Gradcheck failed at index {i}: analytical={}, numerical={}, diff={}, tol={}",
            analytical[i],
            numerical,
            diff,
            tol
        );
    }
}

/// Weighted dot reduction so every output coordinate has a distinct upstream gradient.
fn weighted_sum(t: &Tensor<B>, seed: u64) -> Tensor<B> {
    let dev = B::default_device();
    let weights = Tensor::<B>::from_slice(&dev, &rand_data(t.numel(), seed), t.dims(), false);
    t.mul(&weights).sum_all()
}

#[test]
fn gradcheck_elementwise_ops() {
    let dev = B::default_device();
    let b_data = rand_data(12, 101);
    let b = Tensor::<B>::from_slice(&dev, &b_data, [3, 4], false);

    check_grad(&rand_data(12, 1), &[3, 4], |a| weighted_sum(&a.add(&b), 2));
    check_grad(&rand_data(12, 3), &[3, 4], |a| weighted_sum(&a.sub(&b), 4));
    check_grad(&rand_data(12, 5), &[3, 4], |a| weighted_sum(&b.sub(a), 6));
    check_grad(&rand_data(12, 7), &[3, 4], |a| weighted_sum(&a.mul(&b), 8));
    check_grad(&rand_data(12, 9), &[3, 4], |a| weighted_sum(&a.scale(2.5), 10));
}

#[test]
fn gradcheck_add_broadcast() {
    let dev = B::default_device();
    // Suffix broadcast: [2, 3, 4] + [3, 4]
    let a_const = Tensor::<B>::from_slice(&dev, &rand_data(24, 11), [2, 3, 4], false);
    check_grad(&rand_data(12, 12), &[3, 4], |b| {
        weighted_sum(&a_const.add_broadcast(b), 13)
    });

    // General broadcast: [2, 1, 4] + [1, 3, 4]
    let other = Tensor::<B>::from_slice(&dev, &rand_data(12, 14), [1, 3, 4], false);
    check_grad(&rand_data(8, 15), &[2, 1, 4], |a| {
        weighted_sum(&a.add_broadcast(&other), 16)
    });
}

#[test]
fn gradcheck_layout_ops() {
    check_grad(&rand_data(24, 21), &[2, 3, 4], |x| {
        weighted_sum(&x.reshape(&[6, 4]), 22)
    });
    check_grad(&rand_data(24, 23), &[2, 2, 3, 2], |x| {
        weighted_sum(&x.permute(&[0, 2, 1, 3]), 24)
    });
    check_grad(&rand_data(24, 25), &[2, 3, 4], |x| {
        weighted_sum(&x.slice_axis(2, 1, 2), 26)
    });
    check_grad(&rand_data(24, 27), &[2, 2, 3, 2], |x| {
        weighted_sum(&ops::repeat_kv_heads(x, 3), 28)
    });
}

#[test]
fn gradcheck_matmul_and_linear() {
    let dev = B::default_device();

    // 4D batched matmul
    let b_mat = Tensor::<B>::from_slice(&dev, &rand_data(2 * 2 * 4 * 3, 31), [2, 2, 4, 3], false);
    check_grad(&rand_data(2 * 2 * 3 * 4, 32), &[2, 2, 3, 4], |a| {
        weighted_sum(&a.matmul(&b_mat), 33)
    });
    let a_mat = Tensor::<B>::from_slice(&dev, &rand_data(2 * 2 * 3 * 4, 34), [2, 2, 3, 4], false);
    check_grad(&rand_data(2 * 2 * 4 * 3, 35), &[2, 2, 4, 3], |b| {
        weighted_sum(&a_mat.matmul(b), 36)
    });

    // Fused linear: X [2, 3, 5], W [4, 5], b [4]
    let x_const = Tensor::<B>::from_slice(&dev, &rand_data(30, 37), [2, 3, 5], false);
    let w_const = Tensor::<B>::from_slice(&dev, &rand_data(20, 38), [4, 5], false);
    let b_const = Tensor::<B>::from_slice(&dev, &rand_data(4, 39), [4], false);

    check_grad(&rand_data(30, 40), &[2, 3, 5], |x| {
        weighted_sum(&ops::linear(x, &w_const, Some(&b_const)), 41)
    });
    check_grad(&rand_data(20, 42), &[4, 5], |w| {
        weighted_sum(&ops::linear(&x_const, w, Some(&b_const)), 43)
    });
    check_grad(&rand_data(4, 44), &[4], |bias| {
        weighted_sum(&ops::linear(&x_const, &w_const, Some(bias)), 45)
    });
}

#[test]
fn gradcheck_embedding() {
    let dev = B::default_device();
    // Repeated indices verify scatter-add gradient accumulation
    let idx = IntTensor::<B>::from_slice(&dev, &[0, 2, 2, 4, 0, 1], [2, 3]);
    check_grad(&rand_data(5 * 4, 51), &[5, 4], |w| {
        weighted_sum(&ops::embedding(w, &idx), 52)
    });
}

#[test]
fn gradcheck_gelu_and_softmax() {
    check_grad(&rand_data(16, 61), &[4, 4], |x| weighted_sum(&x.gelu(), 62));
    check_grad(&rand_data(15, 63), &[3, 5], |x| weighted_sum(&x.softmax(), 64));
}

#[test]
fn gradcheck_layer_norm() {
    let dev = B::default_device();
    let x_const = Tensor::<B>::from_slice(&dev, &rand_data(2 * 3 * 5, 71), [2, 3, 5], false);
    let w_const = Tensor::<B>::from_slice(&dev, &rand_data(5, 72), [5], false);
    let b_const = Tensor::<B>::from_slice(&dev, &rand_data(5, 73), [5], false);

    // With bias
    check_grad(&rand_data(2 * 3 * 5, 74), &[2, 3, 5], |x| {
        weighted_sum(&ops::layer_norm(x, &w_const, Some(&b_const), 1e-5), 75)
    });
    check_grad(&rand_data(5, 76), &[5], |w| {
        weighted_sum(&ops::layer_norm(&x_const, w, Some(&b_const), 1e-5), 77)
    });
    check_grad(&rand_data(5, 78), &[5], |b| {
        weighted_sum(&ops::layer_norm(&x_const, &w_const, Some(b), 1e-5), 79)
    });

    // Without bias
    check_grad(&rand_data(2 * 3 * 5, 80), &[2, 3, 5], |x| {
        weighted_sum(&ops::layer_norm(x, &w_const, None, 1e-5), 81)
    });
}

#[test]
fn gradcheck_cross_entropy_and_ignore_index() {
    let dev = B::default_device();
    let targets = IntTensor::<B>::from_slice(&dev, &[1, 3, 0, 2], [4]);
    check_grad(&rand_data(4 * 5, 91), &[4, 5], |logits| {
        ops::cross_entropy(logits, &targets)
    });

    // With IGNORE_INDEX entries
    let targets_ign = IntTensor::<B>::from_slice(&dev, &[1, IGNORE_INDEX, 4, IGNORE_INDEX], [4]);
    check_grad(&rand_data(4 * 5, 92), &[4, 5], |logits| {
        ops::cross_entropy(logits, &targets_ign)
    });
}

#[test]
fn gradcheck_dropout_and_causal_mask() {
    // Fixed seed keeps the Bernoulli mask identical across finite-difference probes
    check_grad(&rand_data(16, 101), &[4, 4], |x| {
        weighted_sum(&ops::dropout(x, 0.3, 42), 102)
    });
    check_grad(&rand_data(2 * 4 * 4, 103), &[2, 4, 4], |x| {
        weighted_sum(&ops::causal_mask(x).softmax(), 104)
    });
}

#[test]
fn gradcheck_causal_sdpa_symmetric_and_asymmetric() {
    let dev = B::default_device();
    // Asymmetric d_qk = 4, d_v = 6 to verify independent Q/K vs V head dims
    let (b, h, t, d_qk, d_v) = (2, 2, 4, 4, 6);
    let q_c = Tensor::<B>::from_slice(&dev, &rand_data(b * h * t * d_qk, 111), [b, h, t, d_qk], false);
    let k_c = Tensor::<B>::from_slice(&dev, &rand_data(b * h * t * d_qk, 112), [b, h, t, d_qk], false);
    let v_c = Tensor::<B>::from_slice(&dev, &rand_data(b * h * t * d_v, 113), [b, h, t, d_v], false);

    check_grad(&rand_data(b * h * t * d_qk, 114), &[b, h, t, d_qk], |q| {
        weighted_sum(&ops::causal_sdpa(q, &k_c, &v_c, 0.0, None), 115)
    });
    check_grad(&rand_data(b * h * t * d_qk, 116), &[b, h, t, d_qk], |k| {
        weighted_sum(&ops::causal_sdpa(&q_c, k, &v_c, 0.0, None), 117)
    });
    check_grad(&rand_data(b * h * t * d_v, 118), &[b, h, t, d_v], |v| {
        weighted_sum(&ops::causal_sdpa(&q_c, &k_c, v, 0.0, None), 119)
    });
}

#[test]
fn no_grad_disables_tracking_and_restores_on_panic() {
    let dev = B::default_device();
    let x = Tensor::<B>::from_slice(&dev, &[1.0, 2.0], [2], true);

    let y = no_grad(|| x.scale(3.0));
    assert!(!y.requires_grad());

    // Simulate panic inside no_grad to verify RAII restore
    let res = std::panic::catch_unwind(|| {
        no_grad(|| panic!("expected unwind"));
    });
    assert!(res.is_err());

    // Tracking must be re-enabled after unwind
    let z = x.scale(3.0);
    assert!(z.requires_grad());
}
