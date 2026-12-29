//! Unit tests for `src/neural_network/`: layers, weight tying, AdamW, grad clipping, LR schedule.

use nanogpt_rust::math::{Backend, CpuBackend, IntTensor, Rng, Tensor};
use nanogpt_rust::neural_network::{
    clip_grad_norm, AdamW, AdamWConfig, CosineLrScheduler, Dropout, Embedding, LayerNorm, Linear,
    NamedParam, TrainMode,
};

type B = CpuBackend;

#[test]
fn layer_norm_standardizes_rows() {
    let dev = B::default_device();
    let ln = LayerNorm::<B>::new(&dev, 4, false);
    let x = Tensor::<B>::from_slice(&dev, &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0], [2, 4], false);
    let y = ln.forward(&x).to_vec();

    for r in 0..2 {
        let row = &y[r * 4..(r + 1) * 4];
        let mean: f32 = row.iter().sum::<f32>() / 4.0;
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5, "mean was {mean}");
        assert!((var - 1.0).abs() < 1e-3, "var was {var}");
    }
}

#[test]
fn dropout_respects_train_and_eval_mode() {
    let dev = B::default_device();
    let mut rng = Rng::seed_from_u64(7);
    let drop = Dropout::new(0.5);
    let x = Tensor::<B>::ones(&dev, [100], false);

    let y_eval = drop.forward(&x, TrainMode::Eval, &mut rng).to_vec();
    assert!(y_eval.iter().all(|&v| (v - 1.0).abs() < 1e-6));

    let y_train = drop.forward(&x, TrainMode::Train, &mut rng).to_vec();
    let zeros = y_train.iter().filter(|&&v| v == 0.0).count();
    let scaled = y_train.iter().filter(|&&v| (v - 2.0).abs() < 1e-5).count();
    assert_eq!(zeros + scaled, 100);
    assert!(zeros > 20 && scaled > 20);
}

#[test]
fn weight_tying_accumulates_gradients_and_deduplicates_optimizer() {
    let dev = B::default_device();
    let mut rng = Rng::seed_from_u64(42);
    let emb = Embedding::<B>::new(&dev, 6, 4, &mut rng);
    let lm_head = Linear::from_shared_weight(emb.weight.clone(), None);
    assert_eq!(emb.weight.id(), lm_head.weight.id());

    let idx = IntTensor::<B>::from_slice(&dev, &[0, 2, 5], [1, 3]);
    let h = emb.forward(&idx); // [1, 3, 4]
    let logits = lm_head.forward(&h); // [1, 3, 6]
    let loss = logits.sum_all();
    loss.backward();

    let g = emb.weight.grad_to_vec().unwrap();
    assert_eq!(g, lm_head.weight.grad_to_vec().unwrap());

    // AdamW & clip_grad_norm must deduplicate the tied parameter
    let params = vec![
        NamedParam::new("wte.weight", emb.weight.clone()),
        NamedParam::new("lm_head.weight", lm_head.weight.clone()),
    ];
    let opt = AdamW::new(&params, AdamWConfig::default());
    let (nd_t, nd_p, nnd_t, nnd_p) = opt.decay_summary();
    assert_eq!(nd_t, 1);
    assert_eq!(nd_p, 24);
    assert_eq!(nnd_t, 0);
    assert_eq!(nnd_p, 0);

    // Clip norm computes true L2 norm once (not sqrt(2) * norm)
    let expected_norm: f32 = g.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let reported_norm = clip_grad_norm(&params, 1000.0);
    assert!((reported_norm - expected_norm).abs() < 1e-4);
}

#[test]
fn adamw_decay_groups_and_state_roundtrip() {
    let dev = B::default_device();
    let w2d = Tensor::<B>::from_slice(&dev, &[1.0, -1.0, 2.0, -2.0], [2, 2], true);
    let b1d = Tensor::<B>::from_slice(&dev, &[1.0, -1.0], [2], true);

    let params = vec![
        NamedParam::new("linear.weight", w2d.clone()),
        NamedParam::new("linear.bias", b1d.clone()),
    ];
    let mut opt = AdamW::new(
        &params,
        AdamWConfig {
            lr: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.5,
        },
    );

    let (nd_t, nd_p, nnd_t, nnd_p) = opt.decay_summary();
    assert_eq!((nd_t, nd_p, nnd_t, nnd_p), (1, 4, 1, 2));

    // Zero-gradient step: 2D param must decay by (1 - lr * wd) = 0.95, 1D param unchanged!
    let zero_loss = w2d.scale(0.0).sum_all().add(&b1d.scale(0.0).sum_all());
    zero_loss.backward();
    opt.step();

    let w_after = w2d.to_vec();
    let b_after = b1d.to_vec();
    assert!((w_after[0] - 0.95).abs() < 1e-5);
    assert!((b_after[0] - 1.0).abs() < 1e-6);

    // State dict roundtrip
    let state = opt.state_dict();
    assert_eq!(state.step, 1);
    let mut opt2 = AdamW::new(&params, AdamWConfig::default());
    opt2.load_state_dict(&state).unwrap();
    assert_eq!(opt2.step_count, 1);
}

#[test]
fn cosine_lr_scheduler_matches_nanogpt() {
    let sched = CosineLrScheduler {
        learning_rate: 1e-3,
        min_lr: 1e-4,
        warmup_iters: 9,
        lr_decay_iters: 109,
        decay_lr: true,
    };

    // Warmup: it=0 -> lr * 1 / 10 = 1e-4
    assert!((sched.get_lr(0) - 1e-4).abs() < 1e-7);
    // End of warmup: it=9 -> decay_ratio=0 -> learning_rate
    assert!((sched.get_lr(9) - 1e-3).abs() < 1e-7);
    // Midpoint: it=59 -> decay_ratio=0.5 -> average of max & min = 5.5e-4
    assert!((sched.get_lr(59) - 5.5e-4).abs() < 1e-7);
    // End of decay: it=109 -> min_lr
    assert!((sched.get_lr(109) - 1e-4).abs() < 1e-7);
    // Past decay: it=500 -> min_lr
    assert!((sched.get_lr(500) - 1e-4).abs() < 1e-7);

    // Constant LR when decay_lr == false
    let flat = CosineLrScheduler {
        decay_lr: false,
        ..sched
    };
    assert!((flat.get_lr(0) - 1e-3).abs() < 1e-7);
    assert!((flat.get_lr(500) - 1e-3).abs() < 1e-7);
}
