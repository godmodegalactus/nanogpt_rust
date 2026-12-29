//! Integration tests for `GPT`: parity, causal mask leakage, configurable dimensions,
//! single-batch overfit, checkpoint resume continuity, and generation.

use std::collections::BTreeMap;

use nanogpt_rust::io::{load_checkpoint, save_checkpoint, TrainConfig};
use nanogpt_rust::math::{no_grad, Backend, CpuBackend, IntTensor, Rng};
use nanogpt_rust::neural_network::{clip_grad_norm, TrainMode};
use nanogpt_rust::transformer::{GPTConfig, GenerateConfig, GPT};

type B = CpuBackend;

#[test]
fn gpt_standard_shapes_and_canonical_state_dict() {
    let dev = B::default_device();
    let mut rng = Rng::seed_from_u64(1337);
    let cfg = GPTConfig {
        block_size: 16,
        vocab_size: 32,
        n_layer: 2,
        n_head: 4,
        n_embd: 32,
        dropout: 0.0,
        bias: true,
        ..GPTConfig::default()
    };
    let model = GPT::<B>::new(dev, cfg, &mut rng).unwrap();

    // Tied weights share TensorId
    assert_eq!(model.wte.weight.id(), model.lm_head.weight.id());
    assert!(model.embd_in_proj.is_none());

    let sd = model.state_dict();
    assert_eq!(sd["transformer.wte.weight"].shape, vec![32, 32]);
    assert_eq!(sd["transformer.wpe.weight"].shape, vec![16, 32]);
    assert_eq!(sd["transformer.h.0.attn.c_attn.weight"].shape, vec![96, 32]);
    assert_eq!(sd["transformer.h.0.attn.c_proj.weight"].shape, vec![32, 32]);
    assert_eq!(sd["transformer.h.0.mlp.c_fc.weight"].shape, vec![128, 32]);
    assert_eq!(sd["transformer.h.0.mlp.c_proj.weight"].shape, vec![32, 128]);
    assert!(!sd.contains_key("lm_head.weight")); // canonical tied entry is transformer.wte.weight
}

#[test]
fn causal_mask_prevents_future_token_leakage() {
    let dev = B::default_device();
    let mut rng = Rng::seed_from_u64(123);
    let cfg = GPTConfig {
        block_size: 12,
        vocab_size: 20,
        n_layer: 2,
        n_head: 4,
        n_kv_head: Some(2),
        qk_head_dim: Some(6),
        v_head_dim: Some(8),
        n_embd: 24,
        mlp_hidden_dims: Some(vec![40, 20]),
        dropout: 0.0,
        bias: false,
        ..GPTConfig::default()
    };
    let mut model = GPT::<B>::new(dev, cfg, &mut rng).unwrap();
    model.set_mode(TrainMode::Eval);

    let seq1 = vec![1u32, 5, 3, 7, 2, 9, 4, 8];
    let mut seq2 = seq1.clone();
    // Perturb future positions t = 5, 6, 7
    seq2[5] = 15;
    seq2[6] = 18;
    seq2[7] = 0;

    let idx1 = IntTensor::<B>::from_slice(&dev, &seq1, [1, 8]);
    let idx2 = IntTensor::<B>::from_slice(&dev, &seq2, [1, 8]);
    let tgt = IntTensor::<B>::from_slice(&dev, &seq1, [1, 8]);

    let (logits1, _) = no_grad(|| model.forward(&idx1, Some(&tgt), &mut rng));
    let (logits2, _) = no_grad(|| model.forward(&idx2, Some(&tgt), &mut rng));

    let v1 = logits1.to_vec();
    let v2 = logits2.to_vec();
    let vocab = 20usize;

    // Positions t = 0..=4 must be bit-for-bit identical
    for t in 0..=4 {
        let s1 = &v1[t * vocab..(t + 1) * vocab];
        let s2 = &v2[t * vocab..(t + 1) * vocab];
        assert_eq!(s1, s2, "Causal leakage detected at position t={t}");
    }
    // Position t = 5 must differ
    let s1 = &v1[5 * vocab..6 * vocab];
    let s2 = &v2[5 * vocab..6 * vocab];
    assert_ne!(s1, s2, "Expected logits at t=5 to change when token 5 changed");
}

#[test]
fn fully_configurable_qkv_mlp_embedding_input_output_sizes() {
    let dev = B::default_device();
    let mut rng = Rng::seed_from_u64(99);

    // Deliberately choose non-GPT-2 asymmetric dimensions for EVERY configurable knob:
    // - n_embd = 30 (not even divisible by n_head = 4!)
    // - input_embd_dim = 18 (adds embd_in_proj: [30, 18])
    // - vocab_size = 25, output_size = 17 (different input vocab vs output dim -> untied lm_head: [17, 30])
    // - n_head = 4, n_kv_head = 2 (GQA 2x), qk_head_dim = 6, v_head_dim = 10
    //   -> Q = 24, K = 12, V = 20 => c_attn: [56, 30], c_proj: [30, 40]
    // - mlp_hidden_dims = [48, 24, 16] (3 hidden layers!)
    let cfg = GPTConfig {
        block_size: 10,
        vocab_size: 25,
        input_embd_dim: Some(18),
        output_size: Some(17),
        tie_weights: None, // auto -> false since shapes differ
        n_layer: 2,
        n_embd: 30,
        n_head: 4,
        n_kv_head: Some(2),
        head_dim: None,
        qk_head_dim: Some(6),
        v_head_dim: Some(10),
        mlp_hidden_dims: Some(vec![48, 24, 16]),
        dropout: 0.0,
        bias: true,
    };
    cfg.validate().unwrap();
    assert!(!cfg.effective_tie_weights());

    let model = GPT::<B>::new(dev, cfg, &mut rng).unwrap();
    let sd = model.state_dict();

    assert_eq!(sd["transformer.wte.weight"].shape, vec![25, 18]);
    assert_eq!(sd["transformer.wpe.weight"].shape, vec![10, 18]);
    assert_eq!(sd["transformer.embd_in_proj.weight"].shape, vec![30, 18]);
    assert_eq!(sd["transformer.h.0.attn.c_attn.weight"].shape, vec![56, 30]);
    assert_eq!(sd["transformer.h.0.attn.c_proj.weight"].shape, vec![30, 40]);
    assert_eq!(sd["transformer.h.0.mlp.c_fc.weight"].shape, vec![48, 30]);
    assert_eq!(sd["transformer.h.0.mlp.c_hidden.0.weight"].shape, vec![24, 48]);
    assert_eq!(sd["transformer.h.0.mlp.c_hidden.1.weight"].shape, vec![16, 24]);
    assert_eq!(sd["transformer.h.0.mlp.c_proj.weight"].shape, vec![30, 16]);
    assert_eq!(sd["lm_head.weight"].shape, vec![17, 30]);

    // Forward & backward must succeed and populate gradients on every single parameter
    let x = IntTensor::<B>::from_slice(&dev, &[0, 5, 12, 24, 1, 3, 7, 19], [2, 4]);
    let y = IntTensor::<B>::from_slice(&dev, &[2, 16, 0, 8, 4, 11, 6, 1], [2, 4]);
    let (logits, loss_opt) = model.forward(&x, Some(&y), &mut rng);
    assert_eq!(logits.dims(), &[2, 4, 17]);
    let loss = loss_opt.unwrap();
    assert!(loss.item().is_finite());
    loss.backward();

    for p in model.named_parameters() {
        assert!(p.tensor.has_grad(), "Missing gradient on parameter '{}'", p.name);
    }
}

#[test]
fn cli_config_parses_all_configurable_dimensions() {
    let args: Vec<String> = vec![
        "--n_layer=3",
        "--n_embd=48",
        "--input_embd_dim=24",
        "--output_size=80",
        "--tie_weights=false",
        "--n_head=6",
        "--n_kv_head=2",
        "--qk_head_dim=8",
        "--v_head_dim=12",
        "--mlp_hidden_dims=96,48",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let tcfg = TrainConfig::from_args(&args).unwrap();
    let gcfg = tcfg.to_gpt_config(65);
    gcfg.validate().unwrap();
    assert_eq!(gcfg.n_layer, 3);
    assert_eq!(gcfg.n_embd, 48);
    assert_eq!(gcfg.effective_input_embd_dim(), 24);
    assert_eq!(gcfg.effective_output_size(), 80);
    assert!(!gcfg.effective_tie_weights());
    assert_eq!(gcfg.q_proj_dim(), 48);
    assert_eq!(gcfg.k_proj_dim(), 16);
    assert_eq!(gcfg.v_proj_dim(), 24);
    assert_eq!(gcfg.attn_out_in_dim(), 72);
    assert_eq!(gcfg.effective_mlp_hidden_dims(), vec![96, 48]);
}

#[test]
fn overfit_single_batch_standard_and_custom_gpt() {
    let dev = B::default_device();

    let configs = vec![
        // Standard GPT-2 ratios
        GPTConfig {
            block_size: 8,
            vocab_size: 16,
            n_layer: 2,
            n_head: 2,
            n_embd: 32,
            dropout: 0.0,
            bias: false,
            ..GPTConfig::default()
        },
        // Custom GQA + asymmetric QK/V + 2-hidden-layer MLP + separate input_embd_dim
        GPTConfig {
            block_size: 8,
            vocab_size: 16,
            input_embd_dim: Some(20),
            n_layer: 2,
            n_head: 4,
            n_kv_head: Some(2),
            qk_head_dim: Some(6),
            v_head_dim: Some(8),
            n_embd: 28,
            mlp_hidden_dims: Some(vec![48, 24]),
            dropout: 0.0,
            bias: true,
            ..GPTConfig::default()
        },
    ];

    for (idx_cfg, cfg) in configs.into_iter().enumerate() {
        let mut rng = Rng::seed_from_u64(42 + idx_cfg as u64);
        let model = GPT::<B>::new(dev, cfg, &mut rng).unwrap();
        let mut opt = model.configure_optimizers(0.0, 1e-2, (0.9, 0.95));

        let x = IntTensor::<B>::from_slice(
            &dev,
            &[1, 2, 3, 4, 5, 6, 7, 8, 8, 7, 6, 5, 4, 3, 2, 1],
            [2, 8],
        );
        let y = IntTensor::<B>::from_slice(
            &dev,
            &[2, 3, 4, 5, 6, 7, 8, 9, 7, 6, 5, 4, 3, 2, 1, 0],
            [2, 8],
        );

        let mut init_loss = 0.0f32;
        let mut final_loss = 0.0f32;
        for step in 0..60 {
            let (_, loss_opt) = model.forward(&x, Some(&y), &mut rng);
            let loss = loss_opt.unwrap();
            let lv = loss.item();
            if step == 0 {
                init_loss = lv;
            }
            final_loss = lv;
            loss.backward();
            clip_grad_norm(&model.named_parameters(), 1.0);
            opt.step();
            opt.zero_grad();
        }
        assert!(
            final_loss < init_loss * 0.15 && final_loss < 0.35,
            "Config {idx_cfg} failed to overfit: init_loss={init_loss:.4}, final_loss={final_loss:.4}"
        );
    }
}

#[test]
fn checkpoint_save_resume_continuity_and_generation() {
    let dev = B::default_device();
    let cfg = GPTConfig {
        block_size: 8,
        vocab_size: 16,
        n_layer: 2,
        n_head: 2,
        n_kv_head: Some(1),
        qk_head_dim: Some(8),
        v_head_dim: Some(12),
        n_embd: 24,
        mlp_hidden_dims: Some(vec![36, 18]),
        dropout: 0.0,
        bias: false,
        ..GPTConfig::default()
    };

    let mut rng_a = Rng::seed_from_u64(777);
    let model_a = GPT::<B>::new(dev, cfg.clone(), &mut rng_a).unwrap();
    let mut opt_a = model_a.configure_optimizers(0.1, 3e-3, (0.9, 0.95));

    let x = IntTensor::<B>::from_slice(&dev, &[0, 1, 2, 3, 4, 5, 6, 7], [1, 8]);
    let y = IntTensor::<B>::from_slice(&dev, &[1, 2, 3, 4, 5, 6, 7, 8], [1, 8]);

    for _ in 0..5 {
        let (_, l) = model_a.forward(&x, Some(&y), &mut rng_a);
        l.unwrap().backward();
        opt_a.step();
        opt_a.zero_grad();
    }

    // Save checkpoint at step 5
    let ckpt_path = std::env::temp_dir().join("nanogpt_rust_test_ckpt.ngpt");
    let tcfg = TrainConfig::default();
    save_checkpoint(
        &ckpt_path,
        &model_a.config,
        &tcfg,
        5,
        1.23,
        &model_a.state_dict(),
        &opt_a.state_dict(),
    )
    .unwrap();

    // Continue model_a for 3 more steps
    let mut losses_a = Vec::new();
    for _ in 0..3 {
        let (_, l) = model_a.forward(&x, Some(&y), &mut rng_a);
        let l = l.unwrap();
        losses_a.push(l.item());
        l.backward();
        opt_a.step();
        opt_a.zero_grad();
    }

    // Load into brand-new model_b + opt_b and run the exact same 3 steps
    let loaded = load_checkpoint(&ckpt_path).unwrap();
    let _ = std::fs::remove_file(&ckpt_path);
    assert_eq!(loaded.header.iter_num, 5);
    assert_eq!(loaded.header.model_args, cfg);

    let mut rng_b = Rng::seed_from_u64(999);
    let mut model_b = GPT::<B>::new(dev, loaded.header.model_args, &mut rng_b).unwrap();
    model_b.load_state_dict(&loaded.model_state).unwrap();
    let mut opt_b = model_b.configure_optimizers(0.1, 3e-3, (0.9, 0.95));
    opt_b.load_state_dict(&loaded.optimizer_state).unwrap();

    let mut losses_b = Vec::new();
    for _ in 0..3 {
        let (_, l) = model_b.forward(&x, Some(&y), &mut rng_b);
        let l = l.unwrap();
        losses_b.push(l.item());
        l.backward();
        opt_b.step();
        opt_b.zero_grad();
    }

    for (la, lb) in losses_a.iter().zip(losses_b.iter()) {
        assert!((la - lb).abs() < 1e-6, "Resume drift: {la} vs {lb}");
    }

    // Verify crop_block_size + generate beyond block_size (tests context cropping!)
    model_b.crop_block_size(5);
    assert_eq!(model_b.config.block_size, 5);
    let generated = model_b.generate(
        &[vec![0, 1, 2]],
        GenerateConfig {
            max_new_tokens: 10,
            temperature: 0.8,
            top_k: Some(5),
        },
        &mut rng_b,
    );
    assert_eq!(generated.len(), 1);
    assert_eq!(generated[0].len(), 13);
    assert!(generated[0].iter().all(|&tok| (tok as usize) < 16));

    // Also verify state_dict keys are deterministic BTreeMap
    let sd: BTreeMap<_, _> = model_b.state_dict();
    assert_eq!(sd["transformer.wpe.weight"].shape, vec![5, 24]);
}
