//! Tests for pure-Rust Google SentencePiece BPE (Gemma/PaLM math-aware tokenizer),
//! `.model` protobuf loader, HuggingFace `tokenizer.json` loader, and `u16`/`u32` datasets.

use std::fs;

use nanogpt_rust::data::{
    prepare_dataset, read_dataset_meta, AnyTokenizer, GoogleSentencePieceTokenizer,
    PrepareTokenizer, SentencePieceConfig, TokenDataset, TokenDtype, Tokenizer, SPIECE_UNDERLINE,
};
use nanogpt_rust::math::Rng;

#[test]
fn single_digit_and_math_operator_isolation() {
    let corpus = concat!(
        "Solve the arithmetic equation carefully.\n",
        "12345 + 67890 = 80235\n",
        "12345 + 67890 = 80235\n",
        "12345 * 2 = 24690\n",
        "3x^2 - 12x + 9 = 0\n",
        "Therefore calculate 987654 - 321098 = 666556.\n",
        "Solve: √(16) + π ≈ 7.14159\n",
        "Solve: \\frac{1}{2} + \\sqrt{9} = 3.5\n",
    )
    .repeat(10);

    let tok = GoogleSentencePieceTokenizer::train(
        &corpus,
        SentencePieceConfig {
            vocab_size: 400,
            split_digits: true,
            math_aware: true,
            byte_fallback: true,
            add_dummy_prefix: false,
            min_pair_freq: 2,
        },
    );

    // 1. Every digit must be its own standalone 1-char token (never merged into "12", "123", etc.)
    let pieces = tok.tokenize_to_pieces("12345 + 67890 = 80235").unwrap();
    let expected = vec![
        "1", "2", "3", "4", "5", "▁", "+", "▁", "6", "7", "8", "9", "0", "▁", "=", "▁", "8", "0",
        "2", "3", "5",
    ];
    assert_eq!(pieces, expected);

    // 2. Tightly packed algebra & LaTeX must keep every digit and math operator isolated
    let alg_pieces = tok.tokenize_to_pieces("3x^2-12x+9=0").unwrap();
    assert_eq!(
        alg_pieces,
        vec!["3", "x", "^", "2", "-", "1", "2", "x", "+", "9", "=", "0"]
    );

    let latex_pieces = tok.tokenize_to_pieces("\\frac{1}{2}+\\sqrt{9}=3.5").unwrap();
    assert!(latex_pieces.contains(&"\\".to_string()));
    assert!(latex_pieces.contains(&"{".to_string()));
    assert!(latex_pieces.contains(&"}".to_string()));
    assert!(latex_pieces.contains(&"+".to_string()));
    assert!(latex_pieces.contains(&"=".to_string()));
    assert!(latex_pieces.contains(&".".to_string()));
    assert!(latex_pieces.iter().all(|p| {
        !(p.len() > 1 && p.chars().any(|c| c.is_ascii_digit()))
    }));

    // 3. Frequent prose words MUST actually learn BPE merges (subwords > 1 char)
    let word_pieces = tok.tokenize_to_pieces("Solve the equation").unwrap();
    assert!(
        word_pieces.iter().any(|p| p.chars().count() > 1),
        "Expected BPE merges on repeated words, got {word_pieces:?}"
    );
}

#[test]
fn lossless_roundtrip_unicode_byte_fallback_and_literal_underline() {
    let train_text = "Hello world! 12 + 34 = 46.\nHello world again!\n".repeat(5);
    let tok = GoogleSentencePieceTokenizer::train(
        &train_text,
        SentencePieceConfig {
            vocab_size: 360,
            ..SentencePieceConfig::default()
        },
    );

    let samples = [
        "Hello world! 12 + 34 = 46.",
        "  leading   multiple   spaces  ",
        "2*(3+4)-5/2 = 11.5\n\tindented line",
        "∑_{i=1}^∞ 1/i^2 = π^2/6 ≈ 1.64493",
        "∀x ∈ ℝ, x^2 ≥ 0 and 𝔼[X] 🚀 日本語",
        &format!("literal {SPIECE_UNDERLINE} underline and spaces 123+456"),
        "",
    ];

    for sample in samples {
        let ids = tok.encode(sample).unwrap();
        let decoded = tok.decode(&ids).unwrap();
        assert_eq!(decoded, sample, "Round-trip failed for: {sample:?}");
    }
}

#[test]
fn special_tokens_encode_and_decode() {
    let tok = GoogleSentencePieceTokenizer::train(
        "calculate 2 + 2 = 4\n".repeat(4).as_str(),
        SentencePieceConfig {
            vocab_size: 350,
            ..SentencePieceConfig::default()
        },
    );

    let ids = tok.encode("<bos>2 + 2 = 4<eos>").unwrap();
    assert_eq!(ids.first().copied(), Some(tok.special_ids.bos_id));
    assert_eq!(ids.last().copied(), Some(tok.special_ids.eos_id));
    // Control tokens are omitted during clean text decoding
    assert_eq!(tok.decode(&ids).unwrap(), "2 + 2 = 4");

    let ids2 = tok.encode_with_special("2 + 2 = 4", true, true).unwrap();
    assert_eq!(ids, ids2);
}

#[test]
fn meta_json_roundtrip_and_prepare_dataset_default() {
    let tmp = std::env::temp_dir().join("nanogpt_sp_test");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let input_path = tmp.join("input.txt");
    let text = "Question: 12 + 34 = 46\nQuestion: 56 + 78 = 134\n".repeat(20);
    fs::write(&input_path, &text).unwrap();

    let stats = prepare_dataset(
        &input_path,
        &tmp,
        PrepareTokenizer::GoogleSentencePiece(SentencePieceConfig {
            vocab_size: 360,
            ..SentencePieceConfig::default()
        }),
    )
    .unwrap();
    assert_eq!(stats.tokenizer_type, "google_sentencepiece");
    assert_eq!(stats.token_dtype, TokenDtype::U16);

    let meta_info = read_dataset_meta(tmp.join("meta.json")).unwrap().unwrap();
    assert_eq!(meta_info.vocab_size, stats.vocab_size);
    assert_eq!(meta_info.tokenizer_type, "google_sentencepiece");

    let loaded = AnyTokenizer::from_meta_file(tmp.join("meta.json")).unwrap();
    assert_eq!(loaded.vocab_size(), stats.vocab_size);
    let ids = loaded.encode("Question: 99 + 1 = 100").unwrap();
    assert_eq!(loaded.decode(&ids).unwrap(), "Question: 99 + 1 = 100");

    let _ = fs::remove_dir_all(&tmp);
}

// --- Helper protobuf encoder for testing real Google SentencePiece .model wire format ---
fn pb_write_varint(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut b = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            b |= 0x80;
        }
        out.push(b);
        if val == 0 {
            break;
        }
    }
}

fn pb_write_tag(out: &mut Vec<u8>, field: u32, wire: u8) {
    pb_write_varint(out, ((field as u64) << 3) | (wire as u64));
}

fn pb_write_bytes(out: &mut Vec<u8>, field: u32, bytes: &[u8]) {
    pb_write_tag(out, field, 2);
    pb_write_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn pb_encode_piece(piece: &str, score: f32, ptype: u64) -> Vec<u8> {
    let mut m = Vec::new();
    pb_write_bytes(&mut m, 1, piece.as_bytes());
    pb_write_tag(&mut m, 2, 5);
    m.extend_from_slice(&score.to_le_bytes());
    pb_write_tag(&mut m, 3, 0);
    pb_write_varint(&mut m, ptype);
    m
}

#[test]
fn loads_binary_google_sentencepiece_protobuf_model() {
    let mut proto = Vec::new();
    let entries: &[(&str, f32, u64)] = &[
        ("<pad>", 0.0, 3),
        ("<eos>", 0.0, 3),
        ("<bos>", 0.0, 3),
        ("<unk>", 0.0, 2),
        ("▁", 0.0, 1),
        ("h", 0.0, 1),
        ("i", 0.0, 1),
        ("+", 0.0, 1),
        ("1", 0.0, 1),
        ("2", 0.0, 1),
        ("▁h", -1.0, 1),
        ("▁hi", -2.0, 1),
    ];
    for &(p, s, t) in entries {
        let msg = pb_encode_piece(p, s, t);
        pb_write_bytes(&mut proto, 1, &msg);
    }

    // TrainerSpec (field 2): split_digits=true (25), byte_fallback=false (35)
    let mut trainer = Vec::new();
    pb_write_tag(&mut trainer, 25, 0);
    pb_write_varint(&mut trainer, 1);
    pb_write_tag(&mut trainer, 35, 0);
    pb_write_varint(&mut trainer, 0);
    pb_write_bytes(&mut proto, 2, &trainer);

    // NormalizerSpec (field 3): add_dummy_prefix=false (3)
    let mut norm = Vec::new();
    pb_write_tag(&mut norm, 3, 0);
    pb_write_varint(&mut norm, 0);
    pb_write_bytes(&mut proto, 3, &norm);

    let tok = GoogleSentencePieceTokenizer::from_sentencepiece_model_bytes(&proto).unwrap();
    assert_eq!(tok.vocab_size(), entries.len());
    assert!(tok.config.split_digits);
    assert!(!tok.config.add_dummy_prefix);

    let pieces = tok.tokenize_to_pieces(" hi 12+1").unwrap();
    assert_eq!(pieces, vec!["▁hi", "▁", "1", "2", "+", "1"]);
    let ids = tok.encode(" hi 12+1").unwrap();
    assert_eq!(tok.decode(&ids).unwrap(), " hi 12+1");
}

#[test]
fn loads_huggingface_gemma_tokenizer_json() {
    let tmp = std::env::temp_dir().join("nanogpt_hf_gemma_tok.json");
    let json = r#"{
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": true},
            {"id": 1, "content": "<eos>", "special": true},
            {"id": 2, "content": "<bos>", "special": true},
            {"id": 3, "content": "<unk>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "byte_fallback": true,
            "vocab": {
                "<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3,
                "<0x41>": 4,
                "▁": 5, "a": 6, "d": 7, "+": 8, "1": 9, "2": 10,
                "ad": 11, "add": 12
            },
            "merges": [
                "a d",
                ["ad", "d"]
            ]
        }
    }"#;
    fs::write(&tmp, json).unwrap();

    let tok = GoogleSentencePieceTokenizer::from_model_file(&tmp).unwrap();
    let _ = fs::remove_file(&tmp);

    let pieces = tok.tokenize_to_pieces("add 12+1").unwrap();
    assert_eq!(pieces, vec!["add", "▁", "1", "2", "+", "1"]);
    let ids = tok.encode("add 12+1").unwrap();
    assert_eq!(tok.decode(&ids).unwrap(), "add 12+1");
}

#[test]
fn u32_token_dataset_supports_256k_gemma_vocab_ids() {
    assert_eq!(TokenDtype::for_vocab_size(65_536), TokenDtype::U16);
    assert_eq!(TokenDtype::for_vocab_size(256_000), TokenDtype::U32);

    let tmp = std::env::temp_dir().join("nanogpt_u32_test.bin");
    let tokens: Vec<u32> = vec![2, 100_000, 200_000, 255_999, 42, 1, 70_000, 123_456];
    let mut raw = Vec::with_capacity(tokens.len() * 4);
    for &t in &tokens {
        raw.extend_from_slice(&t.to_le_bytes());
    }
    fs::write(&tmp, &raw).unwrap();

    let ds = TokenDataset::open_with_dtype(&tmp, TokenDtype::U32).unwrap();
    let _ = fs::remove_file(&tmp);
    assert_eq!(ds.len(), tokens.len());
    assert_eq!(ds.dtype(), TokenDtype::U32);

    let mut rng = Rng::seed_from_u64(1);
    let (x, y) = ds.get_batch(2, 4, &mut rng);
    assert_eq!(x.len(), 8);
    assert_eq!(y.len(), 8);
    assert!(x.iter().chain(y.iter()).all(|t| tokens.contains(t)));
}
