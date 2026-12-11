use std::{
    hint::black_box,
    path::Path,
    sync::{Arc, OnceLock},
    time::Instant,
};

use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    toktrie::{InferenceCapabilities, SimpleVob, TokEnv, TokTrie, TokenizerEnv},
    Matcher, ParserFactory,
};
use llguidance_scheme3::{
    load_trusted_permutation, BytePermutation, MixedArtifact, MixedTokenizerEnv,
};
use serde_json::{json, Value};
use toktrie_hf_tokenizers::{ByteTokenizer, ByteTokenizerEnv};

const SOURCE: &str = "/home/administrator/Constrained-Decoding2/mixed-tokenizer/artifacts/t03/source-qwen38-27b/tokenizer.json";
const VOCAB: u32 = 248320;
const MASK_REPS: usize = 32;
const TOKEN_REPS: usize = 128;

struct Fixture {
    env: MixedTokenizerEnv,
    native: &'static TokEnv,
    permutation: BytePermutation,
    artifact: MixedArtifact,
    artifact_load_ms: f64,
    env_build_ms: f64,
    binding_ms: f64,
}

static NATIVE: OnceLock<TokEnv> = OnceLock::new();

fn native(artifact: &MixedArtifact) -> &'static TokEnv {
    NATIVE.get_or_init(|| {
        let mut tokenizer = ByteTokenizer::from_file(SOURCE).unwrap();
        tokenizer.set_eos_tokens(&[248046, 248044]);
        let special_ids = artifact.special_ids();
        let eos_tokens = tokenizer.eos_tokens();
        let mut info = tokenizer.tokrx_info();
        let mut token_bytes = tokenizer.token_bytes();
        for id in artifact.added_ids() {
            if token_bytes[id as usize].first() == Some(&0xff) {
                token_bytes[id as usize].remove(0);
            }
        }
        while token_bytes.len() < VOCAB as usize {
            let mut name = format!(".<[{}]>", token_bytes.len()).into_bytes();
            name[0] = 0xff;
            token_bytes.push(name);
        }
        info.vocab_size = VOCAB;
        let trie = TokTrie::from(&info, &token_bytes)
            .with_out_of_band_special_tokens(&special_ids)
            .with_eos_tokens(&eos_tokens);
        Arc::new(ByteTokenizerEnv {
            tokenizer,
            tok_trie: trie,
        })
    })
}

fn load(root: &str, profile: &str) -> Fixture {
    let base = format!("{root}/{profile}/trusted-bundle");
    let artifact_path = format!("{base}/runtime/mixed_tokenizer.json");
    let started = Instant::now();
    let artifact = MixedArtifact::from_path(&artifact_path).unwrap();
    let artifact_load_ms = started.elapsed().as_secs_f64() * 1000.0;
    artifact
        .verify_source_file("tokenizer.json", &std::fs::read(SOURCE).unwrap())
        .unwrap();
    let permutation =
        load_trusted_permutation(format!("{base}/trusted/byte_permutation.json"), &artifact)
            .unwrap();
    let native = native(&artifact);
    let started = Instant::now();
    let env = artifact.clone().into_env().unwrap();
    let env_build_ms = started.elapsed().as_secs_f64() * 1000.0;
    let started = Instant::now();
    let env = env.bind_native(native.clone(), &permutation).unwrap();
    let binding_ms = started.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        artifact.binding().artifact_sha256,
        env.artifact().binding().artifact_sha256
    );
    Fixture {
        env,
        native,
        permutation,
        artifact,
        artifact_load_ms,
        env_build_ms,
        binding_ms,
    }
}

fn matcher_pair(fixture: &Fixture, input: &TopLevelGrammar) -> (Matcher, Matcher) {
    let mut native_factory =
        ParserFactory::new(fixture.native, InferenceCapabilities::default(), &[]).unwrap();
    native_factory.quiet();
    let native = Matcher::new(
        native_factory.create_parser_from_init_default(GrammarInit::Serialized(input.clone())),
    );
    let prepared = fixture
        .env
        .prepare_grammar(input.clone(), ParserLimits::default())
        .unwrap();
    let mixed = fixture.env.create_matcher(prepared).unwrap();
    (native, mixed)
}

fn assert_masks_equal(native: &SimpleVob, mixed: &SimpleVob) {
    for id in 0..VOCAB {
        assert_eq!(
            native.is_allowed(id),
            mixed.is_allowed(id),
            "mask token {id}"
        );
    }
}

fn legal_prefix_states(fixture: &Fixture) -> (Vec<(Matcher, Matcher)>, Value, Value) {
    let input = TopLevelGrammar::from_lark(
        r#"
            %llguidance { "no_forcing": true }
            start: "BEGIN " NAME ": " NUMBER "!"
            NAME: /[A-Z][A-Za-z0-9_]+/
            NUMBER: /[0-9]+/
            %ignore /[\t ]+/
        "#
        .to_string(),
    );
    let document = b"BEGIN A9: \t42!";
    let (mut native, mut mixed) = matcher_pair(fixture, &input);
    let mut states = Vec::new();
    let mut native_stats = Value::Null;
    let mut mixed_stats = Value::Null;
    let mut offset = 0;
    while offset < document.len() {
        let native_mask = native.compute_mask().unwrap();
        let mixed_mask = mixed.compute_mask().unwrap();
        assert_masks_equal(&native_mask, &mixed_mask);
        native_stats = serde_json::to_value(native.last_step_stats().unwrap()).unwrap();
        mixed_stats = serde_json::to_value(mixed.last_step_stats().unwrap()).unwrap();
        let remaining = &document[offset..];
        let mut best = None;
        for id in 0..VOCAB {
            if !native_mask.is_allowed(id) {
                continue;
            }
            let token = fixture.native.tok_trie().token(id);
            if !token.is_empty()
                && remaining.starts_with(token)
                && best.is_none_or(|best_id| {
                    token.len() > fixture.native.tok_trie().token(best_id).len()
                })
            {
                best = Some(id);
            }
        }
        let id = best.expect("legal prefix token");
        let length = fixture.native.tok_trie().token(id).len();
        native.consume_token(id).unwrap();
        mixed.consume_token(id).unwrap();
        offset += length;
        if offset < document.len() {
            states.push((native.clone(), mixed.clone()));
        }
    }
    assert!(!states.is_empty());
    (states, native_stats, mixed_stats)
}

fn summary(mut samples_us: Vec<f64>) -> Value {
    assert!(!samples_us.is_empty());
    samples_us.sort_by(f64::total_cmp);
    let len = samples_us.len();
    json!({
        "samples": len,
        "p50_us": samples_us[len / 2],
        "p95_us": samples_us[(len * 95 / 100).min(len - 1)],
        "mean_us": samples_us.iter().sum::<f64>() / len as f64,
        "min_us": samples_us[0],
        "max_us": samples_us[len - 1],
    })
}

fn parser_stats(fixture: &Fixture) -> (Value, Value) {
    let input = TopLevelGrammar::from_lark(
        "%llguidance { \"no_forcing\": true }\nstart: /[A-Za-z0-9 ]+/".to_string(),
    );
    let (mut native, mut mixed) = matcher_pair(fixture, &input);
    let native_mask = native.compute_mask().unwrap();
    let mixed_mask = mixed.compute_mask().unwrap();
    assert_masks_equal(&native_mask, &mixed_mask);
    (
        serde_json::to_value(native.last_step_stats().unwrap()).unwrap(),
        serde_json::to_value(mixed.last_step_stats().unwrap()).unwrap(),
    )
}

fn mask_performance(fixture: &Fixture) -> Value {
    let (states, _, _) = legal_prefix_states(fixture);
    let (native_stats, mixed_stats) = parser_stats(fixture);
    let mut native_samples = Vec::new();
    let mut mixed_samples = Vec::new();
    for (native, mixed) in &states {
        for repetition in 0..MASK_REPS {
            let mut native_probe = native.clone();
            let mut mixed_probe = mixed.clone();
            if repetition % 2 == 0 {
                let started = Instant::now();
                black_box(native_probe.compute_mask().unwrap());
                native_samples.push(started.elapsed().as_secs_f64() * 1e6);
                let started = Instant::now();
                black_box(mixed_probe.compute_mask().unwrap());
                mixed_samples.push(started.elapsed().as_secs_f64() * 1e6);
            } else {
                let started = Instant::now();
                black_box(mixed_probe.compute_mask().unwrap());
                mixed_samples.push(started.elapsed().as_secs_f64() * 1e6);
                let started = Instant::now();
                black_box(native_probe.compute_mask().unwrap());
                native_samples.push(started.elapsed().as_secs_f64() * 1e6);
            }
        }
    }
    json!({
        "prefix_states": states.len(),
        "repetitions_per_state": MASK_REPS,
        "native": summary(native_samples),
        "mixed": summary(mixed_samples),
        "native_regex_step_stats": native_stats,
        "mixed_regex_step_stats": mixed_stats,
    })
}

fn tokenization_performance(fixture: &Fixture) -> Value {
    let original = vec![b'a'; 256];
    let mixed = fixture.permutation.map_bytes(&original);
    let expected = fixture.native.tokenize_bytes(&original);
    assert_eq!(fixture.env.artifact().encode_segment(&mixed), expected);
    assert_eq!(fixture.env.tokenize_bytes(&mixed), expected);
    let mut native_samples = Vec::new();
    let mut segment_samples = Vec::new();
    let mut whole_samples = Vec::new();
    let mut inverse_samples = Vec::new();
    for _ in 0..TOKEN_REPS {
        let started = Instant::now();
        black_box(fixture.native.tokenize_bytes(black_box(&original)));
        native_samples.push(started.elapsed().as_secs_f64() * 1e6);
        let started = Instant::now();
        black_box(fixture.env.artifact().encode_segment(black_box(&mixed)));
        segment_samples.push(started.elapsed().as_secs_f64() * 1e6);
        let started = Instant::now();
        black_box(fixture.env.tokenize_bytes(black_box(&mixed)));
        whole_samples.push(started.elapsed().as_secs_f64() * 1e6);
        let started = Instant::now();
        black_box(fixture.permutation.unmap_bytes(black_box(&mixed)));
        inverse_samples.push(started.elapsed().as_secs_f64() * 1e6);
    }
    json!({
        "bytes_per_call": original.len(),
        "sample": "one presegmented run of 256 ASCII 'a' bytes",
        "repetitions": TOKEN_REPS,
        "native_canonical": summary(native_samples),
        "mixed_single_segment_bpe": summary(segment_samples),
        "mixed_trusted_whole_buffer": summary(whole_samples),
        "trusted_inverse_translation_only": summary(inverse_samples),
    })
}

#[test]
#[ignore = "release-only benchmark requiring generated P6-P10 artifacts"]
fn write_p6_p10_performance_report() {
    if cfg!(debug_assertions) {
        panic!("run this benchmark with --release");
    }
    let root = std::env::var("SCHEME3_EXTRA_ARTIFACTS")
        .expect("set SCHEME3_EXTRA_ARTIFACTS to the generated P6-P10 root");
    let generation_path = Path::new(&root).join("generation.json");
    let generation: Value =
        serde_json::from_slice(&std::fs::read(generation_path).unwrap()).unwrap();
    let mut profiles = json!({});
    for profile in ["P6", "P7", "P8", "P9", "P10"] {
        let fixture = load(&root, profile);
        let artifact_path = format!("{root}/{profile}/trusted-bundle/runtime/mixed_tokenizer.json");
        let record = json!({
            "artifact_bytes": std::fs::metadata(artifact_path).unwrap().len(),
            "artifact_sha256": fixture.artifact.binding().artifact_sha256,
            "python_clean_build_seconds": generation[profile]["build_seconds"],
            "rust_artifact_load_ms": fixture.artifact_load_ms,
            "rust_env_build_ms": fixture.env_build_ms,
            "rust_binding_ms": fixture.binding_ms,
            "native_trie_stats": fixture.native.tok_trie().trie_stats(),
            "mixed_trie_stats": fixture.env.tok_trie().trie_stats(),
            "mask": mask_performance(&fixture),
            "tokenization": tokenization_performance(&fixture),
        });
        println!("{profile}: {}", serde_json::to_string(&record).unwrap());
        profiles[profile] = record;
    }
    let report = json!({
        "format": "scheme3-performance-v1",
        "release": !cfg!(debug_assertions),
        "vocab_size": VOCAB,
        "method": "no_forcing=true; first mask computation on independently cloned states; clone time excluded; native/mixed order alternated",
        "profiles": profiles,
    });
    let output = Path::new(env!("CARGO_MANIFEST_DIR")).join("reports/performance.json");
    let mut encoded = serde_json::to_vec_pretty(&report).unwrap();
    encoded.push(b'\n');
    std::fs::write(&output, encoded).unwrap();
    println!("wrote {}", output.display());
}
