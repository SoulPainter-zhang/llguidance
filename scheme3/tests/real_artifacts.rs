use std::{collections::BTreeMap, path::Path, sync::OnceLock};

use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    earley::SlicedBiasComputer,
    toktrie::{InferenceCapabilities, SimpleVob, TokEnv, TokenizerEnv},
    Constraint, Matcher, ParserFactory,
};
use llguidance_scheme3::{
    load_trusted_permutation, BytePermutation, MixedArtifact, MixedTokenizerEnv,
    PreparedMixedGrammar,
};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde_json::json;
use toktrie_hf_tokenizers::ByteTokenizer;

const ROOT: &str = "/home/administrator/Constrained-Decoding2/mixed-tokenizer/artifacts/t03";
const SOURCE: &str = "/home/administrator/Constrained-Decoding2/mixed-tokenizer/artifacts/t03/source-qwen38-27b/tokenizer.json";

struct Fixture {
    env: MixedTokenizerEnv,
    native: &'static TokEnv,
    permutation: BytePermutation,
}

static NATIVE: OnceLock<TokEnv> = OnceLock::new();
static P4: OnceLock<Fixture> = OnceLock::new();
static P6: OnceLock<Fixture> = OnceLock::new();

fn native(_artifact: &MixedArtifact) -> &'static TokEnv {
    NATIVE.get_or_init(|| {
        let mut tokenizer = ByteTokenizer::from_file(SOURCE).unwrap();
        tokenizer.set_eos_tokens(&[248046, 248044]);
        // This is the same stock HF construction used by llguidance.hf.from_tokenizer.
        tokenizer.into_tok_env(Some(248320)).unwrap()
    })
}

fn load_fixture_paths(artifact_path: String, mapping_path: String) -> Fixture {
    let artifact = MixedArtifact::from_path(artifact_path).unwrap();
    artifact
        .verify_source_file("tokenizer.json", &std::fs::read(SOURCE).unwrap())
        .unwrap();
    let permutation = load_trusted_permutation(mapping_path, &artifact).unwrap();
    let native = native(&artifact);
    let env = artifact
        .bind_native_tokenizer_json(&std::fs::read(SOURCE).unwrap(), &permutation)
        .unwrap();
    Fixture {
        env,
        native,
        permutation,
    }
}

fn load_fixture(profile: &str) -> Fixture {
    let base = format!("{ROOT}/e2e/{profile}");
    load_fixture_paths(
        format!("{base}/service/tokenizer/mixed_tokenizer.json"),
        format!("{base}/trusted-bundle/trusted/byte_permutation.json"),
    )
}

fn load_generated_fixture(profile: &str) -> Fixture {
    let root = std::env::var("SCHEME3_EXTRA_ARTIFACTS").expect(
        "set SCHEME3_EXTRA_ARTIFACTS after running scheme3/tests/generate_extra_profiles.py",
    );
    let base = format!("{root}/{profile}/trusted-bundle");
    load_fixture_paths(
        format!("{base}/runtime/mixed_tokenizer.json"),
        format!("{base}/trusted/byte_permutation.json"),
    )
}

fn fixture(profile: &str) -> &'static Fixture {
    let slot = match profile {
        "P4" => &P4,
        "P6" => &P6,
        _ => panic!("unknown profile"),
    };
    slot.get_or_init(|| load_fixture(profile))
}

#[test]
fn real_p4_p6_artifacts_bind_and_tokenize() {
    let mut expected_special = None;
    for profile in ["P4", "P6"] {
        let fixture = fixture(profile);
        let artifact = fixture.env.artifact();
        let native = fixture.native;
        let mixed_trie = fixture.env.tok_trie();
        let native_trie = native.tok_trie();
        let special_ids = artifact.special_ids();
        if let Some(expected) = &expected_special {
            assert_eq!(&special_ids, expected);
        } else {
            expected_special = Some(special_ids.clone());
        }
        assert_eq!(artifact.model_vocab_size(), 248320);
        assert_eq!(mixed_trie.vocab_size(), native_trie.vocab_size());
        assert!(!mixed_trie.uses_in_band_special_tokens());
        assert!(native_trie.uses_in_band_special_tokens());
        assert_eq!(mixed_trie.eos_tokens(), native_trie.eos_tokens());
        assert_eq!(mixed_trie.info().tok_eos, native_trie.info().tok_eos);
        assert_eq!(
            mixed_trie.info().tok_end_of_turn,
            native_trie.info().tok_end_of_turn
        );
        assert!(fixture.env.tokenize_is_canonical());
        let bound_native = fixture.env.canonical_native_env().unwrap();
        assert!(!bound_native.tok_trie().uses_in_band_special_tokens());
        assert_eq!(
            bound_native.tok_trie().eos_tokens(),
            native_trie.eos_tokens()
        );
        for &id in &special_ids {
            assert!(bound_native.tok_trie().is_special_token(id));
        }

        let mut found_ordinary_ff = false;
        for id in 0..artifact.model_vocab_size() {
            if !artifact.is_special_id(id)
                && artifact
                    .token_bytes(id)
                    .ok()
                    .is_some_and(|bytes| bytes.first() == Some(&0xff))
            {
                assert!(!mixed_trie.is_special_token(id));
                found_ordinary_ff = true;
                break;
            }
        }
        assert!(found_ordinary_ff);
        for &id in artifact.control_ids("generation_eos").unwrap() {
            assert!(mixed_trie.is_special_token(id));
            assert!(native_trie.is_special_token(id));
        }

        for segment in [
            b"Hello".as_slice(),
            b" world".as_slice(),
            b"!".as_slice(),
            b"{".as_slice(),
            b"\"".as_slice(),
            b"name".as_slice(),
            b":".as_slice(),
            b"12".as_slice(),
            "é".as_bytes(),
            "中文".as_bytes(),
        ] {
            let expected = native.tokenize_bytes(segment);
            let actual = artifact.encode_segment(&fixture.permutation.map_bytes(segment));
            assert_eq!(actual, expected, "{profile} segment {segment:?}");
        }

        for document in ["Hello world!", "{\"name\":\"A\",\"n\":12}", "中文 é"] {
            let mixed = fixture.permutation.map_bytes(document.as_bytes());
            assert_eq!(
                fixture.env.tokenize_bytes(&mixed),
                native.tokenize_bytes(document.as_bytes()),
                "{profile} document {document:?}"
            );
            assert_eq!(
                bound_native.tokenize_bytes(document.as_bytes()),
                native.tokenize_bytes(document.as_bytes()),
                "{profile} bound native document {document:?}"
            );
        }
    }
    assert!(Path::new(SOURCE).is_file());
}

fn assert_mask_eq(native: &SimpleVob, mixed: &SimpleVob, context: &str) {
    assert_eq!(native.len(), mixed.len(), "mask length: {context}");
    if native.as_slice() == mixed.as_slice() {
        return;
    }
    for id in 0..native_trie_vocab() as u32 {
        assert_eq!(
            native.is_allowed(id),
            mixed.is_allowed(id),
            "mask mismatch for token {id}: {context}"
        );
    }
    panic!("mask mismatch outside native vocabulary: {context}");
}

fn native_trie_vocab() -> usize {
    248320
}

fn token_prefix_index() -> &'static Vec<Vec<u32>> {
    static INDEX: OnceLock<Vec<Vec<u32>>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let native = NATIVE.get().expect("native tokenizer initialized");
        let mut buckets = vec![Vec::new(); 256];
        for id in 0..native_trie_vocab() as u32 {
            if let Some(&first) = native.tok_trie().token(id).first() {
                buckets[first as usize].push(id);
            }
        }
        buckets
    })
}

fn native_matcher_without_forcing(fixture: &Fixture, input: &TopLevelGrammar) -> Matcher {
    // Stock LLMatcher uses the native general slicer and canonical forced-prefix
    // tokenization. The historical full-language/no-forcing oracle is no longer
    // the deployment parity target.
    let mut factory = ParserFactory::new(
        fixture.native,
        InferenceCapabilities::default(),
        &SlicedBiasComputer::general_slices(),
    )
    .unwrap();
    factory.quiet();
    Matcher::new(factory.create_parser(input.clone()))
}

fn matcher_pair(fixture: &Fixture, input: &TopLevelGrammar) -> (Matcher, Matcher) {
    let native = native_matcher_without_forcing(fixture, input);
    let prepared = fixture
        .env
        .prepare_grammar(input.clone(), ParserLimits::default())
        .unwrap();
    let encoded = prepared.export_deployment_json().unwrap();
    let service = fixture.env.artifact().clone().into_env().unwrap();
    assert!(!service.tokenize_is_canonical());
    let imported =
        PreparedMixedGrammar::import_deployment_json(&encoded, service.binding()).unwrap();
    let mixed = service.create_deployed_matcher(imported).unwrap();
    (native, mixed)
}

fn compare_masks(native: &mut Matcher, mixed: &mut Matcher, context: &str) -> bool {
    let a = native.compute_mask();
    let b = mixed.compute_mask();
    assert_eq!(
        a.is_ok(),
        b.is_ok(),
        "mask availability: {context}; native_error={:?}; mixed_error={:?}",
        native.get_error(),
        mixed.get_error()
    );
    match (a, b) {
        (Ok(a), Ok(b)) => {
            assert_mask_eq(&a, &b, context);
            true
        }
        (Err(_), Err(_)) => false,
        _ => unreachable!(),
    }
}

fn assert_document(fixture: &Fixture, input: &TopLevelGrammar, document: &str) {
    let (mut native, mut mixed) = matcher_pair(fixture, input);
    let bytes = document.as_bytes();
    let mut offset = 0;
    let mut ids = Vec::new();
    while offset < bytes.len() {
        assert!(compare_masks(
            &mut native,
            &mut mixed,
            &format!("document offset {offset}")
        ));
        let mask = native.compute_mask().unwrap();
        let remaining = &bytes[offset..];
        let canonical = fixture.native.tokenize_bytes(remaining);
        let canonical_id = canonical.first().copied().filter(|&id| {
            let token = fixture.native.tok_trie().token(id);
            mask.is_allowed(id) && !token.is_empty() && remaining.starts_with(token)
        });
        let special_id = fixture
            .native
            .tok_trie()
            .get_special_tokens()
            .into_iter()
            .find(|&id| {
                mask.is_allowed(id) && remaining.starts_with(fixture.native.tok_trie().token(id))
            });
        let id = canonical_id.or(special_id).unwrap_or_else(|| {
            let mut best = None;
            for &id in &token_prefix_index()[remaining[0] as usize] {
                if !mask.is_allowed(id) {
                    continue;
                }
                let token = fixture.native.tok_trie().token(id);
                if token.is_empty() || !remaining.starts_with(token) {
                    continue;
                }
                if best.is_none_or(|best_id| {
                    token.len() > fixture.native.tok_trie().token(best_id).len()
                }) {
                    best = Some(id);
                }
            }
            best.unwrap_or_else(|| {
                panic!(
                    "no legal token at byte {offset}; remaining={:?}; parser={}",
                    remaining,
                    fixture.native.tok_trie().tokens_dbg(&ids)
                )
            })
        });
        let token_len = fixture.native.tok_trie().token(id).len();
        native.consume_token(id).unwrap();
        mixed.consume_token(id).unwrap();
        assert_eq!(
            native.is_accepting().unwrap(),
            mixed.is_accepting().unwrap()
        );
        ids.push(id);
        offset += token_len;
        if ids.len() == 1 {
            native.reset().unwrap();
            mixed.reset().unwrap();
            assert!(compare_masks(&mut native, &mut mixed, "reset prefix"));
            native.consume_token(ids[0]).unwrap();
            mixed.consume_token(ids[0]).unwrap();
            compare_masks(&mut native, &mut mixed, "reset replay");
        }
        if ids.len() == 3 {
            native.rollback(1).unwrap();
            mixed.rollback(1).unwrap();
            assert!(compare_masks(
                &mut native,
                &mut mixed,
                "mid-document rollback"
            ));
            native.consume_token(ids[2]).unwrap();
            mixed.consume_token(ids[2]).unwrap();
            compare_masks(&mut native, &mut mixed, "mid-document replay");
        }
    }
    let native_output = fixture.native.tok_trie().decode(&ids);
    let mixed_output = fixture.env.tok_trie().decode(&ids);
    assert_eq!(
        fixture.permutation.unmap_bytes(&mixed_output),
        native_output,
        "trusted mixed decode must reproduce oracle output"
    );
    assert_eq!(native_output, document.as_bytes());
    let can_extend = compare_masks(&mut native, &mut mixed, "document end");
    if can_extend && ids.len() >= 2 {
        native.rollback(2).unwrap();
        mixed.rollback(2).unwrap();
        assert!(compare_masks(&mut native, &mut mixed, "rollback"));
        for &id in &ids[ids.len() - 2..] {
            native.consume_token(id).unwrap();
            mixed.consume_token(id).unwrap();
        }
        compare_masks(&mut native, &mut mixed, "rollback replay");
    }
}

#[test]
fn real_json_lark_masks_rollback_and_reset_match() {
    let json = TopLevelGrammar::from_json_schema(json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "pattern": "^[A-Za-z0-9 é中文-]+$"},
            "code": {"type": "string", "pattern": "^[a-z0-9\\\\\\\"\\n-]+$"},
            "n": {"type": "number", "multipleOf": 3}
        },
        "required": ["name", "code", "n"],
        "additionalProperties": false
    }));
    let json_document = r#"{"name":"Aé中文-9","code":"a0\n\\\"","n":12}"#;
    serde_json::from_str::<serde_json::Value>(json_document).unwrap();
    let lark = TopLevelGrammar::from_lark(
        r#"
            start: "BEGIN " NAME ": " NUMBER "!"
            NAME: /[A-Z][A-Za-z0-9_]+/
            NUMBER: /[0-9]+/
            %ignore /[\t ]+/
        "#
        .to_string(),
    );
    for profile in ["P4", "P6"] {
        let fixture = fixture(profile);
        assert_document(fixture, &json, json_document);
        assert_document(fixture, &lark, "BEGIN A9: \t42!");
    }
}

#[test]
fn bounded_forced_suffix_regressions() {
    let fixture = fixture("P6");
    let cases = vec![
        (
            json!({"type":"string", "minLength":1, "enum":["a", "abc", "é猫"]}),
            r#""abc""#.to_string(),
        ),
        (
            json!({"type":"object", "minProperties":1, "maxProperties":3,
                   "patternProperties":{"^k_[A-Za-z0-9]{1,8}$":{"type":"boolean"}},
                   "additionalProperties":false}),
            r#"{"k_CTIELRTS":true}"#.to_string(),
        ),
        (
            json!({"type":"object", "maxProperties":3,
                   "patternProperties":{"^num_[A-Za-z0-9]{1,3}$":{"enum":[1,2]}}}),
            r#"{"num_sg":1,"num_x":2}"#.to_string(),
        ),
        (
            json!({"type":"object", "additionalProperties":false,
                   "properties":{"name":{"type":"string", "enum":["Ada"]},
                                 "note":{"type":"string", "maxLength":16}},
                   "required":["name"]}),
            r#"{"name":"Ada","note":"acios pigeonVI庆幸"}"#.to_string(),
        ),
        (
            json!({"type":"object", "maxProperties":3,
                   "patternProperties":{"^count[0-9]{1,8}$":{"enum":[2,5]}}}),
            r#"{"count09683288":2}"#.to_string(),
        ),
        (
            json!({"type":"array", "maxItems":3,
                   "items":{"type":"integer", "minimum":-10, "maximum":10},
                   "x-guidance":{"item_separator":"\\s*;\\s*", "whitespace_flexible":false}}),
            "[1;2]".to_string(),
        ),
    ];
    for (schema, document) in cases {
        assert_document(
            &fixture,
            &TopLevelGrammar::from_json_schema(schema),
            &document,
        );
    }
}

#[test]
fn real_non_strict_open_world_forced_transport_and_closed_rejection_match() {
    let input = TopLevelGrammar::from_json_schema(json!({
        "type": "object",
        "properties": {
            "nested": {
                "type": "object",
                "properties": {
                    "open": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                        "required": ["x"]
                    },
                    "closed": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                        "required": ["x"],
                        "additionalProperties": false
                    }
                },
                "required": ["open", "closed"]
            }
        },
        "required": ["nested"]
    }));
    let document =
        r#"{"nested":{"open":{"x":1,"extra":2},"closed":{"x":3},"extra":4},"root_extra":5}"#;
    let invalid = r#"{"nested":{"open":{"x":1,"extra":2},"closed":{"x":3,"extra":9},"extra":4},"root_extra":5}"#;
    let expected = vec![
        4754, 57267, 21624, 2428, 21624, 87, 763, 16, 1288, 15006, 763, 17, 49471, 32958, 21624,
        87, 763, 18, 49471, 15006, 763, 19, 49471, 2794, 30812, 763, 20, 92,
    ];
    for profile in ["P4", "P6"] {
        let fixture = fixture(profile);
        assert_eq!(fixture.native.tokenize_bytes(document.as_bytes()), expected);
        assert_eq!(
            fixture
                .env
                .tokenize_bytes(&fixture.permutation.map_bytes(document.as_bytes())),
            expected
        );
        let (mut native, mut mixed) = matcher_pair(fixture, &input);
        for (index, &token) in expected.iter().enumerate() {
            assert!(compare_masks(
                &mut native,
                &mut mixed,
                &format!("{profile} open-world canonical path index {index}")
            ));
            let native_result = native.consume_token(token);
            let mixed_result = mixed.consume_token(token);
            assert_eq!(native_result.is_ok(), mixed_result.is_ok());
            native_result.unwrap();
            mixed_result.unwrap();
        }
        assert!(native.is_accepting().unwrap());
        assert!(mixed.is_accepting().unwrap());
        compare_masks(&mut native, &mut mixed, "open-world document end");
        assert_eq!(
            fixture.native.tok_trie().decode(&expected),
            document.as_bytes()
        );
        assert_eq!(
            fixture
                .permutation
                .unmap_bytes(&fixture.env.tok_trie().decode(&expected)),
            document.as_bytes()
        );

        let invalid_ids = fixture.native.tokenize_bytes(invalid.as_bytes());
        assert!(invalid_ids.len() > expected.len());
        let (mut native_invalid, mut mixed_invalid) = matcher_pair(fixture, &input);
        let native_valid = native_invalid.validate_tokens(&invalid_ids).unwrap();
        let mixed_valid = mixed_invalid.validate_tokens(&invalid_ids).unwrap();
        assert_eq!(native_valid, mixed_valid);
        assert!(native_valid < invalid_ids.len());
        native_invalid.reset().unwrap();
        mixed_invalid.reset().unwrap();
        let mut consumed = 0;
        for &token in &invalid_ids {
            compare_masks(
                &mut native_invalid,
                &mut mixed_invalid,
                "closed-extra prefix",
            );
            let native_result = native_invalid.consume_token(token);
            let mixed_result = mixed_invalid.consume_token(token);
            assert_eq!(native_result.is_ok(), mixed_result.is_ok());
            if native_result.is_err() {
                break;
            }
            consumed += 1;
        }
        assert!(consumed < invalid_ids.len());

        // A pure arbitrary object has no required/property forcing to witness.
        // It must retain the old static recursive path and never touch the
        // structured-open witness state cap.
        let shorthand = TopLevelGrammar::from_json_schema(json!({"type": "object"}));
        let shorthand_document = r#"{"自由":[1,true,null],"x":"é"}"#;
        let shorthand_ids = fixture.native.tokenize_bytes(shorthand_document.as_bytes());
        assert_eq!(
            fixture
                .env
                .tokenize_bytes(&fixture.permutation.map_bytes(shorthand_document.as_bytes())),
            shorthand_ids
        );
        let (mut native_short, mut mixed_short) = matcher_pair(fixture, &shorthand);
        for &token in &shorthand_ids {
            assert!(compare_masks(
                &mut native_short,
                &mut mixed_short,
                "arbitrary shorthand path"
            ));
            let native_result = native_short.consume_token(token);
            let mixed_result = mixed_short.consume_token(token);
            assert_eq!(native_result.is_ok(), mixed_result.is_ok());
            native_result.unwrap();
            mixed_result.unwrap();
        }
        assert!(native_short.is_accepting().unwrap());
        assert!(mixed_short.is_accepting().unwrap());
        assert_eq!(
            fixture.native.tok_trie().decode(&shorthand_ids),
            shorthand_document.as_bytes()
        );
        assert_eq!(
            fixture
                .permutation
                .unmap_bytes(&fixture.env.tok_trie().decode(&shorthand_ids)),
            shorthand_document.as_bytes()
        );
        compare_masks(
            &mut native_short,
            &mut mixed_short,
            "arbitrary shorthand end",
        );

        let array_items = TopLevelGrammar::from_json_schema(json!({
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"]
            }
        }));
        let array_document = r#"[{"x":1,"extra":2}]"#;
        let array_ids = vec![58, 4754, 87, 763, 16, 1288, 15006, 763, 17, 24634];
        assert_eq!(
            fixture.native.tokenize_bytes(array_document.as_bytes()),
            array_ids
        );
        assert_eq!(
            fixture
                .env
                .tokenize_bytes(&fixture.permutation.map_bytes(array_document.as_bytes())),
            array_ids
        );
        let (mut native_array, mut mixed_array) = matcher_pair(fixture, &array_items);
        for (index, &token) in array_ids.iter().enumerate() {
            assert!(compare_masks(
                &mut native_array,
                &mut mixed_array,
                &format!("{profile} array-items open-extra index {index}")
            ));
            let native_result = native_array.consume_token(token);
            let mixed_result = mixed_array.consume_token(token);
            assert_eq!(native_result.is_ok(), mixed_result.is_ok());
            native_result.unwrap();
            mixed_result.unwrap();
        }
        assert!(native_array.is_accepting().unwrap());
        assert!(mixed_array.is_accepting().unwrap());
        assert_eq!(
            fixture.native.tok_trie().decode(&array_ids),
            array_document.as_bytes()
        );
        assert_eq!(
            fixture
                .permutation
                .unmap_bytes(&fixture.env.tok_trie().decode(&array_ids)),
            array_document.as_bytes()
        );
        compare_masks(
            &mut native_array,
            &mut mixed_array,
            "array-items open-extra end",
        );

        let strict_array_items = TopLevelGrammar::from_json_schema(json!({
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
                "additionalProperties": false
            }
        }));
        let strict_document = r#"[{"x":1}]"#;
        let strict_ids = vec![58, 4754, 87, 763, 16, 24634];
        assert_eq!(
            fixture.native.tokenize_bytes(strict_document.as_bytes()),
            strict_ids
        );
        assert_eq!(
            fixture
                .env
                .tokenize_bytes(&fixture.permutation.map_bytes(strict_document.as_bytes())),
            strict_ids
        );
        let (mut native_strict, mut mixed_strict) = matcher_pair(fixture, &strict_array_items);
        for (index, &token) in strict_ids.iter().enumerate() {
            assert!(compare_masks(
                &mut native_strict,
                &mut mixed_strict,
                &format!("{profile} strict array-items required-x index {index}")
            ));
            let native_result = native_strict.consume_token(token);
            let mixed_result = mixed_strict.consume_token(token);
            assert_eq!(native_result.is_ok(), mixed_result.is_ok());
            native_result.unwrap();
            mixed_result.unwrap();
        }
        assert!(native_strict.is_accepting().unwrap());
        assert!(mixed_strict.is_accepting().unwrap());
        assert_eq!(
            fixture.native.tok_trie().decode(&strict_ids),
            strict_document.as_bytes()
        );
        assert_eq!(
            fixture
                .permutation
                .unmap_bytes(&fixture.env.tok_trie().decode(&strict_ids)),
            strict_document.as_bytes()
        );
        compare_masks(
            &mut native_strict,
            &mut mixed_strict,
            "strict array-items valid end",
        );

        let (mut native_strict, mut mixed_strict) = matcher_pair(fixture, &strict_array_items);
        let native_valid = native_strict.validate_tokens(&array_ids).unwrap();
        let mixed_valid = mixed_strict.validate_tokens(&array_ids).unwrap();
        assert_eq!(native_valid, mixed_valid);
        assert!(native_valid < array_ids.len());
        native_strict.reset().unwrap();
        mixed_strict.reset().unwrap();
        let mut strict_consumed = 0;
        for &token in &array_ids {
            compare_masks(
                &mut native_strict,
                &mut mixed_strict,
                "strict array-items extra prefix",
            );
            let native_result = native_strict.consume_token(token);
            let mixed_result = mixed_strict.consume_token(token);
            assert_eq!(native_result.is_ok(), mixed_result.is_ok());
            if native_result.is_err() {
                break;
            }
            strict_consumed += 1;
        }
        assert_eq!(strict_consumed, native_valid);
        assert!(strict_consumed < array_ids.len());
    }
}

#[test]
fn wrong_profile_or_permutation_binding_is_rejected() {
    let p4 = fixture("P4");
    let p6 = fixture("P6");
    assert!(p4
        .env
        .bind_native(p4.native.clone(), &p6.permutation)
        .is_err());
    let prepared = p4
        .env
        .prepare_grammar(
            TopLevelGrammar::from_lark(r#"start: "x""#.to_string()),
            ParserLimits::default(),
        )
        .unwrap();
    assert!(p6.env.create_matcher(prepared).is_err());
}

fn constraint_pair(fixture: &Fixture, input: &TopLevelGrammar) -> (Constraint, Constraint) {
    let capabilities = InferenceCapabilities {
        ff_tokens: true,
        conditional_ff_tokens: true,
        backtrack: true,
        fork: false,
    };
    let mut native_factory = ParserFactory::new(
        fixture.native,
        capabilities.clone(),
        &SlicedBiasComputer::general_slices(),
    )
    .unwrap();
    native_factory.quiet();
    let native = Constraint::new(
        native_factory
            .create_parser_from_init_default(GrammarInit::Serialized(input.clone()))
            .unwrap(),
    );
    let prepared = fixture
        .env
        .prepare_grammar(input.clone(), ParserLimits::default())
        .unwrap();
    let mixed = fixture
        .env
        .create_constraint(prepared, capabilities)
        .unwrap();
    (native, mixed)
}

fn choose_prefix_token(fixture: &Fixture, mask: &SimpleVob, remaining: &[u8]) -> u32 {
    let mut best = None;
    for id in 0..native_trie_vocab() as u32 {
        if !mask.is_allowed(id) {
            continue;
        }
        let token = fixture.native.tok_trie().token(id);
        if token.is_empty() || !remaining.starts_with(token) {
            continue;
        }
        if best.is_none_or(|best_id| token.len() > fixture.native.tok_trie().token(best_id).len()) {
            best = Some(id);
        }
    }
    best.unwrap_or_else(|| panic!("no legal prefix token for {remaining:?}"))
}

#[test]
fn real_constraint_splices_and_backtracking_match() {
    let input = TopLevelGrammar::from_lark(
        r#"
            start: "Count to 10: 1, 2, 3, 4, 5, 6, 7, " text "\nNot quite."
            text[stop=","]: /.+/
        "#
        .to_string(),
    );
    let target = b"Count to 10: 1, 2, 3, 4, 5, 6, 7,  8,\nNot quite.";
    let expected_output = b"Count to 10: 1, 2, 3, 4, 5, 6, 7,  8\nNot quite.";
    for profile in ["P4", "P6"] {
        let fixture = fixture(profile);
        let (mut native, mut mixed) = constraint_pair(fixture, &input);
        let mut history = Vec::new();
        let mut splices = 0;
        let mut backtracks = 0;
        let mut stopped = false;
        for _step in 0..200 {
            let a = native.compute_mask().unwrap().clone();
            let b = mixed.compute_mask().unwrap().clone();
            assert_eq!(a.is_stop(), b.is_stop());
            assert_eq!(a.sample_mask.is_some(), b.sample_mask.is_some());
            assert_eq!(
                a.unconditional_splice().is_some(),
                b.unconditional_splice().is_some()
            );
            if let (Some(a), Some(b)) = (a.unconditional_splice(), b.unconditional_splice()) {
                assert_eq!(a.backtrack, b.backtrack);
                assert_eq!(a.ff_tokens, b.ff_tokens);
            }
            if a.is_stop() {
                stopped = true;
                break;
            }
            let sampled = if let (Some(a_mask), Some(b_mask)) = (&a.sample_mask, &b.sample_mask) {
                assert_mask_eq(
                    a_mask,
                    b_mask,
                    &format!(
                        "constraint sample profile={profile} step={_step} history={history:?}"
                    ),
                );
                let produced = fixture.native.tok_trie().decode(&history);
                assert!(
                    target.starts_with(&produced),
                    "generated output diverged: {:?}",
                    String::from_utf8_lossy(&produced)
                );
                Some(choose_prefix_token(
                    fixture,
                    a_mask,
                    &target[produced.len()..],
                ))
            } else {
                splices += 1;
                None
            };
            let a_result = native.commit_token(sampled).unwrap();
            let b_result = mixed.commit_token(sampled).unwrap();
            assert_eq!(a_result.stop, b_result.stop);
            assert_eq!(a_result.backtrack, b_result.backtrack);
            assert_eq!(a_result.ff_tokens, b_result.ff_tokens);
            if sampled.is_some_and(|id| a_result.backtrack != 0 || a_result.ff_tokens != [id]) {
                splices += 1;
            }
            if a_result.backtrack != 0
                || sampled.is_some_and(|id| a_result.ff_tokens.first() != Some(&id))
            {
                backtracks += 1;
            }
            for _ in 0..a_result.backtrack {
                history.pop().unwrap();
            }
            history.extend(a_result.ff_tokens);
        }
        assert!(stopped, "{profile} did not stop");
        assert!(splices > 0, "{profile} did not exercise splices");
        assert!(backtracks > 0, "{profile} did not exercise backtracking");
        assert_eq!(fixture.native.tok_trie().decode(&history), expected_output);
    }
}

#[test]
#[ignore = "requires generated P7-P10 artifacts and SCHEME3_EXTRA_ARTIFACTS"]
fn generated_p7_p10_raw_bytes_tokenization_and_full_masks_match() {
    let json = TopLevelGrammar::from_json_schema(json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "pattern": "^[A-Za-z0-9 é中文-]+$"},
            "code": {"type": "string", "pattern": "^[a-z0-9\\\\\\\"\\n-]+$"},
            "n": {"type": "number", "multipleOf": 3}
        },
        "required": ["name", "code", "n"],
        "additionalProperties": false
    }));
    let lark = TopLevelGrammar::from_lark(
        r#"
            start: "H\r\n" NAME ": " NUMBER "!"
            NAME: /[A-Za-z][A-Za-z0-9_]+/
            NUMBER: /[0-9]+/
        "#
        .to_string(),
    );
    for profile in ["P7", "P8", "P9", "P10"] {
        let fixture = load_generated_fixture(profile);
        assert_document(
            &fixture,
            &json,
            r#"{"name":"Aé中文-9","code":"a0\n\\\"","n":12}"#,
        );
        assert_document(&fixture, &lark, "H\r\na9: 42!");
        for segment in [
            b"\0".as_slice(),
            b"\xff".as_slice(),
            b"\xc3\x28".as_slice(),
            b"\x80\xff\0".as_slice(),
            "é 中文 😀".as_bytes(),
        ] {
            let mixed = fixture.permutation.map_bytes(segment);
            assert_eq!(
                fixture.env.artifact().encode_segment(&mixed),
                fixture.native.tokenize_bytes(segment),
                "{profile} raw segment {segment:?}"
            );
            assert_eq!(
                fixture.env.tokenize_bytes(&mixed),
                fixture.native.tokenize_bytes(segment),
                "{profile} canonical raw segment {segment:?}"
            );
        }
        assert_sampling_history(&fixture, false);
        assert_sampling_history(&fixture, true);
    }
}

fn deterministic_logit(id: u32, step: usize) -> f64 {
    let mut x = u64::from(id) ^ (step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    ((x >> 11) as f64 / ((1u64 << 53) as f64)) * 8.0 - 4.0
}

fn select_token(mask: &SimpleVob, step: usize, random: bool, rng: &mut StdRng) -> Option<u32> {
    let candidates: Vec<_> = (0..native_trie_vocab() as u32)
        .filter(|&id| mask.is_allowed(id))
        .map(|id| (id, deterministic_logit(id, step)))
        .collect();
    if candidates.is_empty() {
        return None;
    }
    if random {
        let weights: Vec<_> = candidates
            .iter()
            .map(|&(id, logit)| (id, logit.exp()))
            .collect();
        let total: f64 = weights.iter().map(|(_, weight)| weight).sum();
        let mut target = rng.random::<f64>() * total;
        for (id, weight) in weights {
            if target <= weight {
                return Some(id);
            }
            target -= weight;
        }
        candidates.last().map(|&(id, _)| id)
    } else {
        candidates
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(id, _)| id)
    }
}

fn assert_sampling_history(fixture: &Fixture, random: bool) {
    let input = TopLevelGrammar::from_lark(
        r#"
            start: "S" words "!"
            words: /[A-Za-z0-9 ]+/
        "#
        .to_string(),
    );
    let (mut native, mut mixed) = matcher_pair(fixture, &input);
    let seed = 0x5c3e_3000 + u64::from(random);
    let mut native_rng = StdRng::seed_from_u64(seed);
    let mut mixed_rng = StdRng::seed_from_u64(seed);
    let mut native_history = Vec::new();
    let mut mixed_history = Vec::new();
    for step in 0..32 {
        let a = native.compute_mask();
        let b = mixed.compute_mask();
        assert_eq!(a.is_ok(), b.is_ok(), "sampling mask availability {step}");
        let (Ok(a), Ok(b)) = (a, b) else {
            break;
        };
        assert_mask_eq(&a, &b, "sampling");
        let a_id = select_token(&a, step, random, &mut native_rng);
        let b_id = select_token(&b, step, random, &mut mixed_rng);
        assert_eq!(a_id, b_id, "sampling choice at step {step}");
        let Some(id) = a_id else {
            break;
        };
        native.consume_token(id).unwrap();
        mixed.consume_token(id).unwrap();
        native_history.push(id);
        mixed_history.push(id);
        assert_eq!(native_history, mixed_history);
        assert_eq!(
            native.is_accepting().unwrap(),
            mixed.is_accepting().unwrap()
        );
    }
    assert!(native_history.len() >= 3, "trivial sampling history");
    assert_eq!(
        fixture
            .permutation
            .map_bytes(&fixture.native.tok_trie().decode(&native_history)),
        fixture.env.tok_trie().decode(&mixed_history)
    );
}

#[test]
fn same_logits_greedy_and_same_seed_random_sampling_match() {
    for profile in ["P4", "P6"] {
        let fixture = fixture(profile);
        assert_sampling_history(fixture, false);
        assert_sampling_history(fixture, true);
    }
}

#[test]
#[ignore = "explicit comprehensive structured catalog on real Qwen P6 artifact"]
fn structured_catalog_real_qwen_p6() {
    let catalog: serde_json::Value = serde_json::from_str(include_str!("structured_cases.json"))
        .expect("valid structured case catalog");
    let fixture = fixture("P6");
    let category_filter = std::env::var("SCHEME3_MATRIX_CATEGORIES").unwrap_or_default();
    let mut counts = BTreeMap::<(String, String), usize>::new();
    let mut excluded = BTreeMap::<(String, String), usize>::new();
    let mut selected = 0usize;
    for case in catalog["cases"].as_array().unwrap() {
        let category = case["category"].as_str().unwrap().to_string();
        let feature = case["feature"].as_str().unwrap().to_string();
        if !category_filter.is_empty() && !category_filter.split(',').any(|item| item == category) {
            continue;
        }
        let has_direct_events = case["events"]
            .as_array()
            .is_some_and(|events| !events.is_empty());
        let requires_toy_special_name = case["source_spec"]["assume_special"]
            .as_bool()
            .unwrap_or(false);
        if has_direct_events || requires_toy_special_name {
            // These cases deliberately use toy IDs 257/259 or the non-Qwen
            // name <|python_tag|>. They are proved in the raw-OOB matrix;
            // real Qwen named events have a separate five-name test below.
            *excluded.entry((category, feature)).or_default() += 1;
            continue;
        }
        let input = match case["grammar_format"].as_str().unwrap() {
            "regex" => TopLevelGrammar::from_regex(case["grammar"].as_str().unwrap()),
            "json_schema" => TopLevelGrammar::from_json_schema(case["grammar"].clone()),
            "lark" => TopLevelGrammar::from_lark(case["grammar"].as_str().unwrap().to_string()),
            "top_level_json" => serde_json::from_value(case["grammar"].clone()).unwrap(),
            other => panic!("unknown grammar format {other}"),
        };
        let document = case["document"].as_str().unwrap();
        println!(
            "real case {category}/{feature}/{}",
            case["name"].as_str().unwrap()
        );
        assert_document(fixture, &input, document);
        *counts.entry((category, feature)).or_default() += 1;
        selected += 1;
    }
    if category_filter.is_empty() {
        assert!(selected >= 100, "unexpectedly small real-artifact matrix");
    }
    for ((category, feature), count) in &counts {
        assert!(
            *count >= 5,
            "real matrix undercoverage: {category}/{feature}: {count}"
        );
    }
    let report = json!({
        "format": "scheme3-structured-real-artifact-v1",
        "artifact": "Qwen 248320-token P6 full-byte permutation",
        "oracle": "native ByteTokenizer and native llguidance with identical token IDs",
        "checks": ["full mask bitsets", "acceptance", "rollback/reset/replay", "trusted final bytes"],
        "selected_samples": selected,
        "passed_samples": selected,
        "features": counts.iter().map(|((category, feature), count)| json!({
            "category": category, "feature": feature, "passed_samples": count,
        })).collect::<Vec<_>>(),
        "toy_named_or_direct_special_samples_covered_separately": excluded.iter().map(|((category, feature), count)| json!({
            "category": category, "feature": feature, "samples": count,
        })).collect::<Vec<_>>(),
    });
    let report_file = if category_filter.is_empty() {
        "structured-matrix-real.json"
    } else {
        "structured-matrix-real-filtered.json"
    };
    let output = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reports")
        .join(report_file);
    std::fs::write(&output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!(
        "real structured catalog: {selected} passed; {}",
        output.display()
    );
}

#[test]
fn prepared_roundtrip_preserves_service_only_masks() {
    let fixture = fixture("P6");
    let input = TopLevelGrammar::from_lark(r#"start: "hello""#.to_string());
    let prepared = fixture
        .env
        .prepare_grammar(input.clone(), ParserLimits::default())
        .unwrap();
    let service = fixture.env.artifact().clone().into_env().unwrap();

    let mut native = native_matcher_without_forcing(fixture, &input);
    let mut direct_service = service.create_deployed_matcher(prepared.clone()).unwrap();
    let encoded = prepared.export_deployment_json().unwrap();
    let imported =
        PreparedMixedGrammar::import_deployment_json(&encoded, service.binding()).unwrap();
    let mut imported = service.create_deployed_matcher(imported).unwrap();

    let native_mask = native.compute_mask().unwrap();
    let service_mask = direct_service.compute_mask().unwrap();
    let imported_mask = imported.compute_mask().unwrap();
    assert_mask_eq(&native_mask, &service_mask, "direct service-only prepared");
    assert_mask_eq(
        &service_mask,
        &imported_mask,
        "imported service-only prepared",
    );
}

#[test]
fn noncanonical_forced_literal_split_uses_suffix_transport() {
    let fixture = fixture("P4");
    let input = TopLevelGrammar::from_regex("a{2}");
    let (mut native, mut mixed) = matcher_pair(fixture, &input);
    compare_masks(&mut native, &mut mixed, "literal split initial");
    let a = fixture.native.tokenize_bytes(b"a")[0];
    assert_ne!(a, fixture.native.tokenize_bytes(b"aa")[0]);
    native.consume_token(a).unwrap();
    mixed.consume_token(a).unwrap();
    compare_masks(&mut native, &mut mixed, "literal split suffix");
    native.rollback(1).unwrap();
    mixed.rollback(1).unwrap();
    compare_masks(&mut native, &mut mixed, "literal split rollback");
    native.reset().unwrap();
    mixed.reset().unwrap();
    compare_masks(&mut native, &mut mixed, "literal split reset");
    for _ in 0..2 {
        native.consume_token(a).unwrap();
        mixed.consume_token(a).unwrap();
    }
    compare_masks(&mut native, &mut mixed, "literal split accepted");
    // Closed literal native reports StopReason::NoExtension from is_accepting; the Python wrapper maps that terminal state to accepting.
    assert_eq!(
        native.is_accepting().is_err(),
        mixed.is_accepting().is_err()
    );
}

#[test]
fn direct_override_ranges_256_257_deduplicate_and_rollback() {
    let fixture = fixture("P4");
    for (start, end) in [(87, 341), (87, 342)] {
        let input = TopLevelGrammar::from_lark(format!(
            "start: left \"!\"\nleft: <[{start}-{end}]> | <[{start}-{end}]>"
        ));
        let prepared = fixture
            .env
            .prepare_grammar(input.clone(), ParserLimits::default())
            .unwrap();
        let artifact = prepared.export_deployment_artifact().unwrap();
        assert_eq!(
            artifact.guidance.direct_state_map.len(),
            (end - start + 1) as usize
        );
        assert!(
            artifact
                .guidance
                .direct_state_map
                .iter()
                .map(|entry| entry.direct_token_id)
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                == (end - start + 1) as usize
        );
        let service = fixture.env.artifact().clone().into_env().unwrap();
        let mut native = native_matcher_without_forcing(fixture, &input);
        let mut mixed = service.create_deployed_matcher(prepared).unwrap();
        compare_masks(&mut native, &mut mixed, "direct range initial");
        for id in [start, end, start] {
            native.consume_token(id).unwrap();
            mixed.consume_token(id).unwrap();
            compare_masks(&mut native, &mut mixed, "direct range forced suffix");
            native.rollback(1).unwrap();
            mixed.rollback(1).unwrap();
            compare_masks(&mut native, &mut mixed, "direct range rollback");
        }
        native.consume_token(end).unwrap();
        mixed.consume_token(end).unwrap();
        native.reset().unwrap();
        mixed.reset().unwrap();
        compare_masks(&mut native, &mut mixed, "direct range reset");
        let bang = fixture.native.tokenize_bytes(b"!")[0];
        for id in [start, bang] {
            assert!(native.consume_token(id).is_ok() && mixed.consume_token(id).is_ok());
        }
    }
}

#[test]
fn deployment_envelope_is_service_only_and_fails_closed() {
    let p4 = fixture("P4");
    let p6 = fixture("P6");
    let input = TopLevelGrammar::from_lark(r#"start: "wire-" /[0-9]+/"#.to_string());
    let prepared = p4
        .env
        .prepare_grammar(input, ParserLimits::default())
        .unwrap();
    let artifact = prepared.export_deployment_artifact().unwrap();
    let encoded = serde_json::to_vec(&artifact).unwrap();
    let service = p4.env.artifact().clone().into_env().unwrap();
    assert!(service.canonical_native_env().is_err());
    assert!(!service.tokenize_is_canonical());
    assert_eq!(
        artifact.guidance.special_ids,
        artifact
            .guidance
            .special_ids
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
    );
    let imported =
        PreparedMixedGrammar::import_deployment_json(&encoded, service.binding()).unwrap();
    let reexported = imported.export_deployment_artifact().unwrap();
    assert_eq!(reexported, artifact);
    assert_eq!(serde_json::to_vec(&reexported).unwrap(), encoded);
    let mut matcher = service.create_deployed_matcher(imported).unwrap();
    assert!(matcher.compute_mask().is_ok());

    let mut wrong_format = artifact.clone();
    wrong_format.format.push_str("-future");
    assert!(
        PreparedMixedGrammar::import_deployment_artifact(wrong_format, service.binding()).is_err()
    );

    let mut wrong_abi = artifact.clone();
    wrong_abi.compiler_abi.push_str("-future");
    assert!(
        PreparedMixedGrammar::import_deployment_artifact(wrong_abi, service.binding()).is_err()
    );

    let mut wrong_digest = artifact.clone();
    wrong_digest.payload_sha256 = "0".repeat(64);
    assert!(
        PreparedMixedGrammar::import_deployment_artifact(wrong_digest, service.binding()).is_err()
    );

    let mut changed_payload = serde_json::to_value(&artifact).unwrap();
    changed_payload["grammar"]["limits"]["step_lexer_fuel"] = json!(1);
    let changed_payload: llguidance_scheme3::DeploymentGrammarArtifact =
        serde_json::from_value(changed_payload).unwrap();
    assert!(
        PreparedMixedGrammar::import_deployment_artifact(changed_payload, service.binding())
            .is_err()
    );

    assert!(PreparedMixedGrammar::import_deployment_json(&encoded, p6.env.binding()).is_err());

    let mut unknown = serde_json::to_value(&artifact).unwrap();
    unknown["unexpected"] = json!(true);
    assert!(PreparedMixedGrammar::import_deployment_json(
        &serde_json::to_vec(&unknown).unwrap(),
        service.binding()
    )
    .is_err());

    let encoded_text = String::from_utf8(encoded.clone()).unwrap();
    assert_eq!(
        artifact.format,
        llguidance_scheme3::MIXED_PREPARED_GRAMMAR_FORMAT
    );
    for forbidden in [
        "native_tokenizer",
        "native_trie",
        "native_forced_tokenizer",
        "inverse_permutation",
        "mixed_sha256",
        "forced_sha256",
    ] {
        assert!(
            !encoded_text.contains(forbidden),
            "service envelope leaked {forbidden}"
        );
    }
    let mut missing_forced = artifact.clone();
    missing_forced.guidance.forced_state_map.clear();
    assert!(
        PreparedMixedGrammar::import_deployment_artifact(missing_forced, service.binding())
            .is_err()
    );
    let mut missing_direct = artifact.clone();
    if missing_direct.guidance.direct_state_map.is_empty() {
        let mut value = serde_json::to_value(&artifact).unwrap();
        value["guidance"]["direct_state_map"] =
            json!([{"direct_token_id": 0, "forced_lexeme_idx": 0, "allowed_token_ids": [0]}]);
        missing_direct = serde_json::from_value(value).unwrap();
    } else {
        missing_direct.guidance.direct_state_map.clear();
    }
    assert!(
        PreparedMixedGrammar::import_deployment_artifact(missing_direct, service.binding())
            .is_err()
    );
    let mut changed_specials = artifact.clone();
    changed_specials.guidance.special_ids.push(248045);
    assert!(
        PreparedMixedGrammar::import_deployment_artifact(changed_specials, service.binding())
            .is_err()
    );
    let duplicate = format!(
        "{{\"format\":\"{}\",{}",
        llguidance_scheme3::MIXED_PREPARED_GRAMMAR_FORMAT,
        encoded_text.strip_prefix('{').unwrap()
    );
    assert!(
        PreparedMixedGrammar::import_deployment_json(duplicate.as_bytes(), service.binding())
            .is_err()
    );

    let imported =
        PreparedMixedGrammar::import_deployment_json(&encoded, service.binding()).unwrap();
    assert!(service
        .create_deployed_constraint(imported, InferenceCapabilities::default())
        .is_ok());

    let capabilities = InferenceCapabilities {
        ff_tokens: true,
        conditional_ff_tokens: true,
        backtrack: true,
        fork: false,
    };
    let imported =
        PreparedMixedGrammar::import_deployment_json(&encoded, service.binding()).unwrap();
    let mut constraint = service
        .create_deployed_constraint(imported, capabilities)
        .expect("native forced tokenization supports stock ff/backtrack capabilities");
    assert!(constraint.compute_mask().is_ok());
}

#[test]
fn real_oob_named_special_events_match() {
    let fixture = fixture("P6");
    let eos = fixture.native.tok_trie().eos_tokens();
    let names: Vec<String> = (0..native_trie_vocab() as u32)
        .filter(|&id| fixture.native.tok_trie().is_special_token(id) && !eos.contains(&id))
        .filter_map(|id| {
            let raw = fixture.native.tok_trie().token(id);
            let bytes = raw
                .strip_prefix(&[llguidance::toktrie::TokTrie::SPECIAL_TOKEN_MARKER])
                .unwrap_or(raw);
            let name = std::str::from_utf8(bytes).ok()?;
            (name.starts_with('<') && name.ends_with('>') && !name.starts_with("<["))
                .then(|| name.to_string())
        })
        .take(5)
        .collect();
    assert!(
        names.len() >= 5,
        "need five real non-EOS named special tokens"
    );
    for name in names {
        let id = fixture
            .native
            .tok_trie()
            .get_special_token(&name)
            .unwrap_or_else(|| panic!("real OOB special name did not resolve: {name}"));
        let input = TopLevelGrammar::from_lark(format!("start: {name}"));
        let (mut native, mut mixed) = matcher_pair(fixture, &input);
        compare_masks(&mut native, &mut mixed, "real special initial");
        assert!(native.compute_mask().unwrap().is_allowed(id));
        native.consume_token(id).unwrap();
        mixed.consume_token(id).unwrap();
        assert_eq!(
            native.is_accepting().unwrap(),
            mixed.is_accepting().unwrap()
        );
        assert!(native.is_accepting().unwrap());
        assert_eq!(
            fixture
                .permutation
                .unmap_bytes(&fixture.env.tok_trie().decode(&[id])),
            fixture.native.tok_trie().decode(&[id])
        );
        native.rollback(1).unwrap();
        mixed.rollback(1).unwrap();
        compare_masks(&mut native, &mut mixed, "real special rollback");
        native.consume_token(id).unwrap();
        mixed.consume_token(id).unwrap();
        native.reset().unwrap();
        mixed.reset().unwrap();
        assert_eq!(native.validate_tokens(&[id]).unwrap(), 1);
        assert_eq!(mixed.validate_tokens(&[id]).unwrap(), 1);
        native.consume_token(id).unwrap();
        mixed.consume_token(id).unwrap();
        assert!(native.is_accepting().unwrap());
        assert!(mixed.is_accepting().unwrap());
    }
}
