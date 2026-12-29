use std::sync::Arc;

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    toktrie::{
        InferenceCapabilities, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv,
    },
    earley::SlicedBiasComputer, Matcher, ParserFactory,
};
use llguidance_scheme3::{
    canonical_payload_digest, permutation_commitment, BytePermutation, MixedArtifact,
    PreparedMixedGrammar,
};
use serde_json::{json, Value};

const PROFILE: &str = "123e4567-e89b-42d3-a456-426614174000";

fn identity() -> BytePermutation {
    BytePermutation::new(std::array::from_fn(|idx| idx as u8)).unwrap()
}

fn rehash(envelope: &mut Value) {
    let digest = canonical_payload_digest(&envelope["payload"]).unwrap();
    envelope["sha256"] = Value::String(digest);
}

fn toy_envelope() -> Value {
    let mut ordinary = Vec::new();
    for id in 0..=255u32 {
        ordinary.push(json!([id, BASE64.encode([id as u8])]));
    }
    for (id, bytes) in [
        (256, b"ab".as_slice()),
        (257, b"bc".as_slice()),
        (258, b"abc".as_slice()),
        (259, b"aa".as_slice()),
        (260, b"aaaa".as_slice()),
    ] {
        ordinary.push(json!([id, BASE64.encode(bytes)]));
    }
    let payload = json!({
        "format": "mixed-byte-bpe-v1",
        "profile_id": PROFILE,
        "source": {
            "model_id": "toy",
            "revision": "1",
            "files_sha256": {
                "tokenizer.json": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
            }
        },
        "model_vocab_size": 301,
        "ordinary_vocab": ordinary,
        "merges": [
            [97, 98, 256, 0],
            [98, 99, 257, 1],
            [256, 99, 258, 2],
            [97, 257, 258, 3],
            [97, 97, 259, 4],
            [259, 259, 260, 5]
        ],
        "added_tokens": [{
            "id": 300,
            "bytes": BASE64.encode(b"<eos>"),
            "flags": {
                "special": true,
                "normalized": false,
                "single_word": false,
                "lstrip": false,
                "rstrip": false
            }
        }],
        "control_ids": {
            "tokenizer_eos": [300],
            "model_eos": [300],
            "generation_eos": [300],
            "generation_bos": [],
            "generation_pad": []
        },
        "input_contract": "canonical-presegmented-bytes-v1",
        "permutation_commitment": permutation_commitment(PROFILE, &identity()).unwrap()
    });
    let mut envelope = json!({"payload": payload, "sha256": "0".repeat(64)});
    rehash(&mut envelope);
    envelope
}

fn toy_artifact() -> MixedArtifact {
    MixedArtifact::from_value(toy_envelope()).unwrap()
}

#[test]
fn canonical_segmented_bpe_and_direct_special_events() {
    let artifact = toy_artifact();
    artifact.verify_permutation(&identity()).unwrap();
    artifact.verify_source_file("tokenizer.json", b"").unwrap();
    assert!(artifact
        .verify_source_file("tokenizer.json", b"wrong")
        .is_err());
    assert_eq!(artifact.encode_segment(b""), Vec::<TokenId>::new());
    assert_eq!(artifact.encode_segment(b"abc"), [258]);
    assert_eq!(artifact.encode_segment(b"bc"), [257]);
    assert_eq!(artifact.encode_segment(b"aaaa"), [260]);
    assert_eq!(artifact.encode_segment(b"ababa"), [256, 256, 97]);
    assert_eq!(artifact.encode_segments(&[b"ab", b"c"]), [256, 99]);
    assert_eq!(artifact.encode_segments(&[b"a", b"a", b"a", b"a"]), [97; 4]);
    assert!(!artifact.encode_segment(b"<eos>").contains(&300));
    assert_eq!(artifact.accept_added_id(300).unwrap(), 300);
    assert!(artifact.accept_added_id(97).is_err());

    let env = artifact.clone().into_env().unwrap();
    assert!(!env.tokenize_is_canonical());
    assert_eq!(env.tokenize_bytes(b"abc"), [258]);
    assert_eq!(
        env.tokenize_bytes_special(b"<eos>"),
        env.tokenize_bytes(b"<eos>")
    );
    let (tokens, markers) = env.tokenize_bytes_marker(b"\xff[300]");
    assert_eq!(markers, 0);
    assert!(!tokens.contains(&300));
    assert!(env.tok_trie().is_special_token(300));
    assert!(!env.tok_trie().is_special_token(255));
    assert!(env.tok_trie().is_special_token(261));
    assert_eq!(env.tok_trie().decode_raw(&[255]), [255]);
    assert_eq!(env.tok_trie().decode(&[300]), b"<eos>");
    assert_eq!(env.tok_trie().decode_raw(&[300]), b"\xff[300]");
    assert_eq!(
        env.tok_trie().decode_raw_to_decode(b"\xff[300]"),
        b"\xff[300]"
    );
}

#[test]
fn special_token_ff_byte_is_not_stripped() {
    let mut envelope = toy_envelope();
    envelope["payload"]["added_tokens"][0]["bytes"] = Value::String(BASE64.encode([0xff]));
    rehash(&mut envelope);
    let env = MixedArtifact::from_value(envelope)
        .unwrap()
        .into_env()
        .unwrap();
    assert!(env.tok_trie().is_special_token(300));
    assert!(!env.tok_trie().is_special_token(255));
    assert_eq!(env.tok_trie().decode(&[300]), [0xff]);
    assert_eq!(env.tok_trie().decode(&[255]), [0xff]);
}

#[test]
fn malformed_artifacts_fail_closed() {
    let mut bad = toy_envelope();
    bad["sha256"] = Value::String("0".repeat(64));
    assert!(MixedArtifact::from_value(bad).is_err());

    assert!(
        MixedArtifact::from_value_with_expected(toy_envelope(), Some(&"1".repeat(64))).is_err()
    );

    let mut bad = toy_envelope();
    bad["payload"]["ordinary_vocab"]
        .as_array_mut()
        .unwrap()
        .remove(0);
    rehash(&mut bad);
    assert!(MixedArtifact::from_value(bad).is_err());

    let mut bad = toy_envelope();
    let duplicate = bad["payload"]["ordinary_vocab"][0].clone();
    bad["payload"]["ordinary_vocab"]
        .as_array_mut()
        .unwrap()
        .push(duplicate);
    rehash(&mut bad);
    assert!(MixedArtifact::from_value(bad).is_err());

    let mut bad = toy_envelope();
    bad["payload"]["merges"][0][2] = json!(99);
    rehash(&mut bad);
    assert!(MixedArtifact::from_value(bad).is_err());

    let mut bad = toy_envelope();
    bad["payload"]["ordinary_vocab"][0][1] = json!("!");
    rehash(&mut bad);
    assert!(MixedArtifact::from_value(bad).is_err());

    let mut bad = toy_envelope();
    bad["payload"]["control_ids"]["generation_eos"] = json!([299]);
    rehash(&mut bad);
    assert!(MixedArtifact::from_value(bad).is_err());

    let artifact = toy_artifact();
    let reverse = BytePermutation::new(std::array::from_fn(|idx| 255 - idx as u8)).unwrap();
    assert!(artifact.verify_permutation(&reverse).is_err());
    assert!(permutation_commitment("not-a-uuid", &identity()).is_err());
}

fn terminal_envelope(tokenizer_eos: &[u32], generation_eos: &[u32]) -> Value {
    let mut envelope = toy_envelope();
    let added = envelope["payload"]["added_tokens"].as_array_mut().unwrap();
    for (id, spelling) in [
        (299, b"<generation-eos>".as_slice()),
        (298, b"<other-eos>".as_slice()),
    ] {
        let mut token = added[0].clone();
        token["id"] = json!(id);
        token["bytes"] = Value::String(BASE64.encode(spelling));
        added.push(token);
    }
    envelope["payload"]["control_ids"]["tokenizer_eos"] = json!(tokenizer_eos);
    envelope["payload"]["control_ids"]["generation_eos"] = json!(generation_eos);
    rehash(&mut envelope);
    envelope
}

#[test]
fn terminal_eos_union_matrix_drives_masks_and_actual_consume() {
    type EosCase = (&'static str, &'static [u32], &'static [u32], &'static [u32]);
    let cases: [EosCase; 5] = [
        ("same", &[300], &[300], &[300]),
        ("tokenizer-not-in-generation", &[300], &[299], &[300, 299]),
        ("empty-generation", &[300], &[], &[300]),
        ("empty-tokenizer", &[], &[299], &[299]),
        (
            "multiple-deduplicated",
            &[300, 299],
            &[298, 300],
            &[300, 299, 298],
        ),
    ];
    for (name, tokenizer_eos, generation_eos, expected) in cases {
        let env = MixedArtifact::from_value(terminal_envelope(tokenizer_eos, generation_eos))
            .unwrap()
            .into_env()
            .unwrap();
        assert_eq!(env.tok_trie().eos_tokens(), expected, "{name}");
        let tok_env: TokEnv = Arc::new(env);
        let mut factory =
            ParserFactory::new(&tok_env, InferenceCapabilities::default(), &[]).unwrap();
        factory.quiet();
        let make_matcher = || {
            let input = TopLevelGrammar::from_lark(r#"start: "a" /[0-9]*/"#.to_string());
            Matcher::new(factory.create_parser_from_init_default(GrammarInit::Serialized(input)))
        };
        let mut accepting = make_matcher();
        accepting.consume_token(97).unwrap();
        assert!(accepting.is_accepting().unwrap(), "{name}");
        let mask = accepting.compute_mask_or_eos().unwrap();
        for id in [298, 299, 300] {
            assert_eq!(mask.is_allowed(id), expected.contains(&id), "{name}: {id}");
        }
        accepting.rollback(1).unwrap();
        assert!(!accepting.is_accepting().unwrap(), "{name}");
        accepting.consume_token(97).unwrap();
        assert!(accepting.is_accepting().unwrap(), "{name}");
        for &eos in expected {
            let mut terminal = make_matcher();
            terminal.consume_token(97).unwrap();
            assert!(terminal.is_accepting().unwrap(), "{name}");
            terminal.consume_token(eos).unwrap();
            assert!(terminal.is_stopped(), "{name}: {eos}");
            assert!(!terminal.is_error(), "{name}: {eos}");
        }
    }
}


struct RawByteEnv {
    trie: TokTrie,
}

impl TokenizerEnv for RawByteEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.trie.greedy_tokenize(bytes)
    }

    fn tokenize_bytes_marker(&self, bytes: &[u8]) -> (Vec<TokenId>, usize) {
        (self.trie.greedy_tokenize(bytes), 0)
    }

    fn tokenize_is_canonical(&self) -> bool {
        true
    }
}

#[test]
fn choice_forced_suffix_distinguishes_ascii_and_cyrillic_after_g() {
    const GREEN: TokenId = 261;
    const REEN: TokenId = 264;
    const ASCII_EN: TokenId = 265;
    const CYRILLIC_EN: TokenId = 266;
    const EOS: TokenId = 300;

    let permutation =
        BytePermutation::new(std::array::from_fn(|idx| 255 - idx as u8)).unwrap();
    let mut envelope = toy_envelope();
    let native_tokens = [
        (256, b"ab".as_slice()),
        (257, b"bc".as_slice()),
        (258, b"abc".as_slice()),
        (259, b"aa".as_slice()),
        (260, b"aaaa".as_slice()),
        (GREEN, b"green".as_slice()),
        (262, b"red".as_slice()),
        (263, b"blue".as_slice()),
        (REEN, b"reen".as_slice()),
        (ASCII_EN, b"en".as_slice()),
        (CYRILLIC_EN, "ен".as_bytes()),
    ];
    let ordinary = envelope["payload"]["ordinary_vocab"]
        .as_array_mut()
        .unwrap();
    for (id, token) in ordinary.iter_mut().enumerate().take(256) {
        token[1] = Value::String(BASE64.encode(permutation.map_bytes(&[id as u8])));
    }
    for (id, bytes) in native_tokens {
        let token = json!([id, BASE64.encode(permutation.map_bytes(bytes))]);
        if id < ordinary.len() as TokenId {
            ordinary[id as usize] = token;
        } else {
            ordinary.push(token);
        }
    }
    envelope["payload"]["added_tokens"][0]["bytes"] =
        Value::String(BASE64.encode(permutation.map_bytes(b"<eos>")));
    envelope["payload"]["permutation_commitment"] =
        Value::String(permutation_commitment(PROFILE, &permutation).unwrap());
    rehash(&mut envelope);

    let mut words = vec![Vec::new(); 301];
    for (id, word) in words.iter_mut().enumerate().take(256) {
        *word = vec![id as u8];
    }
    for (id, bytes) in native_tokens {
        words[id as usize] = bytes.to_vec();
    }
    words[EOS as usize] = b"<eos>".to_vec();
    let native_trie = TokTrie::from(&TokRxInfo::new(301, 256), &words)
        .with_out_of_band_special_tokens(&[EOS])
        .with_eos_tokens(&[EOS]);
    let native: TokEnv = Arc::new(RawByteEnv { trie: native_trie });
    let artifact = MixedArtifact::from_value(envelope).unwrap();
    let compiler = artifact
        .clone()
        .into_env()
        .unwrap()
        .bind_native(native.clone(), &permutation)
        .unwrap();
    let input = TopLevelGrammar::from_lark(r#"start: "red" | "green" | "blue""#.to_string());
    let prepared = compiler
        .prepare_grammar(input.clone(), ParserLimits::default())
        .unwrap();
    let encoded = prepared.export_deployment_json().unwrap();
    let service = artifact.into_env().unwrap();
    let imported =
        PreparedMixedGrammar::import_deployment_json(&encoded, service.binding()).unwrap();
    let factory = service.create_deployed_parser_factory(&imported).unwrap();
    let mut mixed = service
        .create_deployed_matcher_from_factory(&imported, &factory)
        .unwrap();

    let mut native_factory = ParserFactory::new(
        &native,
        InferenceCapabilities::default(),
        &SlicedBiasComputer::general_slices(),
    )
    .unwrap();
    native_factory.quiet();
    let mut stock = Matcher::new(native_factory.create_parser(input));

    let native_mask = stock.compute_mask().unwrap();
    let mixed_mask = mixed.compute_mask().unwrap();
    for id in 0..=EOS {
        assert_eq!(
            native_mask.is_allowed(id),
            mixed_mask.is_allowed(id),
            "initial token {id}"
        );
    }
    stock.consume_token(b'g' as TokenId).unwrap();
    mixed.consume_token(b'g' as TokenId).unwrap();
    let native_mask = stock.compute_mask().unwrap();
    let mixed_mask = mixed.compute_mask().unwrap();
    for id in 0..=EOS {
        assert_eq!(
            native_mask.is_allowed(id),
            mixed_mask.is_allowed(id),
            "after g token {id}"
        );
    }
    assert!(!mixed_mask.is_allowed(CYRILLIC_EN));
    assert!(!mixed_mask.is_allowed(ASCII_EN));
    assert_eq!(mixed.validate_tokens(&[CYRILLIC_EN]).unwrap(), 0);
    assert_eq!(mixed.validate_tokens(&[ASCII_EN]).unwrap(), 0);
    stock.consume_token(REEN).unwrap();
    mixed.consume_token(REEN).unwrap();
    assert!(stock.is_accepting().unwrap());
    assert!(mixed.is_accepting().unwrap());

    let expected = (0..=EOS)
        .map(|id| native_mask.is_allowed(id))
        .collect::<Vec<_>>();
    let mut concurrent = Vec::new();
    for _ in 0..16 {
        concurrent.push(
            service
                .create_deployed_matcher_from_factory(&imported, &factory)
                .unwrap(),
        );
    }
    std::thread::scope(|scope| {
        for mut matcher in concurrent {
            let expected = &expected;
            scope.spawn(move || {
                matcher.compute_mask().unwrap();
                matcher.consume_token(b'g' as TokenId).unwrap();
                for _ in 0..4 {
                    let mask = matcher.compute_mask().unwrap();
                    for (id, allowed) in expected.iter().enumerate() {
                        assert_eq!(
                            mask.is_allowed(id as TokenId),
                            *allowed,
                            "concurrent token {id}"
                        );
                    }
                }
                matcher.consume_token(REEN).unwrap();
                assert!(matcher.is_accepting().unwrap());
            });
        }
    });

    let mut invalid = service
        .create_deployed_matcher_from_factory(&imported, &factory)
        .unwrap();
    invalid.consume_token(b'g' as TokenId).unwrap();
    invalid.compute_mask().unwrap();
    assert!(invalid.consume_token(CYRILLIC_EN).is_err());
}

#[test]
fn prepared_nested_json_free_text_respects_forced_collection_state_cap() {
    let artifact = toy_artifact();
    let mut words = (0..=255u32).map(|id| vec![id as u8]).collect::<Vec<_>>();
    words.extend([
        b"ab".to_vec(),
        b"bc".to_vec(),
        b"abc".to_vec(),
        b"aa".to_vec(),
        b"aaaa".to_vec(),
    ]);
    words.resize(300, Vec::new());
    words.push(b"<eos>".to_vec());
    let native_trie = TokTrie::from(&TokRxInfo::new(301, 256), &words)
        .with_out_of_band_special_tokens(&[300])
        .with_eos_tokens(&[300]);
    let native: TokEnv = Arc::new(RawByteEnv { trie: native_trie });
    let compiler = artifact
        .into_env()
        .unwrap()
        .bind_native(native, &identity())
        .unwrap();
    let input = TopLevelGrammar::from_lark(
        concat!(
            "start: free \"<tool_call>\" %json {\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"}}} \"</tool_call>\"\n",
            "free: /a*/"
        )
        .to_string(),
    );
    let error = compiler
        .prepare_grammar(
            input,
            ParserLimits {
                max_direct_tail_states: 8,
                max_direct_tail_depth: 2,
                ..ParserLimits::default()
            },
        )
        .err()
        .expect("unbounded structural preparation unexpectedly succeeded");
    assert!(
        error.to_string().contains("forced suffix state cap"),
        "unexpected error: {error}"
    );
}
