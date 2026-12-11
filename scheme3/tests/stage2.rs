use std::sync::Arc;

use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    derivre::{RegexAst, RegexBuilder},
    scheme3::{prepare_byte_conjugated_grammar, BytePermutation},
    toktrie::{
        InferenceCapabilities, SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv,
    },
    Matcher, ParserFactory,
};
use serde_json::json;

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

fn native_trie() -> TokTrie {
    let mut words: Vec<_> = (0u16..=255).map(|byte| vec![byte as u8]).collect();
    words.push(b"\xff<eos>".to_vec());
    TokTrie::from(&TokRxInfo::new(words.len() as u32, 256), &words)
        .with_out_of_band_special_tokens(&[256])
}

fn env_pair(permutation: &BytePermutation) -> (TokEnv, TokEnv) {
    let native = native_trie();
    let mixed = llguidance::scheme3::conjugate_tok_trie(&native, permutation);
    (
        Arc::new(RawByteEnv { trie: native }),
        Arc::new(RawByteEnv { trie: mixed }),
    )
}

fn factory(env: &TokEnv) -> ParserFactory {
    let mut factory = ParserFactory::new(env, InferenceCapabilities::default(), &[]).unwrap();
    factory.quiet();
    factory
}

fn assert_mask_eq(native: &SimpleVob, mixed: &SimpleVob, context: &str) {
    for id in 0..=256 {
        assert_eq!(
            native.is_allowed(id),
            mixed.is_allowed(id),
            "mask mismatch for token {id}: {context}"
        );
    }
}

fn matcher_pair(input: &TopLevelGrammar, permutation: &BytePermutation) -> (Matcher, Matcher) {
    let (native_env, mixed_env) = env_pair(permutation);
    let native_factory = factory(&native_env);
    let mixed_factory = factory(&mixed_env);
    let native_init = GrammarInit::Serialized(input.clone());
    let mixed_init = prepare_byte_conjugated_grammar(
        input.clone(),
        Some(native_env),
        ParserLimits::default(),
        permutation,
    )
    .unwrap();
    (
        Matcher::new(native_factory.create_parser_from_init_default(native_init)),
        Matcher::new(mixed_factory.create_parser_from_init_default(mixed_init)),
    )
}

fn assert_document(input: &TopLevelGrammar, document: &str, permutation: &BytePermutation) {
    let (mut native, mut mixed) = matcher_pair(input, permutation);
    for (offset, &byte) in document.as_bytes().iter().enumerate() {
        let a = native.compute_mask();
        let b = mixed.compute_mask();
        assert_eq!(a.is_ok(), b.is_ok(), "mask availability at byte {offset}");
        let a = a.unwrap();
        let b = b.unwrap();
        assert_mask_eq(&a, &b, &format!("document offset {offset}"));
        let id = byte as u32;
        assert!(a.is_allowed(id), "native document rejected at {offset}");
        native.consume_token(id).unwrap();
        mixed.consume_token(id).unwrap();
    }

    let native_accepting = native.is_accepting().unwrap();
    assert_eq!(native_accepting, mixed.is_accepting().unwrap());
    if !native_accepting {
        let a = native.compute_mask().unwrap();
        let b = mixed.compute_mask().unwrap();
        assert_mask_eq(&a, &b, "document EOS position");
        assert!(a.is_allowed(256));
        native.consume_token(256).unwrap();
        mixed.consume_token(256).unwrap();
    }
    assert!(native.is_accepting().unwrap());
    assert!(mixed.is_accepting().unwrap());
}

fn assert_invalid_drafts(input: &TopLevelGrammar, document: &str, permutation: &BytePermutation) {
    for (case, offset) in (0..document.len()).step_by(7).enumerate() {
        let mut draft = document.as_bytes().to_vec();
        draft[offset] = if case % 2 == 0 { 0xff } else { 0x00 };
        let draft: Vec<_> = draft.into_iter().map(u32::from).collect();
        let (mut native, mut mixed) = matcher_pair(input, permutation);
        let a = native.validate_tokens(&draft).unwrap();
        let b = mixed.validate_tokens(&draft).unwrap();
        assert_eq!(a, b, "corrupted draft at byte {offset}");
    }
}

fn test_permutations() -> Vec<BytePermutation> {
    let mut p10 = std::array::from_fn(|idx| idx as u8);
    p10.swap(0x61, 0xff);
    vec![
        BytePermutation::identity(),
        BytePermutation::new(std::array::from_fn(|idx| 255 - idx as u8)).unwrap(),
        BytePermutation::new(p10).unwrap(),
    ]
}

#[test]
fn compiled_dag_conjugation_matches_native_on_all_byte_pairs() {
    let mut forward = std::array::from_fn(|idx| idx as u8);
    forward.swap(0x61, 0xff);
    let permutation = BytePermutation::new(forward).unwrap();
    let set = |bytes: &[u8]| {
        let mut bits = vec![0u32; 8];
        for &byte in bytes {
            bits[byte as usize / 32] |= 1u32 << (byte % 32);
        }
        RegexAst::ByteSet(bits)
    };
    let regular = RegexAst::And(vec![
        RegexAst::Concat(vec![
            set(&[0x00, 0x61, 0x80, 0xff]),
            set(&[b'0', b'9', 0x61, 0xff]),
        ]),
        RegexAst::Not(Box::new(RegexAst::ByteLiteral(vec![0x00, 0x00]))),
    ]);
    let numeric = RegexAst::MultipleOf(3, 0);
    let repeat = RegexAst::Repeat(Box::new(set(&[0x61, 0x62, 0xff])), 0, 2);
    let lookahead = RegexAst::LookAhead(Box::new(RegexAst::ByteLiteral(vec![0x61, 0x62])));
    let roots = [regular, numeric, repeat, lookahead];

    let mut native_builder = RegexBuilder::new();
    native_builder.utf8(false).unicode(false);
    let native_roots: Vec<_> = roots
        .iter()
        .map(|ast| native_builder.mk(ast).unwrap())
        .collect();
    let mut query_roots = native_roots.clone();
    query_roots.push(native_roots[0]);
    let (mixed_builder, mixed_roots) =
        mixed_builder_conjugated(&native_builder, &query_roots, &permutation);
    assert_eq!(
        mixed_roots[0], mixed_roots[4],
        "shared roots must stay shared"
    );

    for idx in 0..roots.len() {
        let mut native = native_builder.to_regex(native_roots[idx]);
        let mut mixed = mixed_builder.to_regex(mixed_roots[idx]);
        let mut check = |bytes: &[u8]| {
            let mapped = permutation.map_bytes(bytes);
            assert_eq!(
                native.is_match_bytes(bytes),
                mixed.is_match_bytes(&mapped),
                "DAG root {idx}, input {bytes:?}"
            );
        };
        check(&[]);
        for first in 0u16..=255 {
            check(&[first as u8]);
            for second in 0u16..=255 {
                check(&[first as u8, second as u8]);
            }
        }
        for sample in [
            &b"0"[..],
            &b"3"[..],
            &b"12"[..],
            &b"99"[..],
            &b"100"[..],
            &b"-12"[..],
            &b"1.5"[..],
        ] {
            check(sample);
        }
    }
}

fn mixed_builder_conjugated(
    native: &RegexBuilder,
    roots: &[llguidance::derivre::ExprRef],
    permutation: &BytePermutation,
) -> (RegexBuilder, Vec<llguidance::derivre::ExprRef>) {
    native
        .conjugate_bytes(roots, permutation.forward())
        .unwrap()
}

#[test]
fn json_unicode_quoting_and_numeric_masks_match() {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "pattern": "^[A-Za-z0-9é中文-]+$"},
            "code": {"type": "string", "pattern": "^[a-z0-9\\n\\\\\"]+$"},
            "n": {"type": "number", "multipleOf": 3}
        },
        "required": ["name", "code", "n"],
        "additionalProperties": false
    });
    let input = TopLevelGrammar::from_json_schema(schema);
    let document = r#"{"name":"Aé中文-9","code":"a0\n\\\"","n":12}"#;
    serde_json::from_str::<serde_json::Value>(document).unwrap();
    for permutation in test_permutations() {
        assert_document(&input, document, &permutation);
        assert_invalid_drafts(&input, document, &permutation);
    }
}

#[test]
fn lark_regex_and_skip_roots_match() {
    let input = TopLevelGrammar::from_lark(
        r#"
            start: "BEGIN " NAME ": " NUMBER "!"
            NAME: /[A-Z][A-Za-z0-9_]+/
            NUMBER: /[0-9]+/
            %ignore /[\t ]+/
        "#
        .to_string(),
    );
    let document = "BEGIN A9: \t42!";
    for permutation in test_permutations() {
        assert_document(&input, document, &permutation);
        assert_invalid_drafts(&input, document, &permutation);
    }
}

#[test]
fn int_ranges_compile_through_conjugation() {
    let input = TopLevelGrammar::from_lark(
        r#"start: ranges "!"
        ranges: %int_ranges {"min":0,"max":20,"max_ranges":2}"#
            .to_string(),
    );
    let (native_env, _) = env_pair(&BytePermutation::identity());
    prepare_byte_conjugated_grammar(
        input,
        Some(native_env),
        ParserLimits::default(),
        &BytePermutation::identity(),
    )
    .unwrap();
}
