use std::sync::Arc;

use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    scheme3::{prepare_byte_conjugated_grammar, BytePermutation},
    toktrie::{
        InferenceCapabilities, SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv,
    },
    Matcher, ParserFactory,
};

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

fn factory(env: &TokEnv) -> ParserFactory {
    let mut factory = ParserFactory::new(env, InferenceCapabilities::default(), &[]).unwrap();
    factory.quiet();
    factory
}

fn matcher_pair_with_native(
    input: &TopLevelGrammar,
    permutation: &BytePermutation,
    native: TokTrie,
) -> (Matcher, Matcher) {
    let mixed = llguidance::scheme3::conjugate_tok_trie(&native, permutation);
    let native_env: TokEnv = Arc::new(RawByteEnv { trie: native });
    let mixed_env: TokEnv = Arc::new(RawByteEnv { trie: mixed });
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

fn matcher_pair(input: &TopLevelGrammar, permutation: &BytePermutation) -> (Matcher, Matcher) {
    matcher_pair_with_native(input, permutation, native_trie())
}

fn special_matcher_pair(
    input: &TopLevelGrammar,
    permutation: &BytePermutation,
) -> (Matcher, Matcher) {
    matcher_pair_with_native(
        input,
        permutation,
        native_trie().with_out_of_band_special_tokens(&[100, 200, 201, 255, 256]),
    )
}

fn assert_mask_eq(native: &SimpleVob, mixed: &SimpleVob, context: &str) {
    for id in 0..=256 {
        assert_eq!(
            native.is_allowed(id),
            mixed.is_allowed(id),
            "{context} token {id}"
        );
    }
}

fn assert_document(input: &TopLevelGrammar, document: &str, permutation: &BytePermutation) {
    let (mut native, mut mixed) = matcher_pair(input, permutation);
    let mut history = Vec::new();
    for (offset, &byte) in document.as_bytes().iter().enumerate() {
        let a = native.compute_mask().unwrap();
        let b = mixed.compute_mask().unwrap();
        assert_mask_eq(&a, &b, &format!("document {document:?} byte {offset}"));
        let id = u32::from(byte);
        assert!(a.is_allowed(id), "native rejected {document:?} at {offset}");
        native.consume_token(id).unwrap();
        mixed.consume_token(id).unwrap();
        history.push(id);
        if history.len() == 1 && document.len() > 1 {
            native.reset().unwrap();
            mixed.reset().unwrap();
            let a = native.compute_mask().unwrap();
            let b = mixed.compute_mask().unwrap();
            assert_mask_eq(&a, &b, "reset");
            native.consume_token(id).unwrap();
            mixed.consume_token(id).unwrap();
        }
        if history.len() == 3 {
            native.rollback(1).unwrap();
            mixed.rollback(1).unwrap();
            let a = native.compute_mask().unwrap();
            let b = mixed.compute_mask().unwrap();
            assert_mask_eq(&a, &b, "rollback");
            native.consume_token(id).unwrap();
            mixed.consume_token(id).unwrap();
        }
    }
    assert_eq!(
        native.is_accepting().unwrap(),
        mixed.is_accepting().unwrap()
    );
    assert!(
        native.is_accepting().unwrap(),
        "native rejected {document:?}"
    );
}

fn assert_invalid(input: &TopLevelGrammar, document: &[u8], permutation: &BytePermutation) {
    let (mut native, mut mixed) = matcher_pair(input, permutation);
    let ids: Vec<_> = document.iter().copied().map(u32::from).collect();
    let a = native.validate_tokens(&ids).unwrap();
    let b = mixed.validate_tokens(&ids).unwrap();
    assert_eq!(a, b, "invalid draft {document:?}");
    assert!(
        a < ids.len(),
        "invalid draft unexpectedly accepted {document:?}"
    );
}

fn grammar(config: &str) -> TopLevelGrammar {
    TopLevelGrammar::from_lark(format!("start: ranges \"!\"\nranges: %int_ranges {config}"))
}

fn permutations() -> Vec<BytePermutation> {
    let mut p9 = std::array::from_fn(|idx| idx as u8);
    p9.swap(0x0a, 0x0d);
    let mut p10 = std::array::from_fn(|idx| idx as u8);
    p10.swap(0x61, 0xff);
    vec![
        BytePermutation::identity(),
        BytePermutation::new(std::array::from_fn(|idx| 255 - idx as u8)).unwrap(),
        BytePermutation::new(p9).unwrap(),
        BytePermutation::new(p10).unwrap(),
        BytePermutation::new(std::array::from_fn(|idx| ((idx * 73 + 19) % 256) as u8)).unwrap(),
    ]
}

#[test]
fn ordered_intervals_width_separators_and_empty_sequences_match() {
    let ordered = grammar(r#"{"min":0,"max":20,"max_ranges":2}"#);
    let padded =
        grammar(r#"{"min":2,"max":12,"width":3,"separator":"§","min_ranges":1,"max_ranges":3}"#);
    let empty = grammar(r#"{"min":0,"max":0,"min_ranges":0,"max_ranges":1}"#);
    for permutation in permutations() {
        for document in ["20!", "0,3-5!", "1-3,5-7!", "0-20!"] {
            assert_document(&ordered, document, &permutation);
        }
        assert_invalid(&ordered, b"0,3-5,7!", &permutation);
        assert_invalid(&ordered, b"5-3!", &permutation);
        assert_invalid(&ordered, b"00!", &permutation);

        for document in ["012!", "002-003§010!", "002§003-004§012!"] {
            assert_document(&padded, document, &permutation);
        }
        assert_invalid(&padded, b"2!", &permutation);
        assert_invalid(&padded, b"001!", &permutation);
        assert_invalid(&padded, "002,003!".as_bytes(), &permutation);

        assert_document(&empty, "!", &permutation);
        assert_document(&empty, "0!", &permutation);
        assert_invalid(&empty, b"0,0!", &permutation);
    }
}

#[test]
fn large_numeric_domain_remains_compact_and_exact() {
    let input = grammar(r#"{"min":4000000000,"max":4000000001,"width":10,"max_ranges":1}"#);
    for permutation in permutations() {
        assert_document(&input, "4000000000!", &permutation);
        assert_document(&input, "4000000001!", &permutation);
        assert_invalid(&input, b"4000000002!", &permutation);
        assert_invalid(&input, b"3999999999!", &permutation);
    }
}

fn assert_direct_ids(input: &TopLevelGrammar, ids: &[u32], permutation: &BytePermutation) {
    let (mut native, mut mixed) = special_matcher_pair(input, permutation);
    let mut history = Vec::new();
    for &id in ids {
        let a = native.compute_mask().unwrap();
        let b = mixed.compute_mask().unwrap();
        assert_mask_eq(&a, &b, &format!("direct-ID mask after {history:?}"));
        assert!(a.is_allowed(id), "native direct ID {id} rejected");
        assert_eq!(a.is_allowed(100), b.is_allowed(100));
        native.consume_token(id).unwrap();
        mixed.consume_token(id).unwrap();
        history.push(id);
        if history.len() == 1 && ids.len() > 1 {
            native.rollback(1).unwrap();
            mixed.rollback(1).unwrap();
            let a = native.compute_mask().unwrap();
            let b = mixed.compute_mask().unwrap();
            assert_mask_eq(&a, &b, "direct-ID rollback");
            native.consume_token(id).unwrap();
            mixed.consume_token(id).unwrap();
        }
    }
    assert!(native.is_accepting().unwrap());
    assert!(mixed.is_accepting().unwrap());

    let (mut native, mut mixed) = special_matcher_pair(input, permutation);
    assert_eq!(native.validate_tokens(ids).unwrap(), ids.len());
    assert_eq!(mixed.validate_tokens(ids).unwrap(), ids.len());
}

#[test]
fn token_ranges_use_direct_special_ids() {
    let sequence = TopLevelGrammar::from_lark(
        "%llguidance { \"no_forcing\": true }\nstart: <[100]> <[200-201]> \"!\"".to_string(),
    );
    let plain_ff = TopLevelGrammar::from_lark(
        "%llguidance { \"no_forcing\": true }\nstart: <[255]>".to_string(),
    );
    for permutation in permutations() {
        assert_direct_ids(&sequence, &[100, 200, 33], &permutation);
        assert_direct_ids(&sequence, &[100, 201, 33], &permutation);
        assert_direct_ids(&plain_ff, &[255], &permutation);
    }
}
