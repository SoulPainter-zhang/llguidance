use std::sync::Arc;

use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    scheme3::{prepare_byte_conjugated_grammar, BytePermutation},
    toktrie::{
        InferenceCapabilities, SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv,
    },
    Matcher, ParserFactory, StopController,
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

struct DefaultMarkerEnv {
    trie: TokTrie,
}
impl TokenizerEnv for DefaultMarkerEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }
    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.trie.greedy_tokenize(bytes)
    }
}

fn words() -> Vec<Vec<u8>> {
    let mut words: Vec<_> = (0u16..=255).map(|byte| vec![byte as u8]).collect();
    words.push(b"\xff<eos>".to_vec());
    words
}

fn oob_trie(special: &[TokenId]) -> TokTrie {
    TokTrie::from(&TokRxInfo::new(257, 256), &words()).with_out_of_band_special_tokens(special)
}

fn factory(env: &TokEnv, ff_tokens: bool) -> ParserFactory {
    let caps = InferenceCapabilities {
        ff_tokens,
        backtrack: false,
        ..Default::default()
    };
    let mut factory = ParserFactory::new(env, caps, &[]).unwrap();
    factory.quiet();
    factory
}

fn matcher_pair(
    input: &TopLevelGrammar,
    permutation: &BytePermutation,
    native: TokTrie,
) -> (Matcher, Matcher) {
    let mixed = llguidance::scheme3::conjugate_tok_trie(&native, permutation);
    let native_env: TokEnv = Arc::new(RawByteEnv { trie: native });
    let mixed_env: TokEnv = Arc::new(RawByteEnv { trie: mixed });
    let native_factory = factory(&native_env, false);
    let mixed_factory = factory(&mixed_env, false);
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

fn permutations() -> Vec<BytePermutation> {
    vec![
        BytePermutation::identity(),
        BytePermutation::new(std::array::from_fn(|idx| 255 - idx as u8)).unwrap(),
        BytePermutation::new(std::array::from_fn(|idx| ((idx + 67) % 256) as u8)).unwrap(),
        BytePermutation::new(std::array::from_fn(|idx| {
            (idx as u8).wrapping_mul(37).wrapping_add(11)
        }))
        .unwrap(),
    ]
}

fn assert_mask_eq(native: &SimpleVob, mixed: &SimpleVob, context: &str) {
    for id in 0..=256 {
        assert_eq!(
            native.is_allowed(id),
            mixed.is_allowed(id),
            "{context}: token {id}"
        );
    }
}

fn no_forcing_lark(body: &str) -> TopLevelGrammar {
    TopLevelGrammar::from_lark(format!("%llguidance {{ \"no_forcing\": true }}\n{body}"))
}

struct MissingDirectEnv {
    trie: TokTrie,
}
impl TokenizerEnv for MissingDirectEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }
    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.trie.greedy_tokenize(bytes)
    }
    fn tokenize_is_canonical(&self) -> bool {
        false
    }
    fn missing_direct_mask_is_error(&self, direct_token: TokenId) -> bool {
        direct_token == 100
    }
}

#[test]
fn missing_required_direct_override_fails_instead_of_unknown_mask() {
    let env: TokEnv = Arc::new(MissingDirectEnv {
        trie: oob_trie(&[200, 256]),
    });
    let input = no_forcing_lark("start: <[100]> \"!\"");
    let mut matcher = Matcher::new(factory(&env, false).create_parser(input));
    assert!(matcher.compute_mask().unwrap().is_allowed(100));
    matcher.consume_token(100).unwrap();
    let error = matcher.compute_mask().unwrap_err().to_string();
    assert!(
        error.contains("missing compiled direct-event mask"),
        "{error}"
    );
}

#[test]
fn ordinary_direct_ids_survive_validate_rollback_reset_and_replay() {
    let input = no_forcing_lark("start: <[100]> <[200-201]> \"!\"");
    for permutation in permutations() {
        let native = oob_trie(&[200, 256]);
        let (mut native, mut mixed) = matcher_pair(&input, &permutation, native);
        assert_eq!(native.validate_tokens(&[100, 200, 33]).unwrap(), 3);
        assert_eq!(mixed.validate_tokens(&[100, 200, 33]).unwrap(), 3);
        for id in [100, 200] {
            let a = native.compute_mask().unwrap();
            let b = mixed.compute_mask().unwrap();
            assert_mask_eq(&a, &b, "before ordinary/special direct event");
            assert!(a.is_allowed(id));
            native.consume_token(id).unwrap();
            mixed.consume_token(id).unwrap();
        }
        native.rollback(2).unwrap();
        mixed.rollback(2).unwrap();
        for id in [100, 201, 33] {
            let a = native.compute_mask().unwrap();
            let b = mixed.compute_mask().unwrap();
            assert_mask_eq(&a, &b, "rollback and alternate direct-ID replay");
            assert!(a.is_allowed(id));
            native.consume_token(id).unwrap();
            mixed.consume_token(id).unwrap();
        }
        assert!(native.is_accepting().unwrap());
        assert!(mixed.is_accepting().unwrap());
        native.reset().unwrap();
        mixed.reset().unwrap();
        for id in [100, 200, 33] {
            native.consume_token(id).unwrap();
            mixed.consume_token(id).unwrap();
        }
        assert!(native.is_accepting().unwrap());
        assert!(mixed.is_accepting().unwrap());
    }
}

#[test]
fn direct_special_after_pending_lexeme_preserves_lexer_stack() {
    let input = no_forcing_lark("start: text <[200]> \"!\"\ntext: /a{0,3}/");
    for permutation in permutations() {
        let mut native_words = words();
        native_words[200] = b"\xff[200]".to_vec();
        let native = TokTrie::from(&TokRxInfo::new(257, 256), &native_words);
        let (mut native, mut mixed) = matcher_pair(&input, &permutation, native);
        for id in [97, 97, 200, 33] {
            let a = native.compute_mask().unwrap();
            let b = mixed.compute_mask().unwrap();
            assert_mask_eq(&a, &b, "direct special after pending text");
            assert!(a.is_allowed(id), "native rejected {id}");
            native.consume_token(id).unwrap();
            mixed.consume_token(id).unwrap();
        }
        assert!(native.is_accepting().unwrap());
        assert!(mixed.is_accepting().unwrap());
    }
}

#[test]
#[ignore = "stock native batch/direct-event behavior differs from per-token masks; covered by explicit native oracle Python closure"]
fn direct_id_event_matrix_covers_long_sequences_and_branch_switches() {
    let input = no_forcing_lark("start: item item \"!\"\nitem: \"x\" | <[100]> | <[200-201]>");
    let choices = [120, 100, 200, 201];
    for permutation in permutations() {
        for first in choices {
            for second in choices {
                let sequence = [first, second, 33];
                let native = oob_trie(&[200, 256]);
                let (mut native, mut mixed) = matcher_pair(&input, &permutation, native);
                assert_eq!(native.validate_tokens(&sequence).unwrap(), 3);
                assert_eq!(mixed.validate_tokens(&sequence).unwrap(), 3);
                let a = native.compute_mask().unwrap();
                let b = mixed.compute_mask().unwrap();
                assert_mask_eq(&a, &b, &format!("event matrix {sequence:?} initial"));
                // Stock direct-event validation is a batch boundary: an ordinary
                // prefix followed by a direct ID is not necessarily consumable
                // through the ordinary per-token mask path.
                native.consume_tokens(&sequence).unwrap();
                mixed.consume_tokens(&sequence).unwrap();
                assert!(native.is_accepting().unwrap());
                assert!(mixed.is_accepting().unwrap());
            }
        }
    }
}

#[test]
fn ordinary_mixed_bytes_cannot_spell_a_control_event() {
    let input = no_forcing_lark("start: <[100]>");
    for permutation in permutations() {
        let mut custom = words();
        custom[42] = b"\xff[100]".to_vec();
        let native = TokTrie::from(&TokRxInfo::new(257, 256), &custom)
            .with_out_of_band_special_tokens(&[256]);
        let (mut native, mut mixed) = matcher_pair(&input, &permutation, native);
        let a = native.compute_mask().unwrap();
        let b = mixed.compute_mask().unwrap();
        assert_mask_eq(&a, &b, "ordinary fake FF[100] token");
        assert!(!a.is_allowed(42));
        assert!(a.is_allowed(100));
        assert_eq!(native.validate_tokens(&[42, 100]).unwrap(), 0);
        assert_eq!(mixed.validate_tokens(&[42, 100]).unwrap(), 0);
        native.consume_token(100).unwrap();
        mixed.consume_token(100).unwrap();
        assert!(native.is_accepting().unwrap());
        assert!(mixed.is_accepting().unwrap());
    }
}

#[test]
fn generic_oob_marker_tokenization_is_data_only() {
    let trie = oob_trie(&[256]);
    let env = DefaultMarkerEnv { trie };
    let input = b"\xff[42]";
    let expected = env.tokenize_bytes(input);
    let (actual, fixed) = env.tokenize_bytes_marker(input);
    assert_eq!(actual, expected);
    assert_eq!(fixed, 0);
    assert_ne!(actual, vec![42]);
}

#[test]
fn stop_controller_does_not_strip_an_ordinary_ff_prefix() {
    let mut custom = words();
    custom[42] = vec![0xff, b'A'];
    let native =
        TokTrie::from(&TokRxInfo::new(257, 256), &custom).with_out_of_band_special_tokens(&[256]);
    let mixed = llguidance::scheme3::conjugate_tok_trie(&native, &BytePermutation::identity());
    let env: TokEnv = Arc::new(RawByteEnv { trie: mixed });
    let mut stop = StopController::new(env, vec![], Some("A".to_string()), vec![]).unwrap();
    let text = stop.commit_token(42);
    assert!(stop.is_stopped());
    assert_eq!(text, "\u{fffd}");
}

#[test]
fn legacy_ordinary_direct_forcing_rollback_uses_event_frame_length() {
    let native = TokTrie::from(&TokRxInfo::new(257, 256), &words());
    let env: TokEnv = Arc::new(DefaultMarkerEnv { trie: native });
    let factory = factory(&env, true);
    let input = TopLevelGrammar::from_lark("start: <[97]> \"!\"".to_string());
    let mut matcher =
        Matcher::new(factory.create_parser_from_init_default(GrammarInit::Serialized(input)));
    let mask = matcher.compute_mask().unwrap();
    assert!(mask.is_allowed(97));
    matcher.consume_token(97).unwrap();
    assert!(matcher.compute_mask().unwrap().is_allowed(33));
    matcher.rollback(1).unwrap();
    let mask = matcher.compute_mask().unwrap();
    assert!(mask.is_allowed(97));
    assert!(!mask.is_allowed(33));
    matcher.consume_token(97).unwrap();
    matcher.consume_token(33).unwrap();
    assert!(matcher.is_accepting().unwrap());
    matcher.reset().unwrap();
    assert_eq!(matcher.validate_tokens(&[97, 33]).unwrap(), 2);
    matcher.consume_token(97).unwrap();
    matcher.consume_token(33).unwrap();
    assert!(matcher.is_accepting().unwrap());
}
