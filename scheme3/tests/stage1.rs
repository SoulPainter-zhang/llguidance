use std::sync::Arc;

use llguidance::{
    api::GrammarInit,
    derivre::{ExprRef, JsonQuoteOptions, RegexAst},
    scheme3::{
        byte_regex_grammar, conjugate_regex_ast, conjugate_tok_trie, conjugated_byte_regex_grammar,
        BytePermutation,
    },
    toktrie::{
        InferenceCapabilities, SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv,
    },
    Matcher, ParserFactory,
};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};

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
    let mixed = conjugate_tok_trie(&native, permutation);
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

fn matcher(factory: &ParserFactory, init: GrammarInit) -> Matcher {
    Matcher::new(factory.create_parser_from_init_default(init))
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

fn permutation_cases() -> Vec<(&'static str, BytePermutation)> {
    let identity = BytePermutation::identity();
    let reverse = BytePermutation::new(std::array::from_fn(|idx| 255 - idx as u8)).unwrap();
    let rotate = BytePermutation::new(std::array::from_fn(|idx| ((idx + 1) % 256) as u8)).unwrap();
    let mut p9 = std::array::from_fn(|idx| idx as u8);
    p9.swap(0x0a, 0x0d);
    let p9 = BytePermutation::new(p9).unwrap();
    let mut p10 = std::array::from_fn(|idx| idx as u8);
    p10.swap(0x61, 0xff);
    let p10 = BytePermutation::new(p10).unwrap();
    let mut rng = StdRng::seed_from_u64(0x0053_4348_454d_4533);
    let mut random = std::array::from_fn(|idx| idx as u8);
    random.shuffle(&mut rng);
    let random = BytePermutation::new(random).unwrap();
    vec![
        ("identity", identity),
        ("reverse", reverse),
        ("rotate-no-fixed-points", rotate),
        ("P9-newline-carriage-return", p9),
        ("P10-a-ff", p10),
        ("random-fixed-seed", random),
    ]
}

fn any_byte() -> RegexAst {
    RegexAst::ByteSet(vec![u32::MAX; 8])
}

fn finite_byte_ast() -> RegexAst {
    let first = RegexAst::ByteSet(byte_set(&[0x00, 0x61, 0x80, 0xff]));
    let middle = RegexAst::Or(vec![
        RegexAst::ByteLiteral(vec![0x61, 0xff]),
        RegexAst::ByteLiteral(vec![0x00, 0x80]),
    ]);
    let tail = RegexAst::Repeat(
        Box::new(RegexAst::ByteSet(byte_set(&[0x61, 0x62, 0xff]))),
        1,
        3,
    );
    RegexAst::Concat(vec![first, middle, tail])
}

fn byte_set(bytes: &[u8]) -> Vec<u32> {
    let mut result = vec![0u32; 8];
    for &byte in bytes {
        result[byte as usize / 32] |= 1u32 << (byte % 32);
    }
    result
}

#[test]
fn permutation_is_total_reversible_and_allows_fixed_points() {
    for (name, permutation) in permutation_cases() {
        for byte in 0u16..=255 {
            let byte = byte as u8;
            assert_eq!(
                permutation.unmap_byte(permutation.map_byte(byte)),
                byte,
                "{name}"
            );
            assert_eq!(
                permutation.map_byte(permutation.unmap_byte(byte)),
                byte,
                "{name}"
            );
        }
    }
    let derangement =
        BytePermutation::new(std::array::from_fn(|idx| ((idx + 37) % 256) as u8)).unwrap();
    assert!((0u16..=255).all(|idx| derangement.map_byte(idx as u8) != idx as u8));

    let mut duplicate = std::array::from_fn(|idx| idx as u8);
    duplicate[255] = 0;
    assert!(BytePermutation::new(duplicate).is_err());
}

#[test]
fn trie_preserves_ids_and_separates_ff_data_from_specials() {
    for (name, permutation) in permutation_cases() {
        let native = native_trie();
        let mixed = conjugate_tok_trie(&native, &permutation);
        assert!(!mixed.uses_in_band_special_tokens(), "{name}");
        assert_eq!(mixed.get_special_tokens(), vec![256], "{name}");
        for id in 0..256u32 {
            let expected = permutation.map_bytes(&[id as u8]);
            assert_eq!(mixed.token(id), expected, "{name} token {id}");
            assert!(!mixed.is_special_token(id), "{name} token {id}");
            assert_eq!(mixed.token_len(id), 1, "{name} token {id}");
            assert_eq!(mixed.decode_raw(&[id]), expected, "{name} token {id}");
        }
        assert!(mixed.is_special_token(256), "{name}");
        assert!(mixed.uses_in_band_special_tokens() == native.uses_in_band_special_tokens());

        let mut allowed = SimpleVob::alloc(257);
        allowed.set_all(true);
        let filtered = mixed.filter(&allowed);
        assert!(!filtered.uses_in_band_special_tokens(), "{name}");
        assert_eq!(filtered.get_special_tokens(), vec![256], "{name}");
        assert!(!filtered.is_special_token(0x61), "{name}");
    }
}

#[test]
fn byteset_mapping_covers_every_ordered_byte_pair() {
    let permutation = &permutation_cases()[4].1;
    for first in 0u16..=255 {
        for second in 0u16..=255 {
            let ast = RegexAst::ByteSet(byte_set(&[first as u8, second as u8]));
            let mapped = conjugate_regex_ast(&ast, permutation).unwrap();
            let RegexAst::ByteSet(actual) = mapped else {
                panic!("expected ByteSet")
            };
            let expected = byte_set(&[
                permutation.map_byte(first as u8),
                permutation.map_byte(second as u8),
            ]);
            assert_eq!(actual, expected, "ordered pair ({first}, {second})");
        }
    }
}

#[test]
fn full_parser_masks_match_for_all_ordered_byte_histories() {
    let permutation = &permutation_cases()[4].1;
    let (native_env, mixed_env) = env_pair(permutation);
    let native_factory = factory(&native_env);
    let mixed_factory = factory(&mixed_env);
    let ast = RegexAst::Concat(vec![any_byte(), any_byte()]);
    let mut native = matcher(&native_factory, byte_regex_grammar(ast.clone()).unwrap());
    let mut mixed = matcher(
        &mixed_factory,
        conjugated_byte_regex_grammar(&ast, permutation).unwrap(),
    );

    for first in 0..256u32 {
        for second in 0..256u32 {
            native.reset().unwrap();
            mixed.reset().unwrap();
            assert_mask_eq(
                &native.compute_mask().unwrap(),
                &mixed.compute_mask().unwrap(),
                &format!("initial pair ({first}, {second})"),
            );
            native.consume_token(first).unwrap();
            mixed.consume_token(first).unwrap();
            assert_mask_eq(
                &native.compute_mask().unwrap(),
                &mixed.compute_mask().unwrap(),
                &format!("after first={first}, second={second}"),
            );
            native.consume_token(second).unwrap();
            mixed.consume_token(second).unwrap();
            // No next-token mask exists after the completed two-byte lexeme.
            // Compare the terminal state directly, then reuse both parsers via reset().
            assert_eq!(
                native.is_accepting().unwrap(),
                mixed.is_accepting().unwrap()
            );
            assert!(native.is_accepting().unwrap());
        }
    }
}

#[test]
fn random_valid_histories_and_invalid_drafts_match_for_all_profiles() {
    for (name, permutation) in permutation_cases() {
        let (native_env, mixed_env) = env_pair(&permutation);
        let native_factory = factory(&native_env);
        let mixed_factory = factory(&mixed_env);
        let ast = finite_byte_ast();
        let mut rng = StdRng::seed_from_u64(0x1234_9876);

        for trace in 0..64 {
            let mut native = matcher(&native_factory, byte_regex_grammar(ast.clone()).unwrap());
            let mut mixed = matcher(
                &mixed_factory,
                conjugated_byte_regex_grammar(&ast, &permutation).unwrap(),
            );
            for step in 0..8 {
                let accepting = native.is_accepting().unwrap();
                assert_eq!(accepting, mixed.is_accepting().unwrap());
                if accepting {
                    break;
                }
                let native_mask = native.compute_mask().unwrap();
                let mixed_mask = mixed.compute_mask().unwrap();
                assert_mask_eq(
                    &native_mask,
                    &mixed_mask,
                    &format!("{name} trace {trace} step {step}"),
                );
                let allowed: Vec<_> = native_mask.iter().filter(|&id| id < 256).collect();
                assert!(
                    !allowed.is_empty(),
                    "grammar dead end in {name} trace {trace}"
                );
                let token = allowed[rng.random_range(0..allowed.len())];
                let a = native.consume_token(token);
                let b = mixed.consume_token(token);
                assert_eq!(a.is_ok(), b.is_ok(), "{name} token {token}");
                a.unwrap();
                b.unwrap();
            }
        }

        let mut native = matcher(&native_factory, byte_regex_grammar(ast.clone()).unwrap());
        let mut mixed = matcher(
            &mixed_factory,
            conjugated_byte_regex_grammar(&ast, &permutation).unwrap(),
        );
        for draft_idx in 0..256 {
            let len = rng.random_range(0..10);
            let draft: Vec<_> = (0..len).map(|_| rng.random_range(0..257)).collect();
            let a = native.validate_tokens(&draft).unwrap();
            let b = mixed.validate_tokens(&draft).unwrap();
            assert_eq!(a, b, "{name} invalid draft {draft_idx}: {draft:?}");
        }
    }
}

#[test]
fn unsupported_nodes_fail_closed() {
    let permutation = BytePermutation::identity();
    for ast in [
        RegexAst::Regex("[a-z]+".to_string()),
        RegexAst::SearchRegex("[a-z]+".to_string()),
        RegexAst::MultipleOf(3, 0),
        RegexAst::JsonQuote(
            Box::new(RegexAst::Literal("x".to_string())),
            JsonQuoteOptions::regular(),
        ),
        RegexAst::ExprRef(ExprRef::EMPTY_STRING),
    ] {
        assert!(conjugate_regex_ast(&ast, &permutation).is_err());
    }
}
