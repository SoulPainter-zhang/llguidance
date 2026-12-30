//! Explicit GLM native-vs-mixed segment differential on generated v2 artifacts.

use std::{env, fs, path::PathBuf};

use anyhow::{ensure, Context, Result};
use llguidance::toktrie::TokenizerEnv;
use llguidance_scheme3::{
    load_trusted_permutation, MixedArtifact, MixedCanonicalizer,
};
use serde_json::json;
use tokenizers::{Model, Tokenizer};

fn carrier(raw: &[u8]) -> String {
    let kept: Vec<u16> = (b'!' as u16..=b'~' as u16)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    raw.iter()
        .map(|&byte| {
            let value = byte as u16;
            if kept.contains(&value) {
                char::from_u32(value as u32).unwrap()
            } else {
                let missing = (0..value).filter(|item| !kept.contains(item)).count() as u32;
                char::from_u32(256 + missing).unwrap()
            }
        })
        .collect()
}

fn native_ids(native: &Tokenizer, raw: &[u8]) -> Result<Vec<u32>> {
    if raw.is_empty() {
        return Ok(vec![]);
    }
    Ok(native
        .get_model()
        .tokenize(&carrier(raw))
        .map_err(|error| anyhow::anyhow!(error.to_string()))?
        .into_iter()
        .map(|token| token.id)
        .collect())
}

fn check_segment(
    native: &Tokenizer,
    artifact: &MixedArtifact,
    permutation: &llguidance_scheme3::BytePermutation,
    raw: &[u8],
) -> Result<()> {
    let expected = native_ids(native, raw)?;
    let mixed = permutation.map_bytes(raw);
    let actual = artifact.encode_segment(&mixed);
    ensure!(
        actual == expected,
        "GLM segment mismatch: raw={raw:?}, native={expected:?}, mixed={actual:?}"
    );
    Ok(())
}

fn next_random(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn run_profile(root: PathBuf) -> Result<()> {
    let artifact_path = root.join("bundle/runtime/mixed_tokenizer.json");
    let artifact_bytes = fs::read(&artifact_path)?;
    let artifact = MixedArtifact::from_json_slice(&artifact_bytes)?;
    let source_bytes = fs::read(root.join("native-effective-tokenizer.json"))?;
    artifact.verify_source_file("effective_tokenizer.json", &source_bytes)?;
    let mut bad_source = source_bytes.clone();
    bad_source[0] ^= 1;
    ensure!(artifact
        .verify_source_file("effective_tokenizer.json", &bad_source)
        .is_err());
    let mut mutated: serde_json::Value = serde_json::from_slice(&artifact_bytes)?;
    mutated["payload"]["bpe_ignore_merges"] = serde_json::Value::Bool(false);
    ensure!(MixedArtifact::from_json_slice(&serde_json::to_vec(&mutated)?).is_err());

    let permutation =
        load_trusted_permutation(root.join("bundle/trusted/byte_permutation.json"), &artifact)?;
    let native = Tokenizer::from_bytes(&source_bytes).map_err(|error| anyhow::anyhow!(error))?;
    let mut ordinary_vocab = 0usize;
    for token_id in 0..artifact.model_vocab_size() {
        if artifact.is_added_id(token_id) {
            continue;
        }
        let Ok(mixed_bytes) = artifact.token_bytes(token_id) else {
            continue;
        };
        let raw = permutation.unmap_bytes(mixed_bytes);
        let expected = native_ids(&native, &raw)?;
        ensure!(
            expected == vec![token_id],
            "GLM whole-vocab native lookup changed"
        );
        check_segment(&native, &artifact, &permutation, &raw)?;
        ensure!(permutation.unmap_bytes(artifact.token_bytes(token_id)?) == raw);
        ordinary_vocab += 1;
    }
    let mut one_two = 0usize;
    for first in 0u16..=255 {
        check_segment(&native, &artifact, &permutation, &[first as u8])?;
        one_two += 1;
        for second in 0u16..=255 {
            check_segment(
                &native,
                &artifact,
                &permutation,
                &[first as u8, second as u8],
            )?;
            one_two += 1;
        }
    }
    let lengths = [
        0usize, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 511, 512, 513,
    ];
    let mut random_state = 20_261_125u64;
    for _ in 0..25_000 {
        let length = lengths[(next_random(&mut random_state) % lengths.len() as u64) as usize];
        let mut raw = Vec::with_capacity(length);
        for _ in 0..length {
            raw.push((next_random(&mut random_state) >> 32) as u8);
        }
        check_segment(&native, &artifact, &permutation, &raw)?;
    }
    let canonicalizer =
        MixedCanonicalizer::from_native_tokenizer_json(&source_bytes, &artifact, &permutation)?;
    let canonicalizer_json = canonicalizer.to_json()?;
    let canonicalizer = MixedCanonicalizer::from_json_slice(&canonicalizer_json, &artifact)?;
    let native_env = artifact
        .bind_native_tokenizer_json(&source_bytes, &permutation)?
        .canonical_native_env()?;
    for text in [
        "hello world",
        "I'm you're they'll we'd it's",
        "0 1 12 123 1234 12345 123456 1234567",
        "{\"name\":\"value\",\"count\":12345}",
        "  spaces  \n\nnext\tline  x",
        "中文混合 English 1234",
        "é e\u{301} Å A\u{30a}",
        "\u{2003}\u{3000}\u{2028}unicode whitespace",
    ] {
        let native_bytes = text.as_bytes();
        let actual = canonicalizer.tokenize_bytes_marker(&permutation.map_bytes(native_bytes))?;
        ensure!(
            actual.token_ids == native_env.tokenize_bytes(native_bytes),
            "GLM lazy full tokenization mismatch: {text:?}"
        );
        ensure!(actual.num_fixed == 0);
    }
    for native_bytes in [
        b"\xffa".as_slice(),
        b"a\xc0\xaf",
        b"\xe2\x82",
        b"valid \xe2\x82\xac invalid \xed\xa0\x80 tail",
    ] {
        let actual = canonicalizer.tokenize_bytes_marker(&permutation.map_bytes(native_bytes))?;
        ensure!(
            actual.token_ids == native_env.tokenize_bytes(native_bytes),
            "GLM lazy invalid UTF-8 mismatch: {native_bytes:?}"
        );
    }
    let report = json!({
        "status": "PASS",
        "profile": root.file_name().unwrap().to_string_lossy(),
        "ordinary_vocab": ordinary_vocab,
        "one_two_byte_segments": one_two,
        "random_segments": 25_000,
        "lazy_full_tokenization": true,
        "effective_source_binding": true,
        "source_mutation_rejected": true,
        "artifact_digest_mutation_rejected": true,
        "native_model": "tokenizers model.tokenize(ByteLevel carriers)",
        "mismatches": 0,
    });
    let mut encoded = serde_json::to_vec_pretty(&report)?;
    encoded.push(b'\n');
    fs::write(root.join("rust-glm-segment-differential.json"), encoded)?;
    println!("{report}");
    Ok(())
}

#[test]
#[ignore = "requires generated presearch-nine-v2 GLM artifacts"]
fn glm52_and_glm53_native_segments_match_in_rust() -> Result<()> {
    let base = env::var("SCHEME3_GLM_PRESEARCH_ROOT")
        .context("set SCHEME3_GLM_PRESEARCH_ROOT to presearch-nine-v2")?;
    for name in ["glm52", "glm53"] {
        run_profile(PathBuf::from(&base).join(name))
            .with_context(|| format!("GLM Rust segment differential: {name}"))?;
    }
    Ok(())
}
