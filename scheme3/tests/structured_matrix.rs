use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::Arc,
};

use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    scheme3::{
        export_prepared_grammar, import_prepared_grammar, prepare_byte_conjugated_grammar,
        BytePermutation, PreparedGrammarWire,
    },
    toktrie::{InferenceCapabilities, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv},
    Matcher, ParserFactory,
};
use serde_json::{json, Value};

#[derive(Clone)]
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

#[derive(Clone, Debug)]
struct Case {
    category: String,
    feature: String,
    name: String,
    grammar_format: String,
    grammar: Value,
    document: String,
    events: Vec<Value>,
    invalid: Vec<String>,
}

impl Case {
    fn from_value(value: &Value) -> Self {
        let invalid = value["invalid"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .map(|item| item.as_str().unwrap().to_string())
                    .collect()
            })
            .unwrap_or_default();
        Self {
            category: value["category"].as_str().unwrap().to_string(),
            feature: value["feature"].as_str().unwrap().to_string(),
            name: value["name"].as_str().unwrap().to_string(),
            grammar_format: value["grammar_format"].as_str().unwrap().to_string(),
            grammar: value["grammar"].clone(),
            document: value["document"].as_str().unwrap().to_string(),
            events: value["events"].as_array().cloned().unwrap_or_default(),
            invalid,
        }
    }

    fn id(&self) -> String {
        format!("{}/{}/{}", self.category, self.feature, self.name)
    }

    fn ids(&self) -> Result<Vec<TokenId>, String> {
        if self.events.is_empty() {
            return Ok(self.document.bytes().map(TokenId::from).collect());
        }
        let mut ids = Vec::new();
        for event in &self.events {
            if let Some(id) = event.as_u64() {
                ids.push(TokenId::try_from(id).map_err(|_| format!("token ID overflow: {id}"))?);
            } else if let Some(bytes) = event.as_str() {
                ids.extend(bytes.bytes().map(TokenId::from));
            } else {
                return Err(format!("invalid event in {}: {event}", self.id()));
            }
        }
        Ok(ids)
    }

    fn grammar(&self) -> Result<TopLevelGrammar, String> {
        match self.grammar_format.as_str() {
            "regex" => Ok(TopLevelGrammar::from_regex(self.grammar.as_str().unwrap())),
            "json_schema" => Ok(TopLevelGrammar::from_json_schema(self.grammar.clone())),
            "lark" => Ok(TopLevelGrammar::from_lark(
                self.grammar.as_str().unwrap().to_string(),
            )),
            "top_level_json" => serde_json::from_value(self.grammar.clone())
                .map_err(|error| format!("top-level grammar JSON: {error}")),
            other => Err(format!("unknown grammar_format {other}")),
        }
    }
}

fn catalog() -> &'static Value {
    static CATALOG: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    CATALOG.get_or_init(|| {
        serde_json::from_str(include_str!("structured_cases.json"))
            .expect("valid structured case catalog")
    })
}

fn cases() -> Vec<Case> {
    catalog()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(Case::from_value)
        .collect()
}

fn native_trie() -> TokTrie {
    let mut words: Vec<_> = (0u16..=255).map(|byte| vec![byte as u8]).collect();
    words.push(b"\xff<eos>".to_vec());
    // These OOB special tokens deliberately have no legacy 0xFF prefix, just
    // like real mixed-tokenizer artifacts. Named lookup must use special IDs.
    for word in [
        b"<|python_tag|>".as_slice(),
        b"<|eom_id|>".as_slice(),
        b"<think>".as_slice(),
        b"</think>".as_slice(),
    ] {
        words.push(word.to_vec());
    }
    TokTrie::from(&TokRxInfo::new(words.len() as u32, 256), &words)
        .with_out_of_band_special_tokens(&[256, 257, 258, 259, 260])
}

fn factory(env: &TokEnv) -> ParserFactory {
    let mut factory = ParserFactory::new(env, InferenceCapabilities::default(), &[]).unwrap();
    factory.quiet();
    factory
}

fn matcher_pair(
    input: &TopLevelGrammar,
    permutation: &BytePermutation,
) -> Result<(TokEnv, TokEnv, Matcher, Matcher), String> {
    matcher_pair_with_limits(input, permutation, ParserLimits::default())
}

fn matcher_pair_with_limits(
    input: &TopLevelGrammar,
    permutation: &BytePermutation,
    limits: ParserLimits,
) -> Result<(TokEnv, TokEnv, Matcher, Matcher), String> {
    let native = native_trie();
    let mixed = llguidance::scheme3::conjugate_tok_trie(&native, permutation);
    let native_env: TokEnv = Arc::new(RawByteEnv { trie: native });
    let mixed_env: TokEnv = Arc::new(RawByteEnv { trie: mixed });
    let native_factory = factory(&native_env);
    let mut mixed_factory = factory(&mixed_env);
    let native_init = GrammarInit::Serialized(input.clone());
    let prepared = prepare_byte_conjugated_grammar(
        input.clone(),
        Some(native_env.clone()),
        limits.clone(),
        permutation,
    )
    .map_err(|error| format!("mixed prepare: {error}"))?;
    // Every catalog case must survive the production semantic wire, not merely
    // the in-memory trusted representation.
    let wire = export_prepared_grammar(&prepared, &limits)
        .map_err(|error| format!("wire export: {error}"))?;
    let encoded =
        serde_json::to_vec(&wire).map_err(|error| format!("wire JSON encode: {error}"))?;
    let decoded: PreparedGrammarWire =
        serde_json::from_slice(&encoded).map_err(|error| format!("wire JSON decode: {error}"))?;
    let (mixed_init, imported_limits) =
        import_prepared_grammar(decoded).map_err(|error| format!("wire import: {error}"))?;
    let reexported = export_prepared_grammar(&mixed_init, &imported_limits)
        .map_err(|error| format!("wire re-export: {error}"))?;
    if serde_json::to_value(&wire).unwrap() != serde_json::to_value(&reexported).unwrap() {
        return Err("wire re-export differs after roundtrip".to_string());
    }
    *mixed_factory.limits_mut() = imported_limits;
    Ok((
        native_env.clone(),
        mixed_env,
        Matcher::new(native_factory.create_parser_from_init_default(native_init)),
        Matcher::new(mixed_factory.create_parser_from_init_default(mixed_init)),
    ))
}

fn masks(native: &mut Matcher, mixed: &mut Matcher, context: &str) -> Result<(), String> {
    let a = native
        .compute_mask()
        .map_err(|error| format!("oracle mask {context}: {error}"))?;
    let b = mixed
        .compute_mask()
        .map_err(|error| format!("mixed mask {context}: {error}"))?;
    if a.len() != b.len() || a.as_slice() != b.as_slice() {
        let differences: Vec<String> = (0..a.len() as u32)
            .filter(|&id| a.is_allowed(id) != b.is_allowed(id))
            .take(24)
            .map(|id| {
                format!(
                    "{id}:{}{}",
                    if a.is_allowed(id) {
                        "native+"
                    } else {
                        "native-"
                    },
                    if b.is_allowed(id) {
                        "/mixed+"
                    } else {
                        "/mixed-"
                    }
                )
            })
            .collect();
        return Err(format!(
            "mask mismatch {context}; differences {differences:?}"
        ));
    }
    Ok(())
}

fn consume(native: &mut Matcher, mixed: &mut Matcher, id: TokenId) -> Result<(), String> {
    native
        .consume_token(id)
        .map_err(|error| format!("oracle consume {id}: {error}"))?;
    mixed
        .consume_token(id)
        .map_err(|error| format!("mixed consume {id}: {error}"))?;
    Ok(())
}

fn validation(native: &mut Matcher, mixed: &mut Matcher, ids: &[TokenId]) -> Result<(), String> {
    let a = native
        .validate_tokens(ids)
        .map_err(|error| error.to_string());
    let b = mixed
        .validate_tokens(ids)
        .map_err(|error| error.to_string());
    match (a, b) {
        (Ok(a), Ok(b)) if a == b => Ok(()),
        (Ok(a), Ok(b)) => Err(format!("validate prefix mismatch: oracle {a}, mixed {b}")),
        (Err(_), Err(_)) => Ok(()),
        (a, b) => Err(format!(
            "validate error mismatch: oracle {a:?}, mixed {b:?}"
        )),
    }
}

fn run_case(case: &Case, permutation: &BytePermutation) -> Result<Value, String> {
    let input = case.grammar()?;
    let (native_env, mixed_env, mut native, mut mixed) = matcher_pair(&input, permutation)?;
    let ids: Vec<TokenId> = case.ids()?;
    let mut mask_checks = 0usize;
    for (offset, &id) in ids.iter().enumerate() {
        masks(&mut native, &mut mixed, &format!("byte {offset}"))?;
        mask_checks += 1;
        let allowed = native
            .compute_mask()
            .map_err(|error| format!("oracle mask for document: {error}"))?
            .is_allowed(id);
        if !allowed {
            let mask = native.compute_mask().map_err(|error| error.to_string())?;
            let allowed_bytes: Vec<u8> = (0u16..=255)
                .map(|byte| byte as u8)
                .filter(|&byte| mask.is_allowed(TokenId::from(byte)))
                .collect();
            return Err(format!(
                "oracle rejects document at byte {offset} ({id}); allowed bytes {allowed_bytes:?}"
            ));
        }
        consume(&mut native, &mut mixed, id)?;
    }
    let native_accepting = native
        .is_accepting()
        .map_err(|error| format!("oracle accepting: {error}"))?;
    let mixed_accepting = mixed
        .is_accepting()
        .map_err(|error| format!("mixed accepting: {error}"))?;
    if native_accepting != mixed_accepting {
        return Err(format!(
            "accepting mismatch: oracle {native_accepting}, mixed {mixed_accepting}"
        ));
    }
    if !native_accepting {
        return Err("oracle does not accept documented valid sample".to_string());
    }

    let native_bytes = native_env.tok_trie().decode(&ids);
    let mut trusted_output = Vec::new();
    for &id in &ids {
        if native_env.tok_trie().is_special_token(id) {
            trusted_output.extend_from_slice(&native_env.tok_trie().decode(&[id]));
        } else {
            trusted_output
                .extend_from_slice(&permutation.unmap_bytes(mixed_env.tok_trie().token(id)));
        }
    }
    if trusted_output != native_bytes || native_bytes != case.document.as_bytes() {
        return Err(format!(
            "trusted final-byte output mismatch: expected {:?}, oracle {:?}, trusted {:?}",
            case.document.as_bytes(),
            native_bytes,
            trusted_output
        ));
    }

    let rewind = ids.len().min(2);
    if rewind > 0 {
        native
            .rollback(rewind)
            .map_err(|error| format!("oracle rollback: {error}"))?;
        mixed
            .rollback(rewind)
            .map_err(|error| format!("mixed rollback: {error}"))?;
        masks(&mut native, &mut mixed, "after rollback")?;
        mask_checks += 1;
        for &id in &ids[ids.len() - rewind..] {
            consume(&mut native, &mut mixed, id)?;
        }
    }

    native
        .reset()
        .map_err(|error| format!("oracle reset: {error}"))?;
    mixed
        .reset()
        .map_err(|error| format!("mixed reset: {error}"))?;
    validation(&mut native, &mut mixed, &ids)?;
    for invalid in &case.invalid {
        let invalid_ids: Vec<TokenId> = invalid.bytes().map(TokenId::from).collect();
        validation(&mut native, &mut mixed, &invalid_ids)?;
    }
    for &id in &ids {
        consume(&mut native, &mut mixed, id)?;
    }
    let replay_native = native.is_accepting().map_err(|error| error.to_string());
    let replay_mixed = mixed.is_accepting().map_err(|error| error.to_string());
    if replay_native != Ok(true) || replay_mixed != Ok(true) {
        return Err(format!(
            "replay accepting mismatch: oracle {replay_native:?}, mixed {replay_mixed:?}"
        ));
    }
    Ok(json!({
        "mask_checks": mask_checks,
        "token_ids": ids.len(),
        "invalid_drafts": case.invalid.len(),
        "rollback_tokens": rewind,
        "output_bytes": native_bytes.len(),
        "reset_replay": true,
    }))
}

#[test]
fn wire_preserves_top_level_max_tokens_and_custom_limits() {
    let mut input = TopLevelGrammar::from_lark(r#"start: "ab""#.to_string());
    input.max_tokens = Some(1);
    let limits = ParserLimits {
        step_lexer_fuel: ParserLimits::default().step_lexer_fuel - 17,
        step_max_items: ParserLimits::default().step_max_items - 19,
        ..ParserLimits::default()
    };
    let (_, _, mut native, mut mixed) =
        matcher_pair_with_limits(&input, &BytePermutation::identity(), limits).unwrap();
    masks(&mut native, &mut mixed, "max_tokens initial").unwrap();
    consume(&mut native, &mut mixed, TokenId::from(b'a')).unwrap();
    let native_result = native.consume_token(TokenId::from(b'b'));
    let mixed_result = mixed.consume_token(TokenId::from(b'b'));
    assert!(native_result.is_err(), "native max_tokens was not enforced");
    assert!(
        mixed_result.is_err(),
        "top-level max_tokens was lost during prepared wire roundtrip"
    );
}

fn permutations() -> Vec<(String, BytePermutation)> {
    let identity = BytePermutation::identity();
    let reverse = BytePermutation::new(std::array::from_fn(|idx| 255 - idx as u8)).unwrap();
    let rotate = BytePermutation::new(std::array::from_fn(|idx| ((idx + 1) % 256) as u8)).unwrap();
    let affine = BytePermutation::new(std::array::from_fn(|idx| {
        (idx as u8).wrapping_mul(37).wrapping_add(11)
    }))
    .unwrap();
    let mut newline = std::array::from_fn(|idx| idx as u8);
    newline.swap(0x0a, 0x0d);
    let newline = BytePermutation::new(newline).unwrap();
    let mut ff = std::array::from_fn(|idx| idx as u8);
    ff.swap(0x61, 0xff);
    let ff = BytePermutation::new(ff).unwrap();
    vec![
        ("identity".into(), identity),
        ("reverse".into(), reverse),
        ("rotate-no-fixed".into(), rotate),
        ("affine-37-11".into(), affine),
        ("swap-newline-cr".into(), newline),
        ("swap-a-ff".into(), ff),
    ]
}

fn filter(name: &str) -> Option<BTreeSet<String>> {
    env::var(name).ok().map(|value| {
        value
            .split(',')
            .filter(|item| !item.is_empty())
            .map(str::to_string)
            .collect()
    })
}

fn report_paths() -> (PathBuf, PathBuf) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("reports");
    let stem =
        env::var("SCHEME3_MATRIX_REPORT_STEM").unwrap_or_else(|_| "structured-matrix".to_string());
    (
        root.join(format!("{stem}.json")),
        root.join(format!("{stem}.md")),
    )
}

#[test]
fn catalog_has_five_unique_samples_per_feature() {
    let cases = cases();
    assert_eq!(catalog()["format"], "scheme3-structured-cases-v1");
    let mut counts = BTreeMap::<(String, String), usize>::new();
    let mut ids = BTreeSet::new();
    for case in &cases {
        *counts
            .entry((case.category.clone(), case.feature.clone()))
            .or_default() += 1;
        assert!(ids.insert(case.id()), "duplicate case {}", case.id());
    }
    let missing: Vec<_> = counts
        .iter()
        .filter(|(_, count)| **count < 5)
        .map(|(key, count)| format!("{key:?}: {count}"))
        .collect();
    assert!(
        missing.is_empty(),
        "features with fewer than five: {missing:?}"
    );
    assert!(cases.len() >= 100, "unexpectedly small matrix");
}

#[test]
fn oob_named_specials_resolve_without_ff_prefix() {
    let native = native_trie();
    assert_eq!(native.get_special_token("<|python_tag|>"), Some(257));
    assert_eq!(native.get_special_token("<think>"), Some(259));
    assert_eq!(native.get_special_token("</think>"), Some(260));
    let permutation = &permutations()[3].1;
    let mixed = llguidance::scheme3::conjugate_tok_trie(&native, permutation);
    for id in 0..=255 {
        assert_eq!(mixed.token(id), permutation.map_bytes(&[id as u8]));
    }
    assert_eq!(mixed.token(257), native.token(257));
}

#[test]
fn oob_specials_are_not_json_string_data_candidates() {
    let case = cases()
        .into_iter()
        .find(|case| {
            case.category == "json_schema"
                && case.feature == "type"
                && case.name.ends_with("/string")
        })
        .expect("JSON string regression case");
    let reverse = &permutations()[1].1;
    let metrics =
        run_case(&case, reverse).expect("OOB special IDs must stay out of JSON text masks");
    assert!(metrics["mask_checks"].as_u64().unwrap() > 0);
}

#[test]
#[ignore = "explicit comprehensive native/mixed structured-output matrix"]
fn structured_native_mixed_matrix() {
    let all_cases = cases();
    let category_filter = filter("SCHEME3_MATRIX_CATEGORIES");
    let feature_filter = filter("SCHEME3_MATRIX_FEATURES");
    let profile_filter = filter("SCHEME3_MATRIX_PROFILES");
    let selected_cases: Vec<_> = all_cases
        .iter()
        .filter(|case| {
            category_filter
                .as_ref()
                .is_none_or(|items| items.contains(&case.category))
                && feature_filter
                    .as_ref()
                    .is_none_or(|items| items.contains(&case.feature))
        })
        .collect();
    let selected_permutations: Vec<_> = permutations()
        .into_iter()
        .filter(|(name, _)| {
            profile_filter
                .as_ref()
                .is_none_or(|items| items.contains(name))
        })
        .collect();
    assert!(!selected_cases.is_empty());
    assert!(!selected_permutations.is_empty());

    let mut results = Vec::new();
    let mut feature_stats = BTreeMap::<(String, String), (usize, usize, usize, usize)>::new();
    for case in &selected_cases {
        for (profile_name, permutation) in &selected_permutations {
            let outcome = catch_unwind(AssertUnwindSafe(|| run_case(case, permutation)));
            let (status, detail, metrics) = match outcome {
                Ok(Ok(metrics)) => ("PASS".to_string(), Value::Null, metrics),
                Ok(Err(error)) => ("FAIL".to_string(), json!(error), Value::Null),
                Err(payload) => {
                    let message = payload
                        .downcast_ref::<&str>()
                        .map(|value| (*value).to_string())
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "unknown panic".to_string());
                    ("PANIC".to_string(), json!(message), Value::Null)
                }
            };
            let entry = feature_stats
                .entry((case.category.clone(), case.feature.clone()))
                .or_insert((0, 0, 0, 0));
            entry.0 = all_cases
                .iter()
                .filter(|candidate| {
                    candidate.category == case.category && candidate.feature == case.feature
                })
                .count();
            entry.1 += 1;
            if status == "PASS" {
                entry.2 += 1;
            } else {
                entry.3 += 1;
            }
            results.push(json!({
                "category": case.category,
                "feature": case.feature,
                "name": case.name,
                "profile": profile_name,
                "status": status,
                "detail": detail,
                "metrics": metrics,
            }));
        }
    }

    let features: Vec<Value> = feature_stats
        .iter()
        .map(|((category, feature), (samples, runs, passed, failed))| {
            json!({
                "category": category,
                "feature": feature,
                "samples": samples,
                "runs": runs,
                "passed": passed,
                "failed": failed,
            })
        })
        .collect();
    let passed = results
        .iter()
        .filter(|item| item["status"] == "PASS")
        .count();
    let failed = results.len() - passed;
    let report = json!({
        "format": "scheme3-structured-matrix-v1",
        "oracle": "current native llguidance; identical token IDs; trusted inverse final-byte comparison",
        "cloud_input": "mixed tokenizer, mixed bytes and conjugated grammar only",
        "catalog_samples": all_cases.len(),
        "selected_samples": selected_cases.len(),
        "runs": results.len(),
        "passed": passed,
        "failed": failed,
        "profiles": selected_permutations.iter().map(|(name, _)| name).collect::<Vec<_>>(),
        "features": features,
        "results": results,
    });
    let (json_path, markdown_path) = report_paths();
    fs::create_dir_all(json_path.parent().unwrap()).unwrap();
    fs::write(&json_path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    let mut markdown = format!(
        "# Structured native/mixed matrix\n\n- Catalog samples: {}\n- Selected samples: {}\n- Runs: {}\n- Passed: {}\n- Failed: {}\n\n| Category | Feature | Samples | Runs | Passed | Failed |\n|---|---|---:|---:|---:|---:|\n",
        all_cases.len(), selected_cases.len(), results.len(), passed, failed
    );
    for ((category, feature), (samples, runs, feature_passed, feature_failed)) in &feature_stats {
        markdown.push_str(&format!(
            "| {category} | {feature} | {samples} | {runs} | {feature_passed} | {feature_failed} |\n"
        ));
    }
    if failed > 0 {
        markdown.push_str("\n## Failures\n\n");
        for result in report["results"].as_array().unwrap() {
            if result["status"] != "PASS" {
                markdown.push_str(&format!(
                    "- `{}/{}/{}` `{}`: {} — {}\n",
                    result["category"].as_str().unwrap(),
                    result["feature"].as_str().unwrap(),
                    result["name"].as_str().unwrap(),
                    result["profile"].as_str().unwrap(),
                    result["status"].as_str().unwrap(),
                    result["detail"].as_str().unwrap_or("non-string detail")
                ));
            }
        }
    }
    fs::write(&markdown_path, markdown).unwrap();
    println!(
        "structured matrix: {passed} passed, {failed} failed; {}",
        json_path.display()
    );
    assert_eq!(
        failed, 0,
        "structured matrix failures; see {markdown_path:?}"
    );
}
