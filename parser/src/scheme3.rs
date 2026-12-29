//! Offline byte-language conjugation for centralized constrained decoding.
//!
//! Token IDs and mask positions never change. Only language bytes and ordinary
//! token bytes are transformed. Special-token identity is carried separately.

pub mod wire;
use anyhow::{ensure, Result};
use derivre::RegexAst;
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    sync::Arc,
};
use toktrie::{SimpleVob, TokEnv, TokTrie, TokenId};
pub use wire::{
    export_prepared_grammar, import_prepared_grammar, PreparedGrammarWire, PreparedInternalGrammar,
    PREPARED_GRAMMAR_FORMAT, PREPARED_GRAMMAR_WIRE_FORMAT,
};

use crate::{
    api::{GenOptions, GrammarInit, LLGuidanceOptions, NodeProps, ParserLimits, TopLevelGrammar},
    earley::{lexerspec::LexerSpec, Grammar, SlicedBiasComputer},
    tokenparser::ForcedByteFilterCache,
    GrammarBuilder,
};

/// A complete bijection over all 256 byte values.
///
/// Identity and arbitrary fixed points are explicitly supported. No byte is
/// required to map to itself, including ASCII punctuation and 0xFF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytePermutation {
    forward: [u8; 256],
    inverse: [u8; 256],
}

impl BytePermutation {
    pub fn new(forward: [u8; 256]) -> Result<Self> {
        let mut inverse = [0u8; 256];
        let mut seen = [false; 256];
        for (source, &target) in forward.iter().enumerate() {
            ensure!(
                !seen[target as usize],
                "byte permutation is not bijective: output 0x{target:02x} is repeated"
            );
            seen[target as usize] = true;
            inverse[target as usize] = source as u8;
        }
        Ok(Self { forward, inverse })
    }

    pub fn identity() -> Self {
        Self::new(std::array::from_fn(|idx| idx as u8)).unwrap()
    }

    pub fn map_byte(&self, byte: u8) -> u8 {
        self.forward[byte as usize]
    }

    pub fn unmap_byte(&self, byte: u8) -> u8 {
        self.inverse[byte as usize]
    }

    pub fn forward(&self) -> &[u8; 256] {
        &self.forward
    }

    pub fn inverse(&self) -> &[u8; 256] {
        &self.inverse
    }

    pub fn map_bytes(&self, bytes: &[u8]) -> Vec<u8> {
        bytes.iter().map(|&b| self.map_byte(b)).collect()
    }

    pub fn unmap_bytes(&self, bytes: &[u8]) -> Vec<u8> {
        bytes.iter().map(|&b| self.unmap_byte(b)).collect()
    }
}

/// Conjugate the explicitly byte-oriented regular-expression subset.
///
/// Regex source text, JSON quoting and numeric semantic nodes must be lowered
/// in the original byte domain first. ExprRef is rejected because it belongs
/// to an arena whose compiled nodes must be transformed atomically.
pub fn conjugate_regex_ast(ast: &RegexAst, permutation: &BytePermutation) -> Result<RegexAst> {
    let map_children = |children: &[RegexAst]| -> Result<Vec<RegexAst>> {
        children
            .iter()
            .map(|child| conjugate_regex_ast(child, permutation))
            .collect()
    };
    Ok(match ast {
        RegexAst::EmptyString => RegexAst::EmptyString,
        RegexAst::NoMatch => RegexAst::NoMatch,
        RegexAst::Byte(b) => RegexAst::Byte(permutation.map_byte(*b)),
        RegexAst::ByteLiteral(bytes) => RegexAst::ByteLiteral(permutation.map_bytes(bytes)),
        RegexAst::Literal(text) => RegexAst::ByteLiteral(permutation.map_bytes(text.as_bytes())),
        RegexAst::ByteSet(byteset) => {
            ensure!(byteset.len() == 8, "a byte set must contain 256 bits");
            let mut mapped = vec![0u32; 8];
            for byte in 0u16..=255 {
                let index = byte as usize;
                if byteset[index / 32] & (1u32 << (index % 32)) != 0 {
                    let target = permutation.map_byte(byte as u8) as usize;
                    mapped[target / 32] |= 1u32 << (target % 32);
                }
            }
            RegexAst::ByteSet(mapped)
        }
        RegexAst::Concat(children) => RegexAst::Concat(map_children(children)?),
        RegexAst::Or(children) => RegexAst::Or(map_children(children)?),
        RegexAst::And(children) => RegexAst::And(map_children(children)?),
        RegexAst::Not(child) => RegexAst::Not(Box::new(conjugate_regex_ast(child, permutation)?)),
        RegexAst::LookAhead(child) => {
            RegexAst::LookAhead(Box::new(conjugate_regex_ast(child, permutation)?))
        }
        RegexAst::Repeat(child, min, max) => RegexAst::Repeat(
            Box::new(conjugate_regex_ast(child, permutation)?),
            *min,
            *max,
        ),
        RegexAst::Regex(_) | RegexAst::SearchRegex(_) => {
            anyhow::bail!("regex source must be lowered to byte IR before conjugation")
        }
        RegexAst::JsonQuote(_, _) => {
            anyhow::bail!("JSON quoting must be lowered in the original byte domain")
        }
        RegexAst::MultipleOf(_, _) => {
            anyhow::bail!("multipleOf requires a mixed digit alphabet or prior lowering")
        }
        RegexAst::ExprRef(_) => {
            anyhow::bail!("ExprRef requires atomic arena transformation, not AST relabeling")
        }
    })
}

/// Rebuild a trie from conjugated ordinary token bytes, preserving every ID.
pub fn conjugate_tok_trie(trie: &TokTrie, permutation: &BytePermutation) -> TokTrie {
    let mut words = trie.all_tokens();
    let special_ids: Vec<_> = (0..trie.vocab_size() as u32)
        .filter(|&id| trie.is_special_token(id))
        .collect();
    for id in 0..trie.vocab_size() as u32 {
        if !trie.is_special_token(id) {
            words[id as usize] = permutation.map_bytes(&words[id as usize]);
        }
    }
    TokTrie::from(trie.info(), &words)
        .with_eos_tokens(trie.eos_tokens())
        .with_out_of_band_special_tokens(&special_ids)
}

fn single_regex_grammar(ast: RegexAst) -> Result<(Grammar, LexerSpec)> {
    let mut builder = GrammarBuilder::new(None, ParserLimits::default());
    let start = builder.add_grammar(
        LLGuidanceOptions {
            no_forcing: true,
            model_tokenization: false,
            allow_invalid_utf8: true,
            allow_initial_skip: false,
        },
        RegexAst::NoMatch,
    )?;
    let body = builder.gen(
        GenOptions {
            body_rx: ast,
            stop_rx: RegexAst::EmptyString,
            stop_capture_name: None,
            // Finite byte fixtures remain rollback/reset capable. Production
            // grammar construction keeps its original EOS/stop behavior.
            lazy: Some(true),
            is_suffix: None,
            temperature: None,
        },
        NodeProps::default(),
    )?;
    builder.set_start_node(body);
    let result = builder.finalize(start);
    let builder = result.builder;
    Ok((builder.grammar, builder.regex.spec))
}

/// Build a native parser input from one explicitly byte-oriented regex.
/// This is also a compact fixture for full parser/mask differential tests.
pub fn byte_regex_grammar(ast: RegexAst) -> Result<GrammarInit> {
    let (grammar, lexer) = single_regex_grammar(ast)?;
    Ok(GrammarInit::Internal(grammar, lexer))
}

/// Build and conjugate one explicitly byte-oriented regex grammar.
pub fn conjugated_byte_regex_grammar(
    ast: &RegexAst,
    permutation: &BytePermutation,
) -> Result<GrammarInit> {
    let (grammar, lexer) = single_regex_grammar(ast.clone())?;
    Ok(GrammarInit::Internal(
        grammar,
        lexer.conjugated_byte_subset(permutation)?,
    ))
}

/// Read-only prepared grammar capability query for restricted deployment modes.
pub fn prepared_grammar_has_gen(prepared: &PreparedInternalGrammar) -> bool {
    prepared.grammar.has_gen_grammar()
}

/// Whether trusted metadata contains direct/native special token ranges.
pub fn prepared_grammar_has_direct_tokens(prepared: &PreparedInternalGrammar) -> bool {
    prepared
        .lexer
        .lexemes
        .iter()
        .any(|lexeme| !lexeme.token_ranges.is_empty())
}

/// Trusted-side entry point: compile native schema/Lark first, then conjugate
/// every lowered lexer expression root in one derivre arena. Residual semantic
/// nodes that are not yet supported fail closed.
pub fn prepare_byte_conjugated_grammar(
    input: TopLevelGrammar,
    tok_env: Option<TokEnv>,
    limits: ParserLimits,
    permutation: &BytePermutation,
) -> Result<GrammarInit> {
    let slicer_trie = tok_env.as_ref().map(|env| Arc::new(env.tok_trie().clone()));
    prepare_byte_conjugated_grammar_with_slicer(input, tok_env, limits, permutation, slicer_trie)
}

/// Prepare the stock-native general slicer in the original token-byte domain,
/// then conjugate its parser extra lexemes together with the grammar. The wire
/// retains native token-ID masks so deployed reconstruction needs no native trie.
pub fn prepare_byte_conjugated_grammar_with_slicer(
    input: TopLevelGrammar,
    tok_env: Option<TokEnv>,
    limits: ParserLimits,
    permutation: &BytePermutation,
    slicer_trie: Option<Arc<TokTrie>>,
) -> Result<GrammarInit> {
    let slicer = slicer_trie
        .map(|trie| SlicedBiasComputer::new_with_trie(trie, &SlicedBiasComputer::general_slices()))
        .transpose()?
        .map(Arc::new);
    prepare_byte_conjugated_grammar_with_shared_slicer(input, tok_env, limits, permutation, slicer)
}

/// Prepare with a model-owned general slicer. The slicer contains only
/// immutable token/trie state; grammar and parser state remain request-local.
pub fn prepare_byte_conjugated_grammar_with_shared_slicer(
    input: TopLevelGrammar,
    tok_env: Option<TokEnv>,
    limits: ParserLimits,
    permutation: &BytePermutation,
    slicer: Option<Arc<SlicedBiasComputer>>,
) -> Result<GrammarInit> {
    let max_tokens = input.max_tokens;
    let (grammar, mut lexer) =
        GrammarInit::Serialized(input).to_internal(tok_env.clone(), limits)?;
    if let Some(env) = tok_env.as_ref() {
        // A quoted native special literal keeps its ordinary byte path and
        // also exposes the equivalent out-of-band token when stock forces it.
        for lexeme in &mut lexer.lexemes {
            if !lexeme.token_ranges.is_empty() {
                continue;
            }
            if let Some(bytes) = lexer
                .regex_builder
                .exprset()
                .exact_literal_bytes(lexeme.compiled_rx)
                .filter(|bytes| !bytes.is_empty())
            {
                if let Ok(literal) = std::str::from_utf8(&bytes) {
                    if let Some(id) = env.tok_trie().get_special_token(literal) {
                        lexeme.token_ranges = vec![id..=id];
                    }
                }
            }
        }
        // The loop above can augment otherwise ordinary literal lexemes with
        // direct special-token ranges after the LexerSpec has been built.
        lexer.rebuild_direct_token_ranges();
    }
    if let Some(slicer) = &slicer {
        lexer.add_extra_lexemes(&slicer.extra_lexemes());
    }
    Ok(GrammarInit::Prepared(PreparedInternalGrammar {
        grammar,
        lexer: lexer.conjugated_compiled_bytes(permutation)?,
        max_tokens,
        slicer: slicer.as_deref().map(SlicedBiasComputer::export_wire),
    }))
}

pub type ForcedSuffixMap = BTreeMap<(TokenId, Vec<u8>), (Vec<TokenId>, usize, Vec<TokenId>, usize)>;
type DirectMaskMaps = (BTreeMap<(TokenId, u32), Vec<TokenId>>, ForcedSuffixMap);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ForcedCollectionStats {
    pub visited_states: u64,
    pub clone_pairs: u64,
}

const CLOSING_TRANSITION_STASH_LIMIT: usize = 64;

/// Same-parent, post-record transitions. The parent supplies all parser-state
/// identity implicitly; entries never survive the immediately following main
/// advance pass and are never shared across grammar/tokenizer compilations.
struct ClosingTransitionStash {
    values: HashMap<TokenId, (crate::Matcher, crate::Matcher)>,
    enabled: bool,
}

impl ClosingTransitionStash {
    fn new() -> Self {
        Self {
            values: HashMap::new(),
            enabled: true,
        }
    }

    fn disable(&mut self) {
        self.enabled = false;
        self.values.clear();
    }

    fn remove(&mut self, token: TokenId) -> Option<(crate::Matcher, crate::Matcher)> {
        if self.enabled {
            self.values.remove(&token)
        } else {
            None
        }
    }
}

const DEFAULT_TOKENIZATION_CACHE_ENTRIES: usize = 65_536;
const MAX_CACHE_ENTRIES: usize = 2_097_152;
const DEFAULT_SUFFIX_RECORD_ENTRIES: usize = 65_536;
const DEFAULT_SUFFIX_RECORD_BYTES: usize = 16 * 1024 * 1024;
const MAX_SUFFIX_RECORD_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Hash, PartialEq, Eq)]
struct SuffixRecordKey {
    last: TokenId,
    native_bytes: Vec<u8>,
    native_existing: usize,
    mixed_suffix: Vec<u8>,
}

/// Only fully successful record_suffix calls enter this compilation-local set.
/// Parser forcing still runs before lookup; this memoizes only pure map/value
/// construction. No matcher, parser row, DFA result, or grammar state is stored.
#[derive(Debug)]
struct SuffixRecordCache {
    values: std::collections::HashSet<SuffixRecordKey>,
    bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    hits: u64,
    overflow: u64,
    disabled: bool,
}

impl Default for SuffixRecordCache {
    fn default() -> Self {
        Self {
            values: std::collections::HashSet::new(),
            bytes: 0,
            max_entries: DEFAULT_SUFFIX_RECORD_ENTRIES,
            max_bytes: DEFAULT_SUFFIX_RECORD_BYTES,
            hits: 0,
            overflow: 0,
            disabled: false,
        }
    }
}

impl SuffixRecordCache {
    fn contains(&self, key: &SuffixRecordKey) -> bool {
        !self.disabled && self.values.contains(key)
    }

    fn complete(&mut self, key: SuffixRecordKey) {
        if self.disabled {
            return;
        }
        let cost = std::mem::size_of::<SuffixRecordKey>()
            + key.native_bytes.len()
            + key.mixed_suffix.len();
        if self.values.len() >= self.max_entries || self.bytes.saturating_add(cost) > self.max_bytes
        {
            self.values.clear();
            self.bytes = 0;
            self.disabled = true;
            self.overflow += 1;
            return;
        }
        let inserted = self.values.insert(key);
        debug_assert!(inserted, "successful suffix input inserted twice");
        self.bytes += cost;
    }
}

/// Compilation-local memo for pure native tokenization values. The cache is
/// explicitly threaded through one collector invocation and never stores
/// matcher state, masks, DFA conclusions, or grammar coverage.
#[derive(Debug)]
struct TokenizationCache {
    values: std::collections::HashMap<Vec<u8>, (Vec<TokenId>, usize)>,
    max_entries: usize,
    configured: bool,
    hits: u64,
    misses: u64,
    overflow: u64,
    suffix_records: SuffixRecordCache,
}

impl TokenizationCache {
    fn new() -> Self {
        Self {
            values: std::collections::HashMap::new(),
            max_entries: DEFAULT_TOKENIZATION_CACHE_ENTRIES,
            configured: false,
            hits: 0,
            misses: 0,
            overflow: 0,
            suffix_records: SuffixRecordCache::default(),
        }
    }

    fn ensure_configured(&mut self, native: &TokEnv) {
        if self.configured {
            return;
        }
        let vocab_size = native.tok_trie().vocab_size();
        let entries = vocab_size
            .saturating_mul(4)
            .clamp(DEFAULT_TOKENIZATION_CACHE_ENTRIES, MAX_CACHE_ENTRIES);
        let suffix_bytes = vocab_size
            .saturating_mul(256)
            .clamp(DEFAULT_SUFFIX_RECORD_BYTES, MAX_SUFFIX_RECORD_BYTES);
        self.max_entries = entries;
        self.suffix_records.max_entries = entries;
        self.suffix_records.max_bytes = suffix_bytes;
        self.configured = true;
    }

    fn tokenize_bytes_marker(&mut self, native: &TokEnv, bytes: &[u8]) -> (Vec<TokenId>, usize) {
        self.ensure_configured(native);
        if let Some(value) = self.values.get(bytes).cloned() {
            self.hits += 1;
            return value;
        }
        self.misses += 1;
        let value = native.tokenize_bytes_marker(bytes);
        if self.values.len() < self.max_entries {
            self.values.insert(bytes.to_vec(), value.clone());
        } else {
            self.overflow += 1;
        }
        value
    }
}

/// Native forcing encodes direct tokens as `0xff[id]`; mixed byte forcing
/// intentionally omits them. Direct frames may be interleaved with ordinary
/// bytes, so remove exactly those frames and return the ordinary byte stream.
fn native_ordinary_suffix(native: &TokEnv, bytes: &[u8]) -> Option<Vec<u8>> {
    let mut ordinary = Vec::with_capacity(bytes.len());
    let mut offset = 0;
    while offset < bytes.len() {
        if bytes[offset] == TokTrie::SPECIAL_TOKEN_MARKER && bytes.get(offset + 1) == Some(&b'[') {
            let tail = &bytes[offset + 2..];
            let close = tail.iter().position(|&byte| byte == b']')?;
            let digits = &tail[..close];
            if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
                return None;
            }
            let digits = std::str::from_utf8(digits).ok()?;
            let id = digits.parse::<TokenId>().ok()?;
            if id as usize >= native.tok_trie().vocab_size() {
                return None;
            }
            offset += 3 + close;
        } else {
            ordinary.push(bytes[offset]);
            offset += 1;
        }
    }
    Some(ordinary)
}

fn record_suffix(
    native: &TokEnv,
    tokenization: &mut TokenizationCache,
    stock: &mut crate::Matcher,
    mixed: &mut crate::Matcher,
    result: &mut ForcedSuffixMap,
) -> Result<()> {
    tokenization.ensure_configured(native);
    // Deployed masks eagerly force bytes even when token-based fast-forward is
    // unavailable after the previous token. Mirror that before reading the
    // tokenization input; forced_tokenization_input alone is conditional on
    // can_force_bytes() and otherwise observes an empty suffix.
    let _ = stock.compute_ff_bytes();
    let _ = mixed.compute_ff_bytes();
    let (last, mixed_bytes, mixed_existing) = mixed.forced_tokenization_input()?;
    let (_, native_bytes, native_existing) = stock.forced_tokenization_input()?;
    if native_bytes.len() <= native_existing || mixed_bytes.len() <= mixed_existing {
        return Ok(());
    }
    let native_suffix_with_direct = &native_bytes[native_existing..];
    let mixed_suffix = &mixed_bytes[mixed_existing..];
    let cache_allowed = !tokenization.suffix_records.disabled
        && stock.cancellation_handle().is_none()
        && mixed.cancellation_handle().is_none();
    let record_key = cache_allowed.then(|| SuffixRecordKey {
        last,
        native_bytes: native_bytes.clone(),
        native_existing,
        mixed_suffix: mixed_suffix.to_vec(),
    });
    let cache_hit = record_key
        .as_ref()
        .is_some_and(|key| tokenization.suffix_records.contains(key));
    if cache_hit {
        tokenization.suffix_records.hits += 1;
        return Ok(());
    }
    // Direct IDs remain exact prepared lexer events and can occur anywhere in
    // the native forced run. A lazy mixed lexeme can expose only the tail of
    // that run, so align its conjugated ordinary bytes by suffix length.
    let Some(native_ordinary) = native_ordinary_suffix(native, native_suffix_with_direct) else {
        anyhow::bail!("native forced suffix contains an invalid direct-token frame");
    };
    let ordinary_suffix_len = mixed_suffix.len();
    anyhow::ensure!(
        native_ordinary.len() >= ordinary_suffix_len,
        "native ordinary forced suffix is shorter than the mixed suffix"
    );
    let native_suffix = &native_ordinary[native_ordinary.len() - ordinary_suffix_len..];
    let mut native_transport = native_bytes[..native_existing].to_vec();
    native_transport.extend_from_slice(native_suffix);
    let (full, full_fixed) = tokenization.tokenize_bytes_marker(native, &native_transport);
    let (suffix, suffix_fixed) = tokenization.tokenize_bytes_marker(native, native_suffix);
    let key = (last, mixed_suffix.to_vec());
    let value = (full, full_fixed, suffix, suffix_fixed);
    if let Some(previous) = result.insert(key, value.clone()) {
        anyhow::ensure!(
            previous == value,
            "conflicting native tokenization for forced input"
        );
    }
    // Forcing is an optional parser fast path and may stop at a lazy accepting
    // match before the complete suffix is exposed. Record every observable
    // prefix under the same last-token key, not just the maximal forced run.
    for prefix_len in 1..ordinary_suffix_len {
        let prefix_native = &native_suffix[..prefix_len];
        let mut full_bytes = if last == TokenId::MAX {
            Vec::new()
        } else {
            native.tok_trie().decode_raw(&[last])
        };
        full_bytes.extend(prefix_native);
        let (prefix_full, prefix_full_fixed) =
            tokenization.tokenize_bytes_marker(native, &full_bytes);
        let (prefix_suffix, prefix_suffix_fixed) =
            tokenization.tokenize_bytes_marker(native, prefix_native);
        let key = (last, mixed_suffix[..prefix_len].to_vec());
        let value = (
            prefix_full,
            prefix_full_fixed,
            prefix_suffix,
            prefix_suffix_fixed,
        );
        if let Some(previous) = result.insert(key, value.clone()) {
            anyhow::ensure!(previous == value, "conflicting prefix forced tokenization");
        }
    }
    for split in 1..ordinary_suffix_len {
        let (prefix, _) = tokenization.tokenize_bytes_marker(native, &native_suffix[..split]);
        let Some(&split_last) = prefix.last() else {
            continue;
        };
        let split_native = &native_suffix[split..];
        let mut full_bytes = native.tok_trie().decode_raw(&[split_last]);
        full_bytes.extend(split_native);
        let (split_full, split_full_fixed) =
            tokenization.tokenize_bytes_marker(native, &full_bytes);
        // A full canonical retokenization need not preserve split_last. The
        // stock parser then deliberately falls back to split_suffix below.
        let (split_suffix, split_suffix_fixed) =
            tokenization.tokenize_bytes_marker(native, split_native);
        let split_key = (split_last, mixed_suffix[split..].to_vec());
        let split_value = (
            split_full,
            split_full_fixed,
            split_suffix,
            split_suffix_fixed,
        );
        if let Some(previous) = result.insert(split_key, split_value.clone()) {
            anyhow::ensure!(
                previous == split_value,
                "conflicting split forced tokenization"
            );
        }
    }
    if let Some(key) = record_key {
        tokenization.suffix_records.complete(key);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ChoiceTokenMetadata {
    rank: u8,
    len_bucket: u8,
    closes_structure: bool,
}

/// Decode each vocabulary token once per structural LE7 compilation. The main
/// BFS can then rank hundreds of millions of mask entries without repeating
/// token decoding and byte classification for every parser state.
fn build_choice_token_metadata(native: &TokEnv) -> Vec<ChoiceTokenMetadata> {
    (0..native.tok_trie().vocab_size() as TokenId)
        .map(|token| {
            let bytes = native.tok_trie().decode_raw(&[token]);
            let single_digit = bytes.len() == 1 && bytes[0].is_ascii_digit();
            let rank = if bytes.iter().any(|b| matches!(b, b'}' | b']' | b'"' | b':')) {
                0
            } else if single_digit {
                1
            } else if bytes.len() == 1 {
                2
            } else {
                3
            };
            ChoiceTokenMetadata {
                rank,
                len_bucket: bytes.len().min(4) as u8,
                closes_structure: bytes.iter().any(|b| matches!(b, b'"' | b'}' | b']')),
            }
        })
        .collect()
}

const CHOICE_CATEGORY_BYTE_LIMIT: usize = 16 * 1024 * 1024;
const CHOICE_CATEGORY_COUNT: usize = 4 * 5;

struct ChoiceTokenCategories {
    cells: Vec<SimpleVob>,
    closer: Option<SimpleVob>,
}

fn build_choice_token_categories(
    native: &TokEnv,
    metadata: &[ChoiceTokenMetadata],
) -> ChoiceTokenCategories {
    let empty = native.tok_trie().alloc_token_set();
    let bytes_per_mask = std::mem::size_of_val(empty.as_slice());
    let total_bytes = bytes_per_mask.checked_mul(CHOICE_CATEGORY_COUNT + 1);
    if total_bytes.is_none_or(|bytes| bytes > CHOICE_CATEGORY_BYTE_LIMIT) {
        return ChoiceTokenCategories {
            cells: Vec::new(),
            closer: None,
        };
    }
    drop(empty);
    let mut cells: Vec<SimpleVob> = (0..CHOICE_CATEGORY_COUNT)
        .map(|_| native.tok_trie().alloc_token_set())
        .collect();
    let mut closer = native.tok_trie().alloc_token_set();
    for (token, token_metadata) in metadata.iter().enumerate() {
        let category = token_metadata.rank as usize * 5 + token_metadata.len_bucket as usize;
        cells[category].allow_token(token as TokenId);
        if token_metadata.closes_structure {
            closer.allow_token(token as TokenId);
        }
    }
    ChoiceTokenCategories {
        cells,
        closer: Some(closer),
    }
}

fn legacy_large_structural_choices(
    mask: &SimpleVob,
    metadata: &[ChoiceTokenMetadata],
) -> Vec<TokenId> {
    let mut choices = Vec::new();
    let mut representatives = std::collections::BTreeMap::new();
    mask.iter_set_entries(|raw_token| {
        let token = raw_token as TokenId;
        let token_metadata = metadata[token as usize];
        if token_metadata.closes_structure {
            choices.push(token);
        }
        representatives
            .entry((token_metadata.rank, token_metadata.len_bucket))
            .or_insert(token);
    });
    choices.extend(representatives.into_values());
    choices.sort_unstable();
    choices.dedup();
    choices
}

fn dense_large_structural_choices(
    mask: &SimpleVob,
    categories: &ChoiceTokenCategories,
) -> Option<Vec<TokenId>> {
    let closer = categories.closer.as_ref()?;
    if closer.len() != mask.len()
        || categories.cells.len() != CHOICE_CATEGORY_COUNT
        || categories.cells.iter().any(|cell| cell.len() != mask.len())
    {
        return None;
    }
    let mut choices = Vec::new();
    let mut close_choices = mask.clone();
    close_choices.and(closer);
    close_choices.iter_set_entries(|token| choices.push(token as TokenId));
    // The cell partition and mask traversal are both token-ID ordered. Taking
    // the first intersection exactly reproduces the legacy or_insert winner.
    for cell in &categories.cells {
        if let Some(token) = mask.first_bit_set_here_and_in(cell) {
            choices.push(token as TokenId);
        }
    }
    choices.sort_unstable();
    choices.dedup();
    Some(choices)
}

fn mask_token_choices(mask: &SimpleVob) -> Vec<TokenId> {
    let mut choices = Vec::with_capacity(mask.num_set());
    mask.iter_set_entries(|token| choices.push(token as TokenId));
    choices
}

/// Record native token-healing transport for every successor that immediately
/// reaches a forced suffix. Search representatives are sufficient for queued
/// parser states, but they are not sufficient for this exact last-token keyed
/// map: an unqueued token can be the final character of a bounded string or key.
fn record_forced_successors(
    native: &TokEnv,
    tokenization: &mut TokenizationCache,
    stock: &mut crate::Matcher,
    mixed: &mut crate::Matcher,
    mask: &SimpleVob,
    result: &mut ForcedSuffixMap,
    stats: &mut ForcedCollectionStats,
) -> Result<()> {
    if !stock.parser_forced_bytes()?.is_empty() {
        return Ok(());
    }
    let choices = mask_token_choices(mask);
    record_forced_successor_choices(
        native,
        tokenization,
        stock,
        mixed,
        Some(&choices),
        mask,
        result,
        stats,
        None,
        None,
    )
}

/// Process candidates in ascending token order. With a batch cache, retain the
/// original mask and materialize only conservative survivors; otherwise reuse
/// an existing ordered snapshot or construct it only on the fallback path.
#[allow(clippy::too_many_arguments)]
fn record_forced_successor_choices(
    native: &TokEnv,
    tokenization: &mut TokenizationCache,
    stock: &mut crate::Matcher,
    mixed: &mut crate::Matcher,
    choices: Option<&[TokenId]>,
    mask: &SimpleVob,
    result: &mut ForcedSuffixMap,
    stats: &mut ForcedCollectionStats,
    mut filter_cache: Option<&mut ForcedByteFilterCache>,
    mut closing_stash: Option<&mut ClosingTransitionStash>,
) -> Result<()> {
    // Both callers preserve the legacy late parser_forced_bytes guard before
    // entering this helper, so there is exactly one forcing query per path.
    let batch_candidates = match filter_cache.as_deref() {
        Some(cache) => stock.filter_forced_byte_candidates(mask, cache)?,
        None => None,
    };
    let candidate_count = choices.map_or_else(|| mask.num_set(), |choices| choices.len());
    let filtered_choices;
    let original_choices: Cow<'_, [TokenId]>;
    let active_choices = if let Some(candidate_mask) = &batch_candidates {
        filtered_choices = mask_token_choices(candidate_mask);
        debug_assert!(filtered_choices.len() <= candidate_count);
        let batch_filtered = candidate_count - filtered_choices.len();
        filter_cache.as_deref_mut().expect("batch cache").hits += batch_filtered as u64;
        filtered_choices.as_slice()
    } else {
        original_choices = match choices {
            Some(choices) => Cow::Borrowed(choices),
            None => Cow::Owned(mask_token_choices(mask)),
        };
        original_choices.as_ref()
    };
    for &token in active_choices {
        let may_expose = if let Some(cache) = filter_cache.as_deref_mut() {
            stock.token_may_expose_forced_bytes_cached(token, cache)?
        } else {
            stock.token_may_expose_forced_bytes(token)?
        };
        if !may_expose {
            continue;
        }
        let mut next_stock = stock.clone();
        stats.clone_pairs += 1;
        let stock_forced = if next_stock.consume_token(token).is_err() {
            if let Some(stash) = closing_stash.as_deref_mut() {
                stash.disable();
            }
            Vec::new()
        } else {
            next_stock.parser_forced_bytes()?
        };
        if stock_forced.is_empty() {
            continue;
        }
        let mut next_mixed = mixed.clone();
        stats.clone_pairs += 1;
        if next_mixed.consume_token(token).is_ok() {
            record_suffix(
                native,
                tokenization,
                &mut next_stock,
                &mut next_mixed,
                result,
            )?;
            if let Some(stash) = closing_stash.as_deref_mut() {
                let raw_closer = native
                    .tok_trie()
                    .decode_raw(&[token])
                    .iter()
                    .any(|b| matches!(b, b'"' | b'}' | b']'));
                if stash.enabled && raw_closer {
                    if stash.values.len() >= CLOSING_TRANSITION_STASH_LIMIT {
                        stash.disable();
                    } else {
                        let previous = stash.values.insert(token, (next_stock, next_mixed));
                        debug_assert!(previous.is_none());
                    }
                }
            }
        } else if let Some(stash) = closing_stash.as_deref_mut() {
            stash.disable();
        }
    }
    if batch_candidates.is_some() {
        // Cache-hit wrappers used to sample cancellation per candidate. The
        // batch path must still fail the whole compilation before publishing
        // its local map when cancellation arrives during the shortened loop.
        stock.check_cancellation()?;
    }
    Ok(())
}

fn schema_has_structured_object(schema: &serde_json::Value) -> bool {
    match schema {
        serde_json::Value::Object(map) => {
            let has_properties = map
                .get("properties")
                .and_then(serde_json::Value::as_object)
                .is_some_and(|properties| !properties.is_empty());
            let has_required = map
                .get("required")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|required| !required.is_empty());
            let is_object = map.get("type").and_then(serde_json::Value::as_str) == Some("object")
                || has_properties
                || has_required;
            if is_object && (has_properties || has_required) {
                return true;
            }
            map.values().any(schema_has_structured_object)
        }
        serde_json::Value::Array(items) => items.iter().any(schema_has_structured_object),
        _ => false,
    }
}

fn needs_structured_object_witness(input: &TopLevelGrammar) -> bool {
    input
        .grammars
        .iter()
        .filter_map(|grammar| grammar.json_schema.as_ref())
        .any(schema_has_structured_object)
}

/// Collect a finite canonical witness for recursive structured objects.
///
/// Arbitrary property names and recursive values must not enter the general
/// semantic-state queue: its continuation key is not a recursive-stack
/// abstraction. Instead, exercise one generic property per object, scalar
/// values, and structural closings. Every forced step still records the exact
/// last-token key plus full and suffix tokenizations. The state cap is a hard
/// preparation error; a partial map is never returned.
fn collect_structured_object_witnesses(
    native: &TokEnv,
    tokenization: &mut TokenizationCache,
    initial_stock: crate::Matcher,
    initial_mixed: crate::Matcher,
    result: &mut ForcedSuffixMap,
    stats: &mut ForcedCollectionStats,
) -> Result<()> {
    use crate::Matcher;
    use std::collections::{BTreeSet, VecDeque};
    const MAX_STATES: usize = 2048;
    const MAX_FORCED_STEPS: usize = 4096;
    // 0: ordinary scalar/value, 1: generic property, 2: structural close.
    let mut fixed = Vec::<(Vec<u8>, u8)>::new();
    for value in [
        b"\"s\"".as_slice(),
        b"true",
        b"false",
        b"null",
        b"{}",
        b"[]",
        b"[0]",
    ] {
        fixed.push((value.to_vec(), 0));
    }
    fixed.push((b"{\"".to_vec(), 0));
    fixed.push((b":{\"".to_vec(), 0));
    fixed.push((b":".to_vec(), 0));
    fixed.push((b"}".to_vec(), 2));
    fixed.push((b"]".to_vec(), 2));
    let mut queue = VecDeque::from([(initial_stock, initial_mixed, false)]);
    let mut visited = BTreeSet::new();
    while let Some((mut stock, mut mixed, mut skip_generic)) = queue.pop_front() {
        record_suffix(native, tokenization, &mut stock, &mut mixed, result)?;
        let mut forced_steps = 0;
        loop {
            let forced = stock.parser_forced_bytes()?;
            let _ = mixed.parser_forced_bytes()?;
            if forced.is_empty() {
                break;
            }
            forced_steps += 1;
            anyhow::ensure!(
                forced_steps <= MAX_FORCED_STEPS,
                "open-world forced witness step cap reached"
            );
            if forced == b"{" {
                // The canonical document often starts an object with `{"`
                // rather than a standalone `{`. Required-key forcing after
                // the quote is a distinct path that generic properties cannot
                // replace. Keep both fixed structural choices.
                let ids = native.tokenize_bytes(b"{\"");
                if ids.len() == 1 {
                    let mut combined_stock = stock.clone();
                    let mut combined_mixed = mixed.clone();
                    stats.clone_pairs += 1;
                    if combined_stock.consume_token(ids[0]).is_ok()
                        && combined_mixed.consume_token(ids[0]).is_ok()
                    {
                        record_suffix(
                            native,
                            tokenization,
                            &mut combined_stock,
                            &mut combined_mixed,
                            result,
                        )?;
                        queue.push_back((combined_stock, combined_mixed, skip_generic));
                    }
                }
            }
            let tokens = tokenization.tokenize_bytes_marker(native, &forced).0;
            let Some(&token) = tokens.first() else { break };
            let native_result = stock.consume_token(token);
            let mixed_result = mixed.consume_token(token);
            anyhow::ensure!(
                native_result.is_ok() && mixed_result.is_ok(),
                "canonical open-world forced witness was rejected"
            );
            let token_bytes = native.tok_trie().decode_raw(&[token]);
            if token_bytes.iter().any(|b| matches!(b, b'}' | b']')) {
                skip_generic = false;
            }
            let remaining = stock.parser_forced_bytes()?.len();
            anyhow::ensure!(
                remaining < forced.len(),
                "open-world forced witness did not advance"
            );
            record_suffix(native, tokenization, &mut stock, &mut mixed, result)?;
        }
        let last = mixed.last_token_id()?;
        let visit = (
            stock.mask_state_key()?,
            mixed.mask_state_key()?,
            mixed.current_forced_bytes()?,
            last,
            skip_generic,
        );
        if !visited.insert(visit) {
            continue;
        }
        if visited.len() > MAX_STATES {
            anyhow::bail!("open-world structural witness state cap reached");
        }
        stats.visited_states += 1;
        if let Ok(mask) = stock.compute_mask() {
            if mask.num_set() > 32 {
                record_forced_successors(
                    native,
                    tokenization,
                    &mut stock,
                    &mut mixed,
                    &mask,
                    result,
                    stats,
                )?;
            }
        }
        let last_bytes = if last == TokenId::MAX {
            Vec::new()
        } else {
            native.tok_trie().decode_raw(&[last])
        };
        let last_is_digit = !last_bytes.is_empty() && last_bytes.iter().all(u8::is_ascii_digit);
        let mut candidates = fixed.clone();
        if !last_is_digit {
            for digit in b'0'..=b'9' {
                candidates.push((vec![digit], 0));
            }
        }
        if !skip_generic {
            for digit in b'0'..=b'9' {
                candidates.push((format!("\"e\":{digit}").into_bytes(), 1));
                candidates.push((format!(",\"e\":{digit}").into_bytes(), 1));
            }
            candidates.push((b"\"e\":{\"f\":0}".to_vec(), 1));
            candidates.push((b",\"e\":{\"f\":0}".to_vec(), 1));
        }
        for (bytes, kind) in candidates {
            let ids = native.tokenize_bytes(&bytes);
            if ids.is_empty() {
                continue;
            }
            let mut next_stock: Matcher = stock.clone();
            let mut next_mixed: Matcher = mixed.clone();
            stats.clone_pairs += 1;
            let mut accepted = true;
            let mut next_skip_generic = skip_generic;
            for &token in &ids {
                let native_result = next_stock.consume_token(token);
                let mixed_result = next_mixed.consume_token(token);
                if native_result.is_err() || mixed_result.is_err() {
                    accepted = false;
                    break;
                }
                let token_bytes = native.tok_trie().decode_raw(&[token]);
                if token_bytes.iter().any(|b| matches!(b, b'}' | b']')) {
                    next_skip_generic = false;
                }
                record_suffix(
                    native,
                    tokenization,
                    &mut next_stock,
                    &mut next_mixed,
                    result,
                )?;
            }
            if accepted {
                if kind == 1 {
                    next_skip_generic = true;
                }
                if kind == 2 {
                    next_skip_generic = false;
                }
                queue.push_back((next_stock, next_mixed, next_skip_generic));
            }
        }
    }
    Ok(())
}

/// Return the initial state and every bounded direct-token prefix state that
/// can lead into a `%json` body. Literal-only seeding misses grammars whose
/// structural body is reachable only after a direct control-marker chain.
#[allow(clippy::too_many_arguments)]
fn direct_gen_seed_states(
    native: &TokEnv,
    tokenization: &mut TokenizationCache,
    initial_stock: &crate::Matcher,
    initial_mixed: &crate::Matcher,
    direct_ids: &BTreeSet<TokenId>,
    limits: &ParserLimits,
    result: &mut ForcedSuffixMap,
    stats: &mut ForcedCollectionStats,
) -> Result<Vec<(crate::Matcher, crate::Matcher, usize)>> {
    let mut seeds = Vec::new();
    let mut queue = VecDeque::from([(initial_stock.clone(), initial_mixed.clone(), 0usize)]);
    let mut visited = BTreeSet::new();
    while let Some((mut stock, mut mixed, depth)) = queue.pop_front() {
        let stock_mask = match stock.compute_mask() {
            Ok(mask) => mask,
            Err(_) => continue,
        };
        let mixed_mask = match mixed.compute_mask() {
            Ok(mask) => mask,
            Err(_) => continue,
        };
        let visit = (
            stock.mask_state_key()?,
            mixed.mask_state_key()?,
            mixed.last_token_id()?,
        );
        if !visited.insert(visit) {
            continue;
        }
        anyhow::ensure!(
            visited.len() <= limits.max_direct_tail_states,
            "direct gen seed state cap reached ({})",
            limits.max_direct_tail_states
        );
        record_suffix(native, tokenization, &mut stock, &mut mixed, result)?;
        seeds.push((stock.clone(), mixed.clone(), depth));
        if depth >= limits.max_direct_tail_depth {
            continue;
        }
        for &id in direct_ids {
            if !stock_mask.is_allowed(id) || !mixed_mask.is_allowed(id) {
                continue;
            }
            let mut next_stock = stock.clone();
            let mut next_mixed = mixed.clone();
            stats.clone_pairs += 1;
            if next_stock.consume_token(id).is_err() || next_mixed.consume_token(id).is_err() {
                continue;
            }
            queue.push_back((next_stock, next_mixed, depth + 1));
        }
    }
    Ok(seeds)
}

/// Collect direct events and canonical structural witnesses when a recursive
/// grammar cannot safely enter the ordinary semantic-state BFS. Arbitrary data
/// successors remain excluded. A small ambiguous state may follow the canonical
/// first token of a fixed native literal (for example the LF before a closing
/// direct marker), but never an arbitrary free-text token. Existing direct-tail
/// limits make incomplete witness collection a preparation error.
#[allow(clippy::too_many_arguments)]
fn collect_bounded_direct_witnesses(
    native: &TokEnv,
    tokenization: &mut TokenizationCache,
    initial_stock: &crate::Matcher,
    initial_mixed: &crate::Matcher,
    direct_ids: &BTreeSet<TokenId>,
    literal_tokens: &BTreeSet<TokenId>,
    limits: &ParserLimits,
    result: &mut ForcedSuffixMap,
    mut direct_result: Option<&mut BTreeMap<(TokenId, u32), Vec<TokenId>>>,
    stats: &mut ForcedCollectionStats,
) -> Result<()> {
    let mut queue = VecDeque::from([(initial_stock.clone(), initial_mixed.clone(), 0usize)]);
    let mut visited = BTreeSet::new();
    while let Some((mut stock, mut mixed, witness_depth)) = queue.pop_front() {
        if let Some(direct_map) = direct_result.as_deref_mut() {
            let last = mixed.last_token_id()?;
            if last != TokenId::MAX
                && direct_ids.contains(&last)
                && !stock.parser_forced_bytes()?.is_empty()
            {
                let mask = stock.compute_mask()?;
                if let Some(lexeme) = mixed.next_forced_lexeme_identity()? {
                    let mut allowed = Vec::new();
                    mask.iter_set_entries(|token| allowed.push(token as TokenId));
                    if let Some(previous) = direct_map.insert((last, lexeme), allowed) {
                        anyhow::ensure!(
                            previous == direct_map[&(last, lexeme)],
                            "conflicting reachable direct mask"
                        );
                    }
                }
            }
        }
        record_suffix(native, tokenization, &mut stock, &mut mixed, result)?;
        let visit = (
            stock.mask_state_key()?,
            mixed.mask_state_key()?,
            mixed.current_forced_bytes()?,
            mixed.last_token_id()?,
            witness_depth,
        );
        if !visited.insert(visit) {
            continue;
        }
        anyhow::ensure!(
            visited.len() <= limits.max_direct_tail_states,
            "recursive direct witness state cap reached ({})",
            limits.max_direct_tail_states
        );
        stats.visited_states += 1;

        let forced = stock.parser_forced_bytes()?;
        if !forced.is_empty() {
            let tokens = tokenization.tokenize_bytes_marker(native, &forced).0;
            let Some(&token) = tokens.first() else {
                anyhow::bail!("recursive direct witness has un-tokenizable forced bytes");
            };
            let mut next_stock = stock.clone();
            let mut next_mixed = mixed.clone();
            stats.clone_pairs += 1;
            if direct_ids.contains(&token) {
                // Native forcing can cross a direct-ID frame while mixed
                // forcing stops at that boundary. Use the deployed
                // mask-before-consume protocol before applying the event.
                // The existing consume checks remain authoritative; mask
                // computation is state normalization, not a new filter.
                next_stock.compute_mask()?;
                next_mixed.compute_mask()?;
            }
            let native_result = next_stock.consume_token(token);
            let mixed_result = next_mixed.consume_token(token);
            anyhow::ensure!(
                native_result.is_ok() && mixed_result.is_ok(),
                "recursive direct canonical forced token was rejected"
            );
            let remaining = next_stock.parser_forced_bytes()?.len();
            anyhow::ensure!(
                remaining < forced.len(),
                "recursive direct canonical forced token did not advance"
            );
            queue.push_back((next_stock, next_mixed, witness_depth));
        }

        let mask = match stock.compute_mask() {
            Ok(mask) => mask,
            Err(_) => continue,
        };
        if witness_depth >= limits.max_direct_tail_depth {
            continue;
        }
        for &id in direct_ids {
            if !mask.is_allowed(id) {
                continue;
            }
            let mut next_stock = stock.clone();
            let mut next_mixed = mixed.clone();
            stats.clone_pairs += 1;
            if next_stock.consume_token(id).is_ok() && next_mixed.consume_token(id).is_ok() {
                let structural_continuation = !next_stock.parser_forced_bytes()?.is_empty()
                    || next_stock.next_forced_lexeme_identity()?.is_some()
                    || next_stock
                        .compute_mask()
                        .is_ok_and(|next_mask| next_mask.num_set() <= 512);
                if structural_continuation {
                    queue.push_back((next_stock, next_mixed, witness_depth + 1));
                }
            }
        }
        if forced.is_empty() && mask.num_set() <= 512 {
            for &token in literal_tokens {
                if !mask.is_allowed(token) {
                    continue;
                }
                let mut next_stock = stock.clone();
                let mut next_mixed = mixed.clone();
                stats.clone_pairs += 1;
                if next_stock.consume_token(token).is_ok()
                    && next_mixed.consume_token(token).is_ok()
                {
                    queue.push_back((next_stock, next_mixed, witness_depth + 1));
                }
            }
        }
    }
    Ok(())
}

pub fn compile_forced_token_map(
    input: &TopLevelGrammar,
    native: TokEnv,
    mixed_factory: &crate::ParserFactory,
    mixed_grammar: GrammarInit,
) -> Result<ForcedSuffixMap> {
    Ok(compile_forced_token_map_with_stats(input, native, mixed_factory, mixed_grammar)?.0)
}

pub fn compile_forced_token_map_with_stats(
    input: &TopLevelGrammar,
    native: TokEnv,
    mixed_factory: &crate::ParserFactory,
    mixed_grammar: GrammarInit,
) -> Result<(ForcedSuffixMap, ForcedCollectionStats)> {
    use crate::{Matcher, ParserFactory};
    use std::collections::{BTreeSet, VecDeque};
    let object_json = input.grammars.iter().any(|grammar| {
        grammar
            .json_schema
            .as_ref()
            .and_then(|schema| schema.get("type"))
            .and_then(|kind| kind.as_str())
            == Some("object")
    });
    let mut structural_json = object_json
        || input.grammars.iter().any(|grammar| {
            grammar
                .json_schema
                .as_ref()
                .and_then(|schema| schema.get("type"))
                .and_then(|kind| kind.as_str())
                == Some("array")
        });
    let mut native_factory = ParserFactory::new(
        &native,
        Default::default(),
        &SlicedBiasComputer::general_slices(),
    )?;
    native_factory.quiet();
    let mut queue = VecDeque::new();
    let mut visited = BTreeSet::new();
    let mut result = BTreeMap::new();
    let mut stats = ForcedCollectionStats::default();
    let mut tokenization = TokenizationCache::new();
    let mut filter_cache = ForcedByteFilterCache::default();
    // Seed the initial forced literal, then statically abstract string closing
    // over an ordinary last-token representative. This avoids text-length BFS.
    let mut initial_stock = Matcher::new(native_factory.create_parser(input.clone()));
    let mut initial_mixed =
        Matcher::new(mixed_factory.create_parser_from_init_default(mixed_grammar.clone()));
    record_suffix(
        &native,
        &mut tokenization,
        &mut initial_stock,
        &mut initial_mixed,
        &mut result,
    )?;
    let quote_key = result
        .iter()
        .find(|((last, _), (_, _, suffix, _))| {
            *last == TokenId::MAX && native.tok_trie().decode_raw(suffix) == b"\""
        })
        .map(|((_, bytes), _)| bytes.clone());
    if let Some(mixed_quote) = quote_key {
        let (native_quote, quote_fixed) = tokenization.tokenize_bytes_marker(&native, b"\"");
        let mut representative = None;
        for token in 0..native.tok_trie().vocab_size() as TokenId {
            let last_bytes = native.tok_trie().decode_raw(&[token]);
            if last_bytes.is_empty() {
                continue;
            }
            let mut full_bytes = last_bytes;
            full_bytes.push(b'"');
            let (full, full_fixed) = tokenization.tokenize_bytes_marker(&native, &full_bytes);
            if full.first() == Some(&token) {
                representative = Some((token, full, full_fixed));
                break;
            }
        }
        if let Some((last, full, full_fixed)) = representative {
            result.insert(
                (last, mixed_quote),
                (full, full_fixed, native_quote, quote_fixed),
            );
        }
    }
    let (_, native_lexer) = GrammarInit::Serialized(input.clone())
        .to_internal(Some(native.clone()), ParserLimits::default())?;
    let (mixed_lexer, recursive_grammar, has_gen_grammar, has_captures) = match &mixed_grammar {
        GrammarInit::Prepared(prepared) => (
            &prepared.lexer,
            prepared.grammar.has_recursion()
                && !prepared.grammar.has_gen_grammar()
                && !prepared.grammar.has_captures(),
            prepared.grammar.has_gen_grammar(),
            prepared.grammar.has_captures(),
        ),
        _ => unreachable!(),
    };
    structural_json |= has_gen_grammar;
    // Lazy initialization avoids decoding the full vocabulary for structural
    // grammars that return early or only ever reach small masks.
    let mut choice_metadata = None;
    let mut choice_categories = None;
    let direct_ids: BTreeSet<TokenId> = mixed_lexer
        .lexemes
        .iter()
        .flat_map(|lexeme| {
            lexeme
                .token_ranges
                .iter()
                .flat_map(|range| *range.start()..=*range.end())
        })
        .collect();
    let mut literal_pairs = Vec::new();
    for idx in 0..native_lexer.lexemes.len() {
        let idx = crate::earley::lexerspec::LexemeIdx::new(idx);
        let (Some(native_literal), Some(mixed_literal)) = (
            native_lexer.literal_bytes(idx),
            mixed_lexer.literal_bytes(idx),
        ) else {
            continue;
        };
        if native_literal.is_empty() || mixed_literal.is_empty() {
            continue;
        }
        literal_pairs.push((native_literal.clone(), mixed_literal.clone()));
        // Record every canonical-prefix/canonical-suffix split of a forced
        // literal. The initial native ff_tokens result is often one merged BPE
        // token (e.g. "aa"), while a legal non-canonical consume path is
        // "a","a". Runtime lookup is keyed by the actual last token and the
        // actual remaining bytes, so one representative full-literal entry is
        // not sufficient. This is linear in literal bytes, not a vocabulary or
        // token-prefix BFS.
        for split in 1..native_literal.len() {
            let (prefix, _) = tokenization.tokenize_bytes_marker(&native, &native_literal[..split]);
            let Some(&last) = prefix.last() else { continue };
            let suffix_native = &native_literal[split..];
            let suffix_mixed = &mixed_literal[split..];
            let mut full_bytes = native.tok_trie().decode_raw(&[last]);
            full_bytes.extend(suffix_native);
            let (full, full_fixed) = tokenization.tokenize_bytes_marker(&native, &full_bytes);
            if full.first() != Some(&last) {
                continue;
            }
            let (suffix, suffix_fixed) = tokenization.tokenize_bytes_marker(&native, suffix_native);
            let key = (last, suffix_mixed.to_vec());
            let value = (full, full_fixed, suffix, suffix_fixed);
            if let Some(previous) = result.insert(key, value.clone()) {
                anyhow::ensure!(previous == value, "conflicting split literal suffix");
            }
        }
        let (suffix, suffix_fixed) = tokenization.tokenize_bytes_marker(&native, &native_literal);
        for last in 0..native.tok_trie().vocab_size() as TokenId {
            let mut full_bytes = native.tok_trie().decode_raw(&[last]);
            if full_bytes.is_empty() {
                continue;
            }
            full_bytes.extend(&native_literal);
            let (full, full_fixed) = tokenization.tokenize_bytes_marker(&native, &full_bytes);
            if full.first() != Some(&last) {
                continue;
            }
            let key = (last, mixed_literal);
            let value = (full, full_fixed, suffix, suffix_fixed);
            if let Some(previous) = result.insert(key, value.clone()) {
                anyhow::ensure!(previous == value, "conflicting literal suffix");
            }
            break;
        }
    }
    if has_captures {
        for first in 0..literal_pairs.len() {
            let mut native_literal = Vec::new();
            let mut mixed_literal = Vec::new();
            for (native_part, mixed_part) in &literal_pairs[first..] {
                native_literal.extend(native_part);
                mixed_literal.extend(mixed_part);
                if native_literal.is_empty() || mixed_literal.is_empty() {
                    continue;
                }
                let (suffix, suffix_fixed) =
                    tokenization.tokenize_bytes_marker(&native, &native_literal);
                for last in 0..native.tok_trie().vocab_size() as TokenId {
                    let mut full_bytes = native.tok_trie().decode_raw(&[last]);
                    if full_bytes.is_empty() {
                        continue;
                    }
                    full_bytes.extend(&native_literal);
                    let (full, full_fixed) =
                        tokenization.tokenize_bytes_marker(&native, &full_bytes);
                    if full.first() != Some(&last) {
                        continue;
                    }
                    let key = (last, mixed_literal.clone());
                    let value = (full, full_fixed, suffix.clone(), suffix_fixed);
                    if let Some(previous) = result.insert(key, value.clone()) {
                        anyhow::ensure!(previous == value, "conflicting capture literal suffix");
                    }
                    break;
                }
            }
        }
    }
    if recursive_grammar && needs_structured_object_witness(input) {
        collect_structured_object_witnesses(
            &native,
            &mut tokenization,
            initial_stock,
            initial_mixed,
            &mut result,
            &mut stats,
        )?;
        return Ok((result, stats));
    }
    if recursive_grammar {
        if !direct_ids.is_empty() {
            let literal_tokens = literal_pairs
                .iter()
                .filter_map(|(literal, _)| {
                    tokenization
                        .tokenize_bytes_marker(&native, literal)
                        .0
                        .first()
                        .copied()
                })
                .collect();
            collect_bounded_direct_witnesses(
                &native,
                &mut tokenization,
                &initial_stock,
                &initial_mixed,
                &direct_ids,
                &literal_tokens,
                mixed_factory.limits(),
                &mut result,
                None,
                &mut stats,
            )?;
        }
        return Ok((result, stats));
    }
    if has_gen_grammar {
        let seed_states = direct_gen_seed_states(
            &native,
            &mut tokenization,
            &initial_stock,
            &initial_mixed,
            &direct_ids,
            mixed_factory.limits(),
            &mut result,
            &mut stats,
        )?;
        for grammar in &input.grammars {
            let Some(source) = grammar.lark_grammar.as_ref() else {
                continue;
            };
            let mut literals = Vec::<(usize, String)>::new();
            let bytes = source.as_bytes();
            let mut idx = 0;
            while idx < bytes.len() {
                if bytes[idx] != b'"' {
                    idx += 1;
                    continue;
                }
                let start = idx;
                idx += 1;
                let mut escaped = false;
                while idx < bytes.len() {
                    if escaped {
                        escaped = false;
                        idx += 1;
                        continue;
                    }
                    if bytes[idx] == b'\\' {
                        escaped = true;
                        idx += 1;
                        continue;
                    }
                    idx += 1;
                    if bytes[idx - 1] == b'"' {
                        break;
                    }
                }
                if let Ok(literal) = serde_json::from_str::<String>(&source[start..idx]) {
                    literals.push((start, literal));
                }
            }
            for (json_pos, _) in source.match_indices("%json") {
                let prefix = literals
                    .iter()
                    .take_while(|(pos, _)| *pos < json_pos)
                    .map(|(_, lit)| lit)
                    .collect::<Vec<_>>();
                for (seed_stock, seed_mixed, seed_depth) in &seed_states {
                    // A direct-only prefix has no quoted literals, but its
                    // empty suffix still names the immediate `%json` boundary.
                    let literal_starts = if prefix.is_empty() {
                        vec![0]
                    } else {
                        (0..prefix.len()).collect::<Vec<_>>()
                    };
                    for first in literal_starts {
                        let bytes = prefix[first..]
                            .iter()
                            .map(|part| part.as_str())
                            .collect::<String>();
                        let mut ids = tokenization
                            .tokenize_bytes_marker(&native, bytes.as_bytes())
                            .0;
                        if ids.len() == 1 && native.tok_trie().is_special_token(ids[0]) {
                            ids = native.tok_trie().greedy_tokenize(bytes.as_bytes());
                        }
                        let mut stock_seed = seed_stock.clone();
                        let mut mixed_seed = seed_mixed.clone();
                        stats.clone_pairs += 1;
                        let mut consumed = true;
                        for &token in &ids {
                            if stock_seed.consume_token(token).is_err()
                                || mixed_seed.consume_token(token).is_err()
                            {
                                consumed = false;
                                break;
                            }
                            record_suffix(
                                &native,
                                &mut tokenization,
                                &mut stock_seed,
                                &mut mixed_seed,
                                &mut result,
                            )?;
                        }
                        // A direct marker chain can end immediately before a
                        // lazy `%json` body. There is then neither an ordinary
                        // literal to consume nor forced bytes/nested state yet,
                        // but this bounded direct seed is exactly the JSON
                        // boundary and must enter the paired collector queue.
                        if consumed
                            && (stock_seed.parser_in_nested_grammar()?
                                || !stock_seed.parser_forced_bytes()?.is_empty()
                                || (ids.is_empty() && *seed_depth > 0))
                        {
                            queue.push_back((stock_seed, mixed_seed));
                        }
                    }
                }
            }
        }
    } else {
        queue.push_back((initial_stock, initial_mixed));
    }
    while let Some((mut stock, mut mixed)) = queue.pop_front() {
        if !structural_json && !has_gen_grammar && stats.visited_states >= 256 {
            // Plain Lark/regex grammars can repeat skipped whitespace forever.
            // Their literal, split, and token-healing entries are already
            // recorded statically; do not turn row-indexed parser states into
            // an unbounded text-length BFS.
            break;
        }
        let native_forced = stock.parser_forced_bytes()?;
        let _ = mixed.parser_forced_bytes()?;
        let mixed_forced = mixed.current_forced_bytes()?;
        let last = mixed.last_token_id()?;
        let pre_visit = (
            stock.mask_state_key()?,
            mixed.mask_state_key()?,
            mixed_forced.clone(),
            last,
        );
        // Only previously successful states can be skipped. Errors still take
        // the legacy compute_mask path and are never inserted into visited.
        if visited.contains(&pre_visit) {
            continue;
        }
        let mask = match stock.compute_mask() {
            Ok(mask) => mask,
            Err(_) => continue,
        };
        let visit = (
            stock.mask_state_key()?,
            mixed.mask_state_key()?,
            mixed_forced.clone(),
            last,
        );
        debug_assert_eq!(
            pre_visit, visit,
            "LE7 visit tuple changed across compute_mask"
        );
        // Keep the legacy post-mask insertion as the correctness fallback for
        // newly observed states; pre-key equality is audited over all states.
        if !visited.insert(visit) {
            continue;
        }
        stats.visited_states += 1;
        anyhow::ensure!(
            stats.visited_states <= mixed_factory.limits().max_direct_tail_states as u64,
            "forced suffix state cap reached ({})",
            mixed_factory.limits().max_direct_tail_states
        );
        record_suffix(
            &native,
            &mut tokenization,
            &mut stock,
            &mut mixed,
            &mut result,
        )?;
        let parent_closing =
            !has_gen_grammar && structural_json && mask.num_set() > 512 && native_forced.is_empty();
        let mut closing_stash = if parent_closing
            && stock.cancellation_handle().is_none()
            && mixed.cancellation_handle().is_none()
        {
            Some(ClosingTransitionStash::new())
        } else {
            None
        };
        if mask.num_set() > 32
            && native_forced.is_empty()
            && stock.parser_forced_bytes()?.is_empty()
        {
            record_forced_successor_choices(
                &native,
                &mut tokenization,
                &mut stock,
                &mut mixed,
                None,
                &mask,
                &mut result,
                &mut stats,
                Some(&mut filter_cache),
                closing_stash.as_mut(),
            )?;
        }
        let mut choices = Vec::new();
        if mask.num_set() <= 512 {
            mask.iter_set_entries(|token| choices.push(token as TokenId));
            if choices.len() > 32 {
                let mut representatives = std::collections::BTreeMap::new();
                for token in choices {
                    let bytes = native.tok_trie().decode_raw(&[token]);
                    let rank = if bytes.iter().any(|b| matches!(b, b'}' | b']' | b'"' | b':')) {
                        0
                    } else if bytes.len() == 1 && bytes[0].is_ascii_digit() {
                        1
                    } else if bytes.len() == 1 {
                        2
                    } else {
                        3
                    };
                    representatives
                        .entry((rank, bytes.len().min(4)))
                        .or_insert(token);
                }
                choices = representatives.into_values().collect();
                if structural_json {
                    mask.iter_set_entries(|token| {
                        let bytes = native.tok_trie().decode_raw(&[token as TokenId]);
                        if (bytes.len() == 1 && bytes[0].is_ascii_digit())
                            || bytes.iter().any(|b| matches!(b, b'}' | b']' | b'"'))
                        {
                            choices.push(token as TokenId);
                        }
                    });
                }
                choices.sort_unstable();
                choices.dedup();
            }
        } else if !native_forced.is_empty() {
            if let Some(&token) = tokenization
                .tokenize_bytes_marker(&native, &native_forced)
                .0
                .first()
            {
                choices.push(token);
            }
        } else if structural_json {
            let metadata =
                choice_metadata.get_or_insert_with(|| build_choice_token_metadata(&native));
            let categories = choice_categories
                .get_or_insert_with(|| build_choice_token_categories(&native, metadata));
            choices = dense_large_structural_choices(&mask, categories)
                .unwrap_or_else(|| legacy_large_structural_choices(&mask, metadata));
        }
        // Representative pruning is for ordinary data bytes. A direct-ID event
        // is a semantic successor even when a large free-text mask leaves no
        // ordinary choices at all, so retain every currently allowed direct ID.
        for &id in &direct_ids {
            if mask.is_allowed(id) {
                choices.push(id);
            }
        }
        choices.sort_unstable();
        choices.dedup();
        for token in choices {
            let cached_pair = closing_stash.as_mut().and_then(|stash| {
                if stash.enabled
                    && stash.values.contains_key(&token)
                    && (stock.has_underlying_parser_error() || mixed.has_underlying_parser_error())
                {
                    stash.disable();
                }
                stash.remove(token)
            });
            let cached_used = cached_pair.is_some();
            let (mut next_stock, mut next_mixed) = if let Some(pair) = cached_pair {
                // Preserve the legacy logical count although both physical
                // clone/consume pairs already ran in the successor pass.
                stats.clone_pairs += 1;
                pair
            } else {
                let mut next_stock = stock.clone();
                stats.clone_pairs += 1;
                if next_stock.consume_token(token).is_err() {
                    if let Some(stash) = closing_stash.as_mut() {
                        stash.disable();
                    }
                    continue;
                }
                // Do not clone mixed when the native successor is rejected.
                let mut next_mixed = mixed.clone();
                if next_mixed.consume_token(token).is_err() {
                    if let Some(stash) = closing_stash.as_mut() {
                        stash.disable();
                    }
                    continue;
                }
                (next_stock, next_mixed)
            };
            let token_bytes = native.tok_trie().decode_raw(&[token]);
            let closing_only =
                parent_closing && token_bytes.iter().any(|b| matches!(b, b'"' | b'}' | b']'));
            debug_assert!(!cached_used || closing_only);
            if closing_only {
                let mut made_structural_progress = false;
                let mut suffix_recorded = cached_used;
                loop {
                    if !suffix_recorded {
                        record_suffix(
                            &native,
                            &mut tokenization,
                            &mut next_stock,
                            &mut next_mixed,
                            &mut result,
                        )?;
                    }
                    // Only the first record was already done by successor;
                    // later post-forced-consume iterations still record.
                    suffix_recorded = false;
                    let forced = next_stock.parser_forced_bytes()?;
                    if forced.is_empty() {
                        break;
                    }
                    made_structural_progress = true;
                    let Some(&next_token) = tokenization
                        .tokenize_bytes_marker(&native, &forced)
                        .0
                        .first()
                    else {
                        break;
                    };
                    next_stock.consume_token(next_token)?;
                    next_mixed.consume_token(next_token)?;
                    let remaining = next_stock.parser_forced_bytes()?.len();
                    if remaining >= forced.len() {
                        break;
                    }
                }
                // Braces and brackets are ordinary content while a JSON
                // string remains open. Requeue only after the token really
                // closed the string and forced structure advanced; otherwise
                // this becomes unbounded free-string token-prefix BFS.
                if object_json
                    && made_structural_progress
                    && next_stock.parser_forced_bytes()?.is_empty()
                    && next_stock
                        .compute_mask()
                        .is_ok_and(|next_mask| next_mask.num_set() > 0)
                {
                    queue.push_back((next_stock, next_mixed));
                }
                continue;
            }
            let next_nested = has_gen_grammar && next_stock.parser_in_nested_grammar()?;
            if !has_gen_grammar || next_nested {
                queue.push_back((next_stock, next_mixed));
            } else {
                loop {
                    record_suffix(
                        &native,
                        &mut tokenization,
                        &mut next_stock,
                        &mut next_mixed,
                        &mut result,
                    )?;
                    let forced = next_stock.parser_forced_bytes()?;
                    if forced.is_empty() {
                        break;
                    }
                    let Some(&next_token) = tokenization
                        .tokenize_bytes_marker(&native, &forced)
                        .0
                        .first()
                    else {
                        break;
                    };
                    next_stock.consume_token(next_token)?;
                    next_mixed.consume_token(next_token)?;
                    let remaining = next_stock.parser_forced_bytes()?.len();
                    if remaining >= forced.len() {
                        break;
                    }
                }
            }
        }
    }
    Ok((result, stats))
}

pub fn compile_direct_mask_map(
    input: &TopLevelGrammar,
    native_oob: TokEnv,
    native_stock: TokEnv,
    mixed_factory: &crate::ParserFactory,
    mixed_grammar: GrammarInit,
    limits: &ParserLimits,
    normalize_direct_masks: bool,
) -> Result<DirectMaskMaps> {
    use crate::{Matcher, ParserFactory};
    let has_direct_tokens = match &mixed_grammar {
        GrammarInit::Prepared(prepared) => prepared
            .lexer
            .lexemes
            .iter()
            .any(|lexeme| !lexeme.token_ranges.is_empty()),
        _ => unreachable!(),
    };
    if !has_direct_tokens {
        return Ok((BTreeMap::new(), BTreeMap::new()));
    }
    let (_, lexer) =
        GrammarInit::Serialized(input.clone()).to_internal(Some(native_oob), limits.clone())?;
    let mut ids = std::collections::BTreeSet::new();
    for lexeme in &lexer.lexemes {
        for range in &lexeme.token_ranges {
            for id in *range.start()..=*range.end() {
                ids.insert(id);
            }
        }
    }
    let mut stock_factory = ParserFactory::new(
        &native_stock,
        Default::default(),
        &SlicedBiasComputer::general_slices(),
    )?;
    stock_factory.quiet();
    let mut direct_result = BTreeMap::new();
    let mut suffix_result = BTreeMap::new();
    let mut tokenization = TokenizationCache::new();
    if !ids.is_empty() {
        let literal_tokens: BTreeSet<TokenId> = (0..lexer.lexemes.len())
            .filter_map(|index| {
                let literal =
                    lexer.literal_bytes(crate::earley::lexerspec::LexemeIdx::new(index))?;
                tokenization
                    .tokenize_bytes_marker(&native_stock, &literal)
                    .0
                    .first()
                    .copied()
            })
            .collect();
        let mut initial_stock = Matcher::new(stock_factory.create_parser(input.clone()));
        let mut initial_mixed =
            Matcher::new(mixed_factory.create_parser_from_init_default(mixed_grammar.clone()));
        let _ = initial_stock.compute_mask()?;
        let _ = initial_mixed.compute_mask()?;
        let mut witness_stats = ForcedCollectionStats::default();
        collect_bounded_direct_witnesses(
            &native_stock,
            &mut tokenization,
            &initial_stock,
            &initial_mixed,
            &ids,
            &literal_tokens,
            limits,
            &mut suffix_result,
            Some(&mut direct_result),
            &mut witness_stats,
        )?;
    }
    let (direct_successor_lexemes, model_tokenization): (BTreeSet<u32>, bool) = match &mixed_grammar
    {
        GrammarInit::Prepared(prepared) => (
            prepared
                .lexer
                .lexemes
                .iter()
                .enumerate()
                .filter(|(_, lexeme)| !lexeme.token_ranges.is_empty())
                .map(|(index, _)| index as u32)
                .collect(),
            prepared.lexer.model_tokenization,
        ),
        _ => unreachable!(),
    };
    for id in ids.iter().copied() {
        let mut stock = Matcher::new(stock_factory.create_parser(input.clone()));
        let mut mixed =
            Matcher::new(mixed_factory.create_parser_from_init_default(mixed_grammar.clone()));
        // Match deployed replay: evaluate the initial masks before injecting
        // the direct special token. This initializes lazy/special parser state.
        let initial_stock = stock.compute_mask()?;
        let initial_mixed = mixed.compute_mask()?;
        if !initial_stock.is_allowed(id) || !initial_mixed.is_allowed(id) {
            continue;
        }
        if stock.consume_token(id).is_err() || mixed.consume_token(id).is_err() {
            continue;
        }
        let mask = match stock.compute_mask() {
            Ok(mask) => mask,
            Err(_) => continue,
        };
        if normalize_direct_masks {
            let _ = mixed.compute_mask()?;
        }
        let next_forced = mixed.next_forced_lexeme_identity()?;
        if let Some(lexeme) = next_forced {
            let mut allowed = Vec::new();
            mask.iter_set_entries(|token| allowed.push(token as TokenId));
            if let Some(previous) = direct_result.insert((id, lexeme), allowed) {
                anyhow::ensure!(
                    previous == direct_result[&(id, lexeme)],
                    "conflicting initial direct mask"
                );
            }
        }
        if !normalize_direct_masks {
            continue;
        }
        if model_tokenization {
            // Keep the initial direct-state metadata above, but do not collect
            // nested forced-suffix tails that TokenParser cannot consume under
            // no_forcing. Recursive direct-ID bodies otherwise make this BFS
            // unbounded even though live DFA masks already provide parity.
            continue;
        }
        let mut first_forced_state = true;
        loop {
            let native_forced = stock.parser_forced_bytes()?;
            if native_forced.is_empty() {
                break;
            }
            // The direct override already determines the mask immediately
            // after the special token. Do not query mixed forcing before the
            // first successor: that optional query mutates lazy forcing state
            // and makes subsequent collection differ from deployed replay.
            if !first_forced_state {
                record_suffix(
                    &native_stock,
                    &mut tokenization,
                    &mut stock,
                    &mut mixed,
                    &mut suffix_result,
                )?;
            }
            first_forced_state = false;
            let (tokens, _) = tokenization.tokenize_bytes_marker(&native_stock, &native_forced);
            if tokens.is_empty() {
                break;
            }
            stock.consume_token(tokens[0])?;
            mixed.consume_token(tokens[0])?;
            let remaining = stock.parser_forced_bytes()?.len();
            if remaining >= native_forced.len() {
                break;
            }
        }

        // The direct forced prefix can enter a nested grammar before a closing
        // special token. Explore that finite tail with paired states so closing
        // literals receive token-healing entries for the actual preceding token.
        let mut queue = VecDeque::from([(stock, mixed, 0usize)]);
        let mut visited = BTreeSet::new();
        let mut stats = ForcedCollectionStats::default();
        let mut tail_states = 0usize;
        while let Some((mut stock, mut mixed, depth)) = queue.pop_front() {
            tail_states += 1;
            anyhow::ensure!(
                tail_states <= limits.max_direct_tail_states,
                "direct nested tail state cap reached ({})",
                limits.max_direct_tail_states
            );
            anyhow::ensure!(
                depth <= limits.max_direct_tail_depth,
                "direct nested tail depth cap reached ({})",
                limits.max_direct_tail_depth
            );
            let key = stock.mask_state_key()?;
            if !visited.insert(key) {
                continue;
            }
            if !stock.parser_forced_bytes()?.is_empty() {
                record_suffix(
                    &native_stock,
                    &mut tokenization,
                    &mut stock,
                    &mut mixed,
                    &mut suffix_result,
                )?;
                continue;
            }
            let mask = match stock.compute_mask() {
                Ok(mask) => mask,
                Err(_) => continue,
            };
            record_forced_successors(
                &native_stock,
                &mut tokenization,
                &mut stock,
                &mut mixed,
                &mask,
                &mut suffix_result,
                &mut stats,
            )?;
            // Ordinary nested bodies are handled by compile_forced_token_map.
            // Do not turn arbitrary any_text/JSON strings into an exponential
            // token-prefix BFS here. Only direct-token transitions extend this
            // bounded chain; record_forced_successors above still covers every
            // currently allowed successor for exact last-token token healing.
            let mut choices = Vec::new();
            mask.iter_set_entries(|token| {
                let id = token as TokenId;
                if native_stock.tok_trie().is_special_token(id) {
                    choices.push(id);
                }
            });
            for token in choices {
                let mut next_stock = stock.clone();
                let mut next_mixed = mixed.clone();
                stats.clone_pairs += 1;
                if next_stock.consume_token(token).is_err()
                    || next_mixed.consume_token(token).is_err()
                {
                    continue;
                }
                if next_stock.is_accepting().unwrap_or(false) {
                    continue;
                }
                queue.push_back((next_stock, next_mixed, depth + 1));
            }
        }
    }
    // A direct-token successor already carries native token identity in the
    // prepared lexer and needs no byte-forcing override. Installing only the
    // initially reachable entry for such an ID is harmful when the same marker
    // token occurs later with another direct successor: the missing entry is
    // correctly rejected, although the normal prepared parser is exact. Keep
    // all collected entries for IDs that also lead to a non-direct byte
    // literal; pure direct chains use the normal parser. Missing entries for
    // required byte-literal successors remain fail-closed.
    let required_ids: BTreeSet<TokenId> = direct_result
        .keys()
        .filter(|(_, lexeme)| !direct_successor_lexemes.contains(lexeme))
        .map(|(id, _)| *id)
        .collect();
    direct_result.retain(|(id, _), _| required_ids.contains(id));
    Ok((direct_result, suffix_result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        toktrie::{InferenceCapabilities, TokRxInfo, TokenizerEnv},
        Matcher, ParserFactory,
    };

    struct TestEnv {
        trie: TokTrie,
    }

    impl TokenizerEnv for TestEnv {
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
            false
        }
    }

    fn matcher_pair(
        input: &TopLevelGrammar,
        words: Vec<Vec<u8>>,
        permutation: &BytePermutation,
        general_slices: bool,
    ) -> (Matcher, Matcher, TokEnv) {
        matcher_pair_with_specials(input, words, permutation, general_slices, &[256])
    }

    fn matcher_pair_with_specials(
        input: &TopLevelGrammar,
        words: Vec<Vec<u8>>,
        permutation: &BytePermutation,
        general_slices: bool,
        special_ids: &[TokenId],
    ) -> (Matcher, Matcher, TokEnv) {
        let native = TokTrie::from(&TokRxInfo::new(words.len() as u32, 256), &words)
            .with_out_of_band_special_tokens(special_ids);
        let mixed = conjugate_tok_trie(&native, permutation);
        let native_env: TokEnv = Arc::new(TestEnv { trie: native });
        let mixed_env: TokEnv = Arc::new(TestEnv { trie: mixed });
        let slices = if general_slices {
            SlicedBiasComputer::general_slices()
        } else {
            Vec::new()
        };
        let mut native_factory =
            ParserFactory::new(&native_env, InferenceCapabilities::default(), &slices).unwrap();
        let mut mixed_factory =
            ParserFactory::new(&mixed_env, InferenceCapabilities::default(), &slices).unwrap();
        native_factory.quiet();
        mixed_factory.quiet();
        let prepared = prepare_byte_conjugated_grammar(
            input.clone(),
            Some(native_env.clone()),
            ParserLimits::default(),
            permutation,
        )
        .unwrap();
        (
            Matcher::new(native_factory.create_parser(input.clone())),
            Matcher::new(mixed_factory.create_parser_from_init_default(prepared)),
            native_env,
        )
    }

    fn byte_words() -> Vec<Vec<u8>> {
        let mut words: Vec<_> = (0u16..=255).map(|byte| vec![byte as u8]).collect();
        words.push(b"\xff<eos>".to_vec());
        words
    }

    #[test]
    fn tokenization_cache_is_compilation_local_and_exact() {
        let input = TopLevelGrammar::from_lark("start: \"ab\"".to_string());
        let (_, _, native) =
            matcher_pair(&input, byte_words(), &BytePermutation::identity(), false);
        let expected = native.tokenize_bytes_marker(b"ab");
        let mut cache = TokenizationCache::new();
        assert_eq!(cache.tokenize_bytes_marker(&native, b"ab"), expected);
        assert_eq!(cache.tokenize_bytes_marker(&native, b"ab"), expected);
        assert_eq!((cache.hits, cache.misses, cache.values.len()), (1, 1, 1));
        drop(cache);
        let fresh = TokenizationCache::new();
        assert_eq!((fresh.hits, fresh.misses, fresh.values.len()), (0, 0, 0));
    }

    #[test]
    fn tokenization_cache_retains_a_large_vocabulary() {
        const VOCAB_SIZE: usize = 70_000;
        let words: Vec<Vec<u8>> = (0..VOCAB_SIZE as u32)
            .map(|token| token.to_le_bytes().to_vec())
            .collect();
        let trie = TokTrie::from(&TokRxInfo::new(VOCAB_SIZE as u32, 256), &words);
        let native: TokEnv = Arc::new(TestEnv { trie });
        let inputs: Vec<Vec<u8>> = (0..VOCAB_SIZE as TokenId)
            .map(|token| {
                let mut bytes = native.tok_trie().decode_raw(&[token]);
                bytes.push(b'"');
                bytes
            })
            .collect();
        let expected: Vec<_> = inputs
            .iter()
            .map(|bytes| native.tokenize_bytes_marker(bytes))
            .collect();
        let mut cache = TokenizationCache::new();
        for (bytes, expected) in inputs.iter().zip(&expected) {
            assert_eq!(&cache.tokenize_bytes_marker(&native, bytes), expected);
        }
        for (bytes, expected) in inputs.iter().zip(&expected) {
            assert_eq!(&cache.tokenize_bytes_marker(&native, bytes), expected);
        }
        assert_eq!(cache.hits, VOCAB_SIZE as u64);
        assert_eq!(cache.misses, VOCAB_SIZE as u64);
        assert_eq!(cache.overflow, 0);
    }

    #[test]
    fn suffix_record_cache_retains_large_vocab_histories() {
        const VOCAB_SIZE: usize = 70_000;
        let words: Vec<Vec<u8>> = (0..VOCAB_SIZE as u32)
            .map(|token| token.to_le_bytes().to_vec())
            .collect();
        let trie = TokTrie::from(&TokRxInfo::new(VOCAB_SIZE as u32, 256), &words);
        let native: TokEnv = Arc::new(TestEnv { trie });
        let mut cache = TokenizationCache::new();
        cache.tokenize_bytes_marker(&native, b"configure");
        for token in 0..VOCAB_SIZE as TokenId {
            cache.suffix_records.complete(SuffixRecordKey {
                last: token,
                native_bytes: token.to_le_bytes().to_vec(),
                native_existing: 0,
                mixed_suffix: b"\"".to_vec(),
            });
        }
        for token in [0, VOCAB_SIZE as TokenId - 1] {
            assert!(cache.suffix_records.contains(&SuffixRecordKey {
                last: token,
                native_bytes: token.to_le_bytes().to_vec(),
                native_existing: 0,
                mixed_suffix: b"\"".to_vec(),
            }));
        }
        assert!(!cache.suffix_records.disabled);
        assert_eq!(cache.suffix_records.overflow, 0);
    }

    #[test]
    fn dense_choice_categories_match_legacy_ordered_selection() {
        let input = TopLevelGrammar::from_lark("start: \"ab\"".to_string());
        let mut words = byte_words();
        words.extend([
            b"ab".to_vec(),
            b"abc".to_vec(),
            b"abcd".to_vec(),
            b"abcde".to_vec(),
            Vec::new(),
            b"a".to_vec(),
        ]);
        let (_, _, native) = matcher_pair(&input, words, &BytePermutation::identity(), false);
        let metadata = build_choice_token_metadata(&native);
        let categories = build_choice_token_categories(&native, &metadata);
        let vocab_size = native.tok_trie().vocab_size();
        let mut masks = Vec::new();
        let mut all = native.tok_trie().alloc_token_set();
        all.set_all(true);
        masks.push(all);
        let last = vocab_size as TokenId - 1;
        for tokens in [
            vec![31, 32, 33, last],
            vec![b'a' as TokenId, last],
            vec![last],
        ] {
            let mut mask = native.tok_trie().alloc_token_set();
            for token in tokens {
                mask.allow_token(token);
            }
            masks.push(mask);
        }
        for mask in masks {
            let expected = legacy_large_structural_choices(&mask, &metadata);
            let actual = dense_large_structural_choices(&mask, &categories)
                .expect("supported category layout");
            assert_eq!(actual, expected);
        }
        let mut refused = ChoiceTokenCategories {
            cells: Vec::new(),
            closer: None,
        };
        let mask = native.tok_trie().alloc_token_set();
        assert!(dense_large_structural_choices(&mask, &refused).is_none());
        refused.closer = Some(native.tok_trie().alloc_token_set());
        assert!(dense_large_structural_choices(&mask, &refused).is_none());
    }

    #[test]
    fn lexeme_start_forcing_preserves_simultaneous_direct_events() {
        let input = TopLevelGrammar::from_lark(
            "start: \"\\n\"? \"\\n\" (<[100]> \"x\" | <[101]> \"y\")".to_string(),
        );
        for permutation in [
            BytePermutation::identity(),
            BytePermutation::new(std::array::from_fn(|idx| 255 - idx as u8)).unwrap(),
        ] {
            let (mut native, mut mixed, native_env) =
                matcher_pair(&input, byte_words(), &permutation, false);
            native.consume_token(b'\n' as TokenId).unwrap();
            mixed.consume_token(b'\n' as TokenId).unwrap();
            for token in [100, 101, b'\n' as TokenId] {
                assert_eq!(native.validate_tokens(&[token]).unwrap(), 1);
                assert_eq!(mixed.validate_tokens(&[token]).unwrap(), 1);
            }
            assert_eq!(mixed.validate_tokens(&[102]).unwrap(), 0);
            assert_eq!(native.parser_forced_bytes().unwrap(), b"");
            assert_eq!(
                mixed.parser_forced_bytes().unwrap(),
                b"",
                "direct-only alternatives must inhibit unique-byte forcing"
            );
            for token in [100, 101, b'\n' as TokenId] {
                assert_eq!(mixed.validate_tokens(&[token]).unwrap(), 1);
            }
            assert_eq!(mixed.validate_tokens(&[102]).unwrap(), 0);

            let mixed_trie = conjugate_tok_trie(native_env.tok_trie(), &permutation);
            let mixed_env: TokEnv = Arc::new(TestEnv { trie: mixed_trie });
            let mut mixed_factory = ParserFactory::new(
                &mixed_env,
                InferenceCapabilities::default(),
                &SlicedBiasComputer::general_slices(),
            )
            .unwrap();
            mixed_factory.quiet();
            let prepared = prepare_byte_conjugated_grammar(
                input.clone(),
                Some(native_env.clone()),
                ParserLimits::default(),
                &permutation,
            )
            .unwrap();
            let (direct_map, _) = compile_direct_mask_map(
                &input,
                native_env.clone(),
                native_env,
                &mixed_factory,
                prepared,
                &ParserLimits::default(),
                true,
            )
            .unwrap();
            for (direct, literal) in [(100, b'x' as TokenId), (101, b'y' as TokenId)] {
                let allowed = direct_map
                    .iter()
                    .find(|((id, _), _)| *id == direct)
                    .unwrap_or_else(|| panic!("missing reachable direct override for {direct}"))
                    .1;
                assert_eq!(allowed, &vec![literal]);
            }
            assert!(!direct_map.keys().any(|(id, _)| *id == 102));
        }
    }

    #[test]
    fn forcing_remains_available_without_a_direct_alternative() {
        for permutation in [
            BytePermutation::identity(),
            BytePermutation::new(std::array::from_fn(|idx| 255 - idx as u8)).unwrap(),
        ] {
            let literal = TopLevelGrammar::from_lark("start: \"ab\"".to_string());
            let (_, mut mixed, _) = matcher_pair(&literal, byte_words(), &permutation, false);
            assert_eq!(
                mixed.parser_forced_bytes().unwrap(),
                permutation.map_bytes(b"ab")
            );

            let direct = TopLevelGrammar::from_lark("start: <[100]> \"!\"".to_string());
            let (_, mut mixed, _) = matcher_pair(&direct, byte_words(), &permutation, false);
            mixed.consume_token(100).unwrap();
            assert_eq!(
                mixed.parser_forced_bytes().unwrap(),
                permutation.map_bytes(b"!")
            );
        }
    }

    #[test]
    fn large_plain_lark_mask_queues_direct_successors() {
        let mut words: Vec<Vec<u8>> = (0u16..=255).map(|byte| vec![byte as u8]).collect();
        words.push(b"\xff<eos>".to_vec());
        for id in 257..=899 {
            words.push(vec![b'a'; id - 255]);
        }
        words.push(b"<T>".to_vec()); // 900: initial direct trigger
        words.push(b"</T>".to_vec()); // 901: closing direct trigger
        for id in 902..=1023 {
            words.push(vec![b'b'; id - 900]);
        }
        let plain = TopLevelGrammar::from_lark(
            "start: free (<[900]> \"\\n\" <[901]> \"function>\" \"\\n\")?\nfree: /a*/".to_string(),
        );
        let recursive = TopLevelGrammar::from_lark(
            concat!(
                "start: free (<[900]> \"\\n\" star <[901]> \"function>\" \"\\n\")?\n",
                "free: /a*/\n",
                "star: (\" \" | \"\\n\") star |"
            )
            .to_string(),
        );
        let no_direct = TopLevelGrammar::from_lark("start: free\nfree: /a*/".to_string());
        let json_gen = TopLevelGrammar::from_lark(
            concat!(
                "start: free %json {\"type\":\"object\",\"additionalProperties\":false}\n",
                "free: /a*/"
            )
            .to_string(),
        );
        assert!(json_gen.grammars[0].json_schema.is_none());
        let permutation = BytePermutation::identity();
        let (mut native, _, native_env) = matcher_pair(&plain, words.clone(), &permutation, true);
        let initial = native.compute_mask().unwrap();
        assert!(initial.num_set() > 512);
        assert!(initial.is_allowed(900));
        assert_eq!(native.parser_forced_bytes().unwrap(), b"");

        let mixed = conjugate_tok_trie(native_env.tok_trie(), &permutation);
        let mixed_env: TokEnv = Arc::new(TestEnv { trie: mixed });
        let mut mixed_factory = ParserFactory::new(
            &mixed_env,
            InferenceCapabilities::default(),
            &SlicedBiasComputer::general_slices(),
        )
        .unwrap();
        mixed_factory.quiet();
        let compile = |input: &TopLevelGrammar| {
            let prepared = prepare_byte_conjugated_grammar(
                input.clone(),
                Some(native_env.clone()),
                ParserLimits::default(),
                &permutation,
            )
            .unwrap();
            compile_forced_token_map_with_stats(input, native_env.clone(), &mixed_factory, prepared)
                .unwrap()
        };
        for (input, is_recursive) in [(&plain, false), (&recursive, true)] {
            let (map, stats) = compile(input);
            assert!(stats.visited_states > 0);
            assert!(map.contains_key(&(900, b"\n".to_vec())));
            let (full, _, suffix, _) = map
                .get(&(901, b"function>\n".to_vec()))
                .expect("pruning or recursion must not drop the closing direct successor");
            assert_eq!(full.first(), Some(&901));
            assert_eq!(
                suffix,
                &b"function>\n"
                    .iter()
                    .map(|&byte| byte as TokenId)
                    .collect::<Vec<_>>()
            );
            assert!(!map.contains_key(&(902, b"function>\n".to_vec())));
            if is_recursive {
                assert!(stats.clone_pairs > 0);
            }
        }

        let (mut plain_native, _, _) = matcher_pair(&no_direct, words.clone(), &permutation, true);
        let plain_initial = plain_native.compute_mask().unwrap();
        assert!(plain_initial.num_set() > 512);
        assert!(!plain_initial.is_allowed(900));
        let (plain_map, plain_stats) = compile(&no_direct);
        assert!(plain_map.is_empty());
        assert_eq!(plain_stats.visited_states, 1);
        assert_eq!(plain_stats.clone_pairs, plain_initial.num_set() as u64);

        // A Lark `%json` body has no top-level json_schema, but has_gen_grammar
        // still enables the large-mask structural representative path.
        let (mut json_native, _, _) = matcher_pair(&json_gen, words, &permutation, true);
        assert!(json_native.compute_mask().unwrap().num_set() > 512);
        assert!(json_native.parser_forced_bytes().unwrap().is_empty());
        let (_, json_stats) = compile(&json_gen);
        assert!(json_stats.visited_states > 0);
    }

    fn direct_literal_words() -> Vec<Vec<u8>> {
        let mut words = byte_words();
        for id in 257..=899 {
            words.push(vec![b'a'; id - 255]);
        }
        words.push(b"<T>".to_vec()); // 900
        words.push(b"</T>".to_vec()); // 901
        words.push(b"</".to_vec()); // 902
        words.push(b"<T".to_vec()); // 903
        words
    }

    fn sorted_mask(mask: &mut SimpleVob) -> Vec<TokenId> {
        let mut ids = Vec::new();
        mask.iter_set_entries(|token| ids.push(token as TokenId));
        ids.sort_unstable();
        ids
    }

    #[test]
    fn equivalent_direct_literals_keep_native_ordinary_mask_choices() {
        let input = TopLevelGrammar::from_lark(
            "start: (\"<T>\" | <[900]>) \"\\n\" (\"</T>\" | <[901]>)".to_string(),
        );
        for permutation in [
            BytePermutation::identity(),
            BytePermutation::new(std::array::from_fn(|idx| 255 - idx as u8)).unwrap(),
        ] {
            let (mut native, mut mixed, _) = matcher_pair_with_specials(
                &input,
                direct_literal_words(),
                &permutation,
                true,
                &[256, 900, 901],
            );
            let mut native_mask = native.compute_mask().unwrap();
            let mut mixed_mask = mixed.compute_mask().unwrap();
            assert_eq!(sorted_mask(&mut native_mask), sorted_mask(&mut mixed_mask));
            assert!(mixed_mask.is_allowed(b'<' as TokenId));
            assert!(mixed_mask.is_allowed(900));
            assert!(mixed_mask.is_allowed(903));

            native.consume_token(900).unwrap();
            mixed.consume_token(900).unwrap();
            native.consume_token(b'\n' as TokenId).unwrap();
            mixed.consume_token(b'\n' as TokenId).unwrap();
            let mut native_mask = native.compute_mask().unwrap();
            let mut mixed_mask = mixed.compute_mask().unwrap();
            assert_eq!(sorted_mask(&mut native_mask), sorted_mask(&mut mixed_mask));
            assert!(mixed_mask.is_allowed(b'<' as TokenId));
            assert!(mixed_mask.is_allowed(901));
            assert!(mixed_mask.is_allowed(902));
        }
    }

    #[test]
    fn required_structural_tag_rejects_trigger_free_and_malformed_documents() {
        let required = TopLevelGrammar::from_lark(
            concat!(
                "start: tag_0 tag_end\n",
                "tag_end: TAG_TEXT\n",
                "TAG_TEXT: /(.|\\n)*/\n",
                "tag_0_trig[lazy]: TAG_TEXT \"<result>\"\n",
                "tag_0: tag_0_trig %json {\"type\":\"object\",\"properties\":{\"value\":{\"type\":\"integer\"}},\"required\":[\"value\"],\"additionalProperties\":false} \"</result>\""
            )
            .to_string(),
        );
        let optional = TopLevelGrammar::from_lark(
            required.grammars[0]
                .lark_grammar
                .as_ref()
                .unwrap()
                .replacen("start: tag_0 tag_end", "start: (tag_0)* tag_end", 1),
        );
        for (document, required_valid, optional_valid) in [
            ("<result>{\"value\":1}</result>", true, true),
            ("prefix<result>{\"value\":1}</result>tail", true, true),
            ("plain text", false, true),
            ("<result>{\"other\":1}</result>", false, false),
            ("<result>{\"value\":1}</bad>", false, false),
        ] {
            for (input, expected) in [(&required, required_valid), (&optional, optional_valid)] {
                let (mut native, mut mixed, _) =
                    matcher_pair(input, byte_words(), &BytePermutation::identity(), true);
                let tokens = document
                    .bytes()
                    .map(|byte| byte as TokenId)
                    .collect::<Vec<_>>();
                for matcher in [&mut native, &mut mixed] {
                    let accepted = matcher.validate_tokens(&tokens).unwrap();
                    for &token in &tokens[..accepted] {
                        matcher.consume_token(token).unwrap();
                    }
                    let valid = accepted == tokens.len() && matcher.is_accepting().unwrap();
                    assert_eq!(valid, expected, "{document}");
                }
            }
        }
    }

    #[test]
    fn nested_json_free_text_respects_forced_collection_state_cap() {
        let input = TopLevelGrammar::from_lark(
            concat!(
                "start: free \"<tool_call>\" %json {\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"}}} \"</tool_call>\"\n",
                "free: /a*/"
            )
            .to_string(),
        );
        let permutation = BytePermutation::identity();
        let (_, _, native_env) = matcher_pair(&input, direct_literal_words(), &permutation, true);
        let mixed = conjugate_tok_trie(native_env.tok_trie(), &permutation);
        let mixed_env: TokEnv = Arc::new(TestEnv { trie: mixed });
        let mut mixed_factory = ParserFactory::new(
            &mixed_env,
            InferenceCapabilities::default(),
            &SlicedBiasComputer::general_slices(),
        )
        .unwrap();
        mixed_factory.quiet();
        let limits = ParserLimits {
            max_direct_tail_states: 8,
            max_direct_tail_depth: 2,
            ..ParserLimits::default()
        };
        *mixed_factory.limits_mut() = limits.clone();
        let prepared = prepare_byte_conjugated_grammar(
            input.clone(),
            Some(native_env.clone()),
            limits,
            &permutation,
        )
        .unwrap();
        let error =
            compile_forced_token_map_with_stats(&input, native_env, &mixed_factory, prepared)
                .unwrap_err();
        assert!(
            error.to_string().contains("forced suffix state cap"),
            "unexpected error: {error}"
        );
    }
}
