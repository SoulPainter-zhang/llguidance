use std::{
    collections::{HashMap, HashSet},
    fmt::Display,
    hint::black_box,
    panic::AssertUnwindSafe,
    sync::Arc,
    time::Duration,
};

use crate::{
    api::{GrammarInit, ParserLimits, StopReason},
    earley::{BiasComputer, Parser, ParserError, ParserStats},
    infoln, panic_utils, warn, CancellationHandle, Instant, Logger, ParserFactory,
};
use anyhow::{ensure, Result};
use toktrie::{InferenceCapabilities, SimpleVob, TokEnv, TokTrie, TokenId, INVALID_TOKEN};

const FORCED_BYTE_FILTER_CACHE_LIMIT: usize = 262_144;
const FORCED_BYTE_FILTER_DENSE_BYTE_LIMIT: usize = 16 * 1024 * 1024;

/// Compilation-local negative results for the lexer-only forced-byte probe.
/// Never share this across grammars, token tries, or DFA generations. The set
/// is never iterated, so hash randomization cannot affect artifacts.
#[derive(Default)]
pub(crate) struct ForcedByteFilterCache {
    negative: HashSet<(u32, TokenId)>,
    // Optional dense projections of the same false-only facts. `None` marks a
    // sparse-only state after the independent dense byte budget is exhausted;
    // the original bounded HashSet remains authoritative for every state.
    negative_by_state: HashMap<u32, Option<SimpleVob>>,
    dense_bytes: usize,
    dense_states: usize,
    dense_fallback_states: usize,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) overflow: u64,
}

impl ForcedByteFilterCache {
    #[cfg(test)]
    pub(crate) fn entries(&self) -> usize {
        self.negative.len()
    }

    #[cfg(test)]
    pub(crate) fn dense_states(&self) -> usize {
        self.dense_states
    }

    #[cfg(test)]
    pub(crate) fn dense_fallback_states(&self) -> usize {
        self.dense_fallback_states
    }

    fn insert_negative(
        &mut self,
        initial_state: u32,
        token: TokenId,
        vocab_size: usize,
        allocate: impl FnOnce() -> SimpleVob,
    ) {
        if self.negative.len() >= FORCED_BYTE_FILTER_CACHE_LIMIT {
            self.overflow += 1;
            return;
        }
        if !self.negative.insert((initial_state, token)) {
            return;
        }
        if !self.negative_by_state.contains_key(&initial_state) {
            let allocation_bytes = (vocab_size + 1).div_ceil(32) * 4;
            let projection =
                if self.dense_bytes + allocation_bytes <= FORCED_BYTE_FILTER_DENSE_BYTE_LIMIT {
                    let mask = allocate();
                    debug_assert_eq!(mask.len(), vocab_size);
                    self.dense_bytes += allocation_bytes;
                    self.dense_states += 1;
                    Some(mask)
                } else {
                    self.dense_fallback_states += 1;
                    None
                };
            self.negative_by_state.insert(initial_state, projection);
        }
        if let Some(Some(projection)) = self.negative_by_state.get_mut(&initial_state) {
            projection.allow_token(token);
        }
    }

    fn filter_mask(&self, initial_state: u32, mask: &SimpleVob) -> Option<SimpleVob> {
        let negative = self.negative_by_state.get(&initial_state)?.as_ref()?;
        if negative.len() != mask.len() {
            return None;
        }
        let mut candidates = mask.clone();
        candidates.sub(negative);
        Some(candidates)
    }
}

/// Token-level parser that drives a single constrained-generation session.
///
/// Created by [`ParserFactory::create_parser()`] and typically wrapped in a
/// [`crate::Constraint`] for the sampling loop.  Maintains the grammar state,
/// computes token masks, and processes sampled tokens.
///
/// Cloning snapshots current cancellation into independent cancellation state. Clone the handle
/// explicitly when multiple owners should share future cancellation requests.
#[derive(Clone)]
pub struct TokenParser {
    pub token_env: TokEnv,
    pub parser: Parser,
    pub compute_mask_start_time: Instant,
    pub last_bias_time: Duration,
    pub inference_caps: InferenceCapabilities,
    pub logger: Logger,
    pub limits: ParserLimits,
    pub bias_computer: Arc<dyn BiasComputer>,
    pub dbg_grammar: String,
    last_step_stats: ParserStats,
    max_step_stats: ParserStats,
    eos_tokens: Vec<TokenId>,

    had_rollback: bool,
    pending_native_rollback_capture: Option<(String, Vec<u8>)>,
    had_backtrack: bool,

    is_accepting_cache: Option<bool>,
    ff_tokens_cache: Option<(Vec<TokenId>, Vec<u8>)>,
    masked_forced_token: Option<TokenId>,
    stop_reason: StopReason,
    error_message: Option<String>,
    max_tokens_total: usize,

    // tokens currently in KV cache
    llm_tokens: Vec<TokenId>,
    llm_bytes: Vec<u8>,
    // Per-token lengths in raw llm_bytes and in the parser's contextual
    // data/control-frame representation, respectively.
    llm_token_byte_lens: Vec<usize>,
    llm_parser_byte_lens: Vec<usize>,

    grm_prefix: Vec<u8>,
    is_fresh: bool,
}

impl TokenParser {
    // use ParserFactory externally
    pub(crate) fn from_init(
        factory: &ParserFactory,
        grammar_init: GrammarInit,
        logger: Logger,
        inference_caps: InferenceCapabilities,
        limits: ParserLimits,
    ) -> Result<Self> {
        panic_utils::catch_unwind(AssertUnwindSafe(|| {
            Self::init_inner(factory, grammar_init, logger, inference_caps, limits)
        }))
    }

    fn init_inner(
        factory: &ParserFactory,
        grammar_init: GrammarInit,
        mut logger: Logger,
        inference_caps: InferenceCapabilities,
        limits: ParserLimits,
    ) -> Result<Self> {
        let token_env = factory.tok_env().clone();
        ensure!(
            token_env.tokenize_is_canonical()
                || !inference_caps.ff_tokens
                || token_env.missing_forced_suffix_is_error(),
            "ff_tokens requires canonical tokenization or compiled fail-closed forcing"
        );
        ensure!(
            !inference_caps.backtrack || inference_caps.ff_tokens,
            "backtrack requires ff_tokens"
        );

        let compute_mask_start_time = Instant::now();
        let max_tokens = match &grammar_init {
            GrammarInit::Serialized(input) => input.max_tokens,
            GrammarInit::Prepared(prepared) => prepared.max_tokens,
            GrammarInit::Internal(_, _) => None,
        }
        .unwrap_or(usize::MAX);
        let compiled_grammar = grammar_init.to_cgrammar(
            Some(token_env.clone()),
            &mut logger,
            limits.clone(),
            factory.extra_lexemes(),
        )?;
        let parser = Parser::new(
            token_env.clone(),
            compiled_grammar,
            limits.clone(),
            factory.perf_counters(),
        )?;
        let eos_tokens = token_env.tok_trie().eos_tokens().to_vec();

        Ok(TokenParser {
            bias_computer: factory.slicer().clone(),
            logger,
            token_env,
            inference_caps,
            limits,
            max_step_stats: ParserStats::default(),
            last_step_stats: ParserStats::default(),
            compute_mask_start_time,
            is_accepting_cache: None,
            ff_tokens_cache: None,
            masked_forced_token: None,
            stop_reason: StopReason::NotStopped,
            error_message: None,
            parser,
            dbg_grammar: String::new(),
            eos_tokens,
            llm_tokens: Vec::new(),
            llm_bytes: Vec::new(),
            llm_token_byte_lens: Vec::new(),
            llm_parser_byte_lens: Vec::new(),
            grm_prefix: Vec::new(),
            max_tokens_total: max_tokens,
            last_bias_time: Duration::from_secs(0),
            is_fresh: true,
            had_backtrack: false,
            had_rollback: false,
            pending_native_rollback_capture: None,
        })
    }

    pub fn grammar_warnings(&mut self) -> Vec<String> {
        self.parser.grammar_warnings()
    }

    pub fn get_capture(&self, name: &str) -> Option<&[u8]> {
        self.parser.get_capture(name)
    }

    pub fn captures(&self) -> &[(String, Vec<u8>)] {
        self.parser.captures()
    }

    /// Clone the parser and its lexer caches for independent execution.
    ///
    /// The clone snapshots current cancellation into independent cancellation state. Parser state
    /// already changed by an observed cancellation is still cloned. Regular [`Clone::clone`] uses
    /// shared lexer state.
    pub fn deep_clone(&self) -> Self {
        let mut copy = self.clone();
        copy.parser = self.parser.deep_clone();
        copy
    }

    /// Enable cooperative cancellation and return a handle for requesting it.
    ///
    /// This is idempotent: repeated calls return handles for the same permanent cancellation
    /// state. The handle may outlive the parser. Call this while the parser is idle; cancellation
    /// may then be requested while a parser operation is running. Once requested, cancellation is
    /// permanent for this parser.
    pub fn enable_cancellation(&mut self) -> CancellationHandle {
        self.parser.enable_cancellation()
    }

    /// Return the current cancellation handle, if cancellation has been enabled.
    pub fn cancellation_handle(&self) -> Option<CancellationHandle> {
        self.parser.cancellation_handle()
    }

    pub fn stop_reason(&self) -> StopReason {
        self.stop_reason
    }

    pub fn stopped(&self) -> bool {
        self.stop_reason != StopReason::NotStopped
    }

    pub fn is_fresh(&self) -> bool {
        self.is_fresh
    }

    pub fn parser_stats(&self) -> &ParserStats {
        self.parser.stats()
    }

    pub fn last_step_stats(&self) -> &ParserStats {
        &self.last_step_stats
    }

    pub fn max_step_stats(&self) -> &ParserStats {
        &self.max_step_stats
    }

    pub fn num_tokens(&self) -> usize {
        self.llm_tokens.len()
    }

    pub fn final_bytes(&self) -> &[u8] {
        &self.llm_bytes[self.grm_prefix.len()..]
    }

    pub fn is_accepting(&mut self) -> bool {
        if let Some(acc) = self.is_accepting_cache {
            acc
        } else {
            let r = !self.has_ff_bytes() && self.parser.is_accepting();
            self.is_accepting_cache = Some(r);
            r
        }
    }

    pub fn bytes_since(&self, mut idx: usize) -> &[u8] {
        idx += self.grm_prefix.len();
        let endp = std::cmp::min(self.llm_bytes.len(), self.parser.hidden_start());
        if idx >= self.llm_bytes.len() || idx >= endp {
            return &[];
        }
        &self.llm_bytes[idx..endp]
    }

    pub fn start_without_prompt(&mut self) {
        infoln!(
            self,
            "initial lexer cost: {} (no prompt)",
            self.parser.lexer_stats()
        );

        assert!(self.is_fresh);
        self.is_fresh = false;
    }

    fn tokenize_and_chop(
        &mut self,
        mut tokens: Vec<TokenId>,
        num_fixed: usize,
    ) -> (Vec<TokenId>, usize) {
        let trie = self.token_env.tok_trie();
        let (chop_tokens, chop_bytes) = self
            .parser
            .with_recognizer(|r| trie.chop_tokens(r, &tokens[num_fixed..]));
        infoln!(
            self,
            "tokenize -> {}; chop: {} tokens, {} bytes",
            trie.tokens_dbg(&tokens),
            chop_tokens,
            chop_bytes
        );
        // here we remove a suffix from tokens that could be possibly tokenized differently
        tokens.truncate(tokens.len() - chop_tokens);
        (tokens, chop_bytes)
    }

    pub fn process_prompt(&mut self, prompt: Vec<TokenId>) -> Vec<TokenId> {
        infoln!(self, "initial lexer cost: {}", self.parser.lexer_stats());

        assert!(self.token_env.tokenize_is_canonical());
        assert!(self.is_fresh);
        self.is_fresh = false;

        assert!(self.llm_tokens.is_empty());

        let trie = self.token_env.tok_trie();
        infoln!(self, "prompt: {}", trie.tokens_dbg(&prompt));
        let mut prompt_bytes = trie.decode_raw(&prompt);
        if self.can_force_bytes() {
            self.parser.force_bytes();
        }
        let grm_bytes = self.parser.get_bytes().to_vec();
        prompt_bytes.extend_from_slice(&grm_bytes);

        let (tokens, num_fixed) = self.token_env.tokenize_bytes_marker(&prompt_bytes);
        let (res_prompt, chop_bytes) = self.tokenize_and_chop(tokens, num_fixed);

        let trie = self.token_env.tok_trie();
        infoln!(
            self,
            "prompt+grm: {} {}",
            trie.tokens_dbg(&res_prompt),
            self.parser.grammar().lexer_spec().no_forcing
        );

        // if we moved a bunch of grammar to the prompt, update llm_tokens to reflect that
        if chop_bytes <= grm_bytes.len() {
            self.llm_bytes = grm_bytes[0..grm_bytes.len() - chop_bytes].to_vec();
            self.llm_tokens = self.token_env.tokenize_bytes_marker(&self.llm_bytes).0;
            self.parser.apply_forced(self.llm_bytes.len());
            let decoded = self.tok_trie().decode_raw(&self.llm_tokens);
            if !self.llm_bytes.is_empty()
                && !decoded.is_empty()
                && decoded[1..] == self.llm_bytes
                && decoded[0] == b' '
            {
                infoln!(self, "applying <s>space hack");
                self.grm_prefix = decoded[0..1].to_vec();
                self.llm_bytes = decoded;
            }
            infoln!(self, "ini_tokens: {}", trie.tokens_dbg(&self.llm_tokens));
        } else {
            // pretend the final bit of prompt was the prefix of the grammar
            self.grm_prefix = prompt_bytes
                [prompt_bytes.len() - chop_bytes..prompt_bytes.len() - grm_bytes.len()]
                .to_vec();
            infoln!(
                self,
                "force_prefix: {:?}",
                String::from_utf8_lossy(&self.grm_prefix)
            );
        }

        infoln!(self, "res_prompt: {}", trie.tokens_dbg(&res_prompt));
        self.rebuild_forced_token_lengths();
        res_prompt
    }

    pub fn augment_err(&self, e: impl Display) -> String {
        if self.limits.verbose_errors {
            format!(
                "{e}\n<state>\n{}\n</state><grammar>\n{}\n</grammar>",
                self.dump_state(),
                self.dbg_grammar
            )
        } else {
            format!("{e}\n<non-verbose/>")
        }
    }

    pub fn dump_state(&self) -> String {
        // make sure not take self.parser.shared lock
        // for example, self.parser.lexer_stats() takes it
        // if we take it after panic, it will be poisoned
        format!(
            "Tokens: {}\n{} tokens, {} bytes; grm_prefix: {:?}\nFlags:{}{}\nParser: {}\nStop: {}\nError: {}",
            self.tok_trie().tokens_dbg(&self.llm_tokens),
            self.llm_tokens.len(),
            self.llm_bytes.len(),
            String::from_utf8_lossy(&self.grm_prefix),
            if self.had_backtrack {
                " had_backtrack"
            } else {
                ""
            },
            if self.had_rollback {
                " had_rollback"
            } else {
                ""
            },
            self.parser.stats(),
            self.stop_reason,
            self.error_message.as_deref().unwrap_or("None"),
        )
    }

    fn clear_caches(&mut self) {
        self.is_accepting_cache = None;
        self.ff_tokens_cache = None;
        self.masked_forced_token = None;
    }

    fn stop(&mut self, warn: &str, reason: StopReason) -> anyhow::Error {
        if !warn.is_empty() {
            self.error_message = Some(warn.to_string());
            warn!(self, "{}; stopping", warn);
        }
        self.stop_reason = reason;
        self.anyhow_error()
    }

    fn tok_trie(&self) -> &toktrie::TokTrie {
        self.token_env.tok_trie()
    }

    pub fn error_message(&self) -> Option<String> {
        self.error_message.clone()
    }

    fn check_cancellation(&mut self) -> Result<()> {
        if let Err(error) = self.parser.check_cancelled() {
            self.stop_reason = StopReason::Cancelled;
            return Err(error);
        }
        Ok(())
    }

    fn check_initialized(&mut self, lbl: &str) -> Result<()> {
        self.check_cancellation()?;
        ensure!(!self.is_fresh, "process_prompt() not called in {}", lbl);
        ensure!(
            !self.stopped(),
            "parser stopped in {}; {}",
            lbl,
            self.error_message()
                .unwrap_or("no error message".to_string())
        );
        Ok(())
    }

    pub fn validate_token(&mut self, token: TokenId) -> Result<bool> {
        if self.stopped() {
            return Ok(false);
        }
        self.check_initialized("validate_token")?;
        self.validate_tokens_raw(&[token]).map(|n| n > 0)
    }

    fn rebuild_forced_token_lengths(&mut self) {
        // process_prompt() can move already forced parser bytes into llm_tokens.
        // In native mode an ordinary ID may therefore own a canonical FF[id]
        // frame even though its vocabulary bytes have a different length.
        let tok_env = self.token_env.clone();
        let trie = tok_env.tok_trie();
        let mut offset = 0usize;
        let mut lens = Vec::with_capacity(self.llm_tokens.len());
        for &tok in &self.llm_tokens {
            let remaining = self.llm_bytes.len().saturating_sub(offset);
            let legacy_frame = if trie.uses_in_band_special_tokens() {
                trie.decode_as_special(tok)
            } else {
                Vec::new()
            };
            let len = if !legacy_frame.is_empty()
                && self.llm_bytes[offset..].starts_with(&legacy_frame)
            {
                legacy_frame.len()
            } else if trie.is_special_token(tok) && trie.uses_in_band_special_tokens() {
                trie.token_len(tok).min(remaining)
            } else {
                trie.token(tok).len().min(remaining)
            };
            lens.push(len);
            offset = offset.saturating_add(len).min(self.llm_bytes.len());
        }
        self.llm_token_byte_lens = lens.clone();
        self.llm_parser_byte_lens = lens;
    }

    pub fn reset(&mut self) -> Result<()> {
        self.rollback(self.llm_tokens.len())
    }

    pub fn last_token_id(&self) -> TokenId {
        self.llm_tokens.last().copied().unwrap_or(TokenId::MAX)
    }
    pub fn token_history(&self) -> &[TokenId] {
        &self.llm_tokens
    }

    pub fn rollback(&mut self, n_tokens: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }

        ensure!(
            n_tokens <= self.llm_tokens.len(),
            "rollback: {} > {}",
            n_tokens,
            self.llm_tokens.len()
        );

        if self.stop_reason.is_ok() {
            // if we're stopped in "normal" way (e.g. end of grammar reached),
            // pretend we're not stopped
            self.stop_reason = StopReason::NotStopped;
        }

        // this will fail in case we're in error state or not initialized
        self.check_initialized("rollback")?;

        self.had_rollback = true;

        let new_len = self.llm_tokens.len() - n_tokens;
        ensure!(
            self.llm_token_byte_lens.len() == self.llm_tokens.len()
                && self.llm_parser_byte_lens.len() == self.llm_tokens.len(),
            "rollback: token event length history is inconsistent"
        );
        let has_multiple_capture_names =
            self.parser.captures().first().is_some_and(|(first, _)| {
                self.parser.captures().iter().any(|(name, _)| name != first)
            });
        let has_direct_special = self
            .llm_tokens
            .iter()
            .any(|&token| self.tok_trie().is_special_token(token));
        let direct_multi_reset = new_len == 0
            && has_multiple_capture_names
            && self.parser.captures().len() > 2
            && has_direct_special;
        let direct_event_prefix_rollback = new_len > 0
            && new_len < self.llm_tokens.len()
            && has_multiple_capture_names
            && has_direct_special
            && self.llm_tokens[..new_len]
                .iter()
                .all(|&token| self.tok_trie().is_special_token(token));
        if self.token_env.restore_native_rollback_captures() {
            if direct_event_prefix_rollback {
                if let Some((name, mut bytes)) = self.parser.captures().first().cloned() {
                    let token = self.llm_tokens[new_len];
                    let raw = self.tok_trie().decode_raw(&[token]);
                    bytes.extend(self.token_env.decode_capture_bytes(&raw, None));
                    self.pending_native_rollback_capture = Some((name, bytes));
                }
            } else if new_len == 0 {
                let capture = if direct_multi_reset {
                    let last = self.parser.captures().last();
                    last.and_then(|(last_name, last_bytes)| {
                        self.parser
                            .captures()
                            .iter()
                            .rev()
                            .find(|(name, bytes)| name == last_name && bytes != last_bytes)
                    })
                    .or(last)
                } else {
                    self.parser.captures().first()
                };
                if let Some((name, bytes)) = capture.cloned() {
                    self.pending_native_rollback_capture = Some((name, bytes));
                }
            } else if let Some((name, previous)) = self.parser.captures().last().cloned() {
                let mut restored = previous;
                for &token in &self.llm_tokens[new_len..] {
                    let bytes = if self.tok_trie().is_special_token(token) {
                        let mut event = format!("X[{token}]").into_bytes();
                        event[0] = toktrie::TokTrie::SPECIAL_TOKEN_MARKER;
                        self.token_env.decode_capture_bytes(&event, Some(token))
                    } else {
                        let bytes = self.tok_trie().decode_raw(&[token]);
                        self.token_env.decode_capture_bytes(&bytes, None)
                    };
                    restored.extend(bytes);
                }
                self.pending_native_rollback_capture = Some((name, restored));
            }
        }

        let raw_bytes_to_drop: usize = self.llm_token_byte_lens[new_len..].iter().sum();
        let parser_bytes_to_drop: usize = self.llm_parser_byte_lens[new_len..].iter().sum();
        ensure!(
            raw_bytes_to_drop <= self.llm_bytes.len(),
            "rollback raw bytes: {} > {}",
            raw_bytes_to_drop,
            self.llm_bytes.len()
        );

        let parser_new_len = self.parser.get_bytes().len() - parser_bytes_to_drop;
        let multi_capture_crosses_rollback = has_multiple_capture_names
            && !direct_multi_reset
            && !direct_event_prefix_rollback
            && self
                .parser
                .last_capture_end()
                .is_some_and(|end| end > parser_new_len);
        if multi_capture_crosses_rollback {
            // Stock native retains the preceding capture and can re-emit a new
            // capture from the retained parser rows. Adding the old last capture
            // here would inject revoked bytes as an extra, non-native capture.
            self.pending_native_rollback_capture = None;
        }
        let capture_touches_rollback = !multi_capture_crosses_rollback
            && self.parser.last_capture_end().is_some_and(|end| {
                end > parser_new_len
                    || (end == parser_new_len
                        && self.parser.captures().last().is_some_and(|(_, previous)| {
                            self.pending_native_rollback_capture.as_ref().is_some_and(
                                |(_, restored)| {
                                    restored.len() > previous.len()
                                        && restored.starts_with(previous)
                                        && previous.ends_with(&restored[previous.len()..])
                                },
                            )
                        }))
            });
        if !capture_touches_rollback {
            self.pending_native_rollback_capture = None;
        }
        self.parser.rollback(parser_bytes_to_drop)?;

        self.max_tokens_total = self.max_tokens_total.saturating_add(n_tokens);
        self.llm_tokens.truncate(new_len);
        self.llm_token_byte_lens.truncate(new_len);
        self.llm_parser_byte_lens.truncate(new_len);
        self.llm_bytes
            .truncate(self.llm_bytes.len() - raw_bytes_to_drop);
        self.clear_caches();

        Ok(())
    }

    /// Returns how many of the passed tokens can be accepted by the parser.
    /// It does not tokenize forced bytes, so will accept non-canonical tokenizations.
    /// If called with more than one token, it may ignore max_tokens constraints.
    pub fn validate_tokens_raw(&mut self, tokens: &[TokenId]) -> Result<usize> {
        if self.stopped() {
            return Ok(0);
        }
        self.check_initialized("validate_tokens_raw")?;

        if tokens.is_empty() {
            return Ok(0);
        }

        let n_vocab = self.tok_trie().vocab_size();
        for &t in tokens {
            if t as usize >= n_vocab {
                return Err(self.stop(
                    &format!("token id {t} out of range"),
                    StopReason::InternalError,
                ));
            }
        }

        let n_valid = self
            .parser
            .validate_tokens_with_masked_forced_token(tokens, self.masked_forced_token);
        self.check_cancellation()?;
        Ok(n_valid)
    }

    fn anyhow_error(&self) -> anyhow::Error {
        anyhow::anyhow!(self
            .error_message
            .clone()
            .unwrap_or(self.stop_reason.to_string()))
    }

    // compute_mask() is a top-level method in this file.
    // compute_mask() is called by Constraint::compute_mask().
    pub fn compute_mask(&mut self) -> Result<SimpleVob> {
        self.compute_mask_start_time = Instant::now();
        let r = self.compute_mask_inner();
        self.parser
            .perf_counters()
            .compute_mask
            .record(self.compute_mask_start_time.elapsed());
        self.check_cancellation()?;
        r
    }

    fn compute_mask_inner(&mut self) -> Result<SimpleVob> {
        self.check_initialized("compute_mask")?;

        infoln!(self, "compute_mask");
        if let Some((name, bytes)) = self.pending_native_rollback_capture.take() {
            self.parser.push_restored_capture(name, bytes);
        }

        let mut direct_override = None;
        let mut missing_direct_override = false;
        if let Some(&direct) = self.llm_tokens.last() {
            if let Some(lexeme) = self.parser.next_forced_lexeme_identity() {
                if let Some(tokens) = self.token_env.direct_mask_tokens(direct, lexeme) {
                    direct_override = Some(tokens);
                } else {
                    missing_direct_override = self.token_env.missing_direct_mask_is_error(direct);
                }
            }
        }
        if missing_direct_override {
            return Err(self.stop(
                "missing compiled direct-event mask",
                StopReason::NoExtensionBias,
            ));
        }

        // Only prepared Scheme-3 needs eager forced-byte discovery for its
        // compiled suffix transport. Native non-canonical tokenization must
        // retain the stock can_force_bytes() path below.
        if direct_override.is_none()
            && !self.parser.grammar().lexer_spec().model_tokenization
            && self.token_env.missing_forced_suffix_is_error()
        {
            self.parser.force_bytes();
        }

        let compiled_force_available = if self.parser.grammar().lexer_spec().model_tokenization
            || self.token_env.tokenize_is_canonical()
        {
            false
        } else {
            let (last, bytes, existing) = self.forced_tokenization_input();
            bytes.len() > existing
                && (last != TokenId::MAX
                    || self
                        .token_env
                        .forced_suffix_tokens(last, &bytes[existing..])
                        .is_some())
        };
        let prefix =
            if (self.can_force_bytes() || compiled_force_available) && direct_override.is_none() {
                let (ff_tokens, token_prefix) = self
                    .ff_tokens_cache
                    .take()
                    .unwrap_or_else(|| self.ff_tokens());
                if self.stop_reason != StopReason::NotStopped {
                    return Err(anyhow::anyhow!(
                        "missing compiled forced suffix tokenization"
                    ));
                }
                if !ff_tokens.is_empty() {
                    let t = ff_tokens[0];
                    infoln!(self, "forcing ff_token by mask: {}", t);
                    self.masked_forced_token = Some(t);
                    let mask = self.tok_trie().singleton_token_set(t);
                    self.last_step_stats = ParserStats::default();
                    return Ok(mask);
                } else {
                    // no tokens, so we got all our bytes back
                    token_prefix
                }
            } else {
                let mut trg = Vec::new();
                self.compute_ff_bytes_to(&mut trg);
                trg
            };

        self.parser.check_cancelled()?;
        let mut allowed_tokens = self.compute_bias(&prefix);

        if let Some(s) = self.parser.get_error() {
            return Err(self.stop_for_parser_error("", s));
        }

        if self.is_accepting() {
            for &eos in &self.eos_tokens {
                if eos != INVALID_TOKEN {
                    allowed_tokens.allow_token(eos);
                }
            }
        }

        if let Some(tokens) = direct_override {
            let mut set = self.tok_trie().alloc_token_set();
            for token in tokens {
                set.allow_token(token);
            }
            allowed_tokens = set;
        }

        self.log_final(&prefix, &allowed_tokens);

        if allowed_tokens.is_zero() {
            infoln!(self, "no tokens allowed, stopping");
            return Err(self.stop("", StopReason::NoExtensionBias));
        }

        Ok(allowed_tokens)
    }

    fn stop_for_parser_error(&mut self, pref: &str, err: ParserError) -> anyhow::Error {
        if matches!(err, ParserError::Cancelled) {
            self.stop_reason = StopReason::Cancelled;
            return crate::Cancelled.into();
        }
        self.stop(&format!("{}{}", pref, err.message()), err.stop_reason())
    }

    fn apply_token(&mut self, tok_id: TokenId) -> Result<usize> {
        let masked_forced_token = self.masked_forced_token.take();
        self.clear_caches();

        let trie = self.token_env.tok_trie();

        if (tok_id as usize) >= trie.vocab_size() {
            return Err(self.stop(
                &format!("token id {tok_id} out of range"),
                StopReason::InternalError,
            ));
        }

        self.llm_tokens.push(tok_id);

        let tok_bytes = trie.decode_raw(&[tok_id]);
        let raw_token_bytes_len = tok_bytes.len();

        // first, check we're still in grm_prefix
        let prefix_len = self.grm_prefix.len().saturating_sub(self.llm_bytes.len());

        infoln!(
            self,
            "consume_token: {} {} prefix={}",
            tok_id,
            trie.token_dbg(tok_id),
            prefix_len
        );

        let tok_bytes = if prefix_len > 0 {
            let to_apply = &tok_bytes[0..std::cmp::min(tok_bytes.len(), prefix_len)];
            self.llm_bytes.extend_from_slice(to_apply);

            if self.grm_prefix[0..self.llm_bytes.len()] != self.llm_bytes {
                return Err(self.stop(
                    &format!(
                        "prefix mismatch: applying {:?}; {:?} vs {:?}",
                        String::from_utf8_lossy(to_apply),
                        String::from_utf8_lossy(&self.grm_prefix),
                        String::from_utf8_lossy(&self.llm_bytes)
                    ),
                    StopReason::InternalError,
                ));
            }

            if prefix_len < tok_bytes.len() {
                &tok_bytes[prefix_len..]
            } else {
                // still completely in prefix, nothing more to apply
                self.llm_token_byte_lens.push(raw_token_bytes_len);
                self.llm_parser_byte_lens.push(0);
                return Ok(0);
            }
        } else {
            &tok_bytes
        };

        if let Some(err) = self.parser.get_error() {
            return Err(self.stop_for_parser_error("", err));
        }

        if masked_forced_token == Some(tok_id) {
            if let Some(event_bytes) = self.parser.consume_native_forced_special(tok_id) {
                self.llm_token_byte_lens.push(raw_token_bytes_len);
                self.llm_parser_byte_lens.push(event_bytes);
                self.llm_bytes.extend_from_slice(tok_bytes);
                return Ok(0);
            }
        }

        // now apply normally
        match self.parser.apply_token(tok_bytes, tok_id) {
            Err(e) => {
                self.check_cancellation()?;
                return Err(self.stop(
                    &format!("Parser Error: {e}"),
                    StopReason::ParserTooComplex, // TODO - there are other reasons
                ));
            }
            Ok(backtrack_bytes0) => {
                self.llm_token_byte_lens.push(raw_token_bytes_len);
                self.llm_parser_byte_lens
                    .push(self.parser.last_token_event_bytes());
                self.llm_bytes.extend_from_slice(tok_bytes);

                if backtrack_bytes0 != 0 {
                    self.had_backtrack = true;
                    let mut backtrack_bytes: isize = backtrack_bytes0.try_into().unwrap();
                    let mut backtrack_tokens = 0;
                    while backtrack_bytes > 0 {
                        let tok_off = self.llm_tokens.len() - backtrack_tokens;
                        if tok_off == 0 {
                            break; // we can't backtrack any further
                        }
                        backtrack_bytes -= self.llm_parser_byte_lens[tok_off - 1] as isize;
                        backtrack_tokens += 1;
                    }
                    assert!(backtrack_tokens > 0);
                    let additional_backtrack_bytes: usize = (-backtrack_bytes).try_into().unwrap();
                    let parser_backtrack_bytes = backtrack_bytes0 + additional_backtrack_bytes;
                    let token_ptr = self.llm_tokens.len() - backtrack_tokens;
                    let raw_backtrack_bytes: usize =
                        self.llm_token_byte_lens[token_ptr..].iter().sum();
                    ensure!(raw_backtrack_bytes <= self.llm_bytes.len());

                    let byte_ptr = self.llm_bytes.len() - raw_backtrack_bytes;
                    infoln!(
                        self,
                        "backtrack: {} tokens / parser {}+{} bytes / raw {} bytes (deletes: {:?})",
                        backtrack_tokens,
                        backtrack_bytes0,
                        additional_backtrack_bytes,
                        raw_backtrack_bytes,
                        String::from_utf8_lossy(&self.llm_bytes[byte_ptr..])
                    );
                    debug_assert_eq!(
                        parser_backtrack_bytes,
                        self.llm_parser_byte_lens[token_ptr..].iter().sum::<usize>()
                    );
                    self.llm_bytes.truncate(byte_ptr);
                    if !self.inference_caps.backtrack {
                        warn!(
                            self,
                            "can't backtrack over {}; this may confuse the model",
                            trie.tokens_dbg(&self.llm_tokens[token_ptr..])
                        );
                        // pretend there's no backtrack
                        backtrack_tokens = 0;
                    } else {
                        // make sure the parser know we actually don't have
                        // the non-backtracked bytes of backtracked token
                        self.parser.additional_backtrack(additional_backtrack_bytes);
                    }
                    self.llm_tokens.truncate(token_ptr);
                    self.llm_token_byte_lens.truncate(token_ptr);
                    self.llm_parser_byte_lens.truncate(token_ptr);
                    return Ok(backtrack_tokens);
                }
            }
        }

        Ok(0)
    }

    fn pending_grm_prefix(&self) -> &[u8] {
        &self.grm_prefix[std::cmp::min(self.grm_prefix.len(), self.llm_bytes.len())..]
    }

    /// Conservative one-sided probe used only by offline Scheme-3 collection.
    /// TokenParser-only transitions and special/direct events always fall back
    /// to the full matcher path. Ordinary bytes use the parser's lexer-only
    /// necessary condition and never mutate token history or Earley rows.
    pub fn token_may_expose_forced_bytes(&mut self, token: TokenId) -> bool {
        self.token_may_expose_forced_bytes_inner(token, None)
    }

    /// Remove already-proven false candidates in word-sized mask operations.
    /// Token-specific EOS/direct/special guards need no pre-pass here: those
    /// tokens return before false insertion and therefore never have a bit in
    /// the dense negative projection. Global fallback conditions disable the
    /// batch path just as they bypass the per-token cache.
    pub(crate) fn filter_forced_byte_candidates(
        &self,
        mask: &SimpleVob,
        cache: &ForcedByteFilterCache,
    ) -> Option<SimpleVob> {
        if self.masked_forced_token.is_some()
            || !self.pending_grm_prefix().is_empty()
            || self.parser.grammar().lexer_spec().has_max_tokens
        {
            return None;
        }
        cache.filter_mask(self.parser.mask_state_key().0, mask)
    }

    pub(crate) fn token_may_expose_forced_bytes_cached(
        &mut self,
        token: TokenId,
        cache: &mut ForcedByteFilterCache,
    ) -> bool {
        self.token_may_expose_forced_bytes_inner(token, Some(cache))
    }

    fn token_may_expose_forced_bytes_inner(
        &mut self,
        token: TokenId,
        mut cache: Option<&mut ForcedByteFilterCache>,
    ) -> bool {
        if self.eos_tokens.contains(&token)
            || self.masked_forced_token.is_some()
            || !self.pending_grm_prefix().is_empty()
        {
            return true;
        }
        let tok_bytes = self.token_env.tok_trie().token(token);
        if tok_bytes.is_empty() || tok_bytes[0] == TokTrie::SPECIAL_TOKEN_MARKER {
            return true;
        }
        // max_tokens uses row/token/grammar-stack state, so only the purely
        // lexer-local path is eligible for cross-parser-state memoization.
        let cacheable = cache.is_some() && !self.parser.grammar().lexer_spec().has_max_tokens;
        if cacheable
            && self
                .parser
                .grammar()
                .lexer_spec()
                .contains_direct_token(token)
        {
            return true;
        }
        let key = cacheable.then(|| (self.parser.mask_state_key().0, token));
        if cacheable {
            let cache = cache.as_deref_mut().expect("cacheable cache");
            if cache
                .negative
                .contains(key.as_ref().expect("cacheable key"))
            {
                cache.hits += 1;
                return false;
            }
            cache.misses += 1;
        }
        let may_expose = self.parser.token_may_expose_forced_bytes(token, tok_bytes);
        if cacheable && !may_expose {
            let cache = cache.as_deref_mut().expect("cacheable cache");
            let (initial_state, token) = key.expect("cacheable key");
            cache.insert_negative(
                initial_state,
                token,
                self.token_env.tok_trie().vocab_size(),
                || self.token_env.tok_trie().alloc_token_set(),
            );
        }
        may_expose
    }

    fn has_ff_bytes(&self) -> bool {
        !self.pending_grm_prefix().is_empty() || !self.parser.currently_forced_bytes().is_empty()
    }

    fn can_force_bytes(&self) -> bool {
        !self.parser.grammar().lexer_spec().no_forcing
    }

    pub fn force_bytes(&mut self) -> Vec<u8> {
        self.parser.force_bytes();
        let mut trg = Vec::new();
        self.compute_ff_bytes_inner(&mut trg);
        trg
    }

    fn compute_ff_bytes_to(&mut self, trg: &mut Vec<u8>) {
        // PERF: in some cases, this may be long
        if self.can_force_bytes() {
            self.parser.force_bytes();
        }
        self.compute_ff_bytes_inner(trg);
    }

    fn compute_ff_bytes_inner(&mut self, trg: &mut Vec<u8>) {
        // handle grm_prefix we might have injected
        if self.llm_bytes.len() < self.grm_prefix.len() {
            let inject = &self.grm_prefix[self.llm_bytes.len()..];
            trg.extend_from_slice(inject);
            infoln!(
                self,
                "injecting prefix: {:?}",
                String::from_utf8_lossy(inject)
            );
        }

        trg.extend_from_slice(self.parser.currently_forced_bytes());
    }

    pub fn forced_tokenization_input(&mut self) -> (TokenId, Vec<u8>, usize) {
        let last = self.llm_tokens.last().copied().unwrap_or(TokenId::MAX);
        let mut bytes = if last == TokenId::MAX {
            Vec::new()
        } else {
            self.tok_trie().decode_raw(&[last])
        };
        let existing = bytes.len();
        self.compute_ff_bytes_to(&mut bytes);
        (last, bytes, existing)
    }

    /// Converts forced bytes into tokens.
    /// Also returns any bytes that need to be prefix of the
    /// next sampled token (token healing).
    fn ff_tokens(&mut self) -> (Vec<TokenId>, Vec<u8>) {
        let mut forced_bytes = Vec::new();
        let mut existing_tokens = if self.llm_tokens.is_empty() {
            Vec::new()
        } else {
            let r = self.llm_tokens[self.llm_tokens.len() - 1..].to_vec();
            let trie = self.token_env.tok_trie();
            forced_bytes = trie.decode_raw(&r);
            r
        };
        let num_existing_bytes = forced_bytes.len();

        self.compute_ff_bytes_to(&mut forced_bytes);
        if self.parser.check_cancelled().is_err() {
            return (Vec::new(), Vec::new());
        }

        let mut token_prefix = Vec::new();

        let compiled_suffix = self.token_env.forced_suffix_tokens(
            self.llm_tokens.last().copied().unwrap_or(TokenId::MAX),
            &forced_bytes[num_existing_bytes..],
        );
        if !self.token_env.tokenize_is_canonical()
            && self.token_env.missing_forced_suffix_is_error()
            && forced_bytes.len() > num_existing_bytes
            && compiled_suffix.is_none()
        {
            let _ = self.stop(
                "missing compiled native tokenization for forced suffix",
                StopReason::NoExtensionBias,
            );
            return (Vec::new(), Vec::new());
        }
        let do_force = forced_bytes.len() > num_existing_bytes
            && (self.token_env.tokenize_is_canonical() || compiled_suffix.is_some());
        if do_force {
            let t0 = Instant::now();
            let (mut tokens, mut num_fixed) = if let Some((full, fixed, _, _)) = &compiled_suffix {
                (full.clone(), *fixed)
            } else {
                self.token_env.tokenize_bytes_marker(&forced_bytes)
            };
            if self.parser.check_cancelled().is_err() {
                return (Vec::new(), Vec::new());
            }
            if !tokens.starts_with(&existing_tokens) {
                // whoops, re-tokenize without the prefix
                let trie = self.token_env.tok_trie();
                infoln!(
                    self,
                    "re-tokenizing without prefix: {}; because we got {}",
                    trie.tokens_dbg(&existing_tokens),
                    trie.tokens_dbg(&tokens),
                );
                (tokens, num_fixed) = if let Some((_, _, suffix, fixed)) = &compiled_suffix {
                    (suffix.clone(), *fixed)
                } else {
                    self.token_env
                        .tokenize_bytes_marker(&forced_bytes[num_existing_bytes..])
                };
                infoln!(
                    self,
                    "re-tokenized: {} from: {:?}",
                    trie.tokens_dbg(&tokens),
                    &forced_bytes[num_existing_bytes..]
                );
                existing_tokens.clear();
            } else {
                num_fixed = std::cmp::max(existing_tokens.len(), num_fixed);
            }

            let (mut grm_tokens, chop_bytes) = self.tokenize_and_chop(tokens, num_fixed);
            assert!(grm_tokens.starts_with(&existing_tokens));
            grm_tokens.drain(..existing_tokens.len());

            let trie = self.token_env.tok_trie();
            infoln!(
                self,
                "forced: {} bytes:{:?} tokens:{:?}",
                trie.tokens_dbg(&grm_tokens),
                &forced_bytes[num_existing_bytes..],
                grm_tokens
            );
            token_prefix = forced_bytes[forced_bytes.len() - chop_bytes..].to_vec();

            self.parser.perf_counters().tokenize_ff.record(t0.elapsed());

            if !grm_tokens.is_empty() {
                infoln!(
                    self,
                    "fixed_tokens: {}; prefix len {}",
                    trie.tokens_dbg(&grm_tokens),
                    token_prefix.len()
                );
                return (grm_tokens, token_prefix);
            } else {
                infoln!(self, "no fixed tokens; prefix len {}", token_prefix.len());
            }
        } else if forced_bytes.len() > num_existing_bytes
            && !self.token_env.tokenize_is_canonical()
            && self.token_env.missing_forced_suffix_is_error()
        {
            let _ = self.stop(
                "missing compiled native tokenization for forced suffix",
                StopReason::NoExtensionBias,
            );
            return (Vec::new(), Vec::new());
        } else if forced_bytes.len() > num_existing_bytes {
            infoln!(self, "not-forcing {} bytes", forced_bytes.len());
            token_prefix = forced_bytes[num_existing_bytes..].to_vec();
        }

        (Vec::new(), token_prefix)
    }

    fn compute_bias(&mut self, token_prefix: &[u8]) -> SimpleVob {
        let pre_stats = self.parser.stats().clone();
        let set = self.parser.compute_bias(&*self.bias_computer, token_prefix);
        let p_stats = self.parser.stats().delta(&pre_stats);
        self.last_bias_time = Duration::from_micros(p_stats.compute_time_us);
        self.last_step_stats = p_stats.clone();
        self.max_step_stats = self.max_step_stats.max(&p_stats);
        set
    }

    fn log_final(&mut self, token_prefix: &[u8], allowed_tokens: &SimpleVob) {
        infoln!(
            self,
            "step-stats: {}us; {} lex fuel; {} items; {}",
            self.compute_mask_start_time.elapsed().as_micros(),
            self.last_step_stats.lexer_cost,
            self.last_step_stats.all_items,
            self.parser.lexer_stats(),
        );

        infoln!(
            self,
            "bias: (pref: {:?}; accpt: {}; temp: {:.3}) {}",
            String::from_utf8_lossy(token_prefix),
            self.is_accepting_cache.unwrap(),
            self.parser.temperature().unwrap_or(0.0),
            self.token_env.tok_trie().token_set_dbg(allowed_tokens)
        );
    }

    pub fn temperature(&self) -> Option<f32> {
        self.parser.temperature()
    }

    /// Extend the current state of the parser with given token.
    /// Returns number of tokens to backtrack if any.
    pub fn consume_token(&mut self, token: TokenId) -> Result<usize> {
        self.check_initialized("consume_token")?;

        if self.max_tokens_total == 0 {
            return Err(self.stop("max_tokens_total reached", StopReason::MaxTokensTotal));
        }
        self.max_tokens_total -= 1;

        if self.eos_tokens.contains(&token) {
            if self.parser.scan_eos() {
                // it got scanned correctly, so we remove it
                // this only happens for gen() terminated by EOS
                infoln!(self, "consume_token: scanned eos_token");
                // if self.inference_caps.backtrack {
                //     return Ok(1);
                // } else {
                //     warn!(self, "can't backtrack over eos_token");
                //     return Ok(0);
                // }
                // don't backtrack it for now, fails tests
                return Ok(0);
            } else {
                let accepting = self.is_accepting();
                infoln!(
                    self,
                    "consume_token: eos_token not eaten by parser; accept={}",
                    accepting
                );
                if accepting {
                    self.llm_tokens.push(token);
                    self.llm_token_byte_lens.push(0);
                    self.llm_parser_byte_lens.push(0);
                    return Ok(0);
                }
            }
        }

        let apply_res = self.apply_token(token);
        self.parser.log_row_infos("post-apply");
        match apply_res {
            Err(_) => Err(self.anyhow_error()),
            Ok(n) => Ok(n),
        }
    }

    /// Check whether the current parser state forces the sequence to stop.
    /// If so, puts the parser in stop state and returns true.
    /// Otherwise, returns false.
    /// This generally should be called after consume_token().
    pub fn check_stop(&mut self) -> Result<bool> {
        self.check_cancellation()?;
        let empty_token_prefix = !self.has_ff_bytes();
        let pending_eos = self
            .llm_tokens
            .last()
            .is_some_and(|t| self.eos_tokens.contains(t));
        let lexer_bytes = self.parser.has_pending_lexeme_bytes();
        let is_accepting = self.is_accepting();
        self.check_cancellation()?;
        let can_advance = self.parser.can_advance();
        let parser_done = is_accepting && (!can_advance || pending_eos);
        infoln!(
            self,
            "parser_done: {parser_done}; lexer_bytes: {lexer_bytes}; \
                can_advance: {can_advance} (eos:{pending_eos}); \
                accept: {is_accepting}; \
                empty_token_prefix: {empty_token_prefix}"
        );
        assert!(!is_accepting || empty_token_prefix);

        if parser_done {
            infoln!(
                self,
                "only eos token allowed, stopping; accepting: {}",
                is_accepting
            );
            let reason = if pending_eos {
                StopReason::EndOfSentence
            } else {
                StopReason::NoExtension
            };
            self.stop("", reason);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Check if there are any tokens to fast-forward, forced by the current
    /// parser state.
    pub fn compute_ff_tokens(&mut self) -> Vec<TokenId> {
        let r = self.ff_tokens();
        if self.can_force_bytes() {
            self.ff_tokens_cache = Some(r.clone());
        }
        r.0
    }

    /// Compute and then consume fast-forward tokens.
    pub fn consume_ff_tokens(&mut self) -> Result<Vec<TokenId>> {
        let ff_tokens = self.compute_ff_tokens();
        for &t in &ff_tokens {
            let num_backtrack = self.consume_token(t)?;
            if num_backtrack > 0 {
                return Err(self.stop(
                    &format!("backtrack required after ff_token: {t}"),
                    StopReason::InternalError,
                ));
            }
        }
        Ok(ff_tokens)
    }

    /// This function documents typical use of this interface.
    /// The `tokens` array simulates tokens being sampled.
    #[allow(dead_code)]
    fn typical_use(&mut self, prompt: Vec<TokenId>) -> Result<()> {
        // First, check if we need to token-heal the prompt,
        // and if there are some tokens forced by the beginning
        // of the grammar.
        let new_prompt = self.process_prompt(prompt);

        // pass new prompt to inference engine
        black_box(new_prompt);

        let mut tokens = vec![];

        loop {
            let temp = self.temperature();
            let mask = self.compute_mask()?;

            // model forward pass in parallel with compute_mask() goes here

            // simulate sampling a token with given mask
            black_box((temp, mask));
            let sampled_token = 42;

            let num_backtrack = self.consume_token(sampled_token)?;

            if num_backtrack == 0 {
                // normal situation - the token was accepted
                tokens.push(sampled_token);
            } else {
                // this will only happen if you enable backtrack
                assert!(self.inference_caps.backtrack);
                if num_backtrack == 1 {
                    // don't add the token to the list
                } else if num_backtrack > 1 {
                    // backtrack
                    tokens.truncate(tokens.len() - num_backtrack - 1);
                }
            }

            // This is optional; if you don't check, compute_mask() will
            // return an error when it cannot continue anymore.
            // If you check here, you can distinguish between normal stop
            // and an error.
            if self.check_stop()? {
                break;
            }

            // This is optional - call if you have the ability to append
            // several tokens at once.
            let forced = self.consume_ff_tokens()?;
            tokens.extend_from_slice(&forced);
        }

        Ok(())
    }

    pub fn invalidate_bias_cache(&mut self) {
        self.parser.invalidate_bias_cache();
    }
}

#[cfg(test)]
mod forced_byte_filter_cache_tests {
    use super::*;

    fn token_set(vocab_size: usize, tokens: &[TokenId]) -> SimpleVob {
        let mut mask = SimpleVob::alloc_with_capacity(vocab_size, vocab_size + 1);
        for &token in tokens {
            mask.allow_token(token);
        }
        mask
    }

    fn insert(cache: &mut ForcedByteFilterCache, state: u32, token: TokenId, vocab_size: usize) {
        cache.insert_negative(state, token, vocab_size, || {
            SimpleVob::alloc_with_capacity(vocab_size, vocab_size + 1)
        });
    }

    fn entries(mask: &SimpleVob) -> Vec<usize> {
        let mut result = Vec::new();
        mask.iter_set_entries(|token| result.push(token));
        result
    }

    #[test]
    fn dense_negative_projection_preserves_unknown_and_positive_tokens() {
        let vocab_size = 256;
        let mask = token_set(vocab_size, &[1, 2, 3, 4, 5, 255]);
        let mut cache = ForcedByteFilterCache::default();
        assert!(cache.filter_mask(7, &mask).is_none());

        insert(&mut cache, 7, 2, vocab_size);
        insert(&mut cache, 7, 4, vocab_size);
        insert(&mut cache, 7, 255, vocab_size);
        insert(&mut cache, 8, 1, vocab_size);
        insert(&mut cache, 7, 2, vocab_size);
        assert_eq!(cache.entries(), 4);
        assert_eq!(cache.dense_states(), 2);

        let filtered = cache.filter_mask(7, &mask).expect("dense state");
        assert_eq!(entries(&filtered), vec![1, 3, 5]);
        let other = cache.filter_mask(8, &mask).expect("other dense state");
        assert_eq!(entries(&other), vec![2, 3, 4, 5, 255]);

        insert(&mut cache, 7, 1, vocab_size);
        insert(&mut cache, 7, 3, vocab_size);
        insert(&mut cache, 7, 5, vocab_size);
        let empty = cache.filter_mask(7, &mask).expect("all excluded");
        assert_eq!(empty.num_set(), 0);
    }

    #[test]
    fn dense_projection_respects_word_and_vocab_boundaries() {
        for vocab_size in [31, 32, 33] {
            let last = vocab_size as TokenId - 1;
            let mask = token_set(vocab_size, &[0, 1, last]);
            let mut cache = ForcedByteFilterCache::default();
            insert(&mut cache, 0, 1, vocab_size);
            insert(&mut cache, 0, last, vocab_size);
            let filtered = cache.filter_mask(0, &mask).expect("boundary mask");
            assert_eq!(filtered.len(), vocab_size);
            assert_eq!(entries(&filtered), vec![0]);
        }
    }

    #[test]
    fn dense_budget_refusal_keeps_sparse_cache_and_legacy_overflow() {
        let vocab_size = 64;
        let mask = token_set(vocab_size, &[1, 2]);
        let mut cache = ForcedByteFilterCache::default();
        insert(&mut cache, 1, 1, vocab_size);
        cache.dense_bytes = FORCED_BYTE_FILTER_DENSE_BYTE_LIMIT;
        insert(&mut cache, 2, 2, vocab_size);
        assert_eq!(cache.dense_fallback_states(), 1);
        assert_eq!(cache.overflow, 0);
        assert!(cache.negative.contains(&(2, 2)));
        assert!(cache.filter_mask(2, &mask).is_none());

        cache.negative = (0..FORCED_BYTE_FILTER_CACHE_LIMIT - 1)
            .map(|token| (0, token as TokenId))
            .collect();
        cache.dense_bytes = 0;
        insert(&mut cache, 3, 0, FORCED_BYTE_FILTER_CACHE_LIMIT + 1);
        insert(&mut cache, 3, 1, FORCED_BYTE_FILTER_CACHE_LIMIT + 1);
        assert_eq!(cache.entries(), FORCED_BYTE_FILTER_CACHE_LIMIT);
        assert_eq!(cache.overflow, 1);
        let boundary_mask = token_set(FORCED_BYTE_FILTER_CACHE_LIMIT + 1, &[0, 1]);
        let filtered = cache
            .filter_mask(3, &boundary_mask)
            .expect("last dense state");
        assert_eq!(entries(&filtered), vec![1]);
    }
}
