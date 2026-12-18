use anyhow::{ensure, Context, Result};
use derivre::{raw::ExprSet, ExprRef, HashMap, JsonQuoteOptions, RegexAst, RegexBuilder};
use std::{fmt::Debug, hash::Hash, ops::RangeInclusive};
use toktrie::{bytes::limit_bytes, SimpleVob, TokTrie, TokenId};

use crate::{
    api::{ParserLimits, SkipRepetition, SkipSpec},
    id32_type,
};

use super::{
    int_ranges::IntRanges,
    lexer::MatchingLexemesIdx,
    regexvec::{LexemeSet, MatchingLexemes, RegexVec, RxLexeme},
};

#[derive(Clone)]
pub struct LexerSpec {
    pub lexemes: Vec<LexemeSpec>,
    /// Interval configurations, indexed by lexeme ID.
    int_ranges: Option<Box<HashMap<LexemeIdx, IntRanges>>>,
    pub regex_builder: RegexBuilder,
    pub no_forcing: bool,
    pub model_tokenization: bool,
    pub allow_initial_skip: bool,
    pub num_extra_lexemes: usize,
    pub skip_by_class: Vec<LexemeIdx>,
    class_by_skip: HashMap<(ExprRef, SkipRepetition), LexemeClass>,
    pub current_class: LexemeClass,
    // regex for \xFF \[ [0-9]+ \]
    pub special_token_rx: Option<ExprRef>,
    pub has_stop: bool,
    pub has_max_tokens: bool,
    pub has_temperature: bool,
    pub grammar_warnings: Vec<(String, usize)>,
    byte_conjugated: bool,
    /// Sorted, disjoint inclusive ranges over every declared direct-token event.
    /// Internal runtime metadata only; prepared wire keeps the original lexemes.
    direct_token_ranges: Vec<(TokenId, TokenId)>,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
pub struct LexemeClass(u8);

impl LexemeClass {
    pub const ROOT: LexemeClass = LexemeClass(0);

    pub fn as_usize(&self) -> usize {
        self.0 as usize
    }
    pub fn new(class: usize) -> Self {
        LexemeClass(class.try_into().expect("class too large"))
    }
}

#[derive(Clone)]
pub struct LexemeSpec {
    pub(crate) idx: LexemeIdx,
    pub(crate) single_set: MatchingLexemes,
    pub(crate) name: String,
    pub(crate) rx: RegexAst,
    class: LexemeClass,
    pub(crate) compiled_rx: ExprRef,
    ends_at_eos: bool,
    lazy: bool,
    contextual: bool,
    max_tokens: usize,
    pub(crate) is_extra: bool,
    pub(crate) is_suffix: bool,
    pub(crate) is_skip: bool,
    pub(crate) skip_repetition: SkipRepetition,
    json_options: Option<JsonQuoteOptions>,
    pub(crate) token_ranges: Vec<RangeInclusive<TokenId>>,
}

// LexemeIdx is an index into the lexeme table.
// It corresponds to a category like IDENTIFIER or STRING,
// or to a very specific lexeme like WHILE or MULTIPLY.
id32_type!(LexemeIdx);

pub fn token_ranges_to_string(token_ranges: &Vec<RangeInclusive<TokenId>>) -> String {
    use std::fmt::Write;
    let mut s = "<[".to_string();
    for range in token_ranges {
        if s.len() > 2 {
            s.push(',');
        }
        if range.start() == range.end() {
            write!(s, "{:?}", range.start()).unwrap();
        } else {
            write!(s, "{:?}-{:?}", range.start(), range.end()).unwrap();
        }
    }
    s.push_str("]>");
    s
}

impl LexemeSpec {
    pub fn class(&self) -> LexemeClass {
        self.class
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn to_string(&self, max_len: usize, exprset: Option<&ExprSet>) -> String {
        use std::fmt::Write;
        let mut f = String::new();
        write!(f, "[{}] {} ", self.idx.0, self.name).unwrap();
        self.rx.write_to_str(&mut f, max_len, exprset);
        if self.lazy {
            f.push_str(" lazy");
        }
        if self.is_suffix {
            f.push_str(" suffix");
        }
        if self.contextual {
            f.push_str(" contextual");
        }
        if self.is_extra {
            f.push_str(" extra");
        }
        if !self.token_ranges.is_empty() {
            write!(f, " tokens={}", token_ranges_to_string(&self.token_ranges)).unwrap();
        }
        // write!(f, " compiled={:?}", self.compiled_rx).unwrap();
        f
    }

    pub fn contains_token(&self, token: TokenId) -> bool {
        self.token_ranges.iter().any(|range| range.contains(&token))
    }
}

impl Debug for LexemeSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.to_string(512, None);
        f.write_str(&s)
    }
}

impl LexerSpec {
    fn direct_range_union(lexemes: &[LexemeSpec]) -> Vec<(TokenId, TokenId)> {
        let mut ranges: Vec<(TokenId, TokenId)> = lexemes
            .iter()
            .flat_map(|lexeme| lexeme.token_ranges.iter())
            .map(|range| (*range.start(), *range.end()))
            .collect();
        ranges.sort_unstable();
        let mut merged: Vec<(TokenId, TokenId)> = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            if let Some((_, last_end)) = merged.last_mut() {
                if start <= last_end.saturating_add(1) {
                    *last_end = (*last_end).max(end);
                    continue;
                }
            }
            merged.push((start, end));
        }
        merged
    }

    /// Rebuild after the native special-literal lowering adds direct ranges.
    pub(crate) fn rebuild_direct_token_ranges(&mut self) {
        self.direct_token_ranges = Self::direct_range_union(&self.lexemes);
    }

    pub fn new() -> Result<Self> {
        Ok(LexerSpec {
            lexemes: Vec::new(),
            int_ranges: None,
            special_token_rx: None,
            regex_builder: RegexBuilder::new(),
            no_forcing: false,
            model_tokenization: false,
            allow_initial_skip: false,
            num_extra_lexemes: 0,
            skip_by_class: Vec::new(),
            current_class: LexemeClass(0),
            class_by_skip: HashMap::default(),
            has_stop: false,
            has_max_tokens: false,
            has_temperature: false,
            grammar_warnings: Vec::new(),
            byte_conjugated: false,
            direct_token_ranges: Vec::new(),
        })
    }

    pub fn is_byte_conjugated(&self) -> bool {
        self.byte_conjugated
    }

    /// Rebuild rx and compiled_rx in one fresh arena. Grammar-side lexeme IDs
    /// and all semantic flags remain unchanged.
    pub(crate) fn conjugated_byte_subset(
        &self,
        permutation: &crate::scheme3::BytePermutation,
    ) -> Result<Self> {
        ensure!(!self.byte_conjugated, "lexer is already byte-conjugated");
        ensure!(
            self.num_extra_lexemes == 0,
            "extra lexemes must be added before conjugation"
        );

        let mut result = LexerSpec::new()?;
        result.regex_builder.utf8(false).unicode(false);
        result.no_forcing = self.no_forcing;
        result.model_tokenization = self.model_tokenization;
        result.allow_initial_skip = self.allow_initial_skip;
        result.current_class = self.current_class;
        result.grammar_warnings = self.grammar_warnings.clone();

        for lexeme in &self.lexemes {
            ensure!(
                lexeme.token_ranges.is_empty(),
                "token_ranges require direct-ID events"
            );
            ensure!(
                lexeme.json_options.is_none(),
                "JSON quoting must be lowered first"
            );
            let rx = crate::scheme3::conjugate_regex_ast(&lexeme.rx, permutation).with_context(
                || format!("conjugating lexeme {} ({})", lexeme.idx.0, lexeme.name),
            )?;
            let spec = LexemeSpec {
                idx: lexeme.idx,
                single_set: lexeme.single_set.clone(),
                name: lexeme.name.clone(),
                rx,
                class: lexeme.class,
                compiled_rx: ExprRef::INVALID,
                ends_at_eos: lexeme.ends_at_eos,
                lazy: lexeme.lazy,
                contextual: lexeme.contextual,
                max_tokens: lexeme.max_tokens,
                is_extra: lexeme.is_extra,
                is_suffix: lexeme.is_suffix,
                is_skip: lexeme.is_skip,
                skip_repetition: lexeme.skip_repetition,
                json_options: None,
                token_ranges: vec![],
            };
            let int_ranges = self
                .int_ranges
                .as_ref()
                .and_then(|ranges| ranges.get(&lexeme.idx))
                .cloned()
                .map(|mut config| {
                    config.conjugate_bytes(permutation);
                    config
                });
            let idx = result.add_lexeme_spec_inner(spec, int_ranges)?;
            ensure!(idx == lexeme.idx, "conjugation changed lexeme numbering");
        }

        result.skip_by_class = self.skip_by_class.clone();
        result.has_stop = self.has_stop;
        result.has_max_tokens = self.has_max_tokens;
        result.has_temperature = self.has_temperature;
        result.byte_conjugated = true;
        Ok(result)
    }

    /// Conjugate the fully lowered expression DAG after native JSON/Lark
    /// compilation. Grammar nodes only contain lexeme IDs, so all expression
    /// roots live here and are transformed atomically in one arena.
    pub(crate) fn conjugated_compiled_bytes(
        &self,
        permutation: &crate::scheme3::BytePermutation,
    ) -> Result<Self> {
        ensure!(!self.byte_conjugated, "lexer is already byte-conjugated");
        // Extra slicer lexemes are already native compiled roots. Conjugate
        // them atomically with the grammar and preserve their trailing IDs.
        let mut native_builder = self.regex_builder.clone();
        let no_match = native_builder.mk(&RegexAst::NoMatch)?;
        let mut roots = Vec::with_capacity(self.lexemes.len() + self.class_by_skip.len());
        roots.extend(self.lexemes.iter().map(|lexeme| {
            if lexeme.token_ranges.is_empty() || !matches!(lexeme.rx, RegexAst::NoMatch) {
                lexeme.compiled_rx
            } else {
                // Token IDs are out-of-band events in Scheme-3. Their lexeme
                // metadata stays active, but no ordinary mixed byte sequence
                // is allowed to match a legacy control regex.
                no_match
            }
        }));
        roots.extend(self.class_by_skip.keys().map(|(skip, _)| *skip));
        let (regex_builder, mapped) =
            native_builder.conjugate_bytes(&roots, permutation.forward())?;
        let mapped_by_root: HashMap<_, _> = roots.into_iter().zip(mapped).collect();

        let mut result = self.clone();
        result.regex_builder = regex_builder;
        for lexeme in &mut result.lexemes {
            let native_root =
                if lexeme.token_ranges.is_empty() || !matches!(lexeme.rx, RegexAst::NoMatch) {
                    lexeme.compiled_rx
                } else {
                    no_match
                };
            let mapped = mapped_by_root[&native_root];
            lexeme.rx = RegexAst::ExprRef(mapped);
            lexeme.compiled_rx = mapped;
            // JSON quoting was already applied in the original byte domain.
            lexeme.json_options = None;
        }
        result.class_by_skip = self
            .class_by_skip
            .iter()
            .map(|(&(skip, repetition), &class)| ((mapped_by_root[&skip], repetition), class))
            .collect();
        result.special_token_rx = None;
        result.no_forcing |= self
            .lexemes
            .iter()
            .any(|lexeme| !lexeme.token_ranges.is_empty());
        if let Some(ranges) = &mut result.int_ranges {
            for config in ranges.values_mut() {
                config.conjugate_bytes(permutation);
            }
        }
        result.byte_conjugated = true;
        Ok(result)
    }

    /// Remove the legacy byte control channel for every out-of-band trie,
    /// including a native (non-conjugated) grammar used as a differential oracle.
    pub(crate) fn with_out_of_band_token_events(&self) -> Result<Self> {
        ensure!(
            !self.byte_conjugated,
            "apply OOB lowering before conjugation"
        );
        let mut result = self.clone();
        if self.has_token_ranges() {
            let no_match = result.regex_builder.mk(&RegexAst::NoMatch)?;
            for lexeme in &mut result.lexemes {
                if !lexeme.token_ranges.is_empty() {
                    lexeme.rx = RegexAst::ExprRef(no_match);
                    lexeme.compiled_rx = no_match;
                    lexeme.json_options = None;
                }
            }
            result.no_forcing = true;
        }
        result.special_token_rx = None;
        Ok(result)
    }

    pub fn render_warnings(&self) -> Vec<String> {
        let mut total_len = 0;
        let mut r = vec![];
        for (msg, count) in &self.grammar_warnings {
            let mut s = msg.clone();
            if count > &1 {
                s.push_str(&format!(" ({count} times)"));
            }
            total_len += s.len();
            r.push(s);
            if total_len > 16 * 1024 {
                r.push("...".to_string());
                break;
            }
        }
        r
    }

    pub fn can_rollback(&self) -> bool {
        !self.has_stop && !self.has_max_tokens
    }

    pub fn check_rollback(&self) -> Result<()> {
        ensure!(
            self.can_rollback(),
            "rollback not supported with max_tokens=... or stop=... lexemes; suffix=... is OK"
        );
        Ok(())
    }

    /// Check if the lexeme always matches bytes.
    pub fn has_forced_bytes(&self, lex_spec: &LexemeSpec, bytes: &[u8]) -> bool {
        self.regex_builder
            .exprset()
            .has_simply_forced_bytes(lex_spec.compiled_rx, bytes)
    }

    pub fn setup_lexeme_class(&mut self, skip: RegexAst) -> Result<LexemeClass> {
        self.setup_lexeme_class_with_skip(SkipSpec::unbounded(skip))
    }

    pub fn setup_lexeme_class_with_skip(&mut self, skip: SkipSpec) -> Result<LexemeClass> {
        ensure!(
            !self.byte_conjugated,
            "cannot add a native skip class to a conjugated lexer"
        );
        let SkipSpec {
            regex: skip,
            repetition: skip_repetition,
        } = skip;
        let skip_node = self.regex_builder.mk(&skip)?; // validate first

        if !self.has_max_tokens && !self.has_temperature {
            if let Some(&cls) = self.class_by_skip.get(&(skip_node, skip_repetition)) {
                // re-use existing
                self.current_class = cls;
                return Ok(cls);
            }
        }

        self.current_class = LexemeClass::new(self.skip_by_class.len());
        self.class_by_skip
            .insert((skip_node, skip_repetition), self.current_class);
        self.skip_by_class.push(LexemeIdx(0)); // avoid assert in empty_spec()
        let idx = self
            .add_lexeme_spec(LexemeSpec {
                name: format!("SKIP{}", self.current_class.as_usize()),
                rx: skip,
                is_skip: true,
                skip_repetition,
                ..self.empty_spec()
            })
            .expect("already validated");
        self.skip_by_class.pop();
        self.skip_by_class.push(idx);
        Ok(self.current_class)
    }

    pub fn alloc_lexeme_set(&self) -> LexemeSet {
        LexemeSet::new(self.lexemes.len())
    }

    pub fn alloc_grammar_set(&self) -> SimpleVob {
        SimpleVob::alloc(self.skip_by_class.len())
    }

    pub fn lexeme_set(&self, cond: impl Fn(&LexemeSpec) -> bool) -> LexemeSet {
        let mut v = self.alloc_lexeme_set();
        for (idx, lex) in self.lexemes.iter().enumerate() {
            if cond(lex) {
                v.add(LexemeIdx::new(idx));
            }
        }
        v
    }

    pub fn all_lexemes(&self) -> LexemeSet {
        self.lexeme_set(|_| true)
    }

    pub fn lazy_lexemes(&self) -> LexemeSet {
        self.lexeme_set(|lex| lex.lazy)
    }

    pub fn eos_ending_lexemes(&self) -> LexemeSet {
        self.lexeme_set(|lex| lex.ends_at_eos)
    }

    pub fn has_token_ranges(&self) -> bool {
        !self.direct_token_ranges.is_empty()
    }

    /// Conservative membership in the union of every declared direct range.
    /// The merged ranges have monotonic ends, so partition_point is sufficient.
    pub fn contains_direct_token(&self, token: TokenId) -> bool {
        let index = self
            .direct_token_ranges
            .partition_point(|&(_, end)| end < token);
        self.direct_token_ranges
            .get(index)
            .is_some_and(|&(start, end)| start <= token && token <= end)
    }

    pub fn token_range_lexemes(&self, possible: &LexemeSet) -> Vec<&LexemeSpec> {
        let mut res = Vec::new();
        for idx in possible.iter() {
            let spec = &self.lexemes[idx.as_usize()];
            if !spec.token_ranges.is_empty() {
                res.push(spec);
            }
        }
        res
    }

    pub(crate) fn literal_bytes(&self, idx: LexemeIdx) -> Option<Vec<u8>> {
        fn compiled(exprs: &derivre::raw::ExprSet, rx: ExprRef) -> Option<Vec<u8>> {
            match exprs.get(rx) {
                derivre::Expr::EmptyString => Some(Vec::new()),
                derivre::Expr::Byte(b) => Some(vec![b]),
                derivre::Expr::ByteConcat(_, bytes, tail) => {
                    let mut out = bytes.to_vec();
                    if tail != ExprRef::EMPTY_STRING {
                        out.extend(compiled(exprs, tail)?);
                    }
                    Some(out)
                }
                derivre::Expr::Concat(_, [a, b]) => {
                    let mut out = compiled(exprs, a)?;
                    out.extend(compiled(exprs, b)?);
                    Some(out)
                }
                _ => None,
            }
        }
        let lexeme = &self.lexemes[idx.as_usize()];
        compiled(self.regex_builder.exprset(), lexeme.compiled_rx)
    }

    pub fn is_nullable(&self, idx: LexemeIdx) -> bool {
        if let Some(config) = self.int_ranges.as_ref().and_then(|ranges| ranges.get(&idx)) {
            return config.min_ranges == 0;
        }
        self.regex_builder
            .is_nullable(self.lexemes[idx.as_usize()].compiled_rx)
    }

    pub fn to_regex_vec(&self, limits: &mut ParserLimits) -> Result<RegexVec> {
        // TODO
        // Find all non-contextual lexemes that are literals (we call them 'keywords')
        // This assumes that this is the only possible conflict in the lexer that we want to catch.
        // For every non literals lexeme, find all keywords that match it.
        // Replace the regex R for the lexeme with (R & ~(K1|K2|...)) where K1...
        // are the conflicting keywords.
        let rx_list: Vec<_> = self
            .lexemes
            .iter()
            .map(|lex| RxLexeme {
                rx: lex.compiled_rx,
                priority: 0,
                lazy: lex.lazy,
            })
            .collect();
        RegexVec::new_with_exprset(
            self.regex_builder.exprset().clone(),
            rx_list,
            self.special_token_rx,
            self.int_ranges.as_deref(),
            limits,
        )
    }

    /// Registers a regex lexeme.
    fn add_lexeme_spec(&mut self, spec: LexemeSpec) -> Result<LexemeIdx> {
        self.add_lexeme_spec_inner(spec, None)
    }

    /// Deduplicates lexemes by both their regex and optional interval configuration.
    fn add_lexeme_spec_inner(
        &mut self,
        mut spec: LexemeSpec,
        int_ranges: Option<IntRanges>,
    ) -> Result<LexemeIdx> {
        ensure!(
            !self.byte_conjugated,
            "cannot append native lexemes to a conjugated lexer"
        );
        let compiled = if !spec.token_ranges.is_empty() {
            if let Some(rx) = self.special_token_rx {
                rx
            } else {
                let rx_ast = RegexAst::Concat(vec![
                    RegexAst::Byte(TokTrie::SPECIAL_TOKEN_MARKER),
                    RegexAst::Regex(r"\[[0-9]+\]".to_string()),
                ]);
                let compiled = self.regex_builder.mk(&rx_ast)?;
                self.special_token_rx = Some(compiled);
                compiled
            }
        } else {
            self.regex_builder.mk(&spec.rx)?
        };

        if !self.has_stop && !spec.is_suffix {
            self.has_stop = match &spec.rx {
                RegexAst::Concat(parts) => parts
                    .iter()
                    .any(|part| matches!(part, RegexAst::LookAhead(_))),
                _ => false,
            };
            if spec.ends_at_eos {
                self.has_stop = true;
            }
        }

        if spec.max_tokens < usize::MAX {
            self.has_max_tokens = true;
        }

        let compiled = if let Some(ref opts) = spec.json_options {
            self.regex_builder.json_quote(compiled, opts)?
        } else {
            compiled
        };

        if let Some(idx) = self.lexemes.iter().position(|lex| {
            lex.compiled_rx == compiled
                && lex.class == spec.class
                && lex.max_tokens == spec.max_tokens
                && lex.token_ranges == spec.token_ranges
                && lex.is_extra == spec.is_extra
                && lex.is_skip == spec.is_skip
                && lex.skip_repetition == spec.skip_repetition
                && self
                    .int_ranges
                    .as_ref()
                    .and_then(|ranges| ranges.get(&lex.idx))
                    == int_ranges.as_ref()
        }) {
            return Ok(LexemeIdx::new(idx));
        }
        let idx = LexemeIdx::new(self.lexemes.len());
        spec.idx = idx;
        spec.single_set = MatchingLexemes::One(idx);
        spec.compiled_rx = compiled;
        if spec.name.is_empty() {
            spec.name = format!("[{}]", idx.as_usize());
        }
        if let Some(config) = int_ranges {
            self.int_ranges
                .get_or_insert_with(Default::default)
                .insert(idx, config);
        }
        let has_direct_ranges = !spec.token_ranges.is_empty();
        self.lexemes.push(spec);
        if has_direct_ranges {
            self.rebuild_direct_token_ranges();
        }
        Ok(idx)
    }

    fn empty_spec(&self) -> LexemeSpec {
        assert!(
            !self.skip_by_class.is_empty(),
            "new_lexeme_class() not called"
        );
        LexemeSpec {
            idx: LexemeIdx(0),
            single_set: MatchingLexemes::One(LexemeIdx(0)),
            name: "".to_string(),
            rx: RegexAst::NoMatch,
            compiled_rx: ExprRef::INVALID,
            lazy: false,
            contextual: false,
            ends_at_eos: false,
            is_skip: false,
            skip_repetition: SkipRepetition::Unbounded,
            is_suffix: false,
            is_extra: false,
            json_options: None,
            class: self.current_class,
            max_tokens: usize::MAX,
            token_ranges: vec![],
        }
    }

    /// Registers a dynamic interval lexeme. Its placeholder regex is never
    /// scanned; the regex vector selects the specialized matcher by lexeme ID.
    #[cfg(feature = "lark")]
    pub(crate) fn add_int_ranges(&mut self, config: IntRanges) -> Result<LexemeIdx> {
        self.add_lexeme_spec_inner(
            LexemeSpec {
                name: "%int_ranges".to_string(),
                ..self.empty_spec()
            },
            Some(config),
        )
    }

    pub fn add_rx_and_stop(
        &mut self,
        name: String,
        body_rx: RegexAst,
        stop_rx: RegexAst,
        lazy: bool,
        max_tokens: usize,
        is_suffix: bool,
    ) -> Result<LexemeIdx> {
        let rx = if !matches!(stop_rx, RegexAst::EmptyString) {
            RegexAst::Concat(vec![body_rx, RegexAst::LookAhead(Box::new(stop_rx))])
        } else {
            body_rx
        };
        self.add_lexeme_spec(LexemeSpec {
            name,
            rx,
            lazy,
            ends_at_eos: !lazy,
            max_tokens,
            is_suffix,
            ..self.empty_spec()
        })
    }

    pub fn add_simple_literal(
        &mut self,
        name: String,
        literal: &str,
        contextual: bool,
    ) -> Result<LexemeIdx> {
        self.add_lexeme_spec(LexemeSpec {
            name,
            rx: RegexAst::Literal(literal.to_string()),
            contextual,
            ..self.empty_spec()
        })
    }

    pub fn add_special_token(
        &mut self,
        name: String,
        token_ranges: Vec<RangeInclusive<TokenId>>,
    ) -> Result<LexemeIdx> {
        self.add_lexeme_spec(LexemeSpec {
            name,
            token_ranges,
            ..self.empty_spec()
        })
    }

    pub fn add_greedy_lexeme(
        &mut self,
        name: String,
        rx: RegexAst,
        contextual: bool,
        json_options: Option<JsonQuoteOptions>,
        max_tokens: usize,
    ) -> Result<LexemeIdx> {
        self.add_lexeme_spec(LexemeSpec {
            name,
            rx,
            contextual,
            json_options,
            max_tokens,
            ..self.empty_spec()
        })
    }

    pub fn add_extra_lexemes(&mut self, extra_lexemes: &[String]) {
        if self.num_extra_lexemes != 0 {
            assert!(
                self.byte_conjugated
                    && (extra_lexemes.is_empty() || extra_lexemes.len() == self.num_extra_lexemes),
                "prepared slicer lexemes must be supplied by the matching native slicer"
            );
            return;
        }
        assert!(
            !self.byte_conjugated || extra_lexemes.is_empty(),
            "native slicer lexemes cannot be appended after conjugation"
        );
        self.num_extra_lexemes = extra_lexemes.len();
        let lex0 = self.lexemes.len();
        for (idx, added) in extra_lexemes.iter().enumerate() {
            self.add_lexeme_spec(LexemeSpec {
                name: format!("$extra_{idx}"),
                rx: RegexAst::Regex(added.clone()),
                is_extra: true,
                ..self.empty_spec()
            })
            .expect("adding lexeme");
        }
        assert!(
            self.lexemes.len() - lex0 == self.num_extra_lexemes,
            "repeating slices?"
        );
    }

    pub fn extra_lexeme(&self, idx: usize) -> LexemeIdx {
        assert!(idx < self.num_extra_lexemes);
        self.lexemes[self.lexemes.len() - self.num_extra_lexemes + idx].idx
    }

    pub fn dbg_lexeme_set(&self, vob: &LexemeSet) -> String {
        format!(
            "Lexemes( {} )",
            vob.iter()
                .map(|idx| format!("[{}]", idx.as_usize()))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }

    pub fn lexeme_spec(&self, idx: LexemeIdx) -> &LexemeSpec {
        &self.lexemes[idx.as_usize()]
    }

    pub fn cost(&self) -> u64 {
        self.regex_builder.exprset().cost()
    }

    pub fn skip_id(&self, class: LexemeClass) -> LexemeIdx {
        self.skip_by_class[class.as_usize()]
    }

    pub fn lexeme_def_to_string(&self, idx: LexemeIdx) -> String {
        use std::fmt::Write;
        let mut text =
            self.lexemes[idx.as_usize()].to_string(512, Some(self.regex_builder.exprset()));
        if let Some(config) = self.int_ranges.as_ref().and_then(|ranges| ranges.get(&idx)) {
            write!(text, " %int_ranges {config:?}").unwrap();
        }
        text
    }

    pub fn dbg_lexeme_set_ext(&self, vob: &SimpleVob) -> String {
        format!(
            "LexemesExt(\n    {}\n)",
            vob.iter()
                .map(|idx| self.lexeme_def_to_string(LexemeIdx::new(idx as usize)))
                .collect::<Vec<_>>()
                .join("\n    ")
        )
    }
}

impl LexerSpec {
    pub(crate) fn to_prepared_wire(
        &self,
        limits: &ParserLimits,
    ) -> Result<crate::scheme3::wire::PreparedLexerSpecWire> {
        use crate::scheme3::wire::{
            GrammarWarningWire, IntRangesEntryWire, LexemeSpecWire, PreparedLexerSpecWire,
            TokenRangeWire,
        };

        ensure!(
            self.byte_conjugated,
            "only a byte-conjugated lexer can be exported"
        );
        ensure!(
            self.special_token_rx.is_none(),
            "prepared lexer contains special_token_rx"
        );
        for (position, lexeme) in self.lexemes.iter().enumerate() {
            ensure!(
                lexeme.idx.as_usize() == position,
                "lexeme indices are not continuous"
            );
            ensure!(
                matches!(&lexeme.single_set, MatchingLexemes::One(idx) if *idx == lexeme.idx),
                "lexeme {position} has an invalid single_set cache"
            );
            ensure!(
                matches!(&lexeme.rx, RegexAst::ExprRef(rx) if *rx == lexeme.compiled_rx),
                "lexeme {position} is not lowered to its compiled ExprRef"
            );
            ensure!(
                lexeme.json_options.is_none(),
                "prepared lexeme {position} has JSON options"
            );
        }

        let lexemes = self
            .lexemes
            .iter()
            .map(|lexeme| LexemeSpecWire {
                idx: lexeme.idx.0,
                name: lexeme.name.clone(),
                class: lexeme.class.0,
                compiled_rx: lexeme.compiled_rx.as_u32(),
                ends_at_eos: lexeme.ends_at_eos,
                lazy: lexeme.lazy,
                contextual: lexeme.contextual,
                max_tokens: lexeme.max_tokens,
                is_extra: lexeme.is_extra,
                is_suffix: lexeme.is_suffix,
                is_skip: lexeme.is_skip,
                skip_repetition: lexeme.skip_repetition,
                token_ranges: lexeme
                    .token_ranges
                    .iter()
                    .map(|range| TokenRangeWire {
                        start: *range.start(),
                        end: *range.end(),
                    })
                    .collect(),
            })
            .collect();
        let mut int_ranges: Vec<_> = self
            .int_ranges
            .as_ref()
            .into_iter()
            .flat_map(|ranges| ranges.iter())
            .map(|(&lexeme, config)| IntRangesEntryWire {
                lexeme: lexeme.0,
                config: config.to_wire(),
            })
            .collect();
        // Hash iteration order must never affect artifact digests.
        int_ranges.sort_by_key(|entry| entry.lexeme);
        let wire = PreparedLexerSpecWire {
            regex_builder: self.regex_builder.export_wire(),
            lexemes,
            num_extra_lexemes: self.num_extra_lexemes as u32,
            int_ranges,
            no_forcing: self.no_forcing,
            model_tokenization: self.model_tokenization,
            allow_initial_skip: self.allow_initial_skip,
            skip_by_class: self.skip_by_class.iter().map(|idx| idx.0).collect(),
            current_class: self.current_class.0,
            has_stop: self.has_stop,
            has_max_tokens: self.has_max_tokens,
            has_temperature: self.has_temperature,
            grammar_warnings: self
                .grammar_warnings
                .iter()
                .map(|(message, count)| GrammarWarningWire {
                    message: message.clone(),
                    count: *count,
                })
                .collect(),
            byte_conjugated: self.byte_conjugated,
        };
        Self::validate_prepared_wire(&wire, &self.regex_builder, limits)?;
        Ok(wire)
    }

    pub(crate) fn from_prepared_wire(
        wire: crate::scheme3::wire::PreparedLexerSpecWire,
        limits: &ParserLimits,
    ) -> Result<Self> {
        let regex_builder = RegexBuilder::from_wire(&wire.regex_builder)?;
        Self::validate_prepared_wire(&wire, &regex_builder, limits)?;
        let crate::scheme3::wire::PreparedLexerSpecWire {
            lexemes,
            num_extra_lexemes,
            int_ranges,
            no_forcing,
            model_tokenization,
            allow_initial_skip,
            skip_by_class,
            current_class,
            has_stop,
            has_max_tokens,
            has_temperature,
            grammar_warnings,
            ..
        } = wire;
        let lexemes: Vec<LexemeSpec> = lexemes
            .into_iter()
            .map(|lexeme| {
                let idx = LexemeIdx(lexeme.idx);
                let compiled_rx = ExprRef::new(lexeme.compiled_rx);
                LexemeSpec {
                    idx,
                    single_set: MatchingLexemes::One(idx),
                    name: lexeme.name,
                    rx: RegexAst::ExprRef(compiled_rx),
                    class: LexemeClass(lexeme.class),
                    compiled_rx,
                    ends_at_eos: lexeme.ends_at_eos,
                    lazy: lexeme.lazy,
                    contextual: lexeme.contextual,
                    max_tokens: lexeme.max_tokens,
                    is_extra: lexeme.is_extra,
                    is_suffix: lexeme.is_suffix,
                    is_skip: lexeme.is_skip,
                    skip_repetition: lexeme.skip_repetition,
                    json_options: None,
                    token_ranges: lexeme
                        .token_ranges
                        .into_iter()
                        .map(|range| range.start..=range.end)
                        .collect(),
                }
            })
            .collect();
        let mut ranges = HashMap::default();
        for entry in int_ranges {
            let config = IntRanges::from_wire(entry.config)?;
            ranges.insert(LexemeIdx(entry.lexeme), config);
        }
        let int_ranges = if ranges.is_empty() {
            None
        } else {
            Some(Box::new(ranges))
        };
        let direct_token_ranges = Self::direct_range_union(&lexemes);
        Ok(Self {
            lexemes,
            direct_token_ranges,
            int_ranges,
            regex_builder,
            no_forcing,
            model_tokenization,
            allow_initial_skip,
            num_extra_lexemes: num_extra_lexemes as usize,
            skip_by_class: skip_by_class.into_iter().map(LexemeIdx).collect(),
            // This map only interns native skip ASTs during grammar construction.
            class_by_skip: HashMap::default(),
            current_class: LexemeClass(current_class),
            special_token_rx: None,
            has_stop,
            has_max_tokens,
            has_temperature,
            grammar_warnings: grammar_warnings
                .into_iter()
                .map(|warning| (warning.message, warning.count))
                .collect(),
            byte_conjugated: true,
        })
    }

    fn validate_prepared_wire(
        wire: &crate::scheme3::wire::PreparedLexerSpecWire,
        regex_builder: &RegexBuilder,
        limits: &ParserLimits,
    ) -> Result<()> {
        use crate::scheme3::wire::{
            check_wire_string, MAX_WIRE_REGEX_NODES, MAX_WIRE_TOKEN_RANGES, MAX_WIRE_WARNINGS,
        };

        ensure!(wire.byte_conjugated, "wire lexer is not byte-conjugated");
        ensure!(!wire.lexemes.is_empty(), "prepared lexer has no lexemes");
        ensure!(wire.lexemes.len() <= u32::MAX as usize);
        ensure!(
            (wire.num_extra_lexemes as usize) <= wire.lexemes.len(),
            "invalid extra lexeme count"
        );
        ensure!(
            wire.lexemes.len() <= limits.max_lexer_states,
            "too many lexemes for max_lexer_states"
        );
        ensure!(
            regex_builder.exprset().len() <= MAX_WIRE_REGEX_NODES,
            "regex DAG exceeds the wire node limit"
        );
        let num_classes = wire.skip_by_class.len();
        ensure!(
            num_classes > 0 && num_classes <= 256,
            "invalid skip class count"
        );
        ensure!(
            num_classes <= wire.lexemes.len(),
            "more skip classes than lexemes"
        );
        ensure!(
            (wire.current_class as usize) < num_classes,
            "invalid current_class"
        );
        ensure!(
            wire.grammar_warnings.len() <= MAX_WIRE_WARNINGS,
            "too many grammar warnings"
        );
        let mut warning_bytes = 0usize;
        for warning in &wire.grammar_warnings {
            ensure!(warning.count > 0, "grammar warning has zero count");
            check_wire_string(&warning.message, "grammar warning")?;
            warning_bytes = warning_bytes.saturating_add(warning.message.len());
        }
        ensure!(
            warning_bytes <= 16 * 1024 * 1024,
            "grammar warnings are too large"
        );

        let mut num_token_ranges = 0usize;
        for (position, lexeme) in wire.lexemes.iter().enumerate() {
            ensure!(
                lexeme.idx as usize == position,
                "lexeme indices are not continuous"
            );
            ensure!(
                !lexeme.name.is_empty(),
                "lexeme {position} has an empty name"
            );
            check_wire_string(&lexeme.name, "lexeme name")?;
            ensure!(
                (lexeme.class as usize) < num_classes,
                "lexeme {position} has invalid class"
            );
            let compiled = ExprRef::new(lexeme.compiled_rx);
            ensure!(
                regex_builder.exprset().is_valid(compiled),
                "lexeme {position} has invalid compiled ExprRef {}",
                lexeme.compiled_rx
            );
            let extra_start = wire.lexemes.len() - wire.num_extra_lexemes as usize;
            ensure!(
                lexeme.is_extra == (position >= extra_start),
                "extra lexemes must form the declared trailing section"
            );
            ensure!(
                lexeme.is_skip || matches!(lexeme.skip_repetition, SkipRepetition::Unbounded),
                "non-skip lexeme {position} has skip repetition metadata"
            );
            ensure!(
                !lexeme.ends_at_eos || wire.has_stop,
                "has_stop omits an EOS lexeme"
            );
            ensure!(
                lexeme.max_tokens == usize::MAX || wire.has_max_tokens,
                "has_max_tokens omits a bounded lexeme"
            );
            num_token_ranges = num_token_ranges.saturating_add(lexeme.token_ranges.len());
            for range in &lexeme.token_ranges {
                ensure!(
                    range.start <= range.end,
                    "invalid token range in lexeme {position}"
                );
            }
            if !lexeme.token_ranges.is_empty() {
                ensure!(wire.no_forcing, "token ranges require no_forcing");
                ensure!(!lexeme.is_skip, "skip lexeme cannot have token ranges");
            }
        }
        ensure!(
            num_token_ranges <= MAX_WIRE_TOKEN_RANGES,
            "too many token ranges"
        );

        let mut class_skip = vec![None; num_classes];
        for (class, &skip) in wire.skip_by_class.iter().enumerate() {
            let lexeme = wire
                .lexemes
                .get(skip as usize)
                .ok_or_else(|| anyhow::anyhow!("invalid skip lexeme ID {skip}"))?;
            ensure!(class_skip[class].is_none(), "duplicate skip lexeme {skip}");
            ensure!(
                lexeme.is_skip,
                "skip_by_class[{class}] references a non-skip lexeme"
            );
            ensure!(lexeme.class as usize == class, "skip lexeme class mismatch");
            ensure!(
                lexeme.token_ranges.is_empty(),
                "skip lexeme has token ranges"
            );
            class_skip[class] = Some(skip);
        }
        for lexeme in &wire.lexemes {
            if lexeme.is_skip {
                ensure!(
                    class_skip[lexeme.class as usize] == Some(lexeme.idx),
                    "skip lexeme {} is absent from skip_by_class",
                    lexeme.idx
                );
            }
        }

        ensure!(
            wire.int_ranges.len() <= wire.lexemes.len(),
            "too many int_ranges entries"
        );
        let mut previous = None;
        for entry in &wire.int_ranges {
            let lexeme = wire
                .lexemes
                .get(entry.lexeme as usize)
                .ok_or_else(|| anyhow::anyhow!("invalid int_ranges lexeme ID {}", entry.lexeme))?;
            ensure!(
                previous.is_none_or(|old| old < entry.lexeme),
                "int_ranges entries must be strictly increasing by lexeme ID"
            );
            previous = Some(entry.lexeme);
            ensure!(
                lexeme.token_ranges.is_empty(),
                "int_ranges lexeme has token ranges"
            );
            ensure!(!lexeme.is_skip, "skip lexeme cannot have int_ranges");
            ensure!(
                ExprRef::new(lexeme.compiled_rx) == ExprRef::NO_MATCH,
                "int_ranges placeholder must compile to NoMatch"
            );
            let config = IntRanges::from_wire(entry.config.clone())?;
            ensure!(
                config.has_byte_alphabet(),
                "conjugated int_ranges lexeme {} lacks byte_alphabet",
                entry.lexeme
            );
        }
        Ok(())
    }
}
impl Debug for LexerSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "LexerSpec {{ lexemes: [")?;
        for lex in &self.lexemes {
            let slex = self.lexeme_def_to_string(lex.idx);
            writeln!(f, "  {slex}")?;
        }
        write!(
            f,
            "]{}{} }}",
            if self.has_stop { " has_stop" } else { "" },
            if self.has_max_tokens {
                " has_max_tokens"
            } else {
                ""
            }
        )
    }
}

#[derive(Clone)]
pub struct Lexeme {
    pub idx: MatchingLexemesIdx,
    bytes: Vec<u8>,
    hidden_len: u32,
    is_suffix: bool,
}

impl Debug for Lexeme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Lexeme({:?}, {:?} + {:?}{})",
            self.idx,
            limit_bytes(self.visible_bytes(), 100),
            limit_bytes(self.hidden_bytes(), 100),
            if self.is_suffix { " suffix" } else { "" }
        )
    }
}

impl Lexeme {
    pub fn new(idx: MatchingLexemesIdx, bytes: Vec<u8>, hidden_len: u32, is_suffix: bool) -> Self {
        Lexeme {
            idx,
            bytes,
            hidden_len,
            is_suffix,
        }
    }

    pub fn just_idx(idx: MatchingLexemesIdx) -> Self {
        Lexeme {
            idx,
            hidden_len: 0,
            bytes: Vec::new(),
            is_suffix: false,
        }
    }

    pub fn single_idx(idx: LexemeIdx) -> Self {
        Self::just_idx(MatchingLexemesIdx::Single(idx))
    }

    pub fn bogus() -> Self {
        Self::single_idx(LexemeIdx(0))
    }

    pub fn is_bogus(&self) -> bool {
        self.bytes.is_empty() && matches!(self.idx, MatchingLexemesIdx::Single(LexemeIdx(0)))
    }

    pub fn is_suffix(&self) -> bool {
        self.is_suffix
    }

    #[inline(always)]
    pub fn num_hidden_bytes(&self) -> usize {
        self.hidden_len as usize
    }

    pub fn num_visible_bytes(&self) -> usize {
        self.bytes.len() - self.num_hidden_bytes()
    }

    pub fn visible_bytes(&self) -> &[u8] {
        &self.bytes[0..self.num_visible_bytes()]
    }

    pub fn upper_visible_bytes(&self, is_lexeme: bool) -> &[u8] {
        if is_lexeme || !self.is_suffix {
            self.visible_bytes()
        } else {
            self.all_bytes()
        }
    }

    pub fn hidden_bytes(&self) -> &[u8] {
        &self.bytes[self.num_visible_bytes()..]
    }

    pub fn all_bytes(&self) -> &[u8] {
        &self.bytes
    }
}
