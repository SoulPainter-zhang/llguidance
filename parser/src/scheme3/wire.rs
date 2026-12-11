//! Stable, semantic serialization for prepared Scheme-3 parser inputs.
//!
//! Only byte-conjugated, fully lowered internal grammars are accepted. Native
//! lexer ASTs, JSON quoting state and special-token control regexes are never
//! part of this format.

use anyhow::{ensure, Result};
use derivre::RegexBuilderWire;
use serde::{Deserialize, Serialize};

use crate::{
    api::{GenGrammarOptions, GrammarId, GrammarInit, ParserLimits, SkipRepetition},
    earley::{
        lexerspec::LexerSpec, Grammar, ParamCond, ParamExpr, ParamRef, ParamValue,
        SlicedBiasComputerWire,
    },
};

/// Wire-format version for a fully prepared, byte-conjugated internal grammar.
pub const PREPARED_GRAMMAR_WIRE_FORMAT: &str = "llguidance-conjugated-internal-grammar-v2";
/// Short alias for the current wire-format identifier.
pub const PREPARED_GRAMMAR_FORMAT: &str = PREPARED_GRAMMAR_WIRE_FORMAT;

pub(crate) const MAX_WIRE_STRING_BYTES: usize = 1024 * 1024;
pub(crate) const MAX_WIRE_GRAMMAR_RULES: usize = 2_000_000;
pub(crate) const MAX_WIRE_RHS_ELEMENTS: usize = 8_000_000;
pub(crate) const MAX_WIRE_REGEX_NODES: usize = 1_000_001;
pub(crate) const MAX_WIRE_TOKEN_RANGES: usize = 1_000_000;
pub(crate) const MAX_WIRE_WARNINGS: usize = 100_000;
pub(crate) const MAX_WIRE_PARAM_DEPTH: usize = 1024;

/// An internal grammar together with the top-level token limit lost by the
/// legacy `(Grammar, LexerSpec)` representation.
#[derive(Clone)]
pub struct PreparedInternalGrammar {
    pub grammar: Grammar,
    pub lexer: LexerSpec,
    pub max_tokens: Option<usize>,
    pub slicer: Option<SlicedBiasComputerWire>,
}

/// Complete serializable input needed to reconstruct a prepared parser.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedGrammarWire {
    pub format: String,
    pub limits: ParserLimitsWire,
    pub max_tokens: Option<usize>,
    pub grammar: GrammarWire,
    pub lexer: PreparedLexerSpecWire,
    pub slicer: Option<SlicedBiasComputerWire>,
}

fn default_direct_tail_states() -> usize {
    4096
}

fn default_direct_tail_depth() -> usize {
    16
}

/// Limits are mirrored so unknown fields are rejected recursively as well.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParserLimitsWire {
    pub max_items_in_row: usize,
    pub initial_lexer_fuel: u64,
    pub step_lexer_fuel: u64,
    pub step_max_items: usize,
    pub max_lexer_states: usize,
    pub max_grammar_size: usize,
    pub precompute_large_lexemes: bool,
    pub verbose_errors: bool,
    #[serde(default = "default_direct_tail_states")]
    pub max_direct_tail_states: usize,
    #[serde(default = "default_direct_tail_depth")]
    pub max_direct_tail_depth: usize,
}

impl From<&ParserLimits> for ParserLimitsWire {
    fn from(limits: &ParserLimits) -> Self {
        Self {
            max_items_in_row: limits.max_items_in_row,
            initial_lexer_fuel: limits.initial_lexer_fuel,
            step_lexer_fuel: limits.step_lexer_fuel,
            step_max_items: limits.step_max_items,
            max_lexer_states: limits.max_lexer_states,
            max_grammar_size: limits.max_grammar_size,
            precompute_large_lexemes: limits.precompute_large_lexemes,
            verbose_errors: limits.verbose_errors,
            max_direct_tail_states: limits.max_direct_tail_states,
            max_direct_tail_depth: limits.max_direct_tail_depth,
        }
    }
}

impl From<ParserLimitsWire> for ParserLimits {
    fn from(limits: ParserLimitsWire) -> Self {
        Self {
            max_items_in_row: limits.max_items_in_row,
            initial_lexer_fuel: limits.initial_lexer_fuel,
            step_lexer_fuel: limits.step_lexer_fuel,
            step_max_items: limits.step_max_items,
            max_lexer_states: limits.max_lexer_states,
            max_grammar_size: limits.max_grammar_size,
            precompute_large_lexemes: limits.precompute_large_lexemes,
            verbose_errors: limits.verbose_errors,
            max_direct_tail_states: limits.max_direct_tail_states,
            max_direct_tail_depth: limits.max_direct_tail_depth,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrammarWire {
    pub name: Option<String>,
    pub parametric: bool,
    pub symbols: Vec<SymbolWire>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SymbolWire {
    pub idx: u32,
    pub name: String,
    pub lexeme: Option<u32>,
    pub gen_grammar: Option<GenGrammarOptionsWire>,
    pub rules: Vec<RuleWire>,
    pub props: SymbolPropsWire,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SymbolPropsWire {
    pub max_tokens: usize,
    pub capture_name: Option<String>,
    pub stop_capture_name: Option<String>,
    pub temperature: f32,
    pub grammar_id: u8,
    pub is_start: bool,
    pub parametric: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenGrammarOptionsWire {
    pub grammar: GrammarId,
    pub temperature: Option<f32>,
}

impl GenGrammarOptionsWire {
    pub(crate) fn from_native(options: &GenGrammarOptions) -> Self {
        Self {
            grammar: options.grammar.clone(),
            temperature: options.temperature,
        }
    }

    pub(crate) fn into_native(self) -> GenGrammarOptions {
        GenGrammarOptions {
            grammar: self.grammar,
            temperature: self.temperature,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleWire {
    pub lhs: u32,
    pub rhs: Vec<RhsSymbolWire>,
    pub condition: ParamCondWire,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RhsSymbolWire {
    pub symbol: u32,
    pub param: ParamExprWire,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamRefWire {
    pub start: u8,
    pub end: u8,
}

impl ParamRefWire {
    fn from_native(reference: &ParamRef) -> Self {
        Self {
            start: reference.start(),
            end: reference.end(),
        }
    }

    fn into_native(self) -> Result<ParamRef> {
        ensure!(
            self.start < ParamValue::NUM_BITS as u8
                && self.end <= ParamValue::NUM_BITS as u8
                && self.start < self.end,
            "invalid parameter bit range {}..{}",
            self.start,
            self.end
        );
        Ok(ParamRef::new(self.start, self.end))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ParamExprWire {
    Null,
    Const(u64),
    Incr(ParamRefWire),
    Decr(ParamRefWire),
    BitOr(u64),
    BitAnd(u64),
    SelfRef,
}

impl ParamExprWire {
    pub(crate) fn from_native(expression: &ParamExpr) -> Self {
        match expression {
            ParamExpr::Null => Self::Null,
            ParamExpr::Const(value) => Self::Const(value.0),
            ParamExpr::Incr(reference) => Self::Incr(ParamRefWire::from_native(reference)),
            ParamExpr::Decr(reference) => Self::Decr(ParamRefWire::from_native(reference)),
            ParamExpr::BitOr(value) => Self::BitOr(value.0),
            ParamExpr::BitAnd(value) => Self::BitAnd(value.0),
            ParamExpr::SelfRef => Self::SelfRef,
        }
    }

    pub(crate) fn into_native(self) -> Result<ParamExpr> {
        Ok(match self {
            Self::Null => ParamExpr::Null,
            Self::Const(value) => ParamExpr::Const(ParamValue(value)),
            Self::Incr(reference) => ParamExpr::Incr(reference.into_native()?),
            Self::Decr(reference) => ParamExpr::Decr(reference.into_native()?),
            Self::BitOr(value) => ParamExpr::BitOr(ParamValue(value)),
            Self::BitAnd(value) => ParamExpr::BitAnd(ParamValue(value)),
            Self::SelfRef => ParamExpr::SelfRef,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ParamCondWire {
    True,
    NE(ParamRefWire, u64),
    EQ(ParamRefWire, u64),
    LE(ParamRefWire, u64),
    LT(ParamRefWire, u64),
    GE(ParamRefWire, u64),
    GT(ParamRefWire, u64),
    BitCountNE(ParamRefWire, u8),
    BitCountEQ(ParamRefWire, u8),
    BitCountLE(ParamRefWire, u8),
    BitCountLT(ParamRefWire, u8),
    BitCountGE(ParamRefWire, u8),
    BitCountGT(ParamRefWire, u8),
    And(Box<ParamCondWire>, Box<ParamCondWire>),
    Or(Box<ParamCondWire>, Box<ParamCondWire>),
    Not(Box<ParamCondWire>),
}

impl ParamCondWire {
    pub(crate) fn from_native(condition: &ParamCond) -> Result<Self> {
        Self::from_native_at_depth(condition, 0)
    }

    fn from_native_at_depth(condition: &ParamCond, depth: usize) -> Result<Self> {
        ensure!(
            depth < MAX_WIRE_PARAM_DEPTH,
            "parameter condition is too deep"
        );
        let reference = ParamRefWire::from_native;
        Ok(match condition {
            ParamCond::True => Self::True,
            ParamCond::NE(r, v) => Self::NE(reference(r), v.0),
            ParamCond::EQ(r, v) => Self::EQ(reference(r), v.0),
            ParamCond::LE(r, v) => Self::LE(reference(r), v.0),
            ParamCond::LT(r, v) => Self::LT(reference(r), v.0),
            ParamCond::GE(r, v) => Self::GE(reference(r), v.0),
            ParamCond::GT(r, v) => Self::GT(reference(r), v.0),
            ParamCond::BitCountNE(r, v) => Self::BitCountNE(reference(r), *v),
            ParamCond::BitCountEQ(r, v) => Self::BitCountEQ(reference(r), *v),
            ParamCond::BitCountLE(r, v) => Self::BitCountLE(reference(r), *v),
            ParamCond::BitCountLT(r, v) => Self::BitCountLT(reference(r), *v),
            ParamCond::BitCountGE(r, v) => Self::BitCountGE(reference(r), *v),
            ParamCond::BitCountGT(r, v) => Self::BitCountGT(reference(r), *v),
            ParamCond::And(left, right) => Self::And(
                Box::new(Self::from_native_at_depth(left, depth + 1)?),
                Box::new(Self::from_native_at_depth(right, depth + 1)?),
            ),
            ParamCond::Or(left, right) => Self::Or(
                Box::new(Self::from_native_at_depth(left, depth + 1)?),
                Box::new(Self::from_native_at_depth(right, depth + 1)?),
            ),
            ParamCond::Not(inner) => {
                Self::Not(Box::new(Self::from_native_at_depth(inner, depth + 1)?))
            }
        })
    }

    pub(crate) fn into_native(self) -> Result<ParamCond> {
        self.into_native_at_depth(0)
    }

    fn into_native_at_depth(self, depth: usize) -> Result<ParamCond> {
        ensure!(
            depth < MAX_WIRE_PARAM_DEPTH,
            "parameter condition is too deep"
        );
        Ok(match self {
            Self::True => ParamCond::True,
            Self::NE(r, v) => ParamCond::NE(r.into_native()?, ParamValue(v)),
            Self::EQ(r, v) => ParamCond::EQ(r.into_native()?, ParamValue(v)),
            Self::LE(r, v) => ParamCond::LE(r.into_native()?, ParamValue(v)),
            Self::LT(r, v) => ParamCond::LT(r.into_native()?, ParamValue(v)),
            Self::GE(r, v) => ParamCond::GE(r.into_native()?, ParamValue(v)),
            Self::GT(r, v) => ParamCond::GT(r.into_native()?, ParamValue(v)),
            Self::BitCountNE(r, v) => ParamCond::BitCountNE(r.into_native()?, v),
            Self::BitCountEQ(r, v) => ParamCond::BitCountEQ(r.into_native()?, v),
            Self::BitCountLE(r, v) => ParamCond::BitCountLE(r.into_native()?, v),
            Self::BitCountLT(r, v) => ParamCond::BitCountLT(r.into_native()?, v),
            Self::BitCountGE(r, v) => ParamCond::BitCountGE(r.into_native()?, v),
            Self::BitCountGT(r, v) => ParamCond::BitCountGT(r.into_native()?, v),
            Self::And(left, right) => ParamCond::And(
                Box::new(left.into_native_at_depth(depth + 1)?),
                Box::new(right.into_native_at_depth(depth + 1)?),
            ),
            Self::Or(left, right) => ParamCond::Or(
                Box::new(left.into_native_at_depth(depth + 1)?),
                Box::new(right.into_native_at_depth(depth + 1)?),
            ),
            Self::Not(inner) => ParamCond::Not(Box::new(inner.into_native_at_depth(depth + 1)?)),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedLexerSpecWire {
    pub regex_builder: RegexBuilderWire,
    pub lexemes: Vec<LexemeSpecWire>,
    pub num_extra_lexemes: u32,
    pub int_ranges: Vec<IntRangesEntryWire>,
    pub no_forcing: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub model_tokenization: bool,
    pub allow_initial_skip: bool,
    pub skip_by_class: Vec<u32>,
    pub current_class: u8,
    pub has_stop: bool,
    pub has_max_tokens: bool,
    pub has_temperature: bool,
    pub grammar_warnings: Vec<GrammarWarningWire>,
    pub byte_conjugated: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LexemeSpecWire {
    pub idx: u32,
    pub name: String,
    pub class: u8,
    pub compiled_rx: u32,
    pub ends_at_eos: bool,
    pub lazy: bool,
    pub contextual: bool,
    pub max_tokens: usize,
    pub is_extra: bool,
    pub is_suffix: bool,
    pub is_skip: bool,
    pub skip_repetition: SkipRepetition,
    pub token_ranges: Vec<TokenRangeWire>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenRangeWire {
    pub start: u32,
    pub end: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntRangesEntryWire {
    pub lexeme: u32,
    pub config: IntRangesWire,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntRangesWire {
    pub min: u32,
    pub max: u32,
    pub width: u32,
    pub separator: String,
    pub min_ranges: u64,
    pub max_ranges: Option<u64>,
    pub byte_alphabet: Option<IntRangesAlphabetWire>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntRangesAlphabetWire {
    pub digits: [u8; 10],
    pub hyphen: u8,
    pub separator_bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrammarWarningWire {
    pub message: String,
    pub count: usize,
}

/// Export only the prepared representation.
pub fn export_prepared_grammar(
    init: &GrammarInit,
    limits: &ParserLimits,
) -> Result<PreparedGrammarWire> {
    let GrammarInit::Prepared(prepared) = init else {
        anyhow::bail!("only GrammarInit::Prepared can be exported as prepared grammar wire");
    };
    let lexer = prepared.lexer.to_prepared_wire(limits)?;
    let grammar =
        prepared
            .grammar
            .to_wire(lexer.lexemes.len(), lexer.skip_by_class.len(), limits)?;
    validate_combined_flags(&grammar, &lexer)?;
    Ok(PreparedGrammarWire {
        format: PREPARED_GRAMMAR_WIRE_FORMAT.to_string(),
        limits: ParserLimitsWire::from(limits),
        max_tokens: prepared.max_tokens,
        grammar,
        lexer,
        slicer: prepared.slicer.clone(),
    })
}

/// Rebuild prepared input without running schema/Lark compilation or conjugation.
pub fn import_prepared_grammar(wire: PreparedGrammarWire) -> Result<(GrammarInit, ParserLimits)> {
    ensure!(
        wire.format == PREPARED_GRAMMAR_WIRE_FORMAT,
        "unsupported prepared grammar wire format: {}",
        wire.format
    );
    let PreparedGrammarWire {
        limits,
        max_tokens,
        grammar,
        lexer,
        slicer,
        ..
    } = wire;
    validate_combined_flags(&grammar, &lexer)?;
    let limits = ParserLimits::from(limits);
    let lexer = LexerSpec::from_prepared_wire(lexer, &limits)?;
    let grammar = Grammar::from_wire(
        grammar,
        lexer.lexemes.len(),
        lexer.skip_by_class.len(),
        &limits,
    )?;
    Ok((
        GrammarInit::Prepared(PreparedInternalGrammar {
            grammar,
            lexer,
            max_tokens,
            slicer,
        }),
        limits,
    ))
}

fn validate_combined_flags(grammar: &GrammarWire, lexer: &PreparedLexerSpecWire) -> Result<()> {
    let needs_temperature = grammar.symbols.iter().any(|symbol| {
        symbol
            .gen_grammar
            .as_ref()
            .is_some_and(|options| options.temperature.is_some())
    });
    ensure!(
        !needs_temperature || lexer.has_temperature,
        "nested grammar temperature requires lexer.has_temperature"
    );
    Ok(())
}

pub(crate) fn check_wire_string(value: &str, description: &str) -> Result<()> {
    ensure!(
        value.len() <= MAX_WIRE_STRING_BYTES,
        "{description} exceeds {MAX_WIRE_STRING_BYTES} bytes"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        api::TopLevelGrammar,
        earley::int_ranges::IntRanges,
        scheme3::{
            conjugated_byte_regex_grammar, prepare_byte_conjugated_grammar, BytePermutation,
        },
    };
    use derivre::RegexAst;
    use serde_json::json;

    fn permutation() -> BytePermutation {
        BytePermutation::new(std::array::from_fn(|index| 255 - index as u8)).unwrap()
    }

    fn custom_limits() -> ParserLimits {
        ParserLimits {
            max_items_in_row: 1234,
            initial_lexer_fuel: 900_000,
            step_lexer_fuel: 456_789,
            step_max_items: 777,
            max_lexer_states: 50_000,
            max_grammar_size: 10_000,
            precompute_large_lexemes: true,
            verbose_errors: true,
            ..ParserLimits::default()
        }
    }

    fn prepared(lark: &str, max_tokens: Option<usize>) -> (GrammarInit, ParserLimits) {
        let limits = custom_limits();
        let mut input = TopLevelGrammar::from_lark(lark.to_string());
        input.max_tokens = max_tokens;
        let init =
            prepare_byte_conjugated_grammar(input, None, limits.clone(), &permutation()).unwrap();
        (init, limits)
    }

    fn expect_rejected(
        original: &PreparedGrammarWire,
        description: &str,
        mutate: impl FnOnce(&mut PreparedGrammarWire),
    ) {
        let mut wire = original.clone();
        mutate(&mut wire);
        assert!(
            import_prepared_grammar(wire).is_err(),
            "invalid wire was accepted: {description}"
        );
    }

    #[test]
    fn simple_grammar_json_roundtrip_and_reexport_are_identical() {
        let (init, limits) = prepared("start: /a[0-9]{1,4}/", Some(7));
        let wire = export_prepared_grammar(&init, &limits).unwrap();
        assert_eq!(wire.format, PREPARED_GRAMMAR_WIRE_FORMAT);
        assert_eq!(wire.max_tokens, Some(7));
        assert_eq!(wire.limits, ParserLimitsWire::from(&limits));

        let json = serde_json::to_string(&wire).unwrap();
        let decoded: PreparedGrammarWire = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, wire);
        let (imported, imported_limits) = import_prepared_grammar(decoded).unwrap();
        assert_eq!(ParserLimitsWire::from(&imported_limits), wire.limits);
        let GrammarInit::Prepared(prepared) = &imported else {
            panic!("import did not produce GrammarInit::Prepared");
        };
        assert_eq!(prepared.max_tokens, Some(7));

        let reexported = export_prepared_grammar(&imported, &imported_limits).unwrap();
        assert_eq!(reexported, wire);
        assert_eq!(
            serde_json::to_vec(&reexported).unwrap(),
            serde_json::to_vec(&wire).unwrap()
        );
    }

    #[test]
    fn int_ranges_alphabet_roundtrip_and_bijection_validation() {
        let identity = IntRangesWire {
            min: 0,
            max: 999,
            width: 3,
            separator: ",".to_string(),
            min_ranges: 1,
            max_ranges: Some(8),
            byte_alphabet: Some(IntRangesAlphabetWire {
                digits: *b"0123456789",
                hyphen: b'-',
                separator_bytes: b",".to_vec(),
            }),
        };
        let restored = IntRanges::from_wire(identity.clone()).unwrap();
        assert!(restored.has_byte_alphabet());
        assert_eq!(restored.to_wire(), identity);

        let mut invalid = identity.clone();
        invalid.byte_alphabet.as_mut().unwrap().digits[1] = b'0';
        assert!(IntRanges::from_wire(invalid).is_err());
        let mut invalid = identity;
        invalid.byte_alphabet.as_mut().unwrap().separator_bytes = b"0".to_vec();
        assert!(IntRanges::from_wire(invalid).is_err());

        let (init, limits) = prepared(
            r#"start: %int_ranges {"min":0,"max":999,"width":3,"min_ranges":1}"#,
            None,
        );
        let wire = export_prepared_grammar(&init, &limits).unwrap();
        assert_eq!(wire.lexer.int_ranges.len(), 1);
        let alphabet = wire.lexer.int_ranges[0]
            .config
            .byte_alphabet
            .as_ref()
            .unwrap();
        assert_ne!(alphabet.digits, *b"0123456789");
        let (imported, imported_limits) = import_prepared_grammar(wire.clone()).unwrap();
        assert_eq!(
            export_prepared_grammar(&imported, &imported_limits).unwrap(),
            wire
        );

        expect_rejected(&wire, "missing conjugated alphabet", |bad| {
            bad.lexer.int_ranges[0].config.byte_alphabet = None;
        });
        expect_rejected(&wire, "duplicate int_ranges entry", |bad| {
            let duplicate = bad.lexer.int_ranges[0].clone();
            bad.lexer.int_ranges.push(duplicate);
        });
    }

    #[test]
    fn rejects_invalid_symbol_rule_lexeme_and_skip_references() {
        let (init, limits) = prepared("start: /a[0-9]+/", None);
        let wire = export_prepared_grammar(&init, &limits).unwrap();

        expect_rejected(&wire, "non-contiguous symbol index", |bad| {
            bad.grammar.symbols[0].idx = 99;
        });
        expect_rejected(&wire, "duplicate symbol name", |bad| {
            bad.grammar.symbols[1].name = bad.grammar.symbols[0].name.clone();
        });
        expect_rejected(&wire, "invalid rule LHS", |bad| {
            bad.grammar
                .symbols
                .iter_mut()
                .flat_map(|symbol| symbol.rules.iter_mut())
                .next()
                .unwrap()
                .lhs = u32::MAX;
        });
        expect_rejected(&wire, "invalid rule RHS", |bad| {
            bad.grammar
                .symbols
                .iter_mut()
                .flat_map(|symbol| symbol.rules.iter_mut())
                .flat_map(|rule| rule.rhs.iter_mut())
                .next()
                .unwrap()
                .symbol = u32::MAX;
        });
        expect_rejected(&wire, "invalid grammar lexeme reference", |bad| {
            let symbol = bad
                .grammar
                .symbols
                .iter_mut()
                .find(|symbol| symbol.lexeme.is_some())
                .unwrap();
            symbol.lexeme = Some(u32::MAX);
        });
        expect_rejected(&wire, "non-contiguous lexeme index", |bad| {
            bad.lexer.lexemes[0].idx = 99;
        });
        expect_rejected(&wire, "invalid compiled ExprRef", |bad| {
            bad.lexer.lexemes[0].compiled_rx = 0;
        });
        expect_rejected(&wire, "invalid skip reference", |bad| {
            bad.lexer.skip_by_class[0] = u32::MAX;
        });
        expect_rejected(&wire, "invalid lexeme class", |bad| {
            bad.lexer.lexemes[0].class = 255;
        });
        expect_rejected(&wire, "non-finite symbol temperature", |bad| {
            bad.grammar.symbols[0].props.temperature = f32::NAN;
        });
    }

    #[test]
    fn parameter_expression_and_condition_variants_roundtrip() {
        let reference = ParamRefWire { start: 1, end: 65 };
        assert!(reference.into_native().is_err());
        let reference = ParamRefWire { start: 1, end: 64 };
        let expressions = [
            ParamExprWire::Null,
            ParamExprWire::Const(42),
            ParamExprWire::Incr(reference),
            ParamExprWire::Decr(reference),
            ParamExprWire::BitOr(7),
            ParamExprWire::BitAnd(8),
            ParamExprWire::SelfRef,
        ];
        for expression in expressions {
            let native = expression.into_native().unwrap();
            assert_eq!(ParamExprWire::from_native(&native), expression);
        }
        let conditions = [
            ParamCondWire::True,
            ParamCondWire::NE(reference, 1),
            ParamCondWire::EQ(reference, 2),
            ParamCondWire::LE(reference, 3),
            ParamCondWire::LT(reference, 4),
            ParamCondWire::GE(reference, 5),
            ParamCondWire::GT(reference, 6),
            ParamCondWire::BitCountNE(reference, 1),
            ParamCondWire::BitCountEQ(reference, 2),
            ParamCondWire::BitCountLE(reference, 3),
            ParamCondWire::BitCountLT(reference, 4),
            ParamCondWire::BitCountGE(reference, 5),
            ParamCondWire::BitCountGT(reference, 6),
        ];
        for condition in conditions {
            let native = condition.clone().into_native().unwrap();
            assert_eq!(ParamCondWire::from_native(&native).unwrap(), condition);
        }
        for condition in [
            ParamCondWire::Not(Box::new(ParamCondWire::True)),
            ParamCondWire::And(
                Box::new(ParamCondWire::True),
                Box::new(ParamCondWire::EQ(reference, 1)),
            ),
            ParamCondWire::Or(
                Box::new(ParamCondWire::True),
                Box::new(ParamCondWire::BitCountGT(reference, 7)),
            ),
        ] {
            let native = condition.clone().into_native().unwrap();
            assert_eq!(ParamCondWire::from_native(&native).unwrap(), condition);
        }
    }

    #[test]
    fn unknown_fields_and_native_internal_inputs_are_rejected() {
        let (init, limits) = prepared("start: /a+/", None);
        let wire = export_prepared_grammar(&init, &limits).unwrap();
        let mut value = serde_json::to_value(&wire).unwrap();
        value["limits"]["unknown_limit"] = json!(1);
        assert!(serde_json::from_value::<PreparedGrammarWire>(value).is_err());
        let mut value = serde_json::to_value(&wire).unwrap();
        value["unknown_field"] = json!(true);
        assert!(serde_json::from_value::<PreparedGrammarWire>(value).is_err());

        let native = conjugated_byte_regex_grammar(&RegexAst::Byte(b'a'), &permutation()).unwrap();
        assert!(export_prepared_grammar(&native, &limits).is_err());
    }
}
