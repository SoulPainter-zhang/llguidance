//! Stable serialization of the semantic expression DAG in a [`RegexBuilder`](crate::RegexBuilder).
//!
//! The wire format deliberately contains no derivative, expression-weight,
//! Unicode, or JSON-quoting caches. Node IDs are explicit and contiguous so an
//! importer can preserve every existing [`ExprRef`] exactly.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

use crate::{
    ast::{Expr, ExprFlags, ExprSet},
    ExprRef,
};

/// The only supported [`RegexBuilderWire::format`] value.
pub const REGEX_BUILDER_WIRE_FORMAT: &str = "derivre-regex-builder";
/// The current [`RegexBuilderWire::version`].
pub const REGEX_BUILDER_WIRE_VERSION: u32 = 1;

const WIRE_ALPHABET_SIZE: u32 = 256;
const WIRE_BYTESET_WORDS: usize = WIRE_ALPHABET_SIZE as usize / 32;
const DEFAULT_NODE_COUNT: usize = 5;

/// Resource limits checked while importing a [`RegexBuilderWire`].
///
/// `max_nodes` includes the five predefined nodes. `max_args` applies to each
/// individual `Or` or `And` argument list. These limits are checked after serde
/// decoding; they do not bound allocations performed by a deserializer itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WireLimits {
    /// Maximum number of serialized nodes, including predefined nodes 1 through 5.
    pub max_nodes: usize,
    /// Maximum number of arguments in one `Or` or `And` node.
    pub max_args: usize,
}

impl Default for WireLimits {
    fn default() -> Self {
        Self {
            max_nodes: 1_000_000,
            max_args: 1_000_000,
        }
    }
}

/// Versioned, serde-compatible representation of a [`RegexBuilder`](crate::RegexBuilder).
///
/// Nodes are ordered by their numeric [`ExprRef`] IDs. IDs 1 through 5 must be
/// the predefined nodes created by `ExprSet::new(256)`; all later references
/// must point to an earlier node. Use [`RegexBuilder::export_wire`](crate::RegexBuilder::export_wire)
/// and [`RegexBuilder::from_wire`](crate::RegexBuilder::from_wire) rather than
/// constructing this value manually.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegexBuilderWire {
    /// Format identifier; must equal [`REGEX_BUILDER_WIRE_FORMAT`].
    pub format: String,
    /// Format version; must equal [`REGEX_BUILDER_WIRE_VERSION`].
    pub version: u32,
    /// Byte alphabet size. Version 1 accepts exactly 256.
    pub alphabet_size: u32,
    /// Bytes used for the decimal digits 0 through 9, in that order; all ten must be distinct.
    pub digits: [u8; 10],
    /// Byte used as the decimal point for numeric expressions; must not occur in `digits`.
    pub digit_dot: u8,
    /// All expression nodes, with contiguous IDs starting at 1.
    pub nodes: Vec<WireNode>,
}

/// One explicitly identified node in a [`RegexBuilderWire`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireNode {
    /// The exact [`ExprRef`] ID that this node must have after import.
    pub id: u32,
    /// Semantic expression stored at `id`.
    pub expr: WireExpr,
}

/// Cached expression flags needed for derivative and relevance operations.
///
/// These are serialized as semantic node data, not as a derivative or weight
/// cache. Import validates them against the referenced expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireExprFlags {
    /// Whether the expression can match the empty byte string.
    pub nullable: bool,
    /// Whether the expression is known to match at least one byte string.
    pub positive: bool,
}

impl WireExprFlags {
    fn from_raw(flags: ExprFlags) -> Self {
        Self {
            nullable: flags.is_nullable(),
            positive: flags.is_positive(),
        }
    }

    fn to_raw(self) -> ExprFlags {
        ExprFlags::from_nullable_positive(self.nullable, self.positive)
    }
}

/// Serializable counterpart of every internal expression variant.
///
/// References are numeric IDs into [`RegexBuilderWire::nodes`]. The serde
/// representation is internally tagged with `kind` and uses snake-case variant
/// names, for example `{ "kind": "byte", "byte": 97 }`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireExpr {
    /// Match only the empty byte string.
    EmptyString {},
    /// Match no byte strings.
    NoMatch {},
    /// Match one exact byte.
    Byte {
        /// The byte to match.
        byte: u8,
    },
    /// Match one byte from a 256-bit set, stored as eight little-endian words.
    ByteSet {
        /// Exactly eight bitset words.
        words: Vec<u32>,
    },
    /// Numeric remainder expression.
    RemainderIs {
        /// Nonzero divisor.
        divisor: u32,
        /// Remainder, at most `divisor`.
        remainder: u32,
        /// Decimal scale.
        scale: u32,
        /// Whether the decimal point has been consumed.
        fractional_part: bool,
    },
    /// End lookahead expression.
    Lookahead {
        /// Cached semantic flags.
        flags: WireExprFlags,
        /// Inner expression ID.
        expr: u32,
        /// Lookahead byte offset.
        offset: u32,
    },
    /// Complement expression.
    Not {
        /// Cached semantic flags.
        flags: WireExprFlags,
        /// Inner expression ID.
        expr: u32,
    },
    /// Repetition expression. `u32::MAX` as `max` means unbounded repetition.
    Repeat {
        /// Cached semantic flags.
        flags: WireExprFlags,
        /// Repeated expression ID.
        expr: u32,
        /// Minimum repetition count.
        min: u32,
        /// Maximum repetition count.
        max: u32,
    },
    /// Binary concatenation.
    Concat {
        /// Cached semantic flags.
        flags: WireExprFlags,
        /// Left and right expression IDs.
        args: [u32; 2],
    },
    /// Union of two or more expressions.
    Or {
        /// Cached semantic flags.
        flags: WireExprFlags,
        /// Argument expression IDs.
        args: Vec<u32>,
    },
    /// Intersection of two or more expressions.
    And {
        /// Cached semantic flags.
        flags: WireExprFlags,
        /// Argument expression IDs.
        args: Vec<u32>,
    },
    /// Concatenation of a nonempty byte string and a tail expression.
    ByteConcat {
        /// Cached semantic flags.
        flags: WireExprFlags,
        /// Between 1 and [`ExprRef::MAX_BYTE_CONCAT`] bytes.
        bytes: Vec<u8>,
        /// Tail expression ID.
        tail: u32,
    },
}

pub(crate) fn export_exprset(exprset: &ExprSet) -> RegexBuilderWire {
    let nodes = (1..exprset.len())
        .map(|id| {
            let id = u32::try_from(id).expect("ExprSet has more than u32::MAX nodes");
            let expr = export_expr(exprset.get(ExprRef::new(id)));
            WireNode { id, expr }
        })
        .collect();
    RegexBuilderWire {
        format: REGEX_BUILDER_WIRE_FORMAT.to_string(),
        version: REGEX_BUILDER_WIRE_VERSION,
        alphabet_size: exprset
            .alphabet_size
            .try_into()
            .expect("alphabet size exceeds u32"),
        digits: exprset.digits,
        digit_dot: exprset.digit_dot,
        nodes,
    }
}

fn export_expr(expr: Expr<'_>) -> WireExpr {
    match expr {
        Expr::EmptyString => WireExpr::EmptyString {},
        Expr::NoMatch => WireExpr::NoMatch {},
        Expr::Byte(byte) => WireExpr::Byte { byte },
        Expr::ByteSet(words) => WireExpr::ByteSet {
            words: words.to_vec(),
        },
        Expr::RemainderIs {
            divisor,
            remainder,
            scale,
            fractional_part,
        } => WireExpr::RemainderIs {
            divisor,
            remainder,
            scale,
            fractional_part,
        },
        Expr::Lookahead(flags, expr, offset) => WireExpr::Lookahead {
            flags: WireExprFlags::from_raw(flags),
            expr: expr.as_u32(),
            offset,
        },
        Expr::Not(flags, expr) => WireExpr::Not {
            flags: WireExprFlags::from_raw(flags),
            expr: expr.as_u32(),
        },
        Expr::Repeat(flags, expr, min, max) => WireExpr::Repeat {
            flags: WireExprFlags::from_raw(flags),
            expr: expr.as_u32(),
            min,
            max,
        },
        Expr::Concat(flags, [left, right]) => WireExpr::Concat {
            flags: WireExprFlags::from_raw(flags),
            args: [left.as_u32(), right.as_u32()],
        },
        Expr::Or(flags, args) => WireExpr::Or {
            flags: WireExprFlags::from_raw(flags),
            args: args.iter().map(|arg| arg.as_u32()).collect(),
        },
        Expr::And(flags, args) => WireExpr::And {
            flags: WireExprFlags::from_raw(flags),
            args: args.iter().map(|arg| arg.as_u32()).collect(),
        },
        Expr::ByteConcat(flags, bytes, tail) => WireExpr::ByteConcat {
            flags: WireExprFlags::from_raw(flags),
            bytes: bytes.to_vec(),
            tail: tail.as_u32(),
        },
    }
}

pub(crate) fn import_exprset(wire: &RegexBuilderWire, limits: WireLimits) -> Result<ExprSet> {
    ensure!(
        wire.format == REGEX_BUILDER_WIRE_FORMAT,
        "unsupported RegexBuilder wire format {:?}; expected {:?}",
        wire.format,
        REGEX_BUILDER_WIRE_FORMAT
    );
    ensure!(
        wire.version == REGEX_BUILDER_WIRE_VERSION,
        "unsupported RegexBuilder wire version {}; expected {}",
        wire.version,
        REGEX_BUILDER_WIRE_VERSION
    );
    ensure!(
        wire.alphabet_size == WIRE_ALPHABET_SIZE,
        "unsupported alphabet size {}; expected {}",
        wire.alphabet_size,
        WIRE_ALPHABET_SIZE
    );
    let mut digit_seen = [false; 256];
    for &digit in &wire.digits {
        ensure!(
            !digit_seen[digit as usize],
            "wire digits must be distinct; byte {digit} is repeated"
        );
        digit_seen[digit as usize] = true;
    }
    ensure!(
        !digit_seen[wire.digit_dot as usize],
        "wire digit_dot must differ from all digits; byte {} is repeated",
        wire.digit_dot
    );
    ensure!(
        wire.nodes.len() <= limits.max_nodes,
        "wire node count {} exceeds limit {}",
        wire.nodes.len(),
        limits.max_nodes
    );
    ensure!(
        wire.nodes.len() <= u32::MAX as usize,
        "wire node count {} exceeds the ExprRef ID space",
        wire.nodes.len()
    );
    ensure!(
        wire.nodes.len() >= DEFAULT_NODE_COUNT,
        "wire is missing predefined nodes 1 through {}",
        DEFAULT_NODE_COUNT
    );

    // Validate the complete untrusted shape before invoking raw ExprSet::mk,
    // whose compact encoding assumes many of these invariants.
    for (index, node) in wire.nodes.iter().enumerate() {
        let expected_id = u32::try_from(index + 1).expect("node count was checked against u32");
        ensure!(
            node.id == expected_id,
            "wire node at index {} has ID {}, expected {}; IDs must be unique, contiguous, and ordered",
            index,
            node.id,
            expected_id
        );
        validate_node_shape(node, limits.max_args)?;
    }

    let mut exprset = ExprSet::new(WIRE_ALPHABET_SIZE as usize);
    exprset.digits = wire.digits;
    exprset.digit_dot = wire.digit_dot;

    for node in &wire.nodes {
        validate_node_flags(&exprset, node)?;
        let actual_id = import_expr(&mut exprset, &node.expr);
        ensure!(
            actual_id.as_u32() == node.id,
            "wire node {} rebuilt as ID {}; it is a duplicate expression or does not match a predefined node",
            node.id,
            actual_id.as_u32()
        );
    }
    ensure!(
        exprset.len() == wire.nodes.len() + 1,
        "wire reconstruction did not preserve the expression ID space"
    );
    Ok(exprset)
}

fn validate_node_shape(node: &WireNode, max_args: usize) -> Result<()> {
    fn validate_ref(node_id: u32, reference: u32) -> Result<()> {
        ensure!(
            reference != 0,
            "wire node {node_id} contains invalid ExprRef(0)"
        );
        ensure!(
            reference < node_id,
            "wire node {node_id} contains forward or self reference {reference}"
        );
        Ok(())
    }

    fn validate_args(node_id: u32, args: &[u32]) -> Result<()> {
        for &arg in args {
            validate_ref(node_id, arg)?;
        }
        Ok(())
    }

    match &node.expr {
        WireExpr::EmptyString {} | WireExpr::NoMatch {} | WireExpr::Byte { .. } => {}
        WireExpr::ByteSet { words } => {
            ensure!(
                words.len() == WIRE_BYTESET_WORDS,
                "wire node {} has ByteSet with {} words; expected {}",
                node.id,
                words.len(),
                WIRE_BYTESET_WORDS
            );
        }
        WireExpr::RemainderIs {
            divisor, remainder, ..
        } => {
            ensure!(*divisor > 0, "wire node {} has zero divisor", node.id);
            ensure!(
                remainder <= divisor,
                "wire node {} has remainder {} greater than divisor {}",
                node.id,
                remainder,
                divisor
            );
        }
        WireExpr::Lookahead { flags, expr, .. } | WireExpr::Not { flags, expr } => {
            validate_flags_encoding(node.id, *flags)?;
            validate_ref(node.id, *expr)?;
        }
        WireExpr::Repeat {
            flags,
            expr,
            min,
            max,
            ..
        } => {
            validate_flags_encoding(node.id, *flags)?;
            validate_ref(node.id, *expr)?;
            ensure!(
                min <= max,
                "wire node {} has invalid repeat range {}..={}",
                node.id,
                min,
                max
            );
        }
        WireExpr::Concat { flags, args } => {
            validate_flags_encoding(node.id, *flags)?;
            validate_args(node.id, args)?;
        }
        WireExpr::Or { flags, args } | WireExpr::And { flags, args } => {
            validate_flags_encoding(node.id, *flags)?;
            ensure!(
                args.len() >= 2,
                "wire node {} has variadic expression with fewer than two arguments",
                node.id
            );
            ensure!(
                args.len() <= max_args,
                "wire node {} argument count {} exceeds limit {}",
                node.id,
                args.len(),
                max_args
            );
            validate_args(node.id, args)?;
        }
        WireExpr::ByteConcat { flags, bytes, tail } => {
            validate_flags_encoding(node.id, *flags)?;
            validate_ref(node.id, *tail)?;
            ensure!(
                !bytes.is_empty() && bytes.len() <= ExprRef::MAX_BYTE_CONCAT,
                "wire node {} has invalid ByteConcat length {}; expected 1..={}",
                node.id,
                bytes.len(),
                ExprRef::MAX_BYTE_CONCAT
            );
        }
    }
    Ok(())
}

fn validate_flags_encoding(node_id: u32, flags: WireExprFlags) -> Result<()> {
    ensure!(
        !flags.nullable || flags.positive,
        "wire node {node_id} has nullable=true but positive=false"
    );
    Ok(())
}

fn validate_node_flags(exprset: &ExprSet, node: &WireNode) -> Result<()> {
    let flags = |reference: u32| {
        (
            exprset.is_nullable(ExprRef::new(reference)),
            exprset.is_positive(ExprRef::new(reference)),
        )
    };
    let (expected_nullable, expected_positive, actual) = match &node.expr {
        WireExpr::EmptyString {}
        | WireExpr::NoMatch {}
        | WireExpr::Byte { .. }
        | WireExpr::ByteSet { .. }
        | WireExpr::RemainderIs { .. } => return Ok(()),
        WireExpr::Lookahead {
            flags: actual,
            expr,
            ..
        } => {
            let (nullable, positive) = flags(*expr);
            (nullable, positive, *actual)
        }
        WireExpr::Not {
            flags: actual,
            expr,
        } => {
            let (nullable, _) = flags(*expr);
            (!nullable, !nullable, *actual)
        }
        WireExpr::Repeat {
            flags: actual,
            expr,
            min,
            ..
        } => {
            let (_, positive) = flags(*expr);
            (*min == 0, positive, *actual)
        }
        WireExpr::Concat {
            flags: actual,
            args,
        } => {
            let left = flags(args[0]);
            let right = flags(args[1]);
            (left.0 && right.0, left.1 && right.1, *actual)
        }
        WireExpr::Or {
            flags: actual,
            args,
        } => {
            let nullable = args.iter().any(|&arg| flags(arg).0);
            let positive = args.iter().any(|&arg| flags(arg).1);
            (nullable, positive, *actual)
        }
        WireExpr::And {
            flags: actual,
            args,
        } => {
            let nullable = args.iter().all(|&arg| flags(arg).0);
            (nullable, nullable, *actual)
        }
        WireExpr::ByteConcat {
            flags: actual,
            tail,
            ..
        } => (false, flags(*tail).1, *actual),
    };
    ensure!(
        actual.nullable == expected_nullable && actual.positive == expected_positive,
        "wire node {} has flags (nullable={}, positive={}), expected (nullable={}, positive={})",
        node.id,
        actual.nullable,
        actual.positive,
        expected_nullable,
        expected_positive
    );
    Ok(())
}

fn import_expr(exprset: &mut ExprSet, expr: &WireExpr) -> ExprRef {
    fn refs(ids: &[u32]) -> Vec<ExprRef> {
        ids.iter().copied().map(ExprRef::new).collect()
    }

    match expr {
        WireExpr::EmptyString {} => exprset.mk(Expr::EmptyString),
        WireExpr::NoMatch {} => exprset.mk(Expr::NoMatch),
        WireExpr::Byte { byte } => exprset.mk(Expr::Byte(*byte)),
        WireExpr::ByteSet { words } => exprset.mk(Expr::ByteSet(words)),
        WireExpr::RemainderIs {
            divisor,
            remainder,
            scale,
            fractional_part,
        } => exprset.mk(Expr::RemainderIs {
            divisor: *divisor,
            remainder: *remainder,
            scale: *scale,
            fractional_part: *fractional_part,
        }),
        WireExpr::Lookahead {
            flags,
            expr,
            offset,
        } => exprset.mk(Expr::Lookahead(
            flags.to_raw(),
            ExprRef::new(*expr),
            *offset,
        )),
        WireExpr::Not { flags, expr } => exprset.mk(Expr::Not(flags.to_raw(), ExprRef::new(*expr))),
        WireExpr::Repeat {
            flags,
            expr,
            min,
            max,
        } => exprset.mk(Expr::Repeat(
            flags.to_raw(),
            ExprRef::new(*expr),
            *min,
            *max,
        )),
        WireExpr::Concat { flags, args } => exprset.mk(Expr::Concat(
            flags.to_raw(),
            [ExprRef::new(args[0]), ExprRef::new(args[1])],
        )),
        WireExpr::Or { flags, args } => exprset.mk(Expr::Or(flags.to_raw(), &refs(args))),
        WireExpr::And { flags, args } => exprset.mk(Expr::And(flags.to_raw(), &refs(args))),
        WireExpr::ByteConcat { flags, bytes, tail } => {
            exprset.mk(Expr::ByteConcat(flags.to_raw(), bytes, ExprRef::new(*tail)))
        }
    }
}

#[cfg(test)]
mod tests;
