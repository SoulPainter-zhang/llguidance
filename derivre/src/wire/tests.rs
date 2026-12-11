use std::collections::BTreeSet;

use super::*;
use crate::{RegexAst, RegexBuilder};

fn flags(nullable: bool, positive: bool) -> WireExprFlags {
    WireExprFlags { nullable, positive }
}

fn sample_builder() -> (RegexBuilder, Vec<ExprRef>) {
    let mut builder = RegexBuilder::new();
    builder.utf8(false).unicode(false);
    let empty = builder.mk(&RegexAst::EmptyString).unwrap();
    let no_match = builder.mk(&RegexAst::NoMatch).unwrap();
    let byte = builder.mk(&RegexAst::Byte(b'x')).unwrap();
    let mut words = vec![0; 8];
    crate::ast::byteset_set(&mut words, b'b' as usize);
    crate::ast::byteset_set(&mut words, b'c' as usize);
    let byte_set = builder.mk(&RegexAst::ByteSet(words)).unwrap();
    let remainder = builder.mk(&RegexAst::MultipleOf(7, 2)).unwrap();
    let lookahead = builder
        .mk(&RegexAst::LookAhead(Box::new(RegexAst::ByteLiteral(
            b"yz".to_vec(),
        ))))
        .unwrap();
    let not = builder
        .mk(&RegexAst::Not(Box::new(RegexAst::ExprRef(byte_set))))
        .unwrap();
    let repeat = builder
        .mk(&RegexAst::Repeat(Box::new(RegexAst::ExprRef(byte)), 2, 4))
        .unwrap();
    let concat = builder
        .mk(&RegexAst::Concat(vec![
            RegexAst::ExprRef(repeat),
            RegexAst::ExprRef(not),
        ]))
        .unwrap();
    let or = builder
        .mk(&RegexAst::Or(vec![
            RegexAst::ExprRef(concat),
            RegexAst::ExprRef(lookahead),
            RegexAst::ExprRef(remainder),
        ]))
        .unwrap();
    let and = builder
        .mk(&RegexAst::And(vec![
            RegexAst::ExprRef(or),
            RegexAst::ExprRef(not),
        ]))
        .unwrap();
    let byte_concat = builder.mk(&RegexAst::ByteLiteral(b"ab".to_vec())).unwrap();
    let roots = vec![
        empty,
        no_match,
        byte,
        byte_set,
        remainder,
        lookahead,
        not,
        repeat,
        concat,
        or,
        and,
        byte_concat,
    ];
    (builder, roots)
}

fn round_trip(builder: &RegexBuilder) -> (RegexBuilderWire, RegexBuilder) {
    let wire = builder.export_wire();
    let json = serde_json::to_string(&wire).unwrap();
    let decoded: RegexBuilderWire = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, wire);
    let imported = RegexBuilder::from_wire(&decoded).unwrap();
    (wire, imported)
}

fn append_expr(wire: &mut RegexBuilderWire, expr: WireExpr) -> u32 {
    let id = u32::try_from(wire.nodes.len() + 1).unwrap();
    wire.nodes.push(WireNode { id, expr });
    id
}

fn expect_error(wire: &RegexBuilderWire, message: &str) {
    let error = RegexBuilder::from_wire(wire)
        .err()
        .expect("wire import should fail");
    assert!(
        error.to_string().contains(message),
        "expected error containing {message:?}, got {error:#}"
    );
}

#[test]
fn all_variants_survive_serde_and_exact_reexport() {
    let (builder, _) = sample_builder();
    let (wire, imported) = round_trip(&builder);
    let variants: BTreeSet<&'static str> = wire
        .nodes
        .iter()
        .map(|node| match node.expr {
            WireExpr::EmptyString {} => "EmptyString",
            WireExpr::NoMatch {} => "NoMatch",
            WireExpr::Byte { .. } => "Byte",
            WireExpr::ByteSet { .. } => "ByteSet",
            WireExpr::RemainderIs { .. } => "RemainderIs",
            WireExpr::Lookahead { .. } => "Lookahead",
            WireExpr::Not { .. } => "Not",
            WireExpr::Repeat { .. } => "Repeat",
            WireExpr::Concat { .. } => "Concat",
            WireExpr::Or { .. } => "Or",
            WireExpr::And { .. } => "And",
            WireExpr::ByteConcat { .. } => "ByteConcat",
        })
        .collect();
    let expected: BTreeSet<_> = [
        "EmptyString",
        "NoMatch",
        "Byte",
        "ByteSet",
        "RemainderIs",
        "Lookahead",
        "Not",
        "Repeat",
        "Concat",
        "Or",
        "And",
        "ByteConcat",
    ]
    .into_iter()
    .collect();
    assert_eq!(variants, expected);
    assert_eq!(imported.export_wire(), wire);
    assert_eq!(imported.exprset().len(), builder.exprset().len());
}

#[test]
fn root_ids_and_matching_semantics_are_preserved() {
    let (builder, roots) = sample_builder();
    let (_, imported) = round_trip(&builder);
    let inputs: &[&[u8]] = &[
        b"", b"x", b"xx", b"xxx", b"xxxx", b"xxxxx", b"b", b"c", b"d", b"ab", b"yz", b"0", b"1",
        b"7", b"14", b"1.40", b"2.10", b"xxb", b"xxbyz", b"\xff",
    ];
    for &root in &roots {
        let mut before = builder.to_regex(root);
        let mut after = imported.to_regex(root);
        for input in inputs {
            assert_eq!(
                before.lookahead_len_bytes(input),
                after.lookahead_len_bytes(input),
                "root {root:?}, input {input:?}"
            );
        }
    }
}

#[test]
fn conjugated_digit_alphabet_is_preserved() {
    let mut builder = RegexBuilder::new();
    let root = builder.mk(&RegexAst::MultipleOf(7, 2)).unwrap();
    let mut forward: Vec<u8> = (0..=255).collect();
    forward.swap(b'0' as usize, b'1' as usize);
    forward.swap(b'.' as usize, b';' as usize);
    let forward: &[u8; 256] = forward.as_slice().try_into().unwrap();
    let (conjugated, roots) = builder.conjugate_bytes(&[root], forward).unwrap();
    let (wire, imported) = round_trip(&conjugated);
    assert_eq!(wire.digits, *b"1023456789");
    assert_eq!(wire.digit_dot, b';');
    assert_eq!(imported.export_wire(), wire);

    let mut before = conjugated.to_regex(roots[0]);
    let mut after = imported.to_regex(roots[0]);
    for input in [b"0".as_slice(), b"1", b"7", b"0;70", b"1;40"] {
        assert_eq!(
            before.lookahead_len_bytes(input),
            after.lookahead_len_bytes(input)
        );
    }
}

#[test]
fn import_resets_parser_and_unicode_caches() {
    let mut source = RegexBuilder::new();
    source.mk_regex(r"\w+").unwrap();
    assert!(!source.exprset().unicode_cache.is_empty());
    let (_, mut imported) = round_trip(&source);
    assert!(imported.exprset().unicode_cache.is_empty());
    assert!(!imported.exprset().any_unicode.is_valid());
    assert!(!imported.exprset().any_unicode_star.is_valid());
    assert!(!imported.exprset().any_unicode_non_nl.is_valid());
    // This pattern is accepted only when both UTF-8 and Unicode are disabled.
    imported.mk_regex(r"(?-u:\xFF)").unwrap();
}

#[test]
fn rejects_format_version_alphabet_and_unknown_fields() {
    let mut wire = RegexBuilder::new().export_wire();
    wire.format = "other".to_string();
    expect_error(&wire, "format");

    let mut wire = RegexBuilder::new().export_wire();
    wire.version += 1;
    expect_error(&wire, "version");

    let mut wire = RegexBuilder::new().export_wire();
    wire.alphabet_size = 255;
    expect_error(&wire, "alphabet size");

    let wire = RegexBuilder::new().export_wire();
    let mut value = serde_json::to_value(&wire).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .insert("deriv_cache".to_string(), serde_json::json!({}));
    assert!(serde_json::from_value::<RegexBuilderWire>(value).is_err());

    let mut value = serde_json::to_value(&wire).unwrap();
    value.as_object_mut().unwrap()["nodes"][0]["expr"]
        .as_object_mut()
        .unwrap()
        .insert("unexpected".to_string(), serde_json::json!(true));
    assert!(serde_json::from_value::<RegexBuilderWire>(value).is_err());
}

#[test]
fn rejects_invalid_digit_alphabet() {
    let mut wire = RegexBuilder::new().export_wire();
    wire.digits[7] = wire.digits[3];
    expect_error(&wire, "digits must be distinct");

    let mut wire = RegexBuilder::new().export_wire();
    wire.digit_dot = wire.digits[4];
    expect_error(&wire, "digit_dot must differ");
}

#[test]
fn rejects_duplicate_missing_and_nondefault_nodes() {
    let mut wire = RegexBuilder::new().export_wire();
    wire.nodes[1].id = 1;
    expect_error(&wire, "unique, contiguous");

    let (builder, _) = sample_builder();
    let mut wire = builder.export_wire();
    wire.nodes.remove(6);
    expect_error(&wire, "unique, contiguous");

    let mut wire = RegexBuilder::new().export_wire();
    wire.nodes.clear();
    expect_error(&wire, "missing predefined");

    let mut wire = RegexBuilder::new().export_wire();
    wire.nodes[0].expr = WireExpr::NoMatch {};
    expect_error(&wire, "predefined");

    let mut wire = RegexBuilder::new().export_wire();
    append_expr(&mut wire, WireExpr::EmptyString {});
    expect_error(&wire, "duplicate expression");
}

#[test]
fn rejects_invalid_and_forward_references() {
    for reference in [0, 6, 7] {
        let mut wire = RegexBuilder::new().export_wire();
        append_expr(
            &mut wire,
            WireExpr::Not {
                flags: flags(false, false),
                expr: reference,
            },
        );
        expect_error(
            &wire,
            if reference == 0 {
                "ExprRef(0)"
            } else {
                "reference"
            },
        );
    }

    let mut wire = RegexBuilder::new().export_wire();
    append_expr(
        &mut wire,
        WireExpr::Concat {
            flags: flags(false, false),
            args: [1, 6],
        },
    );
    expect_error(&wire, "forward or self");
}

#[test]
fn rejects_invalid_node_shapes_and_flags() {
    let mut wire = RegexBuilder::new().export_wire();
    append_expr(&mut wire, WireExpr::ByteSet { words: vec![0; 7] });
    expect_error(&wire, "ByteSet");

    for length in [0, ExprRef::MAX_BYTE_CONCAT + 1] {
        let mut wire = RegexBuilder::new().export_wire();
        append_expr(
            &mut wire,
            WireExpr::ByteConcat {
                flags: flags(false, true),
                bytes: vec![b'a'; length],
                tail: 1,
            },
        );
        expect_error(&wire, "ByteConcat length");
    }

    let mut wire = RegexBuilder::new().export_wire();
    append_expr(
        &mut wire,
        WireExpr::Repeat {
            flags: flags(false, true),
            expr: 3,
            min: 3,
            max: 2,
        },
    );
    expect_error(&wire, "repeat range");

    let mut wire = RegexBuilder::new().export_wire();
    append_expr(
        &mut wire,
        WireExpr::RemainderIs {
            divisor: 0,
            remainder: 0,
            scale: 0,
            fractional_part: false,
        },
    );
    expect_error(&wire, "zero divisor");

    let mut wire = RegexBuilder::new().export_wire();
    append_expr(
        &mut wire,
        WireExpr::Or {
            flags: flags(false, true),
            args: vec![3],
        },
    );
    expect_error(&wire, "fewer than two");

    let mut wire = RegexBuilder::new().export_wire();
    append_expr(
        &mut wire,
        WireExpr::Not {
            flags: flags(true, false),
            expr: 1,
        },
    );
    expect_error(&wire, "nullable=true but positive=false");

    let mut wire = RegexBuilder::new().export_wire();
    append_expr(
        &mut wire,
        WireExpr::Not {
            flags: flags(false, false),
            expr: 3,
        },
    );
    expect_error(&wire, "expected (nullable=true, positive=true)");
}

#[test]
fn rejects_node_and_argument_limits() {
    let wire = RegexBuilder::new().export_wire();
    let limits = WireLimits {
        max_nodes: wire.nodes.len() - 1,
        ..WireLimits::default()
    };
    let error = RegexBuilder::from_wire_with_limits(&wire, limits)
        .err()
        .expect("wire import should fail");
    assert!(error.to_string().contains("node count"));

    let (builder, _) = sample_builder();
    let wire = builder.export_wire();
    let limits = WireLimits {
        max_args: 1,
        ..WireLimits::default()
    };
    let error = RegexBuilder::from_wire_with_limits(&wire, limits)
        .err()
        .expect("wire import should fail");
    assert!(error.to_string().contains("argument count"));
}
