#!/usr/bin/env python3
"""Build the deterministic Scheme-3 native/mixed structured oracle catalog.

This generator is deliberately data-driven and dependency-free. It checks the
catalog shape and sample uniqueness, but it does not invoke the native parser.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import textwrap
from typing import Any, Iterable

OUT = Path(__file__).with_name("structured_cases.json")
FORMAT = "scheme3-structured-cases-v1"
MIN_SAMPLES_PER_FEATURE = 5
ALLOWED_GRAMMAR_FORMATS = {"regex", "json_schema", "lark", "top_level_json"}
EXPECTED_FEATURES = {
    "regex": {
        "literals", "alternation", "classes", "repetitions", "grouping",
        "anchors", "escapes", "unicode",
    },
    "json_schema": {
        "anyOf", "oneOf", "allOf", "$ref", "const", "enum", "type",
        "items", "prefixItems", "minItems", "maxItems", "properties",
        "additionalProperties", "patternProperties", "required",
        "minProperties", "maxProperties", "minLength", "maxLength", "pattern",
        "format:date-time", "format:time", "format:date", "format:duration",
        "format:email", "format:hostname", "format:ipv4", "format:ipv6",
        "format:uuid", "format:uri", "minimum", "maximum",
        "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
        "x-guidance:compact", "x-guidance:separators",
        "x-guidance:unicode_escapes",
    },
    "json_object": {
        "properties", "required", "additionalProperties", "patternProperties",
        "nesting",
    },
    "choice_enum": {"choices", "enum", "const"},
    "lark": {
        "literals", "alternation", "repetition", "optional", "grouping",
        "regex_terminals", "ignore", "nested_rules", "inline_json",
        "bounded_repetition", "comments",
    },
}

# Entry: (local name, grammar, valid document[, invalid documents]).
Entry = tuple[Any, ...]
CASES: list[dict[str, Any]] = []


def document(value: Any) -> str:
    """Serialize a JSON value without ASCII-folding meaningful Unicode."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def unicode_escapes(*codes: str) -> str:
    """Build literal JSON \\uXXXX sequences without relying on source encoding."""
    return "".join(chr(92) + "u" + code for code in codes)


def lark(source: str) -> str:
    """Normalize indented Lark literals while preserving their content."""
    return textwrap.dedent(source).strip()


def add(category: str, feature: str, grammar_format: str, entries: Iterable[Entry]) -> None:
    """Append one feature group, requiring five distinct valid documents."""
    entries = list(entries)
    assert category in EXPECTED_FEATURES, category
    assert feature in EXPECTED_FEATURES[category], (category, feature)
    assert grammar_format in ALLOWED_GRAMMAR_FORMATS, grammar_format
    assert len(entries) >= MIN_SAMPLES_PER_FEATURE, (category, feature, len(entries))
    documents: set[str] = set()
    local_names: set[str] = set()
    for entry in entries:
        assert len(entry) in (3, 4), (category, feature, entry)
        local_name, grammar, valid = entry[:3]
        invalid = list(entry[3]) if len(entry) == 4 else []
        assert isinstance(local_name, str) and local_name
        assert local_name not in local_names, (category, feature, local_name)
        local_names.add(local_name)
        assert isinstance(valid, str)
        assert valid not in documents, (category, feature, "duplicate valid document", valid)
        documents.add(valid)
        assert isinstance(invalid, list), (category, feature, local_name)
        assert all(isinstance(item, str) for item in invalid)
        assert len(invalid) == len(set(invalid)), (category, feature, local_name)
        assert valid not in invalid, (category, feature, local_name)
        if grammar_format in {"regex", "lark"}:
            assert isinstance(grammar, str) and grammar.strip(), (category, feature)
        else:
            assert isinstance(grammar, (dict, list, str, int, float, bool)) or grammar is None
        case: dict[str, Any] = {
            "category": category,
            "feature": feature,
            "name": f"{category}/{feature}/{local_name}",
            "grammar_format": grammar_format,
            "grammar": grammar,
            "document": valid,
        }
        if invalid:
            case["invalid"] = invalid
        CASES.append(case)


def schemas(feature: str, entries: Iterable[Entry], category: str = "json_schema") -> None:
    add(category, feature, "json_schema", entries)


def regexes(feature: str, entries: Iterable[Entry]) -> None:
    add("regex", feature, "regex", entries)


def larks(feature: str, entries: Iterable[Entry]) -> None:
    add("lark", feature, "lark", entries)


# Regex: Rust-regex-compatible syntax; no lookaround or backreferences.
regexes("literals", [
    ("hello", "hello", "hello", ["hell", "hello!"]),
    ("scheme_version", "Scheme-3", "Scheme-3", ["scheme-3"]),
    ("data_flow", "data-flow", "data-flow", ["dataflow"]),
    ("iso_day", "2026-11-20", "2026-11-20", ["2026/11/20"]),
    ("two_words", "BEGIN END", "BEGIN END", ["BEGINEND"]),
])
regexes("alternation", [
    ("animals", "cat|dog", "dog", ["bird"]),
    ("colors", "red|green|blue", "green", ["yellow"]),
    ("answers", "yes|no|maybe", "maybe", ["perhaps"]),
    ("http_methods", "GET|POST|PUT|DELETE", "POST", ["PATCH"]),
    ("directions", "north|south|east|west", "west", ["up"]),
])
regexes("classes", [
    ("single_letter", "[abc]", "b", ["d", "ab"]),
    ("lowercase_word", "[a-z]+", "hello", ["Hello"]),
    ("non_digits", "[^0-9]+", "abc-XYZ", ["abc1"]),
    ("hex_code", "[A-F0-9]{4}", "BEEF", ["G00D"]),
    ("identifier", "[A-Za-z_][A-Za-z0-9_]*", "_value9", ["9value"]),
])
regexes("repetitions", [
    ("zero_or_more", "ab*", "abbb", ["ac"]),
    ("one_or_more", "ab+", "ab", ["a"]),
    ("optional", "ab?c", "ac", ["abbc"]),
    ("exact_count", "a{3}", "aaa", ["aa"]),
    ("bounded_group", "(ab){2,4}", "ababab", ["ab"]),
])
regexes("grouping", [
    ("repeated_pair", "(ab)+", "abab", ["aba"]),
    ("prefixed_number", "(foo|bar)-[0-9]+", "foo-42", ["baz-42"]),
    ("inner_alternation", "a(bc|de)f", "abcf", ["abf"]),
    ("optional_color_group", "((red|blue) )?flag", "blue flag", ["green flag"]),
    ("grouped_class_repeat", "(x[0-9]){2}", "x1x2", ["x12"]),
])
regexes("anchors", [
    ("whole_literal", "^start$", "start", ["restart"]),
    ("absolute_ascii", r"\Aabc\z", "abc", ["abc\n"]),
    ("whole_word", "^[a-z]+$", "hello", ["hello!"]),
    ("absolute_digits", r"\A[0-9]{3}\z", "123", ["12"]),
    ("anchored_alternation", "^begin-(one|two)-end$", "begin-two-end", ["begin-three-end"]),
])
regexes("escapes", [
    ("decimal_classes", r"\d{3}-\d{2}", "123-45", ["12a-45"]),
    ("word_classes", r"\w+_\w+", "foo_bar9", ["foo-bar"]),
    ("whitespace_class", r"\s+[a-z]+\s+", " \tabc\n", ["abc"]),
    ("escaped_punctuation", r"a\+b\?c", "a+b?c", ["aabb?c"]),
    ("hex_bytes_as_unicode", r"\x41\x42\x43", "ABC", ["ABCD"]),
])
regexes("unicode", [
    ("latin_literal_repeat", "é+", "éé", ["e"]),
    ("greek_range", "[α-ω]+", "λογος", ["abc"]),
    ("unicode_letters", r"\p{L}+", "東京ABC", ["東京123"]),
    ("greek_script", r"\p{Greek}{2,4}", "αβγ", ["abc"]),
    ("emoji_alternation", "🙂|🚀|🌍", "🚀", ["✈️"]),
])

# JSON Schema core keywords and applicators.
schemas("anyOf", [
    ("string_or_integer", {"anyOf": [{"type": "string"}, {"type": "integer"}]}, document("hello"), [document(True), "[]"]),
    ("boolean_or_null", {"anyOf": [{"type": "boolean"}, {"type": "null"}]}, document(True), [document(0), document("true")]),
    ("nonpositive_or_uppercase", {"anyOf": [{"type": "number", "maximum": 0}, {"type": "string", "pattern": "^[A-Z]+$"}]}, document(-3), [document(2), document("Lower")]),
    ("integer_array_or_tagged_object", {"anyOf": [{"type": "array", "items": {"type": "integer"}, "minItems": 1}, {"type": "object", "properties": {"tag": {"type": "string"}}, "required": ["tag"]}]}, document({"tag": "node"}), ["[]", document({})]),
    ("lifecycle_constants", {"anyOf": [{"const": "draft"}, {"const": "published"}, {"const": "archived"}]}, document("published"), [document("deleted")]),
])
# These oneOf branches are provably disjoint, so conversion to anyOf is valid.
schemas("oneOf", [
    ("disjoint_color_constants", {"oneOf": [{"const": "red"}, {"const": "green"}, {"const": "blue"}]}, document("green"), [document("purple")]),
    ("array_and_number_types", {"oneOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "number"}]}, document([1, 2]), [document("1,2")]),
    ("string_and_integer_types", {"oneOf": [{"type": "string"}, {"type": "integer"}]}, document(7), [document(True)]),
    ("null_and_boolean_types", {"oneOf": [{"type": "null"}, {"type": "boolean"}]}, document(None), [document(0)]),
    ("object_and_string_types", {"oneOf": [{"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}, {"type": "string"}]}, document({"x": 1}), [document(1)]),
])
schemas("allOf", [
    ("integer_range_intersection", {"allOf": [{"type": "integer"}, {"minimum": 2}, {"maximum": 8}]}, document(6), [document(1), document(9)]),
    ("string_length_intersection", {"allOf": [{"type": "string"}, {"minLength": 3}, {"maxLength": 5}]}, document("abcd"), [document("ab"), document("abcdef")]),
    ("uppercase_fixed_width", {"allOf": [{"type": "string", "pattern": "^[A-Z]+$"}, {"pattern": "^.{4}$"}]}, document("INFO"), [document("Info"), document("ABC")]),
    ("decimal_step_and_range", {"allOf": [{"type": "number"}, {"multipleOf": 0.5}, {"minimum": 1, "maximum": 3}]}, document(2.5), [document(2.25), document(4)]),
    ("merged_object_properties", {"allOf": [{"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}, {"properties": {"name": {"type": "string"}}, "required": ["name"]}]}, document({"id": 7, "name": "Ada"}), [document({"id": 7})]),
])
schemas("$ref", [
    ("root_definition", {"$ref": "#/$defs/nonempty", "$defs": {"nonempty": {"type": "string", "minLength": 1}}}, document("local"), [document("")]),
    ("property_definition", {"type": "object", "properties": {"id": {"$ref": "#/$defs/positive_id"}}, "required": ["id"], "$defs": {"positive_id": {"type": "integer", "minimum": 1}}}, document({"id": 42}), [document({"id": 0})]),
    ("array_item_definition", {"type": "array", "items": {"$ref": "#/$defs/mode"}, "$defs": {"mode": {"enum": ["read", "write", "append"]}}}, document(["read", "append"]), [document(["delete"])]),
    ("legacy_definitions", {"$ref": "#/definitions/score", "definitions": {"score": {"type": "number", "minimum": 0, "maximum": 10}}}, document(8.5), [document(11)]),
    ("two_local_branches", {"anyOf": [{"$ref": "#/$defs/name"}, {"$ref": "#/$defs/code"}], "$defs": {"name": {"type": "string", "pattern": "^[A-Za-z]+$"}, "code": {"type": "integer", "minimum": 100}}}, document(200), [document("abc-1"), document(99)]),
])
schemas("const", [
    ("string", {"const": "stable"}, document("stable"), [document("unstable")]),
    ("integer", {"const": 42}, document(42), [document(41)]),
    ("decimal", {"const": -1.25}, document(-1.25), [document(1.25)]),
    ("boolean", {"const": True}, document(True), [document(False)]),
    ("null", {"const": None}, document(None), [document("null")]),
])
schemas("enum", [
    ("strings", {"enum": ["red", "green", "blue"]}, document("blue"), [document("cyan")]),
    ("integers", {"enum": [2, 4, 6, 8]}, document(6), [document(7)]),
    ("decimals", {"enum": [0.5, 1.5, 2.5]}, document(1.5), [document(2)]),
    ("mixed_primitives", {"enum": ["auto", 7, False, None]}, document(False), [document(True)]),
    ("array_values", {"enum": [[1, 2], [3], []]}, document([1, 2]), [document([2, 1])]),
])
schemas("type", [
    ("string", {"type": "string"}, document("text"), [document(1)]),
    ("integer", {"type": "integer"}, document(-12), [document(1.5)]),
    ("number", {"type": "number"}, document(3.75), [document("3.75")]),
    ("boolean", {"type": "boolean"}, document(False), [document(0)]),
    ("nullable_string_union", {"type": ["string", "null"]}, document(None), [document(False)]),
])
schemas("items", [
    ("strings", {"type": "array", "items": {"type": "string"}}, document(["a", "b"]), [document(["a", 1])]),
    ("nonnegative_integers", {"type": "array", "items": {"type": "integer", "minimum": 0}}, document([0, 2, 4]), [document([2, -1])]),
    ("booleans", {"type": "array", "items": {"type": "boolean"}}, document([True, False, True]), [document([True, 0])]),
    ("identified_objects", {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}, document([{"id": 1}, {"id": 2}]), [document([{"id": 1}, {}])]),
    ("nullable_strings", {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "null"}]}}, document(["x", None, "y"]), [document(["x", 2])]),
])
schemas("prefixItems", [
    ("name_age_tuple", {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "items": False}, document(["age", 37]), [document([37, "age"])]),
    ("flag_label_null_tuple", {"type": "array", "prefixItems": [{"type": "boolean"}, {"type": "string"}, {"type": "null"}], "items": False}, document([True, "done", None]), [document([True, "done"])]),
    ("coordinate_pair", {"type": "array", "prefixItems": [{"type": "number"}, {"type": "number"}], "items": False}, document([12.5, -4.25]), [document([12.5])]),
    ("typed_prefix_boolean_tail", {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "items": {"type": "boolean"}}, document(["flags", 1, True, False]), [document(["flags", 1, 0])]),
    ("optional_second_prefix", {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "items": False, "minItems": 1}, document(["only"]), ["[]"]),
])
schemas("minItems", [
    ("one_string", {"type": "array", "items": {"type": "string"}, "minItems": 1}, document(["alpha"]), ["[]"]),
    ("two_integers", {"type": "array", "items": {"type": "integer"}, "minItems": 2}, document([3, 4, 5]), [document([3])]),
    ("three_booleans", {"type": "array", "items": {"type": "boolean"}, "minItems": 3}, document([True, False, True]), [document([True, False])]),
    ("one_identified_object", {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}, "minItems": 1}, document([{"id": 1}]), ["[]"]),
    ("two_to_three_numbers", {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 3}, document([1.5, 2.5]), [document([1.5])]),
])
schemas("maxItems", [
    ("empty_only", {"type": "array", "items": {"type": "string"}, "maxItems": 0}, "[]", [document(["x"])]),
    ("one_string", {"type": "array", "items": {"type": "string"}, "maxItems": 1}, document(["one"]), [document(["one", "two"])]),
    ("two_integers", {"type": "array", "items": {"type": "integer"}, "maxItems": 2}, document([1, 2]), [document([1, 2, 3])]),
    ("three_booleans", {"type": "array", "items": {"type": "boolean"}, "maxItems": 3}, document([True]), [document([True, False, True, False])]),
    ("four_nullable_numbers", {"type": "array", "items": {"type": ["number", "null"]}, "maxItems": 4}, document([1, None, 2.5]), [document([1, 2, 3, 4, 5])]),
])
schemas("properties", [
    ("name_and_age", {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"], "additionalProperties": False}, document({"name": "Ada", "age": 36}), [document({"name": "Ada", "age": "36"})]),
    ("active_and_score", {"type": "object", "properties": {"active": {"type": "boolean"}, "score": {"type": "number"}}, "required": ["active", "score"]}, document({"active": True, "score": 9.5}), [document({"active": 1, "score": 9.5})]),
    ("id_and_tags", {"type": "object", "properties": {"id": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["id", "tags"]}, document({"id": 7, "tags": ["new", "local"]}), [document({"id": 7, "tags": ["new", 2]})]),
    ("optional_nickname", {"type": "object", "properties": {"nickname": {"type": "string", "minLength": 1}}, "additionalProperties": False}, document({"nickname": "Ada"}), [document({"nickname": ""})]),
    ("unicode_property_names", {"type": "object", "properties": {"café": {"type": "string"}, "城市": {"type": "string"}}, "required": ["café", "城市"], "additionalProperties": False}, document({"café": "au lait", "城市": "北京"}), [document({"café": "au lait"})]),
])
schemas("additionalProperties", [
    ("forbid_extra", {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "additionalProperties": False}, document({"name": "Ada"}), [document({"name": "Ada", "extra": 1})]),
    ("allow_arbitrary_extra", {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"], "additionalProperties": True}, document({"id": 1, "extra": "free"}), [document({"extra": "free"})]),
    ("string_valued_extra", {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"], "additionalProperties": {"type": "string"}}, document({"id": 1, "note": "ok"}), [document({"id": 1, "note": 2})]),
    ("integer_map", {"type": "object", "additionalProperties": {"type": "integer"}}, document({"a": 1, "b": 2}), [document({"a": "1"})]),
    ("array_valued_extra", {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"], "additionalProperties": {"type": "array", "items": {"type": "number"}}}, document({"id": 1, "scores": [1, 2.5]}), [document({"id": 1, "scores": [1, "2"]})]),
])
schemas("patternProperties", [
    ("x_prefixed_strings", {"type": "object", "patternProperties": {"^x-": {"type": "string"}}}, document({"x-one": "a", "x-two": "b"}), [document({"x-one": 1})]),
    ("numeric_underscored", {"type": "object", "patternProperties": {"^num_": {"type": "integer"}}}, document({"num_a": 1, "num_b": 2}), [document({"num_a": 1.5})]),
    ("disjoint_prefix_types", {"type": "object", "patternProperties": {"^s_": {"type": "string"}, "^n_": {"type": "number"}}}, document({"s_name": "alpha", "n_count": 2}), [document({"s_name": 3})]),
    ("known_id_and_metadata", {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"], "patternProperties": {"^meta:": {"type": "boolean"}}, "additionalProperties": False}, document({"id": 1, "meta:active": True}), [document({"id": 1, "other": True})]),
    ("disjoint_suffix_types", {"type": "object", "patternProperties": {"_name$": {"type": "string"}, "_count$": {"type": "integer"}}}, document({"first_name": "Ada", "item_count": 2}), [document({"item_count": "two"})]),
])
schemas("required", [
    ("name_only", {"type": "object", "properties": {"name": {"type": "string"}, "note": {"type": "string"}}, "required": ["name"]}, document({"name": "Ada"}), [document({"note": "missing name"})]),
    ("id_and_active", {"type": "object", "properties": {"id": {"type": "integer"}, "active": {"type": "boolean"}}, "required": ["id", "active"]}, document({"id": 3, "active": True}), [document({"id": 3})]),
    ("nested_user_name", {"type": "object", "properties": {"user": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}, "required": ["user"]}, document({"user": {"name": "Grace"}}), [document({"user": {}})]),
    ("required_tag_array", {"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}, "minItems": 1}}, "required": ["tags"]}, document({"tags": ["compiler"]}), [document({}), document({"tags": []})]),
    ("boolean_and_null_fields", {"type": "object", "properties": {"ok": {"type": "boolean"}, "missing": {"type": "null"}}, "required": ["ok", "missing"]}, document({"ok": False, "missing": None}), [document({"ok": False})]),
])
# min/maxProperties use maps, or objects whose declared properties are all
# required, matching the documented supported subset.
schemas("minProperties", [
    ("one_string_map_entry", {"type": "object", "additionalProperties": {"type": "string"}, "minProperties": 1}, document({"a": "x"}), ["{}"]),
    ("two_integer_map_entries", {"type": "object", "additionalProperties": {"type": "integer"}, "minProperties": 2}, document({"a": 1, "b": 2}), [document({"a": 1})]),
    ("one_boolean_pattern_entry", {"type": "object", "patternProperties": {"^k_": {"type": "boolean"}}, "additionalProperties": False, "minProperties": 1}, document({"k_ready": True}), ["{}"]),
    ("required_id_plus_extra", {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"], "additionalProperties": {"type": "string"}, "minProperties": 2}, document({"id": 1, "label": "ok"}), [document({"id": 1})]),
    ("three_number_map_entries", {"type": "object", "additionalProperties": {"type": "number"}, "minProperties": 3}, document({"a": 1, "b": 2.5, "c": -3}), [document({"a": 1, "b": 2})]),
])
schemas("maxProperties", [
    ("one_string_map_entry", {"type": "object", "additionalProperties": {"type": "string"}, "maxProperties": 1}, document({"one": "x"}), [document({"one": "x", "two": "y"})]),
    ("two_integer_map_entries", {"type": "object", "additionalProperties": {"type": "integer"}, "maxProperties": 2}, document({"a": 1, "b": 2}), [document({"a": 1, "b": 2, "c": 3})]),
    ("required_id_only", {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"], "additionalProperties": False, "maxProperties": 1}, document({"id": 1}), [document({"id": 1, "extra": 2})]),
    ("three_boolean_pattern_entries", {"type": "object", "patternProperties": {"^x-": {"type": "boolean"}}, "additionalProperties": False, "maxProperties": 3}, document({"x-a": True, "x-b": False}), [document({"x-a": True, "x-b": True, "x-c": False, "x-d": True})]),
    ("required_id_plus_note", {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"], "additionalProperties": {"type": "string"}, "maxProperties": 2}, document({"id": 7, "note": "ok"}), [document({"id": 7, "note": "ok", "extra": "no"})]),
])
schemas("minLength", [
    ("nonempty", {"type": "string", "minLength": 1}, document("a"), [document("")]),
    ("three_ascii", {"type": "string", "minLength": 3}, document("abc"), [document("ab")]),
    ("two_unicode_scalars", {"type": "string", "minLength": 2}, document("é猫"), [document("猫")]),
    ("five_letters", {"type": "string", "minLength": 5, "pattern": "^[A-Za-z]+$"}, document("hello"), [document("four")]),
    ("exactly_four_digits", {"type": "string", "minLength": 4, "maxLength": 4, "pattern": "^[0-9]+$"}, document("2026"), [document("123")]),
])
schemas("maxLength", [
    ("empty_string", {"type": "string", "maxLength": 0}, document(""), [document("x")]),
    ("single_character", {"type": "string", "maxLength": 1}, document("x"), [document("xy")]),
    ("three_unicode_scalars", {"type": "string", "maxLength": 3}, document("é猫"), [document("é猫abc")]),
    ("five_letters", {"type": "string", "maxLength": 5}, document("hello"), [document("worlds")]),
    ("eight_alphanumerics", {"type": "string", "maxLength": 8, "pattern": "^[A-Za-z0-9]*$"}, document("abc123"), [document("abc123456")]),
])
schemas("pattern", [
    ("capitalized_name", {"type": "string", "pattern": "^[A-Z][a-z]+$"}, document("Ada"), [document("ada"), document("ADA")]),
    ("year_month", {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}$"}, document("2026-11"), [document("2026/11")]),
    ("snake_case", {"type": "string", "pattern": "^[a-z]+(_[a-z]+)*$"}, document("hello_world"), [document("HelloWorld")]),
    ("two_letters_three_digits", {"type": "string", "pattern": "^[A-Z]{2}[0-9]{3}$"}, document("AB123"), [document("ABC123")]),
    ("unicode_words", {"type": "string", "pattern": r"^[\p{L}]+( [\p{L}]+)*$"}, document("北京 上海"), [document("北京 2026")]),
])

# Each format is its own feature and has five independently meaningful values.
FORMAT_SAMPLES = {
    "date-time": [("utc", "2024-01-02T03:04:05Z"), ("positive_offset", "2023-06-15T12:30:00+02:00"), ("negative_offset", "2022-12-31T23:59:59-05:00"), ("leap_day_fraction", "2024-02-29T00:00:00.123Z"), ("microseconds", "2019-07-01T08:15:30.123456+00:00")],
    "time": [("midnight_utc", "00:00:00Z"), ("last_second", "23:59:59Z"), ("positive_offset", "12:34:56+02:30"), ("fractional", "01:02:03.456Z"), ("negative_offset", "15:16:17-04:00")],
    "date": [("leap_day", "2024-02-29"), ("new_year", "2023-01-01"), ("century_end", "1999-12-31"), ("leap_century", "2000-06-15"), ("november_day", "2025-11-20")],
    "duration": [("full_date_time", "P3Y6M4DT12H30M5S"), ("one_day", "P1D"), ("hours_minutes", "PT2H30M"), ("weeks", "P2W"), ("seconds", "PT45S")],
    "email": [("simple", "ada@example.com"), ("dotted_local", "first.last@sub.example.org"), ("plus_tag", "user+tag@example.co.uk"), ("single_label_domain", "x@localhost"), ("ipv4_domain_literal", "admin@[192.168.1.10]")],
    "hostname": [("dns_name", "example.com"), ("localhost", "localhost"), ("single_letter", "a"), ("hyphenated_labels", "sub-domain.example.org"), ("punycode", "xn--bcher-kva.example")],
    "ipv4": [("unspecified", "0.0.0.0"), ("loopback", "127.0.0.1"), ("private_network", "192.168.1.10"), ("public_dns", "8.8.8.8"), ("broadcast", "255.255.255.255")],
    "ipv6": [("unspecified", "::"), ("loopback", "::1"), ("documentation_compressed", "2001:db8::1"), ("documentation_full", "2001:0db8:85a3:0000:0000:8a2e:0370:7334"), ("link_local", "fe80::1")],
    "uuid": [("v4_example", "550e8400-e29b-41d4-a716-446655440000"), ("v1_example", "6ba7b810-9dad-11d1-80b4-00c04fd430c8"), ("rfc_example", "123e4567-e89b-12d3-a456-426614174000"), ("nil", "00000000-0000-0000-0000-000000000000"), ("max", "ffffffff-ffff-ffff-ffff-ffffffffffff")],
    "uri": [("https_query_fragment", "https://example.com/path?x=1#frag"), ("urn", "urn:isbn:0451450523"), ("mailto", "mailto:ada@example.com"), ("file", "file:///tmp/data.txt"), ("ipv6_authority", "https://[2001:db8::1]:8443/a%20b")],
}
FORMAT_INVALID = {
    "date-time": "2024-01-02 03:04:05Z", "time": "25:00:00Z",
    "date": "2023-02-31", "duration": "2 days", "email": "not-an-email",
    "hostname": "-bad.example", "ipv4": "256.1.1.1", "ipv6": "2001:::1",
    "uuid": "550e8400e29b41d4a716446655440000", "uri": "not a uri",
}
for format_name, samples in FORMAT_SAMPLES.items():
    schemas(f"format:{format_name}", [
        (name, {"type": "string", "format": format_name}, document(value), [document(FORMAT_INVALID[format_name])])
        for name, value in samples
    ])

schemas("minimum", [
    ("zero_integer", {"type": "integer", "minimum": 0}, document(0), [document(-1)]),
    ("negative_decimal", {"type": "number", "minimum": -2.5}, document(-2.5), [document(-2.75)]),
    ("ten_integer", {"type": "integer", "minimum": 10}, document(12), [document(9)]),
    ("positive_tenth", {"type": "number", "minimum": 0.1}, document(0.2), [document(0.05)]),
    ("million", {"type": "integer", "minimum": 1_000_000}, document(1_000_001), [document(999_999)]),
])
schemas("maximum", [
    ("one_hundred", {"type": "integer", "maximum": 100}, document(100), [document(101)]),
    ("zero", {"type": "number", "maximum": 0}, document(-1), [document(0.5)]),
    ("negative_decimal", {"type": "number", "maximum": -1.5}, document(-2.0), [document(-1)]),
    ("four_digits", {"type": "integer", "maximum": 9999}, document(9998), [document(10000)]),
    ("three_quarters", {"type": "number", "maximum": 0.75}, document(0.5), [document(1)]),
])
schemas("exclusiveMinimum", [
    ("positive_integer", {"type": "integer", "exclusiveMinimum": 0}, document(1), [document(0)]),
    ("above_negative_one", {"type": "number", "exclusiveMinimum": -1}, document(0), [document(-1)]),
    ("above_two_point_five", {"type": "number", "exclusiveMinimum": 2.5}, document(2.75), [document(2.5)]),
    ("above_ten_integer", {"type": "integer", "exclusiveMinimum": 10}, document(11), [document(10)]),
    ("above_negative_half", {"type": "number", "exclusiveMinimum": -0.5}, document(0.25), [document(-0.5)]),
])
schemas("exclusiveMaximum", [
    ("below_ten_integer", {"type": "integer", "exclusiveMaximum": 10}, document(9), [document(10)]),
    ("below_zero", {"type": "number", "exclusiveMaximum": 0}, document(-0.5), [document(0)]),
    ("below_negative_two", {"type": "number", "exclusiveMaximum": -2}, document(-2.5), [document(-2)]),
    ("below_one_hundred", {"type": "integer", "exclusiveMaximum": 100}, document(99), [document(100)]),
    ("below_three_quarters", {"type": "number", "exclusiveMaximum": 0.75}, document(0.5), [document(0.75)]),
])
schemas("multipleOf", [
    ("integer_threes", {"type": "integer", "multipleOf": 3}, document(9), [document(10)]),
    ("decimal_halves", {"type": "number", "multipleOf": 0.5}, document(2.5), [document(2.25)]),
    ("negative_tens", {"type": "integer", "multipleOf": 10}, document(-20), [document(-15)]),
    ("decimal_tenths", {"type": "number", "multipleOf": 0.1}, document(1.2), [document(1.25)]),
    ("zero_is_seven_multiple", {"type": "integer", "multipleOf": 7}, document(0), [document(1)]),
])
schemas("x-guidance:compact", [
    ("object_two_numbers", {"x-guidance": {"whitespace_flexible": False}, "type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"], "additionalProperties": False}, '{"a":1,"b":2}', ['{"a": 1, "b": 2}']),
    ("integer_array", {"x-guidance": {"whitespace_flexible": False}, "type": "array", "items": {"type": "integer"}}, "[1,2,3]", ["[1, 2,3]"]),
    ("nested_user", {"x-guidance": {"whitespace_flexible": False}, "type": "object", "properties": {"user": {"type": "object", "properties": {"name": {"type": "string"}, "active": {"type": "boolean"}}, "required": ["name", "active"], "additionalProperties": False}}, "required": ["user"], "additionalProperties": False}, '{"user":{"name":"Ada","active":true}}', ['{"user": {"name":"Ada","active":true}}']),
    ("root_string", {"x-guidance": {"whitespace_flexible": False}, "type": "string"}, '"compact"', [' "compact"']),
    ("object_with_array", {"x-guidance": {"whitespace_flexible": False}, "type": "object", "properties": {"items": {"type": "array", "items": {"type": "integer"}}, "ok": {"type": "boolean"}}, "required": ["items", "ok"], "additionalProperties": False}, '{"items":[1,2],"ok":false}', ['{"items": [1,2],"ok":false}']),
])
schemas("x-guidance:separators", [
    ("two_space_comma_colon", {"x-guidance": {"item_separator": r"\s{0,2},\s{0,2}", "key_separator": r"\s{0,2}:\s{0,2}", "whitespace_flexible": False}, "type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"], "additionalProperties": False}, '{"a": 1, "b":2}', ['{"a":1,   "b":2}']),
    ("semicolon_equals", {"x-guidance": {"item_separator": ";", "key_separator": "=", "whitespace_flexible": False}, "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"], "additionalProperties": False}, '{"a"=1;"b"=2}', ['{"a":1,"b":2}']),
    ("semicolon_array", {"x-guidance": {"item_separator": r"\s*;\s*", "whitespace_flexible": False}, "type": "array", "items": {"type": "integer"}}, "[1; 2;3]", ["[1,2,3]"]),
    ("newline_comma_tab_colon", {"x-guidance": {"item_separator": r",\n?", "key_separator": r":\t?", "whitespace_flexible": False}, "type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["x", "y"], "additionalProperties": False}, '{"x":\t1,\n"y":2}', ['{"x": 1,"y":2}']),
    ("pipe_array", {"x-guidance": {"item_separator": r"\s*\|\s*", "whitespace_flexible": False}, "type": "array", "items": {"type": "string"}, "minItems": 2}, '["a" | "b"|"c"]', ['["a","b","c"]']),
])
schemas("x-guidance:unicode_escapes", [
    ("printable_latin_escape", {"x-guidance": {"json_allow_general_unicode_escapes": True}, "type": "string"}, '"caf' + unicode_escapes("00e9") + '"', [r'"bad\u12G4"']),
    ("escaped_key_and_value", {"x-guidance": {"json_allow_general_unicode_escapes": True}, "type": "object", "additionalProperties": {"type": "string"}}, '{"' + unicode_escapes("0061") + '":"' + unicode_escapes("00e9") + '"}', ['{"a":1}']),
    ("surrogate_pair_one_character", {"x-guidance": {"json_allow_general_unicode_escapes": True}, "type": "string", "minLength": 1, "maxLength": 1}, '"' + unicode_escapes("D83D", "DE00") + '"', ['"😀😀"', '"' + unicode_escapes("D83D") + '"']),
    ("named_and_general_escapes", {"x-guidance": {"json_allow_general_unicode_escapes": True}, "type": "string"}, '"line\\n' + unicode_escapes("4e2d", "6587") + '"', [r'"line\x0A中文"']),
    ("plain_unicode_when_u_disabled", {"x-guidance": {"json_allowed_escapes": 'nrbtf\\"', "json_allow_general_unicode_escapes": True}, "type": "string"}, document("café中文"), [r'"caf\u00e9"']),
])

# JSON-object-focused cases (also consumed as native JSON Schema grammars).
schemas("properties", [
    ("product_fields", {"type": "object", "properties": {"sku": {"type": "string"}, "price": {"type": "number"}}, "required": ["sku", "price"], "additionalProperties": False}, document({"sku": "A-1", "price": 9.99}), [document({"sku": "A-1", "price": "9.99"})]),
    ("account_fields", {"type": "object", "properties": {"login": {"type": "string"}, "enabled": {"type": "boolean"}}, "required": ["login", "enabled"]}, document({"login": "ada", "enabled": True}), [document({"login": "ada", "enabled": 1})]),
    ("measurement_fields", {"type": "object", "properties": {"unit": {"enum": ["m", "cm", "mm"]}, "value": {"type": "number"}}, "required": ["unit", "value"]}, document({"unit": "cm", "value": 12.5}), [document({"unit": "inch", "value": 12.5})]),
    ("optional_description", {"type": "object", "properties": {"description": {"type": "string", "maxLength": 20}}, "additionalProperties": False}, document({"description": "short note"}), [document({"description": "this description is much too long"})]),
    ("unicode_object_fields", {"type": "object", "properties": {"名前": {"type": "string"}, "年齢": {"type": "integer", "minimum": 0}}, "required": ["名前", "年齢"], "additionalProperties": False}, document({"名前": "葵", "年齢": 8}), [document({"名前": "葵", "年齢": -1})]),
], category="json_object")
schemas("required", [
    ("required_title", {"type": "object", "properties": {"title": {"type": "string"}, "subtitle": {"type": "string"}}, "required": ["title"]}, document({"title": "Report"}), [document({"subtitle": "missing title"})]),
    ("required_coordinates", {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"], "additionalProperties": False}, document({"x": 1.5, "y": -2}), [document({"x": 1.5})]),
    ("required_nested_profile", {"type": "object", "properties": {"profile": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}, "required": ["profile"]}, document({"profile": {"id": 10}}), [document({"profile": {}})]),
    ("required_nonempty_roles", {"type": "object", "properties": {"roles": {"type": "array", "items": {"type": "string"}, "minItems": 1}}, "required": ["roles"]}, document({"roles": ["admin", "author"]}), [document({"roles": []})]),
    ("required_status_and_error", {"type": "object", "properties": {"status": {"const": "error"}, "error": {"type": "string"}}, "required": ["status", "error"]}, document({"status": "error", "error": "failed"}), [document({"status": "error"})]),
], category="json_object")
schemas("additionalProperties", [
    ("closed_event", {"type": "object", "properties": {"kind": {"type": "string"}}, "required": ["kind"], "additionalProperties": False}, document({"kind": "start"}), [document({"kind": "start", "time": 1})]),
    ("open_event", {"type": "object", "properties": {"kind": {"type": "string"}}, "required": ["kind"], "additionalProperties": True}, document({"kind": "start", "time": 1}), [document({"time": 1})]),
    ("boolean_labels", {"type": "object", "additionalProperties": {"type": "boolean"}}, document({"visible": True, "enabled": False}), [document({"visible": "yes"})]),
    ("named_object_extras", {"type": "object", "properties": {"version": {"type": "integer"}}, "required": ["version"], "additionalProperties": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}, document({"version": 1, "component": {"name": "parser"}}), [document({"version": 1, "component": {}})]),
    ("null_or_string_extras", {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"], "additionalProperties": {"type": ["string", "null"]}}, document({"id": "x", "note": None, "label": "ok"}), [document({"id": "x", "note": 4})]),
], category="json_object")
schemas("patternProperties", [
    ("dash_metadata", {"type": "object", "patternProperties": {"^meta-": {"type": "string"}}, "additionalProperties": False}, document({"meta-author": "Ada", "meta-date": "2026"}), [document({"meta-author": 1})]),
    ("count_prefix", {"type": "object", "patternProperties": {"^count[0-9]+$": {"type": "integer", "minimum": 0}}}, document({"count1": 2, "count20": 5}), [document({"count1": -1})]),
    ("flag_and_text_disjoint", {"type": "object", "patternProperties": {"^flag_": {"type": "boolean"}, "^text_": {"type": "string"}}}, document({"flag_on": True, "text_label": "hello"}), [document({"flag_on": "true"})]),
    ("known_name_and_attributes", {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "patternProperties": {"^attr:": {"type": "number"}}, "additionalProperties": False}, document({"name": "node", "attr:weight": 1.5}), [document({"name": "node", "weight": 1.5})]),
    ("json_and_xml_suffixes", {"type": "object", "patternProperties": {r"\.json$": {"type": "string"}, r"\.xml$": {"type": "string", "pattern": "^<.*>$"}}}, document({"data.json": "{}", "data.xml": "<root/>"}), [document({"data.xml": "root"})]),
], category="json_object")
schemas("nesting", [
    ("nested_user", {"type": "object", "properties": {"user": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "additionalProperties": False}}, "required": ["user"], "additionalProperties": False}, document({"user": {"name": "Ada"}}), [document({"user": {}})]),
    ("order_item_array", {"type": "object", "properties": {"order": {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {"sku": {"type": "string"}, "qty": {"type": "integer", "minimum": 1}}, "required": ["sku", "qty"]}}}, "required": ["items"]}}, "required": ["order"]}, document({"order": {"items": [{"sku": "A", "qty": 2}]}}), [document({"order": {"items": [{"sku": "A", "qty": 0}]}})]),
    ("three_level_config", {"type": "object", "properties": {"service": {"type": "object", "properties": {"http": {"type": "object", "properties": {"port": {"type": "integer", "minimum": 1, "maximum": 65535}}, "required": ["port"]}}, "required": ["http"]}}, "required": ["service"]}, document({"service": {"http": {"port": 8080}}}), [document({"service": {"http": {"port": 0}}})]),
    ("nested_parent_child", {"type": "object", "properties": {"parent": {"type": "object", "properties": {"child": {"type": "object", "properties": {"value": {"type": ["string", "null"]}}, "required": ["value"]}}, "required": ["child"]}}, "required": ["parent"]}, document({"parent": {"child": {"value": None}}}), [document({"parent": {"child": {}}})]),
    ("matrix_in_object", {"type": "object", "properties": {"matrix": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}, "minItems": 1}}, "required": ["matrix"], "additionalProperties": False}, document({"matrix": [[1, 2], [3.5, 4]]}), [document({"matrix": [[1, 2, 3]]})]),
], category="json_object")

# Choice and enum/const coverage across JSON value types.
schemas("choices", [
    ("color_choice", {"anyOf": [{"const": "red"}, {"const": "blue"}, {"const": "green"}]}, document("blue"), [document("orange")]),
    ("small_integer_choice", {"anyOf": [{"const": 1}, {"const": 2}, {"const": 3}]}, document(3), [document(4)]),
    ("boolean_choice", {"anyOf": [{"const": True}, {"const": False}]}, document(False), [document(0)]),
    ("null_or_none_word", {"anyOf": [{"const": None}, {"const": "none"}]}, document(None), [document("null")]),
    ("array_choice", {"anyOf": [{"const": [1, 2]}, {"const": [3, 4]}]}, document([1, 2]), [document([2, 1])]),
], category="choice_enum")
schemas("enum", [
    ("workflow_strings", {"enum": ["draft", "review", "done"]}, document("review"), [document("blocked")]),
    ("port_integers", {"enum": [80, 443, 8080]}, document(443), [document(22)]),
    ("ratio_numbers", {"enum": [0.25, 0.5, 1.0]}, document(0.5), [document(0.75)]),
    ("booleans", {"enum": [True, False]}, document(True), [document(None)]),
    ("mixed_with_object", {"enum": ["auto", 7, None, {"mode": "manual"}]}, document({"mode": "manual"}), [document({"mode": "auto"})]),
], category="choice_enum")
schemas("const", [
    ("constant_string", {"const": "fixed"}, document("fixed"), [document("other")]),
    ("constant_integer", {"const": -7}, document(-7), [document(7)]),
    ("constant_number", {"const": 3.125}, document(3.125), [document(3.12)]),
    ("constant_boolean", {"const": False}, document(False), [document(True)]),
    ("constant_object", {"const": {"kind": "origin", "value": [0, 0]}}, document({"kind": "origin", "value": [0, 0]}), [document({"kind": "origin", "value": [1, 0]})]),
], category="choice_enum")

# Lark grammars: supported rule, terminal, ignore, and inline-JSON syntax.
larks("literals", [
    ("hello", 'start: "hello"', "hello", ["hell"]),
    ("begin_colon_end", 'start: "BEGIN" ":" "END"', "BEGIN:END", ["BEGIN END"]),
    ("unicode_literal", 'start: "café"', "café", ["cafe"]),
    ("newline_escape", r'start: "line\n"', "line\n", ["line"]),
    ("emoji", 'start: "🙂"', "🙂", ["🚀"]),
])
larks("alternation", [
    ("animal_rule", 'start: "cat" | "dog"', "dog", ["bird"]),
    ("color_nested_rule", 'start: color "\\n"\ncolor: "red" | "green" | "blue"', "green\n", ["yellow\n"]),
    ("http_method", 'start: method " /"\nmethod: "GET" | "POST"', "POST /", ["PATCH /"]),
    ("grouped_sizes", 'start: ("small" | "large") " coffee"', "large coffee", ["medium coffee"]),
    ("answer_terminal", 'start: ANSWER\nANSWER: "yes" | "no"', "yes", ["maybe"]),
])
larks("repetition", [
    ("zero_or_more_ha", 'start: "ha"*', "hahaha", ["ha!"]),
    ("one_or_more_ab", 'start: "ab"+', "ababab", ["a"]),
    ("repeated_nested_item", 'start: item*\nitem: "x"', "xxx", ["xy"]),
    ("group_plus", 'start: ("a" "b")+', "abab", ["abba"]),
    ("comma_name_list", 'start: NAME ("," NAME)*\nNAME: /[A-Za-z]+/', "Ada,Grace,Linus", ["Ada,"]),
])
larks("optional", [
    ("optional_color_value", 'start: "color" ":" ["red"]', "color:red", ["color:blue"]),
    ("optional_version_fraction", 'start: "v" /[0-9]+/ ("." /[0-9]+/)?', "v1.2", ["v1."]),
    ("optional_sign", 'start: "signed " "-"? DIGITS\nDIGITS: /[0-9]+/', "signed -42", ["signed +42"]),
    ("optional_id_suffix", 'start: "row" ("[" ID "]")?\nID: /[A-Z]+/', "row[ABC]", ["row[abc]"]),
    ("optional_greeting_name", 'start: greeting (" " NAME)? "!"\ngreeting: "hello" | "hi"\nNAME: /[A-Za-z]+/', "hi Ada!", ["hi 42!"]),
])
larks("grouping", [
    ("grouped_alternation", 'start: ("ab" | "cd") "!"', "cd!", ["ef!"]),
    ("grouped_assignment", 'start: "item" ("=" ("name" | "id"))', "item=name", ["item=value"]),
    ("group_exact_repeat", 'start: (("a" "b") | ("c" "d")){2}', "abcd", ["ab"]),
    ("grouped_comma_tail", 'start: "sum(" NUMBER ("," NUMBER)* ")"\nNUMBER: /[0-9]+/', "sum(1,2,3)", ["sum(1,)"]),
    ("repeated_bracket_group", 'start: ("[" ("a" | "b") "]")+', "[a][b][a]", ["[ab]"]),
])
larks("regex_terminals", [
    ("identifier", 'start: ID\nID: /[a-z][a-z0-9_]*/', "user_1", ["1user"]),
    ("json_style_integer", 'start: NUMBER\nNUMBER: /-?(0|[1-9][0-9]*)/', "-42", ["01"]),
    ("hex_color", 'start: COLOR\nCOLOR: /#[0-9A-Fa-f]{6}/', "#A1b2C3", ["#12345"]),
    ("unicode_words", 'start: WORD (" " WORD)*\nWORD: /\\p{L}+/', "Ada 東京", ["Ada 123"]),
    ("date_and_time_terminals", 'start: DATE " " TIME\nDATE: /[0-9]{4}-[0-9]{2}-[0-9]{2}/\nTIME: /[0-2][0-9]:[0-5][0-9]/', "2026-11-20 17:59", ["2026/11/20 17:59"]),
])
larks("ignore", [
    ("spaces_and_tabs", lark(r'''
        start: "BEGIN " NAME ": " NUMBER "!"
        NAME: /[A-Z][A-Za-z0-9_]+/
        NUMBER: /[0-9]+/
        %ignore /[\t ]+/
    '''), "BEGIN A9: \t42!", ["BEGIN 9A: 42!"]),
    ("json_layout_whitespace", lark(r'''
        start: "{" "a" ":" "1" "}"
        %ignore /[ \n\r]+/
    '''), "{\n a : 1\r}", ["{a:2}"]),
    ("hash_comment_and_whitespace", lark(r'''
        start: "a" "b"
        COMMENT: /#[^\n]*/
        %ignore COMMENT
        %ignore /[ \t\r\n]+/
    '''), "a # comment\n b", ["a # comment\n c"]),
    ("variable_horizontal_space", lark(r'''
        start: "x" "y" "z"
        %ignore / +/
    '''), "x y  z", ["x\ty z"]),
    ("arithmetic_space", lark(r'''
        start: NUMBER "+" NUMBER
        NUMBER: /[0-9]+/
        %ignore /[ \t]+/
    '''), "1\t+  2", ["1 + + 2"]),
])
larks("nested_rules", [
    ("addition_expression", 'start: expr\nexpr: term "+" term | term\nterm: NUMBER\nNUMBER: /[0-9]+/', "1+2", ["1+*2"]),
    ("parenthesized_expression", 'start: expr\nexpr: NUMBER | "(" expr ")"\nNUMBER: /[0-9]+/', "((7))", ["(7"]),
    ("object_and_pair_rules", 'start: json_object\njson_object: "{" member "}"\nmember: NAME ":" NUMBER\nNAME: /[a-z]+/\nNUMBER: /[0-9]+/', '{a:1}', ['{a:}']),
    ("sentence_rules", 'start: sentence\nsentence: subject " " verb " " object\nsubject: "the cat" | "the dog"\nverb: "eats" | "sees"\nobject: "fish" | "bird"', "the cat eats fish", ["the cat fish"]),
    ("recursive_list", 'start: value\nvalue: NUMBER | "[" list "]"\nlist: value ("," value)*\nNUMBER: /[0-9]+/', "[1,[2,3],4]", ["[1,[]]"]),
])
larks("inline_json", [
    ("object_payload", 'start: %json {"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false}', '{"name":"Ada"}', ['{"name":1}']),
    ("prefixed_tool_call", 'start: "call:" payload\npayload: %json {"type":"object","properties":{"tool":{"const":"ping"}},"required":["tool"],"additionalProperties":false}', 'call:{"tool":"ping"}', ['call:{"tool":"pong"}']),
    ("primitive_anyof", 'start: %json {"anyOf":[{"type":"string"},{"type":"integer"}]}', "42", ["true"]),
    ("integer_array", 'start: %json {"type":"array","items":{"type":"integer"},"minItems":1}', "[1,2,3]", ["[]"]),
    ("prefixed_nested_object", 'start: "payload=" %json {"type":"object","properties":{"user":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]},"ok":{"type":"boolean"}},"required":["user","ok"],"additionalProperties":false}', 'payload={"user":{"id":7},"ok":true}', ['payload={"user":{},"ok":true}']),
])
larks("bounded_repetition", [
    ("two_to_four_a", 'start: "a"{2,4}', "aaa", ["a"]),
    ("exact_three_digits", 'start: DIGIT{3}\nDIGIT: /[0-9]/', "123", ["12"]),
    ("one_to_three_rule_items", 'start: item{1,3}\nitem: "x"', "xx", ["xxxx"]),
    ("exact_two_ab", 'start: ("ab"){2}', "abab", ["ab"]),
    ("two_to_three_mixed_items", 'start: ("x" | "yz"){2,3}', "xyzyz", ["x"]),
])
larks("comments", [
    ("slash_header_and_trailing", '// grammar purpose: literal alpha\nstart: "alpha" // accepted terminator', "alpha", ["beta"]),
    ("hash_header_and_trailing", '# hash comments are supported\nstart: "beta" # trailing note', "beta", ["alpha"]),
    ("comments_between_rules", lark('''
        // The outer rule delegates to a terminal.
        start: VALUE
        # VALUE is deliberately uppercase.
        VALUE: /[a-z]+/ // one lexeme
    '''), "gamma", ["123"]),
    ("comment_inside_alternation", lark('''
        start: mode "!"
        // Each branch remains a literal.
        mode: "on"  # enabled
            | "off" // disabled
    '''), "off!", ["unknown!"]),
    ("double_slash_in_comment_text", 'start: "delta" // URL text // is only a grammar comment', "delta", ["delta // URL text"]),
])


def canonical_grammar(grammar: Any) -> str:
    if isinstance(grammar, str):
        return grammar
    return json.dumps(grammar, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def validate_catalog(cases: list[dict[str, Any]]) -> Counter[tuple[str, str]]:
    """Fail closed on shape, coverage, or uniqueness regressions."""
    assert cases
    counts: Counter[tuple[str, str]] = Counter()
    names: set[str] = set()
    signatures: set[tuple[str, str, str, str]] = set()
    observed_features: dict[str, set[str]] = {}
    required_case_keys = {"category", "feature", "name", "grammar_format", "grammar", "document"}
    for case in cases:
        assert set(case) in (required_case_keys, required_case_keys | {"invalid"})
        category = case["category"]
        feature = case["feature"]
        observed_features.setdefault(category, set()).add(feature)
        assert feature in EXPECTED_FEATURES[category]
        assert case["grammar_format"] in ALLOWED_GRAMMAR_FORMATS
        assert case["name"] not in names, case["name"]
        names.add(case["name"])
        assert isinstance(case["document"], str)
        signature = (category, case["grammar_format"], canonical_grammar(case["grammar"]), case["document"])
        assert signature not in signatures, ("duplicate case", case["name"])
        signatures.add(signature)
        invalid = case.get("invalid", [])
        assert isinstance(invalid, list)
        assert all(isinstance(item, str) for item in invalid)
        assert case["document"] not in invalid
        counts[(category, feature)] += 1
    assert observed_features == EXPECTED_FEATURES, (observed_features, EXPECTED_FEATURES)
    for key in EXPECTED_FEATURES:
        for feature in EXPECTED_FEATURES[key]:
            assert counts[(key, feature)] >= MIN_SAMPLES_PER_FEATURE, (key, feature)
    assert not ({"ebnf", "structural_tag"} & set(observed_features))
    return counts


def main() -> None:
    counts = validate_catalog(CASES)
    payload = {"format": FORMAT, "cases": CASES}
    rendered = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with OUT.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(rendered)
    invalid_counts = Counter(
        (case["category"], case["feature"])
        for case in CASES for _ in case.get("invalid", [])
    )
    category_counts = Counter(case["category"] for case in CASES)
    for category in EXPECTED_FEATURES:
        for feature in sorted(EXPECTED_FEATURES[category]):
            key = (category, feature)
            print(f"{category}/{feature}: {counts[key]} valid, {invalid_counts[key]} invalid")
        print(f"{category} subtotal: {category_counts[category]} valid")
    print(f"TOTAL: {len(CASES)} valid cases across {len(counts)} features; {sum(invalid_counts.values())} invalid documents")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
