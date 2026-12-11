#!/usr/bin/env python3
"""Append real EBNF/GBNF and StructTag frontend cases to the core catalog."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATALOG = HERE / "structured_cases.json"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gbnf = load_module("scheme3_gbnf_to_lark", ROOT / "python/llguidance/gbnf_to_lark.py")
struct = load_module("scheme3_struct_tag", ROOT / "python/llguidance/_struct_tag.py")
StructTag = struct.StructTag


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def ebnf_case(feature: str, index: int, source: str, document: str, invalid=None):
    # Keep the compact tables readable while emitting actual GBNF assignments.
    source = re.sub(r"(?<!\S)([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(?!=)", r"\1 ::= ", source)
    source = re.sub(r"\s+(?=[A-Za-z_][A-Za-z0-9_-]*\s*::=)", "\n", source)
    return {
        "category": "ebnf",
        "feature": feature,
        "name": f"{feature}_{index}",
        "source_format": "ebnf_gbnf_any_to_lark",
        "source_grammar": source,
        "grammar_format": "lark",
        "grammar": gbnf.any_to_lark(source),
        "document": document,
        "invalid": invalid or [],
    }


def structural_case(feature, index, tags, document, events=None, assume_special=True, invalid=None):
    grammar = StructTag.to_grammar(tags, assume_special=assume_special)
    result = {
        "category": "structural_tag",
        "feature": feature,
        "name": f"{feature}_{index}",
        "source_format": "python_StructTag_to_grammar",
        "source_spec": {
            "assume_special": assume_special,
            "tags": [
                {"trigger": t.trigger, "begin": t.begin, "grammar": t.grammar, "end": t.end}
                for t in tags
            ],
        },
        "grammar_format": "top_level_json" if grammar.lstrip().startswith("{") else "lark",
        "grammar": json.loads(grammar) if grammar.lstrip().startswith("{") else grammar,
        "document": document,
        "invalid": invalid or [],
    }
    if events is not None:
        result["events"] = events
    return result


def build_ebnf():
    groups = {
        "literal_sequence": [
            ('root = "hello"', "hello", "hallo"),
            ('root = "A" "B" "C"', "ABC", "AB"),
            ('root = "{" "x" ":" "1" "}"', '{x:1}', '{x:2}'),
            ('root = "中文" "-" "é"', '中文-é', '中文-'),
            ('root = "line\\n" "end"', 'line\nend', 'lineend'),
        ],
        "alternation": [
            ('root = "red" | "green" | "blue"', "green", "yellow"),
            ('root = "cat" | "dog"', "dog", "cow"),
            ('root = "a" | "ab" | "abc"', "ab", "abcd"),
            ('root = "yes" | "no" | "maybe"', "maybe", "unknown"),
            ('root = "左" | "右" | "中"', "右", "上"),
        ],
        "optional": [
            ('root = "a" "b"? "c"', "ac", "abbc"),
            ('root = "-"? [0-9]+', "-42", "--42"),
            ('root = "x" "y"? "z"?', "xz", "xyzx"),
            ('root = "<"? "name" ">"?', "<name", "<<name"),
            ('root = "color" ("=" ("red" | "blue"))?', "color=blue", "color=green"),
        ],
        "repetition": [
            ('root = "a"* "b"', "aaab", "aaa"),
            ('root = "a"+ "b"', "ab", "b"),
            ('root = ("ab")+ "!"', "ababab!", "ab"),
            ('root = [0-9]+ "." [0-9]*', "12.5", ".5"),
            ('root = ("x" | "y")* "end"', "xyyxend", "xyyx"),
        ],
        "grouping": [
            ('root = ("ab" | "cd") "!"', "cd!", "ce!"),
            ('root = "a" ("b" "c" | "d") "e"', "abce", "abe"),
            ('root = ("-"? [0-9]+) ("." [0-9]+)?', "-12.5", "-."),
            ('root = (("x" | "y") "0")+', "x0y0x0", "x0y"),
            ('root = ("(" root_inner ")") root_inner = "a" | "b"', "(b)", "(c)"),
        ],
        "bounded_repetition": [
            ('root = "a"{2,4}', "aaa", "a"),
            ('root = "x"{3}', "xxx", "xx"),
            ('root = [0-9]{2} "-" [0-9]{2}', "12-34", "1-34"),
            ('root = ("ab"){1,3} "!"', "abab!", "!"),
            ('root = "z"{0,2} "q"', "zzq", "zzzq"),
        ],
        "character_class": [
            ('root = [0-9]+', "90210", "12a"),
            ('root = [a-z] [A-Z] [0-9]', "aZ9", "a99"),
            ('root = [^0-9]+', "abcXYZ", "abc1"),
            ('root = [A-F0-9]{4}', "BEEF", "G000"),
            ('root = [_a-z] [_a-z0-9]*', "_value9", "9value"),
        ],
        "nested_rules": [
            ('root = pair pair = "{" key ":" value "}" key = "a" | "b" value = [0-9]+', '{a:12}', '{c:12}'),
            ('root = word "=" number word = "width" | "height" number = [0-9]+', 'height=120', 'depth=120'),
            ('root = "BEGIN " name " " digits " END" name = [A-Z] [a-z]+ digits = [0-9]+', 'BEGIN Alice 42 END', 'BEGIN alice 42 END'),
            ('root = item ("," item)* item = "x" | "y" | "z"', 'x,y,z,x', 'x,w'),
            ('root = sign? digits digits = [0-9]+ sign = "+" | "-"', '-42', '+x'),
        ],
        "comments_and_escapes": [
            ('# leading comment\nroot = "a" "b" # trailing comment', 'ab', 'ac'),
            ('root = "quote\\\""', 'quote"', 'quote'),
            ('root = "tab\\tvalue"', 'tab\tvalue', 'tabvalue'),
            ('root = "slash\\\\" "end"', 'slash\\end', 'slashend'),
            ('root = "snowman \\u2603"', 'snowman ☃', 'snowman'),
        ],
        "start_autodetect": [
            ('start ::= "a" | "b"', 'b', 'c'),
            ('start ::= [0-9]+', '123', 'x'),
            ('start ::= "x" ("y" | "z")', 'xz', 'xx'),
            ('start ::= "hello" " " "world"', 'hello world', 'hello'),
            ('start ::= "{" [a-z]+ "}"', '{abc}', '{}'),
        ],
        "recursion": [
            ('root = expr expr = "x" | "(" expr ")"', '(((x)))', '((x)'),
            ('root = list list = "a" | "a" "," list', 'a,a,a', 'a,'),
            ('root = tree tree = "0" | "[" tree " " tree "]"', '[[0 0] [0 0]]', '[0 0'),
            ('root = expr expr = "n" | "(" expr "+" expr ")"', '((n+n)+(n+n))', '(n+)'),
            ('root = block block = "{" [a-z]* "}" | "{" block "}"', '{{a}}', '{{a}'),
        ],
    }
    cases = []
    for feature, samples in groups.items():
        assert len(samples) == 5
        for index, (source, document, invalid) in enumerate(samples):
            # A few comments/escapes examples intentionally use concrete accepted
            # documents; native validation below remains the authority.
            cases.append(ebnf_case(feature, index, source, document, [invalid]))
    return cases


JSON_SCHEMAS = [
    ({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}, {"city": "Paris"}),
    ({"type": "array", "items": {"type": "integer"}, "minItems": 1}, [1, 2, 3]),
    ({"type": "object", "properties": {"n": {"type": "integer", "multipleOf": 3}}, "required": ["n"]}, {"n": 12}),
    ({"enum": ["red", "green", "blue"]}, "green"),
    ({"type": "object", "properties": {"ok": {"type": "boolean"}, "name": {"type": "string"}}, "required": ["ok", "name"]}, {"ok": True, "name": "中文"}),
]

LARK_BODIES = [
    'start: "A" /[0-9]+/',
    'start: "{" /[a-z]+/ "}"',
    'start: ("x" | "y")+ "!"',
    'start: /[0-9]{2}/ "-" /[0-9]{2}/',
    'start: "值=" /[0-9]+/',
]


def build_structural():
    cases = []
    for index, (schema, value) in enumerate(JSON_SCHEMAS):
        body = compact(value)
        tag = StructTag(trigger="<tool", begin=f"<tool=fn{index}>", grammar=schema, end="</tool>")
        document = f"prefix{index}<tool=fn{index}>{body}</tool>suffix"
        cases.append(structural_case("lazy_json", index, [tag], document, assume_special=False,
                                     invalid=[f"prefix<tool=fn{index}>null</tool>"]))

        special = StructTag(trigger="<|python_tag|>", begin=f"<|python_tag|>CALL{index}:", grammar=schema, end=";")
        ordinary = f"CALL{index}:{body};tail"
        events = [257, ordinary]
        cases.append(structural_case("special_json", index, [special], f"<|python_tag|>{ordinary}", events=events))

        lark = LARK_BODIES[index]
        lazy_tag = StructTag(trigger="<calc", begin=f"<calc={index}>", grammar=lark, end="</calc>")
        lark_docs = ["A42", "{abc}", "xyx!", "12-34", "值=9"]
        cases.append(structural_case("lazy_lark", index, [lazy_tag],
                                     f"text<calc={index}>{lark_docs[index]}</calc>done", assume_special=False))

        special_tag = StructTag(trigger="<think>", begin=f"<think>ARG{index}=", grammar=lark, end="</think>")
        ordinary = f"ARG{index}={lark_docs[index]}</think>"
        cases.append(structural_case("special_lark", index, [special_tag], f"<think>{ordinary}",
                                     events=[259, ordinary]))

        first = StructTag(trigger="<a", begin=f"<a{index}>", grammar=schema, end="</a>")
        second = StructTag(trigger="<b", begin=f"<b{index}>", grammar={"type": "string", "pattern": "^[a-z]+$"}, end="</b>")
        multi_doc = f"lead<a{index}>{body}</a>middle<b{index}>\"abc\"</b>end"
        cases.append(structural_case("multiple_tags", index, [first, second], multi_doc, assume_special=False))

        free_tag = StructTag(trigger="<data", begin=f"<data{index}>", grammar={"type": "string"}, end="</data>")
        free_doc = f"自由文本{index} é\n<data{index}>\"hello 世界\"</data>tail 😀 {index}"
        cases.append(structural_case("free_text", index, [free_tag], free_doc, assume_special=False))

        # Only the trigger is a special event. An end spelling such as <|end|>
        # remains ordinary bytes in StructTag's generated grammar.
        end_tag = StructTag(trigger="<|python_tag|>", begin="<|python_tag|>", grammar={"type": "integer"}, end="<|end|>")
        ordinary = f"{index - 2}<|end|>"
        cases.append(structural_case("literal_vs_event", index, [end_tag], f"<|python_tag|>{ordinary}",
                                     events=[257, ordinary], invalid=["x<|end|>"]))

        lookalike = f"ordinary {index} <|python_tag|> text <|end|>"
        cases.append(structural_case("ordinary_control_lookalike", index, [end_tag], lookalike))
        literal_tag = StructTag(trigger="<|python_tag|>", begin="<|python_tag|>", grammar={"type": "string"}, end="<|end|>")
        literal_doc = f"<|python_tag|>\"literal {index}\"<|end|>"
        cases.append(structural_case("literal_trigger_mode", index, [literal_tag], literal_doc,
                                     assume_special=False, invalid=["<|python_tag|>1<|end|>"]))
    return cases


def main():
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    cases = [case for case in data["cases"] if case["category"] not in ("ebnf", "structural_tag")]
    cases.extend(build_ebnf())
    cases.extend(build_structural())
    counts = Counter((case["category"], case["feature"]) for case in cases)
    deficient = {f"{k[0]}/{k[1]}": v for k, v in counts.items() if v < 5}
    if deficient:
        raise AssertionError(deficient)
    ids = [(case["category"], case["feature"], case["name"]) for case in cases]
    if len(ids) != len(set(ids)):
        raise AssertionError("duplicate case IDs")
    data["cases"] = cases
    data["frontend_generator"] = "generate_frontend_cases.py"
    CATALOG.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = Counter(case["category"] for case in cases)
    print(json.dumps({"cases": len(cases), "categories": summary,
                      "ebnf": sum(c["category"] == "ebnf" for c in cases),
                      "structural_tag": sum(c["category"] == "structural_tag" for c in cases)},
                     ensure_ascii=False, default=dict))


if __name__ == "__main__":
    main()
