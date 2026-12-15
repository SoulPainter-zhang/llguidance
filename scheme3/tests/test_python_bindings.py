#!/usr/bin/env python3
"""Real-artifact integration tests for the Scheme-3 Python production bindings."""

import base64
import json
import os
from pathlib import Path
import unittest

from llguidance import (
    LLMatcher,
    LLParserLimits,
    LLScheme3Env,
    LLTokenizer,
    prepare_scheme3_grammar,
)
try:
    from mixed_tokenizer.runtime import MixedTokenizer
except ImportError as error:
    MixedTokenizer = None
    MIXED_TOKENIZER_IMPORT_ERROR = error


ROOT = Path(
    os.environ.get(
        "SCHEME3_TEST_ARTIFACTS",
        "/home/administrator/Constrained-Decoding2/mixed-tokenizer/artifacts/t03",
    )
)
SOURCE = ROOT / "source-qwen38-27b" / "tokenizer.json"
BASE_PROFILES = ("P4", "P6")
EXTRA_PROFILES = ("P7", "P8", "P9", "P10")
_extra_root = os.environ.get("SCHEME3_EXTRA_ARTIFACTS")
EXTRA_ROOT = Path(_extra_root) if _extra_root else None
PROFILES = BASE_PROFILES + (EXTRA_PROFILES if EXTRA_ROOT else ())
VOCAB_SIZE = 248320


def profile_paths(profile):
    if profile in BASE_PROFILES:
        base = ROOT / "e2e" / profile
        return (
            base / "service" / "tokenizer" / "mixed_tokenizer.json",
            base / "trusted-bundle" / "trusted" / "byte_permutation.json",
        )
    if EXTRA_ROOT is None:
        raise unittest.SkipTest(f"SCHEME3_EXTRA_ARTIFACTS is required for {profile}")
    base = EXTRA_ROOT / profile / "trusted-bundle"
    return (
        base / "runtime" / "mixed_tokenizer.json",
        base / "trusted" / "byte_permutation.json",
    )


def allowed(bitmask, token_id):
    offset = (token_id // 32) * 4
    word = int.from_bytes(bitmask[offset : offset + 4], "little")
    return bool(word & (1 << (token_id % 32)))


class PythonBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if MixedTokenizer is None:
            raise unittest.SkipTest(
                f"mixed-tokenizer test dependency is unavailable: {MIXED_TOKENIZER_IMPORT_ERROR}"
            )
        required = [SOURCE]
        for profile in PROFILES:
            required.extend(profile_paths(profile))
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise unittest.SkipTest(f"real Scheme-3 fixtures are unavailable: {missing}")

        cls.native_source = SOURCE.read_bytes()
        cls.native = LLTokenizer(
            str(SOURCE), n_vocab=VOCAB_SIZE, eos_token=[248046, 248044]
        )
        cls.grammar = LLMatcher.grammar_from_json_schema(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "pattern": "^[A-Za-z0-9 é中文-]+$"},
                    "code": {"type": "string", "pattern": "^[a-z0-9\\\\\\\"\\n-]+$"},
                    "n": {"type": "number", "multipleOf": 3},
                },
                "required": ["name", "code", "n"],
                "additionalProperties": False,
            }
        )
        cls.document = '{"name":"Aé中文-9","code":"a0\\n\\\\\\"","n":12}'
        cls.fixtures = {}
        for profile in PROFILES:
            artifact_path, mapping_path = profile_paths(profile)
            artifact = artifact_path.read_bytes()
            mapping = json.loads(mapping_path.read_text())
            permutation = base64.b64decode(mapping["table_base64"], validate=True)
            prepared = prepare_scheme3_grammar(
                cls.grammar, cls.native_source, artifact, permutation
            )
            cls.fixtures[profile] = {
                "artifact": artifact,
                "permutation": permutation,
                "prepared": prepared,
                "runtime": MixedTokenizer.from_file(artifact_path),
                "env": LLScheme3Env(artifact),
            }

    def token_history(self, profile):
        fixture = self.fixtures[profile]
        table = fixture["permutation"]
        mixed = self.document.encode("utf-8").translate(table)
        return fixture["runtime"].encode_segment(mixed)

    def assert_real_profile_behavior(self, profile, use_template=False):
        fixture = self.fixtures[profile]
        tokens = self.token_history(profile)
        if use_template:
            template = fixture["env"].create_runtime_template(fixture["prepared"])
            matcher = template.create_matcher()
        else:
            matcher = fixture["env"].create_matcher(fixture["prepared"])
        one_shot = LLMatcher.from_scheme3(fixture["artifact"], fixture["prepared"])
        self.assertEqual(matcher.compute_bitmask(), one_shot.compute_bitmask())
        self.assertFalse(matcher.is_error(), matcher.get_error())
        self.assertEqual(matcher.validate_tokens(tokens), len(tokens))
        self.assertFalse(matcher.is_accepting())

        for index, token in enumerate(tokens):
            bitmask = matcher.compute_bitmask()
            self.assertEqual(len(bitmask), VOCAB_SIZE // 32 * 4)
            self.assertTrue(
                allowed(bitmask, token),
                f"{profile}: token {token} at prefix {index} is masked",
            )
            self.assertTrue(matcher.consume_token(token))
            self.assertFalse(matcher.is_error(), matcher.get_error())
        self.assertTrue(matcher.is_accepting())
        stopped = matcher.deep_copy()
        self.assertTrue(allowed(stopped.compute_bitmask(), 248044))
        self.assertTrue(stopped.consume_token(248044))
        self.assertTrue(stopped.is_stopped())

        self.assertTrue(matcher.rollback(1))
        self.assertFalse(matcher.is_accepting())
        self.assertTrue(allowed(matcher.compute_bitmask(), tokens[-1]))
        self.assertTrue(matcher.consume_token(tokens[-1]))
        self.assertTrue(matcher.is_accepting())

        self.assertTrue(matcher.reset())
        self.assertFalse(matcher.is_accepting())
        prefix = max(1, len(tokens) // 2)
        self.assertTrue(matcher.consume_tokens(tokens[:prefix]))
        copied = matcher.deep_copy()
        self.assertTrue(matcher.consume_tokens(tokens[prefix:]))
        self.assertTrue(copied.consume_tokens(tokens[prefix:]))
        self.assertTrue(matcher.is_accepting())
        self.assertTrue(copied.is_accepting())

        self.assertTrue(matcher.reset())
        self.assertTrue(matcher.consume_tokens(tokens))
        self.assertTrue(matcher.is_accepting())

    def test_real_p4_p6_mask_consume_validate_reset_rollback_and_copy(self):
        for profile in BASE_PROFILES:
            with self.subTest(profile=profile):
                self.assert_real_profile_behavior(profile)

    def test_real_p7_p10_mask_consume_validate_reset_rollback_and_copy(self):
        if EXTRA_ROOT is None:
            self.skipTest("SCHEME3_EXTRA_ARTIFACTS is required for P7-P10")
        for profile in EXTRA_PROFILES:
            with self.subTest(profile=profile):
                self.assert_real_profile_behavior(profile)

    def test_real_p4_p6_runtime_template_mask_reset_rollback_and_copy(self):
        for profile in BASE_PROFILES:
            with self.subTest(profile=profile):
                self.assert_real_profile_behavior(profile, use_template=True)

    def test_relaxed_prototype_format_apis_and_request_isolation(self):
        fixture = self.fixtures["P4"]
        trusted = LLScheme3Env.trusted_native(
            fixture["artifact"], self.native_source, fixture["permutation"]
        )
        relaxed = trusted.prepare_relaxed_grammar(self.grammar)
        document = json.loads(relaxed)
        self.assertEqual(
            document["format"], "llguidance-mixed-relaxed-prepared-grammar-v1"
        )
        self.assertEqual(
            base64.b64decode(document["guidance"]["forced_state_map"], validate=True),
            b"FSM3\x00\x00\x00\x00",
        )
        self.assertEqual(document["guidance"]["direct_state_map"], [])
        self.assertEqual(document["guidance"]["collector_visited_states"], 0)
        self.assertEqual(document["guidance"]["collector_clone_pairs"], 0)
        with self.assertRaisesRegex(ValueError, "exact matcher API rejects relaxed"):
            fixture["env"].create_runtime_template(relaxed)
        with self.assertRaisesRegex(ValueError, "exact matcher API rejects relaxed"):
            fixture["env"].create_matcher(relaxed)
        with self.assertRaisesRegex(ValueError, "exact matcher API rejects relaxed"):
            LLMatcher.from_scheme3(fixture["artifact"], relaxed)
        with self.assertRaisesRegex(ValueError, "relaxed matcher API requires relaxed"):
            fixture["env"].create_relaxed_runtime_template(fixture["prepared"])
        with self.assertRaisesRegex(ValueError, "relaxed matcher API requires relaxed"):
            fixture["env"].create_relaxed_matcher(fixture["prepared"])

        template = fixture["env"].create_relaxed_runtime_template(relaxed)
        matcher = template.create_matcher()
        independent = template.create_matcher()
        one_shot = fixture["env"].create_relaxed_matcher(relaxed)
        initial = matcher.compute_bitmask()
        self.assertEqual(independent.compute_bitmask(), initial)
        self.assertEqual(one_shot.compute_bitmask(), initial)
        tokens = self.token_history("P4")
        for index, token in enumerate(tokens):
            bitmask = matcher.compute_bitmask()
            self.assertTrue(allowed(bitmask, token), f"relaxed token {index} masked")
            self.assertTrue(matcher.consume_token(token))
            self.assertFalse(matcher.is_error(), matcher.get_error())
            self.assertEqual(independent.compute_bitmask(), initial)
        self.assertTrue(matcher.is_accepting())
        self.assertTrue(allowed(matcher.compute_bitmask(), 248044))
        self.assertTrue(matcher.consume_token(248044))
        self.assertTrue(matcher.is_stopped())
        self.assertTrue(matcher.rollback(1))
        self.assertTrue(matcher.reset())
        self.assertEqual(matcher.compute_bitmask(), initial)
        for token in tokens:
            self.assertTrue(one_shot.consume_token(token))
        self.assertTrue(one_shot.is_accepting())
        self.assertTrue(one_shot.rollback(1))
        self.assertFalse(one_shot.is_accepting())
        self.assertTrue(allowed(one_shot.compute_bitmask(), tokens[-1]))
        self.assertTrue(one_shot.consume_token(tokens[-1]))
        self.assertTrue(one_shot.is_accepting())

        added = json.loads(self.native_source)["added_tokens"]
        special = next(entry["content"] for entry in added if entry.get("content"))
        direct = LLMatcher.grammar_from_lark(f"start: {json.dumps(special)}")
        with self.assertRaisesRegex(ValueError, "excludes direct/special tokens"):
            trusted.prepare_relaxed_grammar(direct)

    def test_runtime_template_matchers_do_not_share_parser_state(self):
        fixture = self.fixtures["P4"]
        template = fixture["env"].create_runtime_template(fixture["prepared"])
        first = template.create_matcher()
        second = template.create_matcher()
        initial = first.compute_bitmask()
        self.assertEqual(second.compute_bitmask(), initial)
        tokens = self.token_history("P4")
        self.assertTrue(first.consume_token(tokens[0]))
        self.assertNotEqual(first.compute_bitmask(), initial)
        self.assertEqual(second.compute_bitmask(), initial)
        third = template.create_matcher()
        self.assertEqual(third.compute_bitmask(), initial)

    def test_trusted_native_binding_is_reusable_and_byte_identical(self):
        fixture = self.fixtures["P4"]
        env = LLScheme3Env.trusted_native(
            fixture["artifact"], self.native_source, fixture["permutation"]
        )
        first = env.prepare_grammar(self.grammar)
        second = env.prepare_grammar(self.grammar)
        self.assertEqual(first, fixture["prepared"])
        self.assertEqual(second, fixture["prepared"])
        template = env.create_runtime_template(first)
        matcher = template.create_matcher()
        self.assertFalse(matcher.is_error(), matcher.get_error())
        self.assertTrue(matcher.consume_tokens(self.token_history("P4")))
        self.assertTrue(matcher.is_accepting())

    def test_p5_model_slicer_reuse_across_constraints_and_semantics(self):
        fixture = self.fixtures["P4"]
        other = LLMatcher.grammar_from_json_schema(
            {
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "required": ["value"],
                "additionalProperties": False,
            }
        )
        trusted = LLScheme3Env.trusted_native(
            fixture["artifact"], self.native_source, fixture["permutation"]
        )
        exact_a = trusted.prepare_grammar(self.grammar)
        exact_b = trusted.prepare_grammar(other)
        relaxed_a = trusted.prepare_relaxed_grammar(self.grammar)
        relaxed_b = trusted.prepare_relaxed_grammar(other)
        self.assertNotEqual(exact_a, exact_b)
        self.assertNotEqual(relaxed_a, relaxed_b)
        self.assertEqual(exact_a, fixture["prepared"])
        self.assertEqual(
            exact_b,
            prepare_scheme3_grammar(
                other, self.native_source, fixture["artifact"], fixture["permutation"]
            ),
        )
        documents = [json.loads(raw) for raw in (exact_a, exact_b, relaxed_a, relaxed_b)]
        wires = [document["grammar"]["slicer"] for document in documents]
        for wire in wires[1:]:
            self.assertEqual(wire, wires[0])
        # Relaxed uses the same immutable model slicer but a distinct semantics
        # cache key and deliberately empty exact forced/direct tables.
        self.assertEqual(documents[2]["grammar"], documents[0]["grammar"])
        self.assertEqual(documents[3]["grammar"], documents[1]["grammar"])
        for document in documents[2:]:
            self.assertEqual(
                base64.b64decode(
                    document["guidance"]["forced_state_map"], validate=True
                ),
                b"FSM3\x00\x00\x00\x00",
            )
            self.assertEqual(document["guidance"]["direct_state_map"], [])

        histories = [
            self.token_history("P4"),
            fixture["runtime"].encode_segment(
                b'{"value":7}'.translate(fixture["permutation"])
            ),
        ]
        env = LLScheme3Env(fixture["artifact"])
        exact = [
            env.create_runtime_template(raw).create_matcher()
            for raw in (exact_a, exact_b)
        ]
        exact_reference = [
            LLMatcher.from_scheme3(fixture["artifact"], raw)
            for raw in (exact_a, exact_b)
        ]
        relaxed = [
            env.create_relaxed_runtime_template(raw).create_matcher()
            for raw in (relaxed_a, relaxed_b)
        ]
        # Independent deployed environments prevent the reference matchers from
        # sharing the cache under test. Existing exact templates must also remain
        # valid after the bounded cache switches to relaxed semantics.
        relaxed_reference = [
            LLScheme3Env(fixture["artifact"]).create_relaxed_matcher(raw)
            for raw in (relaxed_a, relaxed_b)
        ]
        for index in range(max(map(len, histories))):
            for lane, history in enumerate(histories):
                if index >= len(history):
                    continue
                token = history[index]
                for matchers, references in (
                    (exact, exact_reference),
                    (relaxed, relaxed_reference),
                ):
                    actual = matchers[lane].compute_bitmask()
                    expected = references[lane].compute_bitmask()
                    self.assertEqual(actual, expected, (lane, index))
                    self.assertTrue(allowed(actual, token), (lane, index, token))
                    self.assertTrue(matchers[lane].consume_token(token))
                    self.assertTrue(references[lane].consume_token(token))
        for matchers in (exact, exact_reference, relaxed, relaxed_reference):
            for matcher in matchers:
                self.assertFalse(matcher.is_error(), matcher.get_error())
                self.assertTrue(matcher.is_accepting())

    def test_reusable_deployed_env_is_canonical_free_and_independent(self):
        fixture = self.fixtures["P4"]
        env = fixture["env"]
        self.assertFalse(env.is_canonical)
        first = env.create_matcher(fixture["prepared"])
        second = env.create_matcher(fixture["prepared"])
        one_shot = LLMatcher.from_scheme3(fixture["artifact"], fixture["prepared"])
        initial = one_shot.compute_bitmask()
        self.assertEqual(first.compute_bitmask(), initial)
        self.assertEqual(second.compute_bitmask(), initial)
        tokens = self.token_history("P4")
        self.assertTrue(first.consume_token(tokens[0]))
        self.assertEqual(second.compute_bitmask(), initial)
        self.assertEqual(one_shot.compute_bitmask(), initial)

    def test_json_size_is_checked_before_owned_copy(self):
        fixture = self.fixtures["P4"]
        oversized = b" " * (64 * 1024 * 1024 + 1)
        with self.assertRaisesRegex(ValueError, "64 MiB"):
            LLScheme3Env(oversized)
        with self.assertRaisesRegex(ValueError, "64 MiB"):
            LLMatcher.from_scheme3(fixture["artifact"], oversized)
        with self.assertRaisesRegex(ValueError, "64 MiB"):
            fixture["env"].create_runtime_template(oversized)
        with self.assertRaisesRegex(ValueError, "64 MiB"):
            fixture["env"].create_relaxed_runtime_template(oversized)
        with self.assertRaisesRegex(ValueError, "64 MiB"):
            prepare_scheme3_grammar(
                self.grammar,
                oversized,
                fixture["artifact"],
                fixture["permutation"],
            )

    def test_existing_native_matcher_is_unchanged(self):
        matcher = LLMatcher(self.native, self.grammar)
        self.assertFalse(matcher.is_error(), matcher.get_error())
        tokens = self.native.tokenize_str(self.document)
        self.assertEqual(matcher.validate_tokens(tokens), len(tokens))

    def test_grammar_dict_limits_and_max_tokens_survive_export(self):
        fixture = self.fixtures["P4"]
        grammar = json.loads(self.grammar)
        grammar["max_tokens"] = 7
        limits = LLParserLimits(initial_lexer_fuel=123456, step_lexer_fuel=234567)
        prepared = prepare_scheme3_grammar(
            grammar,
            self.native_source,
            fixture["artifact"],
            fixture["permutation"],
            limits=limits,
        )
        wire = json.loads(prepared)["grammar"]
        self.assertEqual(wire["max_tokens"], 7)
        self.assertEqual(wire["limits"]["initial_lexer_fuel"], 123456)
        self.assertEqual(wire["limits"]["step_lexer_fuel"], 234567)
        matcher = LLMatcher.from_scheme3(fixture["artifact"], prepared)
        self.assertFalse(matcher.is_error(), matcher.get_error())

    def test_invalid_permutations_fail_closed(self):
        fixture = self.fixtures["P4"]
        for permutation in (bytes(range(255)), bytes(256)):
            with self.subTest(size=len(permutation), unique=len(set(permutation))):
                with self.assertRaises(ValueError):
                    prepare_scheme3_grammar(
                        self.grammar,
                        self.native_source,
                        fixture["artifact"],
                        permutation,
                    )
        with self.assertRaises(ValueError):
            prepare_scheme3_grammar(
                self.grammar,
                self.native_source,
                fixture["artifact"],
                self.fixtures["P6"]["permutation"],
            )

    def test_wrong_native_source_fails_closed(self):
        fixture = self.fixtures["P4"]
        with self.assertRaises(ValueError):
            prepare_scheme3_grammar(
                self.grammar,
                self.native_source + b"\n",
                fixture["artifact"],
                fixture["permutation"],
            )

    def test_wrong_artifact_binding_fails_closed(self):
        with self.assertRaises(ValueError):
            LLMatcher.from_scheme3(
                self.fixtures["P6"]["artifact"],
                self.fixtures["P4"]["prepared"],
            )
        with self.assertRaises(ValueError):
            self.fixtures["P6"]["env"].create_runtime_template(
                self.fixtures["P4"]["prepared"]
            )

    def test_envelope_tampering_and_noncanonical_json_fail_closed(self):
        fixture = self.fixtures["P4"]
        cases = []
        unknown = json.loads(fixture["prepared"])
        unknown["unexpected"] = True
        cases.append(json.dumps(unknown).encode())

        digest = json.loads(fixture["prepared"])
        digest["grammar"]["max_tokens"] = 1
        cases.append(json.dumps(digest).encode())

        abi = json.loads(fixture["prepared"])
        abi["compiler_abi"] = "scheme3@invalid"
        cases.append(json.dumps(abi).encode())

        text = fixture["prepared"].decode("utf-8")
        duplicate = (
            '{"format":"llguidance-mixed-prepared-grammar-v1",'
            + text[text.index("{") + 1 :]
        ).encode()
        cases.append(duplicate)
        cases.append(b"not json")

        for raw in cases:
            with self.subTest(prefix=raw[:50]):
                with self.assertRaises(ValueError):
                    LLMatcher.from_scheme3(fixture["artifact"], raw)
        with self.assertRaises(ValueError):
            LLMatcher.from_scheme3(b"not json", fixture["prepared"])


if __name__ == "__main__":
    unittest.main()
