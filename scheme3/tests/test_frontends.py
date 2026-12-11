#!/usr/bin/env python3
"""Focused regressions for the real EBNF/GBNF frontend converter."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "python/llguidance/gbnf_to_lark.py"
SPEC = importlib.util.spec_from_file_location("scheme3_tested_gbnf", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FrontendAutodetectTests(unittest.TestCase):
    def test_start_gbnf_with_spaces_is_converted(self):
        result = MODULE.any_to_lark('start ::= "a" | "b"')
        self.assertIn("start:", result)
        self.assertNotIn("::=", result)

    def test_start_gbnf_without_spaces_is_converted(self):
        result = MODULE.any_to_lark('start::="a"')
        self.assertIn("start:", result)
        self.assertNotIn("::=", result)

    def test_normal_lark_start_is_unchanged(self):
        source = 'start: /[a-z]+/'
        self.assertEqual(MODULE.any_to_lark(source), source)

    def test_llguidance_lark_is_unchanged(self):
        source = '%llguidance {}\nstart ::= "not relevant because this is Lark input"'
        self.assertEqual(MODULE.any_to_lark(source), source)

    def test_root_gbnf_still_converts(self):
        result = MODULE.any_to_lark('root ::= [0-9]+')
        self.assertIn("start:", result)
        self.assertNotIn("::=", result)


if __name__ == "__main__":
    unittest.main()
