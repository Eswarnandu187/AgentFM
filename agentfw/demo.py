"""Offline demo scenario: a scripted model drives the real framework.

Everything except the model is real: planning output is validated, files
are written through the permission-checked executor, tests run in the
sandbox, the evaluator independently verifies, a failure is recovered,
checkpoints are committed and lessons are stored in memory.
"""
from __future__ import annotations

import json

from .models.providers import ScriptedProvider

OBJECTIVE = ("Build a small calculator module with add and divide functions, where divide raises ValueError "
             "on division by zero, with unit tests and a README.")

CALC_TITLE = "Implement calculator module"
README_TITLE = "Write README"

TESTS = '''import unittest

from calc import add, divide


class CalcTests(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)

    def test_divide(self):
        self.assertEqual(divide(6, 3), 2)

    def test_divide_by_zero(self):
        with self.assertRaises(ValueError):
            divide(1, 0)


if __name__ == "__main__":
    unittest.main()
'''

CALC_BUGGY = '''def add(a, b):
    """Return a + b."""
    return a + b


def divide(a, b):
    """Return a / b."""
    return a / b
'''

CALC_FIXED = '''def add(a, b):
    """Return a + b."""
    return a + b


def divide(a, b):
    """Return a / b. Raises ValueError when b is zero."""
    if b == 0:
        raise ValueError("cannot divide by zero")
    return a / b
'''

README = '''# calc

Tiny calculator module.

- `add(a, b)` returns the sum.
- `divide(a, b)` returns the quotient and raises `ValueError` when `b` is zero.

Run the tests with `python -m unittest test_calc`.
'''

README_CHECK = ("python -c \"raise SystemExit(0 if 'ValueError' in __import__('pathlib').Path('README.md')"
                ".read_text() else 1)\"")


def _j(obj) -> str:
    return json.dumps(obj)


def review_rules() -> list:
    return [
        ("researcher", "", [
            _j({"question": "Which boundary conditions need explicit tests?", "urls": []}),
            _j({"findings": ["Check exception types at the input boundary."],
                "alternatives": ["explicit guard", "translate runtime exception"],
                "experiment": "Exercise a zero denominator."})]),
        ("evaluator", "Before execution", [_j({"pass": True, "reason": "Coverage matches the objective."})]),
        ("supervisor", "", [_j({"approve": True, "guidance": "Verify each declared check."})] * 12),
    ]


def demo_rules() -> list:
    return review_rules() + [
        ("requirements", "", [_j({
            "requirements": ["calc.py exposes add(a, b) returning a + b",
                             "calc.py exposes divide(a, b) returning a / b",
                             "divide raises ValueError when b == 0",
                             "test_calc.py covers add, divide and the zero case with unittest",
                             "README.md documents both functions and the ValueError"],
            "assumptions": ["Standard library only", "Python 3.10+"],
            "questions": [],
            "memories": [{"kind": "decision", "content": "Use unittest from the standard library for tests"}]})]),
        ("planner", "", [_j({"tasks": [
            {"key": "t1", "title": CALC_TITLE, "kind": "implement", "priority": 10,
             "files": ["calc.py", "test_calc.py"], "effort": "code",
             "objective": "Create calc.py with add and divide (divide raises ValueError on zero) and "
                          "test_calc.py with unittest tests.",
             "acceptance": [{"description": "unit tests pass", "method": "test",
                             "check": "python -m unittest -q test_calc"}]},
            {"key": "t2", "title": README_TITLE, "kind": "implement", "depends_on": ["t1"], "priority": 20,
             "files": ["README.md"], "effort": "small",
             "objective": "Write README.md describing add and divide, including the ValueError behaviour.",
             "acceptance": [{"description": "README mentions ValueError", "method": "command",
                             "check": README_CHECK}]}]})]),
        ("worker", f"Task: {CALC_TITLE}", [
            _j({"approach": "write module and tests directly", "done": True,
                "summary": "created calc.py and test_calc.py",
                "actions": [{"tool": "write_file", "args": {"path": "calc.py", "content": CALC_BUGGY}},
                            {"tool": "write_file", "args": {"path": "test_calc.py", "content": TESTS}}]}),
            _j({"approach": "guard zero divisor and raise ValueError explicitly", "done": True,
                "summary": "divide now raises ValueError for b == 0",
                "actions": [{"tool": "read_file", "args": {"path": "calc.py"}},
                            {"tool": "write_file", "args": {"path": "calc.py", "content": CALC_FIXED}}],
                "memories": [{"kind": "fact", "content": "Python raises ZeroDivisionError, not ValueError, "
                                                         "for a / 0; requirements asking for ValueError need "
                                                         "an explicit guard"}]}),
        ]),
        ("worker", f"Task: {README_TITLE}", [
            _j({"approach": "document public functions", "done": True, "summary": "wrote README.md",
                "actions": [{"tool": "write_file", "args": {"path": "README.md", "content": README}}]}),
        ]),
    ]


def demo_provider() -> ScriptedProvider:
    return ScriptedProvider(demo_rules())
