"""Tests for the eval gate (scripts/eval_gate.py).

SDET framing: a gate that can't fail is worse than no gate, because people trust the green
tick. So these tests prove that it says NO. The real measurements aren't repeated here: CI
runs the gate itself as its own step.
"""

import pytest

from scripts import eval_gate
from scripts.eval_gate import Check, report


@pytest.mark.parametrize(("got", "rule", "limit", "passed"), [
    (33, "at least", 33, True),    # exactly on the limit is fine
    (32, "at least", 33, False),
    (1, "at most", 1, True),
    (2, "at most", 1, False),
])
def test_each_rule_passes_up_to_its_limit(got, rule, limit, passed):
    assert Check("x", got, 35, rule, limit).passed is passed


@pytest.mark.parametrize("rule", ["at least", "at most"])
def test_nothing_measured_is_never_a_pass(rule):
    # "0 of 0 bad replies got through" looks perfect and means the data was empty.
    assert not Check("x", 0, 0, rule, 0).passed


def test_the_report_names_what_broke():
    text = report([Check("good one", 5, 5, "at least", 5), Check("bad one", 3, 5, "at least", 5)])
    assert "PASS  good one" in text and "FAIL  bad one" in text
    assert "1 of 2 limits broken" in text


@pytest.mark.parametrize(("got", "exit_code"), [(5, 0), (4, 1)])
def test_one_broken_limit_gives_the_exit_code_ci_looks_at(monkeypatch, capsys, got, exit_code):
    async def no_grader_checks():
        return []

    monkeypatch.setattr(eval_gate.policy_search, "warm_up", lambda: None)
    monkeypatch.setattr(eval_gate.redaction, "warm_up", lambda: None)
    monkeypatch.setattr(eval_gate, "search_checks", lambda: [Check("search", got, 5, "at least", 5)])
    monkeypatch.setattr(eval_gate, "redaction_checks", lambda: [Check("privacy", 5, 5, "at least", 5)])
    monkeypatch.setattr(eval_gate, "emergency_checks", lambda: [])
    monkeypatch.setattr(eval_gate, "grader_checks", no_grader_checks)
    assert eval_gate.main() == exit_code
