"""Tests for the M9 redaction eval (scripts/eval_redaction.py).

SDET: an eval is code too, and a broken one gives CONFIDENT WRONG numbers.
  1. The DATA: a label that points at nothing, or a message that's in both files,
     quietly skews every number. Loading checks the labels; tests check the files.
  2. The MATH: if "partly caught" counted as caught, a leaked first name would
     look like a success. So the scoring has worked examples.
"""

import pytest
from pydantic import ValidationError

from scripts.eval_redaction import (
    CHALLENGE_PATH,
    DETECTED,
    MESSAGES_PATH,
    Case,
    _target,
    coverage,
    evaluate,
    load_cases,
    needed_kept,
    precision,
    recall,
    score,
)

MESSAGES, CHALLENGE = load_cases(MESSAGES_PATH), load_cases(CHALLENGE_PATH)


# ---- The data ----

def test_both_files_load_with_valid_labels():
    # Loading runs the Case checks: every label is in its text, once, no overlaps.
    assert len(MESSAGES) == 52 and len(CHALLENGE) == 30


def test_ids_are_unique_and_no_message_is_in_both_files():
    ids = [c.id for c in MESSAGES + CHALLENGE]
    assert len(ids) == len(set(ids))
    # A message in both files would let the held-out set leak into tuning.
    assert not {c.text for c in MESSAGES} & {c.text for c in CHALLENGE}


def test_every_kind_we_detect_is_measured_in_both_files():
    for cases in (MESSAGES, CHALLENGE):
        assert DETECTED <= {kind for c in cases for _, kind in c.pii}


def test_the_kinds_we_detect_come_from_the_redaction_labels():
    assert DETECTED == {"NAME", "PHONE", "EMAIL", "SSN", "PAYMENT_CARD", "MEMBER_ID", "DATE_OF_BIRTH", "ADDRESS"}


@pytest.mark.parametrize("bad, problem", [
    ({"pii": [["Jon Smith", "NAME"]]}, "appears 0 times"),         # typo: points at nothing
    ({"text": "Smith and Smith", "pii": [["Smith", "NAME"]]}, "appears 2 times"),
    ({"pii": [["John Smith", "NAME"]], "keep": ["Smith"]}, "labels overlap"),
    ({"member": "M999"}, "unknown member"),
    ({"pii": [["John Smith", "NICKNAME"]]}, "NICKNAME"),           # not a known kind
    ({"extra": 1}, "extra"),
])
def test_bad_labels_are_refused_when_the_file_loads(bad, problem):
    fields = {"id": "x1", "text": "Call John Smith", **bad}
    with pytest.raises(ValidationError, match=problem):
        Case(**fields)


# ---- The math ----

TEXT = "Call John Smith at 512-555-0142 about C-1005"
CASE = Case(id="w1", text=TEXT, pii=[("John Smith", "NAME"), ("512-555-0142", "PHONE")], keep=["C-1005"])


def _at(part: str, label: str = "[NAME]") -> tuple[int, int, str]:
    start = TEXT.index(part)
    return start, start + len(part), label


def test_coverage_counts_characters_and_ignores_spaces():
    span = CASE.span("John Smith")
    assert coverage(TEXT, span, [_at("John Smith")]) == "caught"
    assert coverage(TEXT, span, [_at("John"), _at("Smith")]) == "caught"   # the space between doesn't count
    assert coverage(TEXT, span, [_at("John")]) == "partly"                 # "Smith" went out
    assert coverage(TEXT, span, [_at("C-1005")]) == "missed"


def test_score_worked_example():
    # Redacted: "John" only, the whole phone number, and the claim ID by mistake.
    scored = score(CASE, [_at("John"), _at("512-555-0142", "[PHONE]"), _at("C-1005")])
    assert scored.identifiers == [("John Smith", "NAME", "partly"), ("512-555-0142", "PHONE", "caught")]
    assert scored.needed_removed == ["C-1005"]
    assert scored.elsewhere == [_at("C-1005")]

    results = [scored]
    assert recall(results, {"NAME", "PHONE"}) == (1, 2)   # PARTLY counts as missed
    assert recall(results, {"PHONE"}) == (1, 1)
    assert needed_kept(results) == (0, 1)
    assert precision(results) == (2, 3)                    # 2 of 3 redactions touched an identifier


def test_a_message_with_nothing_redacted():
    scored = score(CASE, [])
    assert [status for _, _, status in scored.identifiers] == ["missed", "missed"]
    assert needed_kept([scored]) == (1, 1) and precision([scored]) == (0, 0)


def test_evaluate_redacts_like_the_gateway_with_the_members_known_names():
    # Asha knows Meera (step 1 will turn the name into PERSON_4); Ravi doesn't.
    asha = Case(id="e1", member="M123", text="Is Meera's claim C-1005 paid?", keep=["Meera", "C-1005"])
    ravi = Case(id="e2", member="M124", text="Is Meera's claim C-1005 paid?", pii=[("Meera", "NAME")], keep=["C-1005"])
    for_asha, for_ravi = evaluate([asha, ravi])
    assert for_asha.needed_removed == [] and for_asha.redactions == []
    assert for_ravi.identifiers == [("Meera", "NAME", "caught")]


def test_a_redaction_that_only_touches_a_term_doesnt_remove_it():
    # "about " ends exactly where "C-1005" starts: next to it, not on it.
    scored = score(CASE, [_at("about ")])
    assert scored.needed_removed == []
    assert scored.elsewhere == [_at("about ")]


def test_a_target_is_judged_on_the_exact_fraction_not_the_rounded_one():
    # Step 3b: 35/37 = 0.946 printed as "0.95" next to a 0.95 target.
    assert _target(35, 37, 0.95) == "(target 0.95: NOT met)"
    assert _target(37, 37, 0.95) == "(target 0.95: met)"
    assert _target(0, 0, 0.95) == "(target 0.95: NOT met)"   # nothing measured isn't a pass
