"""Tests for the M8 search evaluation (scripts/eval_policy_search.py).

SDET framing: an evaluation is code too, and a broken one gives CONFIDENT WRONG
numbers. Two things can go wrong without anyone noticing:
  1. The DATA: a typo in an expected chunk ID can never match, so that question
     counts as a miss forever, and every search variant looks worse than it is.
  2. The MATH: a wrong MRR formula makes every comparison meaningless.
So we test both, the same way we'd test any other code.
"""

import pandas as pd
import pytest

from app.policy_search import POLICY_DIR, PolicyChunk, SearchHit, documents_for_member, load_chunks
from scripts.eval_policy_search import first_right_rank, load_eval_set, scores

ALL_CHUNK_IDS = {c.chunk_id for path in POLICY_DIR.glob("*.md") for c in load_chunks(path)}


def test_every_expected_section_exists_and_is_in_the_members_documents():
    # SDET: collect EVERY bad row and assert once, so one run shows all the problems
    # instead of stopping at the first.
    problems = []
    df = load_eval_set()
    # TYPING: zip over columns instead of .itertuples(), which Pylance can't type
    # (same note as in report() in the eval script).
    for member, question, expected in zip(df["member_id"], df["question"], df["expected"]):
        for chunk_id in expected:
            doc_id = chunk_id.split("#")[0]
            if chunk_id not in ALL_CHUNK_IDS:
                problems.append(f"no such section {chunk_id!r} ({question!r})")
            elif doc_id not in documents_for_member(member):
                # The search can never return this for this member (plan isolation),
                # so the label is wrong, not the search.
                problems.append(f"{member} can't search {doc_id} ({question!r})")
    assert problems == []


def test_no_duplicate_questions_and_only_known_styles():
    df = load_eval_set()
    assert not df.duplicated(["member_id", "question"]).any()
    assert set(df["style"]) == {"same_words", "own_words"}


def _hit(chunk_id: str) -> SearchHit:
    """A fake search result: only the chunk_id matters for the metrics."""
    return SearchHit(PolicyChunk(chunk_id, chunk_id.split("#")[0], "section", "text"), score=1.0)


def test_first_right_rank_counts_from_one():
    hits = [_hit("A#x"), _hit("A#y"), _hit("A#z")]
    assert first_right_rank(hits, ["A#x"]) == 1
    assert first_right_rank(hits, ["A#y"]) == 2
    assert first_right_rank(hits, ["A#nope"]) is None
    assert first_right_rank([], ["A#x"]) is None
    # Two acceptable sections: whichever comes first in the results counts.
    assert first_right_rank(hits, ["A#z", "A#y"]) == 2


def test_scores_match_the_worked_example_in_the_docstring():
    # Right section ranked 1st, 2nd, not found, 1st (None = not found).
    results = pd.DataFrame({"rank": [1, 2, None, 1]})
    assert scores(results, k=3) == pytest.approx({"recall@1": 0.5, "recall@3": 0.75, "MRR": 0.625})
