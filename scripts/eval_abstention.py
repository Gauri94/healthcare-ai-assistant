"""M8 step 5b: MEASURE abstention: does the search say "nothing found" at the right times?

Run from the project folder:   uv run python -m scripts.eval_abstention

TWO QUESTION SETS:
  data/policy_eval.csv           35 questions the documents CAN answer (step 2a)
  data/policy_unanswerable.csv   16 they CAN'T, labeled by reading the documents first:
      off_topic          nothing to do with health plans ("How do I bake sourdough bread?")
      not_in_documents   health plan questions no document answers ("Is acupuncture covered?")
      not_in_your_plan   answerable for someone else, not for this member (Ben, who has
                         no vision plan: "How often can I get new glasses?")

CONCEPT (two kinds of mistakes, the same trade-off as the emergency threshold in M6):
  caught     unanswerable questions where the search returned nothing     want: all
  blocked    answerable questions where the search returned nothing       want: none
  recall@3   of the 35 answerable questions, right section in the top 3 AFTER
             abstention: a blocked question counts as a miss, because the member
             gets no answer.
A higher threshold catches more unanswerable questions but blocks more real ones.
The eval shows the price of each threshold BEFORE we choose one.

CAVEATS: 16 + 35 questions is small, and I wrote both sets. Off-topic questions are
easy to write and easy to catch; real members send messier ones. Treat this as a
development set, like the 35 questions; the held-out check is M10.
"""

from functools import partial
from pathlib import Path

import pandas as pd

from app.policy_search import MIN_SIMILARITY, hybrid_search, semantic_search
from scripts.eval_policy_search import evaluate, load_eval_set, pin_eval_date, scores

UNANSWERABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "policy_unanswerable.csv"
THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.56, 0.60, 0.65, 0.70)


def load_unanswerable(path: Path = UNANSWERABLE_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def top_similarity(member_id: str, question: str) -> float:
    """The best section's raw embedding similarity: the number the threshold looks at."""
    # semantic_search returns the raw cosine as the score, best first, so the top
    # hit's score IS the highest similarity among this member's sections.
    return semantic_search(member_id, question, k=1)[0].score


def similarity_table(answerable: pd.DataFrame, unanswerable: pd.DataFrame) -> pd.DataFrame:
    """One row per question (all 51): its group and its top similarity."""
    rows = [("answerable", m, q, top_similarity(m, q))
            for m, q in zip(answerable["member_id"], answerable["question"])]
    rows += [(kind, m, q, top_similarity(m, q))
             for m, q, kind in zip(unanswerable["member_id"], unanswerable["question"], unanswerable["kind"])]
    return pd.DataFrame(rows, columns=["group", "member_id", "question", "similarity"])


def sweep(unanswerable: pd.DataFrame, thresholds=THRESHOLDS) -> None:
    """For each threshold: how many caught, how many blocked, and recall@3 after abstention."""
    n_off = int((unanswerable["kind"] == "off_topic").sum())
    n_near = len(unanswerable) - n_off
    print("\n=== Threshold sweep (return nothing if the best section's similarity is below it)\n")
    print(f"{'threshold':>9s} {f'off-topic caught':>17s} {f'near-misses caught':>19s} "
          f"{'answerable blocked':>19s} {'recall@3':>9s}")
    for t in thresholds:
        search = partial(hybrid_search, min_similarity=t)
        # An unanswerable question is "caught" when the search returns nothing ([]).
        caught = [search(m, q) == [] for m, q in zip(unanswerable["member_id"], unanswerable["question"])]
        off = sum(c for c, kind in zip(caught, unanswerable["kind"]) if kind == "off_topic")
        near = sum(caught) - off
        # The 35 answerable questions, end to end: evaluate() records a blocked
        # question ([] returned) as "not found", so recall@3 already pays for it.
        results = evaluate(search=search)
        blocked = sum(search(m, q) == [] for m, q in zip(results["member_id"], results["question"]))
        marker = "   <- used" if t == MIN_SIMILARITY else ""
        print(f"{t:9.2f} {f'{off} of {n_off}':>17s} {f'{near} of {n_near}':>19s} "
              f"{f'{blocked} of {len(results)}':>19s} {scores(results)['recall@3']:9.2f}{marker}")


def main() -> None:
    pin_eval_date()  # M12 step 4: the labels are for the plans members have on that date
    answerable, unanswerable = load_eval_set(), load_unanswerable()
    table = similarity_table(answerable, unanswerable)

    print("=== Top similarity by group (min / median / max)\n")
    for group, g in table.groupby("group", sort=False):
        s = g["similarity"]
        print(f"  {group:17s} {len(g):3d} questions   {s.min():.3f} / {s.median():.3f} / {s.max():.3f}")

    # The whole picture in one list: where the threshold falls, and what overlaps.
    print("\n=== Every question, lowest similarity first (A = answerable, U = unanswerable)\n")
    line_drawn = False
    ordered = table.sort_values("similarity")
    # TYPING: zip over columns, not .itertuples() (same note as in report() in eval_policy_search).
    for group, member, question, similarity in zip(
        ordered["group"], ordered["member_id"], ordered["question"], ordered["similarity"],
    ):
        if not line_drawn and similarity >= MIN_SIMILARITY:
            print(f"  ----- threshold {MIN_SIMILARITY:.2f}: above this line the search answers -----")
            line_drawn = True
        tag = "A" if group == "answerable" else "U"
        kind = "" if group == "answerable" else f"  [{group}]"
        print(f"  {similarity:.3f}  {tag}  [{member}] {question}{kind}")

    sweep(unanswerable)


if __name__ == "__main__":
    main()
