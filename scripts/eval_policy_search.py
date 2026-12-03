"""M8 step 2: MEASURE the policy search on a labeled question set.

Run from the project folder:   uv run python -m scripts.eval_policy_search

CONCEPT (same habit as M6): before changing the search (stopwords, embeddings,
hybrid), get a BASELINE number. Then every change is judged by the number, not
by whether a few hand-picked questions look better.

CONCEPT (the question set): data/policy_eval.csv has one row per question:
    member_id  who asks (it decides which documents are searched)
    question   what the member typed
    expected   the section(s) that answer it, written by a human BEFORE running the
               search. Two acceptable sections are joined with "|".
    style      same_words = uses the documents' own words ("Is IVF covered?")
               own_words  = how a member really talks ("can I see a therapist?")
This is a labeled dataset again, like data/emergency_messages.csv, but the label
is "which section", not "emergency or not".

CONCEPT (the metrics), using the rank of the first RIGHT section in the results:
    recall@1   right section ranked FIRST. Matters for the citation we show.
    recall@3   right section anywhere in the TOP 3. Matters most: step 5 gives
               the LLM the top 3 sections, and it can only answer from what it sees.
    MRR        Mean Reciprocal Rank: 1 / rank, averaged. Ranked 1st = 1.0,
               2nd = 0.5, 3rd = 0.33, not found = 0. One number that also rewards
               ranking the right section HIGHER.

  WORKED EXAMPLE: 4 real questions from the set (Asha), and where the right section
  landed in the step 2a baseline.
    "Is IVF covered?"                          1st      (right section ranked first)
    "How often are dental cleanings covered?"  2nd      (1st was "Annual maximum and
                                                         dental accumulator")
    "Can I see a therapist?"                   not found (not in the top 3 at all)
    "What is an EOB?"                          1st

                                     IVF   cleanings  therapist  EOB
    recall@1  right section FIRST?   yes   no         no         yes  -> 2 of 4 = 0.50
    recall@3  right one in TOP 3?    yes   yes        no         yes  -> 3 of 4 = 0.75
    MRR       1 / rank               1     1/2        0          1    -> (1 + 0.5 + 0 + 1) / 4 = 0.625

  The cleanings question shows why MRR exists: recall@1 says "missed", recall@3
  says "found", and MRR gives half credit for coming 2nd.

  THE FULL BASELINE, worked out the same way: of the 35 questions, 18 ranked 1st,
  2 ranked 2nd and 15 were not found.
    recall@1 = 18/35 = 0.51    recall@3 = (18 + 2)/35 = 0.57    MRR = (18 x 1 + 2 x 0.5)/35 = 0.54

  When a question lists two acceptable sections ("A|B"), finding either one counts.
  FOR INTERVIEWS: you'll also hear recall@k called "hit rate@k". They mean the same
  thing when each question has one right answer, as ours do.

RESULTS LOG: one change at a time, each measured on the same 35 questions.
                                              recall@1  recall@3   MRR   recall@3 own words
    2a  BM25 baseline                           0.51      0.57    0.54        0.25
    2b  + stopwords removed (keep find, out)    0.54      0.69    0.61        0.45
    3   embeddings instead (bge-small)          0.86      0.94    0.89        0.90
  (Details and the regressions we checked are in app/policy_search.py, at STOPWORDS
  for 2b and at semantic_search for 3.)
  Checked, not adopted: plain TF-IDF instead of BM25 in the 2b setup scored
  0.54 / 0.69 / 0.60, a tie (see the BM25 comment in app/policy_search.py).

HONEST CAVEATS (good to say in an interview):
  - 35 questions is small: one question = 3 percentage points. Treat a change of
    one or two questions as noise, not progress.
  - This set will GUIDE our changes (stopwords, embeddings), so it's a DEVELOPMENT
    set, like the cross-validation data in M6. Numbers on it get optimistic as we
    tune. Final numbers need held-out questions nobody tuned on (M10 golden set),
    the same golden rule as the emergency challenge set.
  - Labels were written BEFORE running the search and are not changed to match the
    results. Example: "I'm diabetic, is there anything that can help me?" expects
    the diabetes program; BM25 ranked health coaching first, which also mentions
    diabetes. Maybe both are right, but deciding that AFTER seeing the result is how
    evaluations quietly get inflated. Fix a label by re-reading the documents, not
    the scores.
"""

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from app.policy_search import SearchHit, search_policy, semantic_search

EVAL_PATH = Path(__file__).resolve().parent.parent / "data" / "policy_eval.csv"
K = 3  # step 5 will give the LLM the top 3 sections

# TYPING: "any function that takes (member_id, question, k) and returns hits".
# evaluate() accepts any such function, so step 2b can measure a variant of the
# search (e.g. without stopwords) on exactly the same questions.
SearchFn = Callable[[str, str, int], list[SearchHit]]


def load_eval_set(path: Path = EVAL_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    # PANDAS: .str.split("|") on a text column turns each cell into a list:
    # "A|B" -> ["A", "B"], and "A" -> ["A"].
    df["expected"] = df["expected"].str.split("|")
    return df


def first_right_rank(hits: list[SearchHit], expected: list[str]) -> int | None:
    """1 if the first hit is right, 2 if the second is, ..., None if none of them is."""
    # PYTHON: enumerate(..., start=1) counts 1, 2, 3 alongside the items.
    for rank, hit in enumerate(hits, start=1):
        if hit.chunk.chunk_id in expected:
            return rank
    return None


def evaluate(search: SearchFn = search_policy, k: int = K) -> pd.DataFrame:
    """Run every question; add columns 'rank' (of the first right section) and 'top'."""
    df = load_eval_set()
    ranks, tops = [], []
    for member, question, expected in zip(df["member_id"], df["question"], df["expected"]):
        hits = search(member, question, k)
        ranks.append(first_right_rank(hits, expected))
        tops.append(hits[0].chunk.chunk_id if hits else None)
    # PANDAS: a column of ints with some None becomes float with NaN ("not a
    # number" = missing). That's handy: NaN means "not found" below.
    df["rank"] = ranks
    df["top"] = tops
    return df


def scores(results: pd.DataFrame, k: int = K) -> dict[str, float]:
    """recall@1, recall@k and MRR from the 'rank' column."""
    rank = results["rank"]
    return {
        # PANDAS: (rank == 1) is a column of True/False, and .mean() of booleans is
        # the share that's True (True = 1, False = 0).
        "recall@1": float((rank == 1).mean()),
        f"recall@{k}": float(rank.notna().mean()),
        # 1 / NaN is NaN; fillna(0) turns "not found" into a reciprocal rank of 0.
        "MRR": float((1 / rank).fillna(0).mean()),
    }


def report(results: pd.DataFrame, k: int = K) -> None:
    print(f"{'':16s} {'recall@1':>9s} {f'recall@{k}':>9s} {'MRR':>6s}")
    # PANDAS: groupby("style") splits the table into one smaller table per style.
    groups = [("all", results)] + list(results.groupby("style"))
    for name, group in groups:
        s = scores(group, k)
        label = f"{name} ({len(group)})"
        print(f"{label:16s} {s['recall@1']:9.2f} {s[f'recall@{k}']:9.2f} {s['MRR']:6.2f}")

    misses = results[results["rank"].isna()]
    print(f"\nMisses: the right section is not in the top {k} ({len(misses)}):")
    # TYPING: pandas' type hints can't know which columns a row from .itertuples()
    # has, so Pylance doesn't know row.expected is a list and rejects ' or '.join(...).
    # Looping over the columns with zip, as evaluate() does, avoids that.
    columns = zip(misses["member_id"], misses["question"], misses["expected"], misses["top"])
    for member, question, expected, top in columns:
        print(f"  [{member}] {question}")
        print(f"      expected:    {' or '.join(expected)}")
        # PANDAS: a missing value (None) in a column is stored as NaN, which is not a str.
        print(f"      ranked 1st:  {top if isinstance(top, str) else '(nothing found)'}")


SEARCHES: dict[str, SearchFn] = {
    "BM25 (keywords, stopwords removed)": search_policy,
    "Embeddings (meaning, bge-small)": semantic_search,
}


def main() -> None:
    # Same questions, same metrics, one report per search method.
    for name, search in SEARCHES.items():
        results = evaluate(search=search)
        print(f"\n=== {name}: {len(results)} questions, top {K}\n")
        report(results)


if __name__ == "__main__":
    main()
