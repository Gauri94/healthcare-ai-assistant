"""M9 step 3: MEASURE redaction on labeled messages.

Run from the project folder:   uv run python -m scripts.eval_redaction

No LLM is called: this measures app/redaction.py on its own, with the same
"keep" spans the gateway gives it (each member's known family names).

CONCEPT (recall and precision, for redaction; the same ch. 3 ideas as M6):
    RECALL      of the identifiers members typed, how many did we remove?
                A miss is a LEAK: that phone number reached the LLM provider.
    PRECISION   of what we removed, how much was an identifier?
                The rest is meaning the answer lost.
For privacy, recall comes first: a false positive costs a worse answer, a miss
can't be taken back. Separately, NEEDED TERMS are the words an answer depends on
("C-1005", "73721", "Crohn's disease", "Mexico"). Removing one breaks the answer,
so they're counted on their own.

CONCEPT (scoring on characters, not on "did something match"): an identifier is
CAUGHT only if every character of it (spaces aside) was redacted.
    "John Smith"  ->  "John [NAME]"    PARTLY caught, and that counts as a MISS:
                                       "John" still went out.

THE DATA, two files, the same idea as M6's challenge set:
    data/redaction_messages.jsonl   52 messages: we look at its misses and fix them
    data/redaction_challenge.jsonl  30 messages: HELD OUT. The script prints only its
                                    numbers, never its misses, so no fix is tuned to
                                    it, and its numbers stay an honest check.
One message per line:
    {"id": "m26", "member": "M456", "text": "you can reach my wife Wei Chen on 512-555-0188",
     "pii": [["Wei Chen", "NAME"], ["512-555-0188", "PHONE"]], "keep": []}
    member  whose message it is (default M123, Asha): decides which names are KNOWN
    pii     EVERY identifier in the text, with its kind. All of them, or precision
            can't be measured: an unlabeled one would count as a false positive.
    keep    needed terms that must survive
A family name the member knows is NOT an identifier here: step 1 turns it into
PERSON_n. The same name typed by someone who may not know it is: Ravi typing
"Meera" is labeled NAME.

TARGETS, set before the first run:
    recall >= 0.95 on the kinds we have a recognizer for
    needed terms kept >= 0.98

HONEST CAVEATS:
  - Synthetic, and written by the people who built the redaction, so it can't be
    representative of real members. To keep it from flattering the detector, hard
    cases are in on purpose: lowercase names, names from many languages, phone
    numbers without separators, the last four digits of an SSN, and street
    addresses, which have no recognizer yet. The eval measures what members type,
    not only what we catch.
  - Small: about 20 names in each file, so one name is about 5 points of name recall.
"""

import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from app import data, redaction
from app.privacy import outgoing, pseudonyms_for

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MESSAGES_PATH = DATA_DIR / "redaction_messages.jsonl"
CHALLENGE_PATH = DATA_DIR / "redaction_challenge.jsonl"
RECALL_TARGET = 0.95
KEPT_TARGET = 0.98

Kind = Literal["NAME", "PHONE", "EMAIL", "SSN", "PAYMENT_CARD", "MEMBER_ID", "DATE_OF_BIRTH", "ADDRESS"]
Status = Literal["caught", "partly", "missed"]
Span = tuple[int, int]

# The kinds redaction has a recognizer for, read from its labels ("[NAME]" -> "NAME"),
# so adding a recognizer moves its kind into the target automatically.
DETECTED = {label.strip("[]") for label in redaction.LABELS.values()}


class Case(BaseModel):
    """One labeled message. SDET: a label that points at nothing would count as a
    miss forever, so labels are checked when the file loads (like data/payer)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    member: str = "M123"
    text: str
    pii: list[tuple[str, Kind]] = []
    keep: list[str] = []

    @model_validator(mode="after")
    def _labels_point_into_the_text(self) -> "Case":
        if self.member not in data.MEMBERS:
            raise ValueError(f"{self.id}: unknown member {self.member!r}")
        parts = [part for part, _ in self.pii] + self.keep
        for part in parts:
            n = self.text.count(part)
            if n != 1:
                raise ValueError(f"{self.id}: {part!r} appears {n} times in the text; it must appear once")
        spans = sorted(self.span(part) for part in parts)
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            if s2 < e1:
                raise ValueError(f"{self.id}: labels overlap: {self.text[s1:e1]!r} and {self.text[s2:e2]!r}")
        return self

    def span(self, part: str) -> Span:
        start = self.text.index(part)
        return start, start + len(part)


def load_cases(path: Path) -> list[Case]:
    return [Case.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@dataclass
class Scored:
    case: Case
    redactions: list[tuple[int, int, str]]     # what redaction.find returned
    identifiers: list[tuple[str, str, Status]]  # (text, kind, caught/partly/missed)
    needed_removed: list[str]
    elsewhere: list[tuple[int, int, str]]       # redactions touching no identifier


def _overlaps(a: tuple, b: tuple) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def coverage(text: str, span: Span, redactions: list[tuple[int, int, str]]) -> Status:
    """How much of `span` was redacted, counting characters and ignoring spaces."""
    chars = [i for i in range(*span) if not text[i].isspace()]
    covered = sum(any(s <= i < e for s, e, _ in redactions) for i in chars)
    return "caught" if covered == len(chars) else "partly" if covered else "missed"


def score(case: Case, redactions: list[tuple[int, int, str]]) -> Scored:
    pii_spans = [case.span(part) for part, _ in case.pii]
    return Scored(
        case=case,
        redactions=redactions,
        identifiers=[(part, kind, coverage(case.text, case.span(part), redactions)) for part, kind in case.pii],
        needed_removed=[t for t in case.keep if any(_overlaps(case.span(t), r) for r in redactions)],
        elsewhere=[r for r in redactions if not any(_overlaps(r, s) for s in pii_spans)],
    )


def evaluate(cases: list[Case]) -> list[Scored]:
    """Redact each message the way the gateway does: with the member's known names kept."""
    results = []
    for case in cases:
        key = pseudonyms_for(case.member)
        results.append(score(case, redaction.find(case.text, keep=key.spans(case.text))))
    return results


def recall(results: list[Scored], kinds: set[str]) -> tuple[int, int]:
    """(caught, total) over identifiers of these kinds. PARTLY counts as missed."""
    statuses = [status for r in results for _, kind, status in r.identifiers if kind in kinds]
    return statuses.count("caught"), len(statuses)


def needed_kept(results: list[Scored]) -> tuple[int, int]:
    total = sum(len(r.case.keep) for r in results)
    return total - sum(len(r.needed_removed) for r in results), total


def precision(results: list[Scored]) -> tuple[int, int]:
    """(redactions touching an identifier, all redactions)."""
    total = sum(len(r.redactions) for r in results)
    return total - sum(len(r.elsewhere) for r in results), total


def sent_text(case: Case) -> str:
    """What the gateway would send for this message: redacted, then pseudonymized."""
    return outgoing([{"role": "user", "content": case.text}], pseudonyms_for(case.member))[0]["content"]


def _ratio(part: int, whole: int) -> str:
    return f"{part}/{whole} = {part / whole:.2f}" if whole else "n/a"


def report(name: str, results: list[Scored], details: bool, ms_per_message: float) -> None:
    n_ids = sum(len(r.identifiers) for r in results)
    print(f"\n=== {name}: {len(results)} messages, {n_ids} identifiers ===")
    counts: dict[str, Counter] = {}
    for r in results:
        for _, kind, status in r.identifiers:
            counts.setdefault(kind, Counter())[status] += 1
    print(f"{'kind':<15}{'total':>6}{'caught':>8}{'partly':>8}{'missed':>8}{'recall':>8}")
    for kind in sorted(counts, key=lambda k: (k not in DETECTED, k)):
        c = counts[kind]
        total = sum(c.values())
        note = "" if kind in DETECTED else "   (no recognizer yet)"
        print(f"{kind:<15}{total:>6}{c['caught']:>8}{c['partly']:>8}{c['missed']:>8}"
              f"{c['caught'] / total:>8.2f}{note}")

    caught, total = recall(results, DETECTED)
    kept, needed = needed_kept(results)
    on_ids, redactions = precision(results)
    print(f"\nRecall, kinds we detect:  {_ratio(caught, total)}   (target {RECALL_TARGET})")
    print(f"Recall, every kind:       {_ratio(*recall(results, set(counts)))}")
    print(f"Needed terms kept:        {_ratio(kept, needed)}   (target {KEPT_TARGET})")
    print(f"Precision of redactions:  {_ratio(on_ids, redactions)}")
    print(f"Speed:                    {ms_per_message:.1f} ms per message")

    if not details:
        print("(held out: misses not shown, so no fix is tuned to this set)")
        return
    print("\nMissed or partly caught (a leak):")
    for r in results:
        for part, kind, status in r.identifiers:
            if status != "caught":
                print(f"  {r.case.id} {kind:<13} {status:<6} {part!r:<24} sent: {sent_text(r.case)!r}")
    print("\nNeeded terms removed (a broken answer):")
    for r in results:
        for term in r.needed_removed:
            print(f"  {r.case.id} {term!r:<24} sent: {sent_text(r.case)!r}")
    print("\nRedacted, but not an identifier (lost meaning):")
    for r in results:
        for s, e, label in r.elsewhere:
            print(f"  {r.case.id} {r.case.text[s:e]!r} -> {label}")


def main() -> None:
    redaction.warm_up()  # load spaCy first, so the timing is per message
    for path, details in [(MESSAGES_PATH, True), (CHALLENGE_PATH, False)]:
        cases = load_cases(path)
        start = time.perf_counter()
        results = evaluate(cases)
        ms = 1000 * (time.perf_counter() - start) / len(cases)
        report(path.name, results, details, ms)


if __name__ == "__main__":
    main()
