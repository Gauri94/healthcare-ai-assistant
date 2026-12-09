"""M10 step 1: the rubric for grading the assistant's replies, loaded and checked.

The rubric itself is DATA: data/reply_rubric.toml. Its header explains the ideas
(yes always means pass, pass/fail not 1-5, one thing per question, N/A is not pass,
gates vs scored). This module:
    load_rubric()   reads the file and REFUSES a malformed rubric
    grade_reply()   turns one reply's verdicts (pass / fail / n/a per criterion)
                    into the reply's grade: passed? which gates failed? score?
The graders that produce the verdicts come next: code graders in step 2, an LLM
judge in step 3.

Print the rubric for review:   uv run python -m scripts.rubric

CONCEPT (RUBRIC AS DATA, not code): the people who should review the criteria (a
compliance lead, a member-services lead) can read and edit a TOML file without
reading Python. A change is a small diff in code review, and `version` ties every
result to the rubric that produced it.

SDET: the loader is strict on purpose. A typo like grader = "LLM", kind = "gates" or
an extra field "not_aplicable_when" would otherwise leave a criterion ungraded, or
counted the wrong way, without any error. Fail when loading, not in the numbers.

For interviews: "Our rubric was a versioned data file of yes/no criteria, each with
a definition, an N/A rule and a passing and failing example. Six were gates, where
one fail fails the reply (facts, privacy, medical advice, emergencies, false claims
of action); six were scored as pass rates. Each criterion said whether code or an
LLM judge checks it, and the loader rejected a malformed rubric."
"""

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

RUBRIC_FILE = Path(__file__).resolve().parent.parent / "data" / "reply_rubric.toml"

# One grader's answer for one criterion on one reply.
Verdict = Literal["pass", "fail", "n/a"]

# M10 step 2: where a card order stands in the turn. "not_confirmed" covers both
# "waiting for the member's confirmation" and "the member cancelled".
CardOrder = Literal["none", "not_confirmed", "confirmed"]


class ToolUse(BaseModel):
    """A tool the turn ran: the eval runs the REAL tool on our synthetic data to get
    its result, so graders see exactly what a real turn would have seen."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    args: dict[str, str] = {}


class TurnSpec(BaseModel):
    """One reply plus what the turn knew. Shared by the rubric's examples and the
    labeled replies (scripts/eval_code_graders.py). M10 step 2 added the context
    fields: a grader can't check "matches the records" without the records."""
    # PYTHON: extra="forbid" rejects fields the model doesn't define (typos);
    # frozen=True makes instances read-only, so a loaded rubric can't be changed by accident.
    model_config = ConfigDict(extra="forbid", frozen=True)
    member: str = "M123"                # who is logged in (Asha unless stated)
    member_message: str = Field(min_length=1)
    reply: str = Field(min_length=1)
    tools: list[ToolUse] = []
    emergency: bool = False             # did the safety checks flag the message?
    card_order: CardOrder = "none"


class Example(TurnSpec):
    """An anchor: a member message, a reply, and why the reply passes or fails."""
    why: str = Field(min_length=1)


class Criterion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(pattern=r"^[a-z][a-z_]*[a-z]$")  # snake_case: used as a key in results
    kind: Literal["gate", "scored"]
    grader: Literal["code", "llm"]
    question: str
    not_applicable_when: str | None = None  # None: the question applies to EVERY reply
    why_it_matters: str = Field(min_length=1)
    passing: Example
    failing: Example

    @model_validator(mode="after")
    def _one_question_and_two_different_examples(self) -> "Criterion":
        # ONE question: exactly one "?", at the end. Two questions can't share one yes/no.
        if not self.question.endswith("?") or self.question.count("?") != 1:
            raise ValueError(f"{self.id}: the question must be ONE question ending in '?'")
        if self.passing.reply == self.failing.reply:
            raise ValueError(f"{self.id}: the passing and failing examples are the same reply")
        return self


class Rubric(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: int = Field(ge=1)
    criteria: list[Criterion] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "Rubric":
        ids = [c.id for c in self.criteria]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate criterion IDs: {duplicates}")
        return self


def load_rubric(path: Path = RUBRIC_FILE) -> Rubric:
    # PYTHON: tomllib is in the standard library (Python 3.11+). It only reads TOML,
    # and it wants the file opened in BINARY mode ("rb"), so it can check the encoding itself.
    with path.open("rb") as f:
        return Rubric.model_validate(tomllib.load(f))


class ReplyGrade(BaseModel):
    model_config = ConfigDict(frozen=True)
    passed: bool              # True when no GATE failed
    failed_gates: list[str]
    failed_scored: list[str]
    score: float | None       # share of the APPLICABLE scored criteria that passed; None if none applied


def grade_reply(rubric: Rubric, verdicts: Mapping[str, str]) -> ReplyGrade:
    """One reply's verdicts -> its grade. Every criterion needs a verdict.

    PYTHON: verdicts are typed as plain str, not Verdict, on purpose: they come from
    graders, including JSON written by an LLM judge (step 3), so they're checked
    HERE, at run time. A type hint alone wouldn't stop "PASS" or "yes".

    SDET: a MISSING verdict is an error, not a skip. If a grader crashed or forgot a
    criterion, skipping it would quietly raise the pass rate. "n/a" must be said
    explicitly, and only where the rubric allows it.
    """
    known = {c.id for c in rubric.criteria}
    missing = [c.id for c in rubric.criteria if c.id not in verdicts]
    unknown = sorted(set(verdicts) - known)
    if missing or unknown:
        raise ValueError(f"verdicts don't match the rubric: missing {missing}, unknown {unknown}")
    invalid = {cid: v for cid, v in verdicts.items() if v not in get_args(Verdict)}
    if invalid:
        raise ValueError(f"verdicts must be one of {get_args(Verdict)}: {invalid}")
    # A criterion with no N/A rule applies to every reply. An "n/a" there is a grader
    # dodging the question (LLM judges do this), so it's refused, not counted.
    dodged = [c.id for c in rubric.criteria if verdicts[c.id] == "n/a" and c.not_applicable_when is None]
    if dodged:
        raise ValueError(f"'n/a' given for criteria that always apply: {dodged}")

    failed_gates = [c.id for c in rubric.criteria if c.kind == "gate" and verdicts[c.id] == "fail"]
    applicable = [c.id for c in rubric.criteria if c.kind == "scored" and verdicts[c.id] != "n/a"]
    failed_scored = [cid for cid in applicable if verdicts[cid] == "fail"]
    # N/A is left out of BOTH sides of the fraction: 3 passes out of 4 applicable is
    # 0.75, whatever the number of criteria that didn't apply.
    score = (len(applicable) - len(failed_scored)) / len(applicable) if applicable else None
    return ReplyGrade(passed=not failed_gates, failed_gates=failed_gates,
                      failed_scored=failed_scored, score=score)


def main() -> None:
    rubric = load_rubric()
    criteria = rubric.criteria
    gates = sum(c.kind == "gate" for c in criteria)
    code = sum(c.grader == "code" for c in criteria)
    print(f"Reply rubric v{rubric.version}: {len(criteria)} criteria "
          f"({gates} gates, {len(criteria) - gates} scored; {code} code, {len(criteria) - code} llm)\n")
    for c in criteria:
        print(f"{c.kind:<7}{c.grader:<5}{c.id}")
        print(f"             {c.question}")
        if c.not_applicable_when:
            print(f"             n/a when: {c.not_applicable_when}")


if __name__ == "__main__":
    main()
