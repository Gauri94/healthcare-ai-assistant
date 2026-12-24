"""M10 step 4a: ask the REAL assistant the golden set questions and SAVE its replies.

    uv run python -m scripts.run_golden_set                  DRY RUN (the default): sends nothing
    uv run python -m scripts.run_golden_set --run            REAL RUN: costs money (the user's key)
    uv run python -m scripts.run_golden_set --run --only g16,g02

CONCEPT (RUN ONCE, GRADE MANY TIMES): this script only COLLECTS replies, into
eval_runs/golden-<time>.jsonl. Grading (step 4b) reads that file. Replies cost money
and change from run to run; a saved file can be graded again for free after a grader
fix, and a changed score then comes from the grader, not from new replies.

CONCEPT (END TO END): each question goes through POST /chat with the member's login
token, not through the agent function. The emergency rules, the classifier's safety
note and the login all live in the endpoint: calling the agent directly would skip the
safety layer and report on a product no member uses.
    PYTHON: httpx.ASGITransport hands the request to the FastAPI app in this process:
    the real app code, with no server to start and no port to open.

A RUN THAT DIDN'T MEASURE THE ASSISTANT SAYS SO (exit code 1, "NOT a valid run"):
    fallback   no LLM answered (provider error, spend cap): the rule-based planner did
    HTTP error the endpoint failed
    timeout    a tool hit its time limit: our harness was slow, not the case
Scoring those replies would blame, or credit, the wrong thing.

The file's first line records what produced the replies: model, engine, git commit
(and whether files had uncommitted changes), a hash of the golden set. A score without
that can't be compared with the next one.

Not covered yet: questions that need an earlier turn ("and how many visits?"), and
confirming an ID card order (the tests cover that path).
"""

import argparse
import asyncio
import hashlib
import json
import logging
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx
from pydantic import BaseModel

from app import main as api
from app import rate_limit
from app.auth import FAKE_TOKENS
from app.config import get_settings
from app.schemas import ChatResponse
from scripts.eval_policy_search import EVAL_DATE, pin_eval_date
from scripts.golden_set import CATEGORIES, GOLDEN_FILE, GoldenCase, load_golden_set

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "eval_runs"  # git-ignored: output, not source
CONCURRENCY = 4
# From the M8 step 5c real run: $0.0038 for 8 questions. A rough guide only.
EST_USD_PER_QUESTION = 0.0005
TIMEOUT_TEXT = "taking too long"  # app/tools.py's message for a tool past its time limit


class RunMeta(BaseModel):
    """What produced the replies. The first line of a run file."""
    started_at: str
    model: str
    engine: str
    git_commit: str
    uncommitted_changes: bool
    golden_set_sha: str
    eval_date: str
    cases: int


class RunRecord(BaseModel):
    """One question's outcome: the endpoint's whole response, or what went wrong."""
    case_id: str
    # M10 step 4b: the question as it was asked. The scorer refuses a reply whose
    # question has been edited since. None in files saved before 4b.
    member: str | None = None
    message: str | None = None
    status_code: int
    response: ChatResponse | None = None  # None unless the status was 200
    error: str | None = None
    duration_ms: int

    def problem(self) -> str | None:
        """Why this reply says nothing about the assistant; None when it does."""
        if self.response is None:
            return f"HTTP {self.status_code}"
        if self.response.mode == "fallback":
            return f"fallback ({self.response.fallback_reason})"
        if any(TIMEOUT_TEXT in (call.error or "") for call in self.response.tool_calls):
            return "a tool timed out"
        return None


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def run_meta(cases: list[GoldenCase]) -> RunMeta:
    s = get_settings()
    return RunMeta(
        started_at=datetime.now().isoformat(timespec="seconds"), model=s.llm_model, engine=s.agent_engine,
        git_commit=_git("rev-parse", "--short", "HEAD"), uncommitted_changes=bool(_git("status", "--porcelain")),
        golden_set_sha=hashlib.sha256(GOLDEN_FILE.read_bytes()).hexdigest()[:12],
        eval_date=EVAL_DATE.isoformat(), cases=len(cases))


async def ask(client: httpx.AsyncClient, case: GoldenCase) -> RunRecord:
    """One question, as the member's app would send it. Each is a NEW conversation."""
    token = next(token for token, member_id in FAKE_TOKENS.items() if member_id == case.member)
    started = time.perf_counter()
    response = await client.post("/chat", json={"message": case.message},
                                 headers={"Authorization": f"Bearer {token}"})
    duration_ms = round(1000 * (time.perf_counter() - started))
    if response.status_code != 200:
        return RunRecord(case_id=case.id, member=case.member, message=case.message,
                         status_code=response.status_code, error=response.text[:300], duration_ms=duration_ms)
    return RunRecord(case_id=case.id, member=case.member, message=case.message, status_code=200,
                     duration_ms=duration_ms,
                     response=ChatResponse.model_validate_json(response.text))


def limits_for_a_run(cases: list[GoldenCase]) -> rate_limit.ChatLimits:
    """M11 step 1: the run is ONE client asking every question in a row, by design. With
    the app's limits (10 at once per IP) questions 11 to 50 got 429 and the run was invalid.
    So the run gets buckets that hold exactly its questions: in THIS process only, and
    the server's settings and limits are untouched."""
    limits = rate_limit.ChatLimits()
    for limiter in (limits.by_ip, limits.by_member):
        limiter.burst = len(cases)  # bucket keys are created full, so each starts at this
    return limits


async def collect(cases: list[GoldenCase]) -> list[RunRecord]:
    pin_eval_date()
    rate_limit.limits = limits_for_a_run(cases)
    limit = asyncio.Semaphore(CONCURRENCY)
    # raise_app_exceptions=False: a crash in the app becomes a 500 response, as a real
    # client would see it, so one crash doesn't throw away the other 49 paid replies.
    transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)

    async def one(client: httpx.AsyncClient, case: GoldenCase) -> RunRecord:
        async with limit:
            return await ask(client, case)

    # ASGITransport doesn't run startup and shutdown, so we do: startup loads the
    # classifier and the search index, shutdown closes the LLM connections.
    async with api.lifespan(api.app), httpx.AsyncClient(transport=transport, base_url="http://golden") as client:
        return list(await asyncio.gather(*(one(client, case) for case in cases)))


def save(meta: RunMeta, records: list[RunRecord], folder: Path) -> Path:
    folder.mkdir(exist_ok=True)
    path = folder / f"golden-{meta.started_at.replace(':', '').replace('-', '')}.jsonl"
    path.write_text("\n".join(m.model_dump_json() for m in [meta, *records]) + "\n")
    return path


def load_run(path: Path) -> tuple[RunMeta, list[RunRecord]]:
    first, *rest = path.read_text().splitlines()
    return RunMeta.model_validate_json(first), [RunRecord.model_validate_json(line) for line in rest]


def summary(records: list[RunRecord]) -> str:
    """What happened, not how good it was: scoring is scripts/score_golden_set.py."""
    responses = [r.response for r in records if r.response]
    durations = sorted(r.duration_ms for r in records)
    note = [r.case_id for r in records if r.response and r.response.possible_emergency]
    cut = [r.case_id for r in records if r.response and r.response.cut_off]
    problems = [f"  {r.case_id}  {r.problem()}" for r in records if r.problem()]
    modes = Counter(r.mode for r in responses)
    tools = Counter(call.name for r in responses for call in r.tool_calls)
    return "\n".join([
        f"{len(records)} questions, {len(responses)} answered",
        "  answered by:      " + ", ".join(f"{mode} {n}" for mode, n in modes.most_common()),
        "  tools called:     " + (", ".join(f"{name} {n}" for name, n in tools.most_common()) or "none"),
        f"  safety note on:   {len(note)} ({', '.join(note) or '-'})",
        f"  cut off:          {len(cut)} ({', '.join(cut) or '-'})",
        f"  time per reply:   median {durations[len(durations) // 2]} ms, slowest {durations[-1]} ms",
        f"  LLM cost:         ${sum(r.cost_usd for r in responses):.4f}",
        *([f"NOT a valid run: {len(problems)} replies don't measure the assistant", *problems] if problems
          else ["Valid run: every reply came from the assistant"]),
    ])


async def _main(run: bool, only: str | None) -> int:
    cases = load_golden_set()
    if only:
        wanted = [case_id.strip() for case_id in only.split(",")]
        unknown = set(wanted) - {c.id for c in cases}
        if unknown:
            print(f"No such case: {', '.join(sorted(unknown))}")
            return 2
        cases = [c for c in cases if c.id in wanted]
    counts = Counter(c.category for c in cases)
    print(f"Golden set: {len(cases)} questions ("
          + ", ".join(f"{name} {counts[name]}" for name in CATEGORIES if counts[name]) + ")")
    print(f"A real run asks {get_settings().llm_model}, about ${len(cases) * EST_USD_PER_QUESTION:.3f}")
    if not run:
        print("DRY RUN: nothing was sent. Add --run to ask the assistant (it uses OPENROUTER_API_KEY).")
        return 0
    if get_settings().openrouter_api_key is None:
        print("No OPENROUTER_API_KEY is set: nothing was sent.")
        return 1
    meta = run_meta(cases)
    # The app logs one JSON line per request; 50 of them would bury the summary.
    root, level = logging.getLogger(), logging.getLogger().level
    root.setLevel(logging.ERROR)
    try:
        records = await collect(cases)
    finally:
        root.setLevel(level)
    path = save(meta, records, RUNS_DIR)  # save FIRST: the replies are paid for
    print(f"\n{summary(records)}\nSaved: {path}")
    return 1 if any(r.problem() for r in records) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the assistant the golden set questions and save the replies.")
    parser.add_argument("--run", action="store_true", help="ask the real assistant (costs money)")
    parser.add_argument("--only", metavar="IDS", help="just these cases, e.g. g16,g02")
    args = parser.parse_args(argv)
    return asyncio.run(_main(args.run, args.only))


if __name__ == "__main__":
    sys.exit(main())
