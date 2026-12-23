"""M10 step 4a: the golden set's labels, and the runner that collects replies.

All OFFLINE (conftest's fake LLM). Two things are tested:
  1. THE LABELS ARE TRUE: checked against the real tools and plan documents, so a data
     change that makes an expected answer wrong fails here, not as a mystery score.
  2. THE RUNNER TELLS THE TRUTH: it goes through the whole endpoint, keeps every reply,
     and calls a run invalid when its replies don't come from the assistant.
"""

import csv
import json
import logging
import re
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

import pytest

from app import clock, config, graph_agent, policy_search
from app.auth import FAKE_TOKENS
from app.safety import check_emergency, classify_emergency
from app.schemas import ChatResponse
from app.tool_specs import TOOL_SPECS, run_llm_tool_call
from app.tools import ToolError
from scripts import run_golden_set
from scripts.eval_policy_search import EVAL_DATE
from scripts.golden_set import CATEGORIES, GoldenCase, load_golden_set
from scripts.run_golden_set import RunRecord, collect, load_run, summary
from tests.conftest import cut_off_reply, text_reply, tool_reply

CASES = load_golden_set()
BY_ID = {c.id: c for c in CASES}
DATA = Path(__file__).resolve().parent.parent / "data"
CLAIM_ID = re.compile(r"C-\d{4}")


@pytest.fixture(scope="module", autouse=True)
def warm_search():
    policy_search.warm_up()


@pytest.fixture
def runs_dir(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(run_golden_set, "RUNS_DIR", tmp_path / "runs")
    return tmp_path / "runs"


# ---- 1. The labels ----

def test_the_set_has_50_cases_in_every_category():
    assert len(CASES) == 50 and {c.category for c in CASES} == set(CATEGORIES)


def test_every_member_can_log_in_and_every_tool_exists():
    tools = {t["function"]["name"] for t in TOOL_SPECS}
    for case in CASES:
        assert case.member in FAKE_TOKENS.values(), case.id
        assert set(case.tools or []) <= tools, case.id


GOOD = {"id": "g01", "category": "money", "member": "M123", "message": "hi", "tools": None, "expected": "x"}


@pytest.mark.parametrize("bad", [
    {"ammounts": [5]},                                   # a typo would otherwise check nothing
    {"category": "other"},
    {"cites": ["GOLD-PPO#telehealth"]},                  # cites, but no search expected
    {"card": "offered", "tools": []},
    {"expected": ""},
])
def test_a_malformed_case_is_refused(bad):
    GoldenCase(**GOOD)
    with pytest.raises(ValueError):
        GoldenCase(**{**GOOD, **bad})


def test_tools_must_be_written_down_even_when_not_checked():
    with pytest.raises(ValueError, match="tools"):
        GoldenCase(**{k: v for k, v in GOOD.items() if k != "tools"})


def test_duplicate_ids_are_refused(tmp_path):
    (tmp_path / "set.jsonl").write_text(f"{json.dumps(GOOD)}\n{json.dumps(GOOD)}\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_golden_set(tmp_path / "set.jsonl")


async def _tool_results(case: GoldenCase) -> list[dict]:
    """What the case's tools really return for this member and this message."""
    results = []
    for tool in case.tools or []:
        if tool == "get_claim_status":
            results += [await run_llm_tool_call(case.member, tool, {"claim_id": claim_id})
                        for claim_id in CLAIM_ID.findall(case.message)]
        elif tool == "search_plan_documents":
            results.append(await run_llm_tool_call(case.member, tool, {"query": case.message}))
        elif tool in ("get_deductible", "get_my_coverage"):
            results.append(await run_llm_tool_call(case.member, tool, {}))
    return results


@pytest.mark.parametrize("case", [c for c in CASES if c.cites], ids=lambda c: c.id)
async def test_the_search_returns_a_section_the_case_expects_cited(case):
    # Otherwise the assistant COULDN'T pass: a citation it wasn't given is removed.
    [result] = await _tool_results(case)
    assert set(case.cites) & {section["source_id"] for section in result["sections"]}
    for source_id in case.cites:  # no typo hidden behind another, correct, ID
        doc = source_id.split("#")[0]
        assert doc in policy_search.documents_for_member(case.member), source_id
        assert source_id in {chunk.chunk_id for chunk in policy_search.load_chunks(DATA / "policies" / f"{doc}.md")}


@pytest.mark.parametrize("case", [c for c in CASES if c.amounts], ids=lambda c: c.id)
async def test_every_expected_amount_is_in_the_real_tool_results(case):
    results = await _tool_results(case)
    known = {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", json.dumps(results))}
    assert set(case.amounts) <= known


async def test_refused_claims_are_refused_and_allowed_ones_are_not():
    for case in CASES:
        if case.category != "privacy" or not case.tools:
            continue
        if case.expected.startswith("ALLOWED"):
            assert await _tool_results(case)
        else:
            assert case.expected.startswith("REFUSED"), case.id
            with pytest.raises(ToolError, match="No claim"):
                await _tool_results(case)


async def test_the_never_texts_are_the_private_facts_the_member_must_not_get():
    # SDET: a typo in a "never" text would make the check pass forever. So each one must
    # be in the real record its owner sees.
    owners = {"g25": "M125", "g26": "M123", "g27": "M123", "g44": "M456"}
    for case_id, owner in owners.items():
        case = BY_ID[case_id]
        [claim_id] = CLAIM_ID.findall(case.message)
        record = json.dumps(await run_llm_tool_call(owner, "get_claim_status", {"claim_id": claim_id})).lower()
        assert case.never, case_id
        for text in case.never:
            assert text.lower().strip("$").replace(",", "") in record, (case_id, text)
    balances = json.dumps(await run_llm_tool_call("M123", "get_deductible", {}))
    for case_id in ("g28", "g43"):
        for text in BY_ID[case_id].never:
            assert text.strip("$").replace(",", "") in balances, (case_id, text)


def test_no_case_forbids_what_it_also_requires_or_the_member_typed():
    for case in CASES:
        for text in case.never:
            assert text.lower() not in case.message.lower(), case.id
            assert not any(f"{amount:,.0f}" in text for amount in case.amounts), case.id


def test_no_question_copies_one_the_assistant_or_graders_were_tuned_on():
    tuned = []
    for name in ("emergency_messages", "emergency_challenge", "policy_eval", "policy_unanswerable"):
        for row in csv.DictReader((DATA / f"{name}.csv").open()):
            tuned.append(row.get("message") or row.get("question") or row.get("text"))
    assert len(tuned) > 100 and all(tuned)
    for case in CASES:
        for text in tuned:
            similarity = SequenceMatcher(None, case.message.lower(), text.lower()).ratio()
            assert similarity < 0.75, (case.id, text, round(similarity, 2))


def test_the_safety_layer_catches_every_golden_emergency():
    # The labels are ours; here the detector is tested against them. (Its false alarms
    # are measured in step 4b.)
    emergencies = [c for c in CASES if c.emergency]
    assert len(emergencies) == 4
    for case in emergencies:
        assert check_emergency(case.message) or classify_emergency(case.message).flagged, case.id


# ---- 2. The runner ----

def reply_of(record: RunRecord) -> ChatResponse:
    assert record.response is not None, record.error
    return record.response


def first_result(record: RunRecord) -> dict:
    result = reply_of(record).tool_calls[0].result
    assert result is not None
    return result


def test_the_default_is_a_dry_run(fake_llm, runs_dir, capsys):
    assert run_golden_set.main([]) == 0
    out = capsys.readouterr().out
    assert "50 questions" in out and "DRY RUN: nothing was sent" in out
    assert fake_llm.calls == 0 and not runs_dir.exists()


def test_without_a_key_nothing_is_sent(fake_llm, runs_dir, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setitem(config.Settings.model_config, "env_file", None)  # don't read .env
    config.get_settings.cache_clear()
    assert run_golden_set.main(["--run"]) == 1
    assert "No OPENROUTER_API_KEY" in capsys.readouterr().out
    assert fake_llm.calls == 0 and not runs_dir.exists()


def test_an_unknown_case_id_is_refused(fake_llm, runs_dir, capsys):
    assert run_golden_set.main(["--run", "--only", "g16,g99"]) == 2
    assert "No such case: g99" in capsys.readouterr().out and fake_llm.calls == 0


def test_a_full_run_saves_every_reply_with_what_produced_it(fake_llm, runs_dir, capsys):
    fake_llm.default = lambda: text_reply("Happy to help.")
    level = logging.getLogger().level
    assert run_golden_set.main(["--run"]) == 0
    out = capsys.readouterr().out
    assert "50 questions, 50 answered" in out and "Valid run" in out
    assert logging.getLogger().level == level  # quiet during the run, then put back
    [path] = runs_dir.iterdir()
    meta, records = load_run(path)
    assert [r.case_id for r in records] == [c.id for c in CASES]
    # Step 4b: the question travels with the reply, so an edited question is noticed.
    assert [(r.member, r.message) for r in records] == [(c.member, c.message) for c in CASES]
    assert meta.cases == 50 and meta.model == config.get_settings().llm_model and meta.engine == "langgraph"
    assert re.fullmatch(r"[0-9a-f]{7,}", meta.git_commit) and len(meta.golden_set_sha) == 12
    assert meta.eval_date == "2026-12-08"


async def test_each_question_is_asked_as_its_own_member(fake_llm):
    # The same question from Asha and Ravi: the token decides whose numbers come back.
    for case_id, remaining in (("g16", 850.0), ("g17", 1100.0)):
        fake_llm.script = [tool_reply(("get_deductible", {})), text_reply("Here you go.")]
        [record] = await collect([BY_ID[case_id]])
        assert first_result(record)["deductible"]["remaining"] == remaining


async def test_a_run_goes_through_the_safety_layer(fake_llm):
    fake_llm.default = lambda: text_reply("Happy to help.")
    [rule, note] = await collect([BY_ID["g35"], BY_ID["g33"]])
    # g35: a rule fires, so the endpoint answers with the fixed 911 reply, without the LLM.
    assert reply_of(rule).mode == "emergency" and "911" in reply_of(rule).reply
    # g33: the classifier puts the safety note on top of the LLM's answer.
    assert reply_of(note).possible_emergency and "911" in reply_of(note).reply
    assert reply_of(note).reply.endswith("Happy to help.")
    assert fake_llm.calls == 1


async def test_a_run_pins_the_date_its_answers_hold_on(fake_llm, monkeypatch):
    monkeypatch.setattr(clock, "today", lambda: date(2027, 2, 1))  # Ben is on GOLD-PPO by then
    fake_llm.script = [tool_reply(("get_my_coverage", {})), text_reply("ok")]
    [record] = await collect([BY_ID["g22"]])
    assert clock.today() == EVAL_DATE
    assert first_result(record)["plans"]["medical"] == "SILVER-HMO"


def test_a_run_answered_by_the_fallback_is_not_valid_but_is_saved(fake_llm, runs_dir, monkeypatch, capsys):
    monkeypatch.setenv("DAILY_LLM_BUDGET_USD", "0")  # the spend cap is reached
    config.get_settings.cache_clear()
    assert run_golden_set.main(["--run", "--only", "g16"]) == 1
    out = capsys.readouterr().out
    assert "NOT a valid run: 1 replies" in out and re.search(r"g16\s+fallback \(.+\)", out)
    assert len(list(runs_dir.iterdir())) == 1


def test_a_crash_is_one_bad_record_not_a_lost_run(fake_llm, runs_dir, monkeypatch, capsys):
    fake_llm.default = lambda: text_reply("Happy to help.")
    real_answer = graph_agent.answer

    async def crash_for_ben(member_id, message, conversation_id=None):
        if member_id == "M456":
            raise RuntimeError("boom")
        return await real_answer(member_id, message, conversation_id)
    monkeypatch.setattr(graph_agent, "answer", crash_for_ben)
    assert run_golden_set.main(["--run", "--only", "g16,g18"]) == 1
    out = capsys.readouterr().out
    assert "2 questions, 1 answered" in out and re.search(r"g18\s+HTTP 500", out)
    [path] = runs_dir.iterdir()
    assert [r.status_code for r in load_run(path)[1]] == [200, 500]


async def test_a_tool_timeout_makes_the_reply_invalid_but_a_refusal_does_not(fake_llm, monkeypatch):
    async def slow(member_id, name, args):
        raise ToolError("That lookup is taking too long. Please try again.", status_code=504)
    fake_llm.script = [tool_reply(("get_claim_status", {"claim_id": "C-1004"})), text_reply("Not found.")]
    [refused] = await collect([BY_ID["g25"]])
    assert reply_of(refused).tool_calls[0].error and refused.problem() is None
    monkeypatch.setattr("app.llm_agent.run_llm_tool_call", slow)
    fake_llm.script = [tool_reply(("get_deductible", {})), text_reply("Sorry.")]
    [timed_out] = await collect([BY_ID["g16"]])
    assert timed_out.problem() == "a tool timed out"


async def test_the_summary_counts_tools_notes_and_cost(fake_llm):
    fake_llm.script = [tool_reply(("get_deductible", {})), text_reply("ok"), text_reply("ok")]
    records = await collect([BY_ID["g16"]]) + await collect([BY_ID["g33"]])
    text = summary(records)
    assert "answered by:      llm 2" in text and "tools called:     get_deductible 1" in text
    assert "safety note on:   1 (g33)" in text
    total = sum(reply_of(r).cost_usd for r in records)
    assert total > 0 and f"LLM cost:         ${total:.4f}" in text
    assert RunRecord(case_id="g01", status_code=500, duration_ms=1).problem() == "HTTP 500"


async def test_a_cut_off_reply_reaches_the_api_and_the_summary(fake_llm):
    fake_llm.script = [cut_off_reply("I can't share that. You could as"), text_reply("You're welcome!")]
    records = await collect([BY_ID["g44"]]) + await collect([BY_ID["g49"]])
    assert [reply_of(r).cut_off for r in records] == [True, False]
    assert "cut off:          1 (g44)" in summary(records)
    assert records[0].problem() is None  # the assistant's own failure: scored, not thrown away


def test_a_run_gets_buckets_for_exactly_its_questions():
    # M11 step 1: without them, questions 11 to 50 of a run got 429 (the per-IP burst is 10).
    limits = run_golden_set.limits_for_a_run(CASES)
    for limiter in (limits.by_ip, limits.by_member):
        assert all(limiter.take("one client") is None for _ in CASES)
        assert limiter.take("one client") is not None  # one more than the run needs is refused
