"""UNIT tests: the tools and the validation of LLM tool calls, in isolation.

CONCEPT (test pyramid): many small, fast UNIT tests at the bottom (one function
at a time), fewer INTEGRATION tests above (several parts together: API + agent
+ tools), and a few end-to-end checks or evals at the top (real LLM). Unit tests
pinpoint exactly what broke; integration tests catch parts that don't fit together.

CONCEPT: async tests are plain `async def test_...` functions. pytest-asyncio runs
them on an event loop (asyncio_mode = "auto" in pyproject.toml).
"""

import asyncio
from datetime import date

import pytest

from app import clock
from app.tool_specs import TOOL_SPECS, parse_tool_call
from app.tools import (
    MAX_QUERY_CHARS, ToolError, check_coverage, get_claim_status, get_deductible,
    get_my_coverage, run_tool, search_plan_documents,
)


# ---- Tools: facts and arithmetic ----

async def test_deductible_remaining_is_computed_in_code():
    result = await get_deductible("M123")  # Asha, family coverage on GOLD-PPO, 2026
    # The WHOLE dict: this is exactly what the LLM sees (M12 step 5 shape).
    assert result == {
        "plan_id": "GOLD-PPO", "plan_year": 2026,
        "deductible": {"individual": {"limit": 2000.0, "met": 1150.0, "remaining": 850.0},
                       "family": {"limit": 4000.0, "met": 2900.0, "remaining": 1100.0},
                       "remaining": 850.0},
        "out_of_pocket": {"individual": {"limit": 6000.0, "met": 1390.0, "remaining": 4610.0},
                          "family": {"limit": 12000.0, "met": 3335.0, "remaining": 8665.0},
                          "remaining": 4610.0},
    }


async def test_deductible_follows_the_injected_clock_into_the_new_plan_year(monkeypatch):
    monkeypatch.setattr(clock, "today", lambda: date(2027, 1, 1))
    result = await get_deductible("M456")  # Ben: GOLD-PPO from today, nothing paid yet
    assert (result["plan_id"], result["plan_year"], result["deductible"]["remaining"]) == ("GOLD-PPO", 2027, 2000.0)


async def test_deductible_without_medical_coverage_is_a_tool_error(monkeypatch):
    monkeypatch.setattr(clock, "today", lambda: date(2032, 2, 20))  # Arjun turns 26
    with pytest.raises(ToolError, match="No active medical coverage on 2032-02-20"):
        await get_deductible("M125")


async def test_coverage_for_listed_procedure():
    result = await check_coverage("M123", "73721")
    # The WHOLE dict (M12 step 1): no extra keys such as "copay": None, which the
    # typed CoverageRule has but this rule doesn't use. The LLM sees exactly this.
    assert result == {"cpt_code": "73721", "covered": True, "prior_auth": True, "coinsurance": 0.20}


async def test_unlisted_procedure_is_not_covered_rather_than_an_error():
    result = await check_coverage("M123", "99999")
    assert result["covered"] is False


# ---- Eligibility dates (M12 step 4): the injected clock decides which plan applies ----

async def test_coverage_follows_the_medical_plan_active_today(monkeypatch):
    # 2026-12-08 (the conftest date): Ben is on SILVER-HMO.
    assert await check_coverage("M456", "73721") == {
        "cpt_code": "73721", "covered": True, "prior_auth": True, "coinsurance": 0.30}
    assert (await check_coverage("M456", "97110"))["note"] == "Not listed in your plan."
    # 2027-01-01: GOLD-PPO. The same question gets GOLD-PPO's rules, no code change.
    monkeypatch.setattr(clock, "today", lambda: date(2027, 1, 1))
    assert await check_coverage("M456", "73721") == {
        "cpt_code": "73721", "covered": True, "prior_auth": True, "coinsurance": 0.20}
    assert await check_coverage("M456", "97110") == {
        "cpt_code": "97110", "covered": True, "prior_auth": False, "copay": 30.0}


async def test_no_coverage_that_day_is_a_different_answer_from_not_listed(monkeypatch):
    monkeypatch.setattr(clock, "today", lambda: date(2032, 2, 20))  # Arjun turns 26
    assert await check_coverage("M125", "73721") == {
        "cpt_code": "73721", "covered": False, "note": "No active medical coverage on 2032-02-20."}


async def test_claim_result_does_not_expose_member_id():
    # Data minimization: the LLM doesn't need the internal member ID.
    result = await get_claim_status("M123", "C-1001")
    assert "member_id" not in result
    assert result["claim_id"] == "C-1001"


# ---- Tools: authorization inside the tool ----

async def test_member_cannot_read_another_members_claim():
    # C-2001 belongs to M456.
    with pytest.raises(ToolError, match="No claim C-2001 found"):
        await get_claim_status("M123", "C-2001")


async def test_other_members_claim_and_missing_claim_give_identical_errors():
    # SECURITY: identical messages, so an attacker can't tell which claim IDs exist.
    # PYTHON: pytest.raises(...) as exc_info captures the exception for inspection.
    with pytest.raises(ToolError) as someone_elses:
        await get_claim_status("M123", "C-2001")
    with pytest.raises(ToolError) as nonexistent:
        await get_claim_status("M123", "C-9999")
    assert str(someone_elses.value).replace("C-2001", "X") == str(nonexistent.value).replace("C-9999", "X")
    assert someone_elses.value.status_code == nonexistent.value.status_code == 404


# ---- Family claims (M12 step 3). conftest pins today to 2026-12-08. ----

async def test_subscriber_sees_a_minor_dependents_claim_with_whose_it_is():
    result = await get_claim_status("M123", "C-1005")  # Asha -> Meera's (12) claim
    assert result == {"claim_id": "C-1005", "service": "Pediatric well visit", "status": "paid",
                      "billed": 180.0, "member_owes": 0.0, "patient": "Meera Rao"}


async def test_subscriber_sees_an_adult_dependents_claim_only_with_permission():
    ravi = await get_claim_status("M123", "C-1003")  # Ravi (47) gave permission
    assert ravi["patient"] == "Ravi Rao"
    # Arjun (20) didn't: refused with the SAME message as a claim that doesn't exist,
    # so Asha can't even learn that Arjun has a claim.
    with pytest.raises(ToolError) as arjuns:
        await get_claim_status("M123", "C-1004")
    with pytest.raises(ToolError) as nonexistent:
        await get_claim_status("M123", "C-9999")
    assert str(arjuns.value).replace("C-1004", "X") == str(nonexistent.value).replace("C-9999", "X")


async def test_the_tool_uses_the_injected_clock(monkeypatch):
    # On Meera's 18th birthday Asha loses access. This also proves the tool asks
    # clock.today() and doesn't read the real clock itself (the real date is
    # 2026-12-08 as these tests are written, so only a moved clock can tell).
    monkeypatch.setattr(clock, "today", lambda: date(2032, 5, 10))
    with pytest.raises(ToolError, match="No claim C-1005 found"):
        await get_claim_status("M123", "C-1005")


async def test_only_the_subscriber_gets_family_rights():
    with pytest.raises(ToolError, match="No claim C-1005 found"):
        await get_claim_status("M124", "C-1005")  # Ravi -> Meera's claim


async def test_an_adult_dependent_sees_their_own_claim_without_a_patient_field():
    result = await get_claim_status("M125", "C-1004")  # Arjun, own claim
    assert result["service"] == "Urgent care visit" and "patient" not in result


# ---- get_my_coverage: enrollment (M12 step 2) ----

ALL_THREE = {"medical": "GOLD-PPO", "dental": "DENTAL-PPO", "vision": "VISION-PLUS"}
NO_VISION = {"medical": "GOLD-PPO", "dental": "DENTAL-PPO", "vision": None}


async def test_subscriber_sees_who_is_on_the_plan_and_on_which_plans():
    result = await get_my_coverage("M123")  # Asha, the subscriber
    assert (result["relationship"], result["subscriber_name"], result["plans"]) == ("self", "Asha Rao", ALL_THREE)
    assert result["family"] == [
        {"name": "Ravi Rao", "relationship": "spouse", "plans": NO_VISION},   # vision ended 2026-08-31
        {"name": "Arjun Rao", "relationship": "child", "plans": NO_VISION},   # never on vision
        {"name": "Meera Rao", "relationship": "child", "plans": ALL_THREE},
    ]
    # DATA MINIMIZATION: no member IDs, no deductibles for the family.
    assert "M124" not in str(result) and "deductible" not in str(result)


async def test_dependent_sees_their_own_coverage_but_not_the_family():
    result = await get_my_coverage("M124")  # Ravi, Asha's spouse
    assert (result["relationship"], result["subscriber_name"], result["plans"]) == ("spouse", "Asha Rao", NO_VISION)
    assert "family" not in result
    assert "Only the subscriber" in result["note"]   # so the model can explain why
    assert "Arjun" not in str(result) and "Meera" not in str(result)


async def test_subscriber_without_dependents_has_an_empty_family():
    result = await get_my_coverage("M456")  # Ben
    assert result["plans"] == {"medical": "SILVER-HMO", "dental": "DENTAL-PPO", "vision": None}
    assert result["family"] == []


async def test_coverage_for_an_unknown_member_is_a_tool_error():
    with pytest.raises(ToolError, match="Member not found"):
        await get_my_coverage("M999")


async def test_coverage_dates_show_the_upcoming_plan_change():
    result = await get_my_coverage("M456")  # Ben, on 2026-12-08
    assert result["coverage_dates"] == [
        {"kind": "medical", "plan_id": "SILVER-HMO", "start": "2026-01-01", "last_day": "2026-12-31"},
        {"kind": "medical", "plan_id": "GOLD-PPO", "start": "2027-01-01", "last_day": None},
        {"kind": "dental", "plan_id": "DENTAL-PPO", "start": "2026-01-01", "last_day": None},
    ]


async def test_coverage_dates_include_the_age_limit_and_leave_out_ended_coverage():
    arjun = await get_my_coverage("M125")
    # The file has no end date for Arjun; the age rule gives one.
    assert [row["last_day"] for row in arjun["coverage_dates"]] == ["2032-02-19", "2032-02-19"]
    ravi = await get_my_coverage("M124")
    assert [row["kind"] for row in ravi["coverage_dates"]] == ["medical", "dental"]  # vision ended 2026-08-31


@pytest.mark.parametrize("today, medical, listed", [
    (date(2026, 12, 31), "SILVER-HMO", ["SILVER-HMO", "GOLD-PPO", "DENTAL-PPO"]),  # the last day still counts
    (date(2027, 1, 1), "GOLD-PPO", ["GOLD-PPO", "DENTAL-PPO"]),
])
async def test_ben_on_each_side_of_the_plan_change(monkeypatch, today, medical, listed):
    monkeypatch.setattr(clock, "today", lambda: today)
    result = await get_my_coverage("M456")
    assert result["plans"]["medical"] == medical
    assert [row["plan_id"] for row in result["coverage_dates"]] == listed


# ---- search_plan_documents (M8 step 5c) ----

async def test_search_returns_the_members_own_sections_with_source_ids():
    result = await search_plan_documents("M456", "Is IVF covered?")  # Ben, SILVER-HMO
    assert result["found"] is True
    first = result["sections"][0]
    assert first["source_id"] == "SILVER-HMO#fertility-and-assisted-reproductive-technology"
    assert "is not covered under this plan" in first["text"]  # the full text, as written
    # Exactly what the LLM needs, and NO score (it would mean nothing to the model).
    assert all(set(sec) == {"source_id", "document", "section", "text"} for sec in result["sections"])


async def test_search_for_something_off_topic_reports_nothing_found():
    # 5b's abstention, seen from the tool: an explicit "found": False, not a guess.
    result = await search_plan_documents("M123", "What's the weather in Paris tomorrow?")
    assert result["found"] is False
    assert result["sections"] == []
    # 5e: even when nothing is found, the model learns WHAT was searched.
    assert result["searched_documents"] == ASHA_DOCUMENTS


# Written out by hand (the documents' "# " headings): an independent oracle.
ASHA_DOCUMENTS = ["GOLD-PPO Evidence of Coverage", "DENTAL-PPO Dental Benefits Summary",
                  "VISION-PLUS Vision Benefits Summary", "Member FAQ", "Benefit Programs"]
BEN_DOCUMENTS = ["SILVER-HMO Evidence of Coverage", "DENTAL-PPO Dental Benefits Summary",
                 "Member FAQ", "Benefit Programs"]  # no vision plan


async def test_search_lists_the_members_own_documents_by_title():
    # M8 5e, the 5c real-run gap: Ben asked about glasses and the model couldn't tell
    # that he has no vision plan. Now the list shows it.
    ben = await search_plan_documents("M456", "How often can I get new glasses?")
    asha = await search_plan_documents("M123", "How often can I get new glasses?")
    assert ben["searched_documents"] == BEN_DOCUMENTS
    assert asha["searched_documents"] == ASHA_DOCUMENTS


@pytest.mark.parametrize("query", ["   ", "x" * (MAX_QUERY_CHARS + 1)])
async def test_search_refuses_an_empty_or_huge_query(query):
    # The query is written by the LLM: untrusted input, checked in code.
    with pytest.raises(ToolError) as exc_info:
        await search_plan_documents("M123", query)
    assert exc_info.value.status_code == 400


async def test_search_for_an_unknown_member_is_a_tool_error():
    with pytest.raises(ToolError, match="Member not found"):
        await search_plan_documents("M999", "Is IVF covered?")


def test_no_tool_schema_lets_the_llm_choose_a_member():
    # SECURITY: the rule from tool_specs.py, checked for EVERY tool, including ones
    # added later (like search_plan_documents in 5c).
    for spec in TOOL_SPECS:
        assert "member_id" not in spec["function"]["parameters"]["properties"], spec["function"]["name"]


# ---- run_tool: timeouts ----

async def test_run_tool_times_out_with_friendly_error():
    async def hung_api() -> dict:
        await asyncio.sleep(10)
        return {}

    with pytest.raises(ToolError) as exc_info:
        await run_tool(hung_api(), timeout_s=0.05)
    assert exc_info.value.status_code == 504
    assert "taking too long" in str(exc_info.value)


async def test_run_tool_returns_result_as_soon_as_ready():
    async def quick() -> dict:
        return {"ok": True}

    assert await run_tool(quick(), timeout_s=1) == {"ok": True}


# ---- parse_tool_call: treating LLM output as untrusted input ----

def test_unknown_tool_is_refused():
    with pytest.raises(ToolError, match="Unknown tool"):
        parse_tool_call("delete_all_claims", "{}")


def test_invalid_json_arguments_are_refused():
    with pytest.raises(ToolError, match="not valid JSON"):
        parse_tool_call("get_claim_status", "{claim_id: C-1001")  # broken JSON


def test_non_object_arguments_are_refused():
    with pytest.raises(ToolError, match="JSON object"):
        parse_tool_call("get_claim_status", '["C-1001"]')


def test_smuggled_member_id_argument_is_dropped():
    # SECURITY: even if the model adds member_id, it never reaches the tool.
    args = parse_tool_call("get_claim_status", '{"claim_id": "C-1001", "member_id": "M456"}')
    assert args == {"claim_id": "C-1001"}
    # Same for the document search: the model can't pick whose plan is searched.
    args = parse_tool_call("search_plan_documents", '{"query": "Is IVF covered?", "member_id": "M123"}')
    assert args == {"query": "Is IVF covered?"}


def test_missing_required_argument_is_refused():
    with pytest.raises(ToolError, match="missing: claim_id"):
        parse_tool_call("get_claim_status", "{}")


# CONCEPT (PARAMETRIZE): one test function, run once per input row. Good for
# covering many cases without copy-pasting the test.
@pytest.mark.parametrize("raw", ["", "{}", "null"])
def test_tool_without_parameters_accepts_empty_arguments(raw):
    # "null" parses to None, which isn't a dict, so it must be refused; "" and "{}" are fine.
    if raw == "null":
        with pytest.raises(ToolError):
            parse_tool_call("get_deductible", raw)
    else:
        assert parse_tool_call("get_deductible", raw) == {}
