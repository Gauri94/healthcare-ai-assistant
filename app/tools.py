"""The tools the agent can call.

CONCEPT (agents): a TOOL is a normal function the LLM can ask us to run. The LLM
only *chooses* a tool and its arguments; our code runs it and returns the result.
So the LLM never touches the data directly, and these functions are where
facts, identity and security are enforced.

CONCEPT (async): tools are `async` because real ones wait on slow I/O (a claims
API, a database, a vector search). While one tool waits, the event loop can run
other tools or serve other members' requests on the same server.
"""

import asyncio  # Python's built-in library for async code: event loop, sleep, gather, timeout
from collections.abc import Coroutine  # type of an un-awaited coroutine (used by run_tool)
from typing import Any

from app import access, accumulators, clock, data, eligibility  # works because app/__init__.py makes "app" a package
from app.policy_search import document_title, documents_for_member, hybrid_search


# CONCEPT: a CUSTOM EXCEPTION. Subclassing Exception gives us our own error type,
# so the agent can tell two kinds of failure apart:
#   - ToolError  -> expected ("claim not found"): explain it politely to the member
#   - anything else (KeyError, TypeError...) -> a bug: log it, show a generic error
class ToolError(Exception):
    """A tool failed in a way the agent should explain to the member."""

    # PYTHON: __init__ runs when the exception is created: ToolError("msg", 504).
    # super().__init__(message) lets the parent Exception store the message, so
    # str(err) still returns it. We add one extra attribute, status_code, which the
    # API layer (app/main.py) uses as the HTTP status.
    # CONCEPT (HTTP): 404 = not found, 504 = an upstream service timed out.
    def __init__(self, message: str, status_code: int = 404):
        super().__init__(message)
        self.status_code = status_code


async def simulate_latency(seconds: float) -> None:
    """Pretend to wait on a slow external API (non-blocking).

    CONCEPT (testability): every fake delay goes through this ONE function, so tests
    can swap it for a no-op and run in milliseconds instead of seconds (see
    tests/conftest.py). Real tools would await an HTTP or database call here instead.
    """
    await asyncio.sleep(seconds)


# PYTHON: `async def` defines a COROUTINE FUNCTION. Calling get_deductible("M123")
# does NOT run it; it returns a paused coroutine object. It only runs when
# something awaits it (`await get_deductible(...)`) or schedules it (asyncio.gather).
#
# PYTHON: `member_id: str` and `-> dict` are TYPE HINTS. Python doesn't enforce
# them at runtime, but editors use them for autocomplete, FastAPI/Pydantic use them
# to validate input (M2), and LLM tool definitions can be generated from them (M3).
#
# SECURITY: member_id is always the LOGGED-IN member, passed in by our code from
# the session token. The LLM never supplies it, so a prompt like
# "show me M456's deductible" can't change whose data is read.
async def get_deductible(member_id: str) -> dict:
    # CONCEPT: `await` = "pause this coroutine until the slow thing finishes, and let
    # the event loop run other work meanwhile". asyncio.sleep is a NON-BLOCKING wait,
    # standing in for network latency. (time.sleep would BLOCK the whole loop.)
    await simulate_latency(0.8)  # simulated API latency

    # PYTHON: dict.get(key) returns None if the key is missing, instead of raising
    # KeyError like data.MEMBERS[member_id] would.
    member = data.MEMBERS.get(member_id)
    if member is None:
        raise ToolError("Member not found.")

    # CONCEPT: the arithmetic happens HERE in code, not in the LLM. LLMs are
    # unreliable at math and may invent numbers; tools return exact facts and the
    # LLM only puts them into words.
    # M12 step 5: the deductible AND the out-of-pocket maximum, for the person and
    # (on family coverage) the family, for the plan active today. Real output for Ravi:
    #   {"plan_id": "GOLD-PPO", "plan_year": 2026,
    #    "deductible": {"individual": {"limit": 2000.0, "met": 300.0, "remaining": 1700.0},
    #                   "family":     {"limit": 4000.0, "met": 2900.0, "remaining": 1100.0},
    #                   "remaining": 1100.0},
    #    "out_of_pocket": {... same shape ...}}
    # The top "remaining" is THE answer to "how much is left?": the family rule is
    # already applied, so the LLM never has to compare or subtract.
    # SECURITY (DATA MINIMIZATION): the family part is a TOTAL. It doesn't say who
    # paid what, the same as the family line on a real Explanation of Benefits. Each
    # person's own amounts stay private (claim access rules are in app/access.py).
    today = clock.today()
    result = accumulators.totals(member, today)
    if result is None:
        raise ToolError(f"No active medical coverage on {today.isoformat()}.")
    return result


async def get_claim_status(member_id: str, claim_id: str) -> dict:
    await simulate_latency(1.0)
    claim = data.CLAIMS.get(claim_id)

    # SECURITY: AUTHORIZATION INSIDE THE TOOL. claim_id may come from the member's
    # chat text (via the LLM), so it's untrusted. We check ownership here, at the
    # data access point, so even a prompt-injected LLM can't read another member's claim.
    #
    # SECURITY: we return the SAME message for "doesn't exist" and "belongs to
    # someone else". Different messages would let an attacker probe which claim IDs
    # exist (an "enumeration" leak).
    #
    # M12 step 3: "may see" is no longer just "owns it". access.can_view_claims adds
    # the family rules (a subscriber sees a minor dependent's claims, or an adult
    # dependent's with permission). Same identical message when refused: telling
    # Asha "C-1004 exists but it's private" would itself leak that Arjun (an adult)
    # had a claim. The prompt lets the model explain the GENERAL rule instead.
    if claim is None or not access.can_view_claims(member_id, claim.member_id, on=clock.today()):
        # PYTHON: f-string. Anything in {braces} is evaluated and inserted into the text.
        raise ToolError(f"No claim {claim_id} found on your account.")

    # PYDANTIC: model_dump turns the Claim into a plain dict for the LLM;
    # exclude={"member_id"} leaves out the owner's ID (data minimization: don't hand
    # the LLM more than it needs). For the member's OWN claim, the same dict as before M12:
    #   {"claim_id": "C-1001", "service": "Physical therapy", "status": "paid",
    #    "billed": 240.0, "member_owes": 40.0}
    result = claim.model_dump(exclude={"member_id"})
    # For a family member's claim, add whose it is, so the reply can say "Meera's
    # well visit" instead of sounding like it was Asha's. Only then: for an own claim
    # the name is not needed, so it's not sent.
    if claim.member_id != member_id:
        result["patient"] = data.MEMBERS[claim.member_id].name
    return result


async def check_coverage(member_id: str, cpt_code: str) -> dict:
    await simulate_latency(1.5)  # the slowest tool, so it decides the total time in gather()
    member = data.MEMBERS.get(member_id)
    if member is None:
        raise ToolError("Member not found.")

    # Coverage depends on the member's PLAN, so we look up their plan_id first
    # and then use the (plan_id, cpt_code) tuple as the key.
    # M12 step 4: the MEDICAL plan active TODAY (eligibility first, benefits second).
    # Ben's knee MRI (73721): SILVER-HMO's rule (30% coinsurance) until 2026-12-31,
    # GOLD-PPO's (20%) from 2027-01-01.
    today = clock.today()
    plan_id = eligibility.active_plan(member, "medical", today)
    if plan_id is None:
        # Not ELIGIBLE is different from "the plan doesn't cover it": say which.
        return {"cpt_code": cpt_code, "covered": False,
                "note": f"No active medical coverage on {today.isoformat()}."}
    rule = data.COVERAGE.get((plan_id, cpt_code))
    if rule is None:
        # CONCEPT: "not covered" is a normal ANSWER, not an error, so we return it
        # instead of raising. Raise only when the tool genuinely couldn't do its job.
        return {"cpt_code": cpt_code, "covered": False, "note": "Not listed in your plan."}
    # exclude_none drops the fields this rule doesn't use (a coinsurance rule has no
    # copay), so the LLM gets the same dict as before M12:
    #   {"cpt_code": "73721", "covered": True, "prior_auth": True, "coinsurance": 0.2}
    return rule.model_dump(exclude={"plan_id"}, exclude_none=True)


# =============================================================================
# Enrollment: who is covered, on which plans (M12 step 2)
# =============================================================================
def _plans(member: data.Member) -> dict[str, str | None]:
    # M12 step 4: the plans active TODAY (None = not covered by that kind of plan today).
    return eligibility.active_plans(member, clock.today())


def _current_and_upcoming(member: data.Member) -> list[dict]:
    """The member's own coverages that haven't ended, with their dates (M12 step 4).

    So "Am I changing plans?" or "When does my coverage end?" can be answered. Ben on
    2026-12-08:
      [{"kind": "medical", "plan_id": "SILVER-HMO", "start": "2026-01-01", "last_day": "2026-12-31"},
       {"kind": "medical", "plan_id": "GOLD-PPO", "start": "2027-01-01", "last_day": None},
       {"kind": "dental", "plan_id": "DENTAL-PPO", "start": "2026-01-01", "last_day": None}]
    last_day includes rules: Arjun's medical shows "2032-02-19" (the day before turning 26)
    though the file has no end date. Ended coverages (Ravi's vision) are history, left out.
    Dates as ISO strings: tool results are sent with json.dumps, which can't encode a date.
    """
    today = clock.today()
    rows = []
    for coverage in member.coverages:
        last_day = eligibility.last_covered_day(member, coverage)
        if last_day is None or last_day >= today:
            rows.append({"kind": coverage.kind, "plan_id": coverage.plan_id,
                         "start": coverage.start.isoformat(),
                         "last_day": last_day.isoformat() if last_day else None})
    return rows


async def get_my_coverage(member_id: str) -> dict:
    """Which plans the logged-in member is enrolled in; for the subscriber, the family too.

    CONCEPT (ENROLLMENT vs HEALTH DATA): WHO is on the plan is the SUBSCRIBER's
    business: they enrolled everyone and usually pay for it. So the subscriber sees
    each family member's name, relationship and plans. A dependent sees their own
    coverage and the subscriber's name (it's printed on their ID card too), but not
    the rest of the family. Claims and other HEALTH data are a separate, stricter
    question (an adult child's claims are private even from the subscriber): step 3.

    Real output for Asha (M123), the subscriber:
      {"relationship": "self", "subscriber_name": "Asha Rao",
       "plans": {"medical": "GOLD-PPO", "dental": "DENTAL-PPO", "vision": "VISION-PLUS"},
       "coverage_dates": [... Asha's own coverages with start and last_day (step 4) ...],
       "family": [
         {"name": "Ravi Rao",  "relationship": "spouse",
          "plans": {"medical": "GOLD-PPO", "dental": "DENTAL-PPO", "vision": None}},  # ended 2026-08-31
         {"name": "Arjun Rao", "relationship": "child",
          "plans": {"medical": "GOLD-PPO", "dental": "DENTAL-PPO", "vision": None}},
         {"name": "Meera Rao", "relationship": "child", "plans": {... all three ...}}]}
    For Ravi (M124), a dependent: relationship "spouse", subscriber_name "Asha Rao",
    Ravi's own plans, NO "family", and a "note" saying why, so the model can explain
    instead of guessing.
    DATA MINIMIZATION: no member IDs and no deductibles for the others. "Who's on
    my plan?" needs names, relationships and plans, nothing more.
    """
    await simulate_latency(0.5)
    member = data.MEMBERS.get(member_id)
    if member is None:
        raise ToolError("Member not found.")

    family = data.family_of(member_id)  # subscriber first
    result: dict = {"relationship": member.relationship,
                    "subscriber_name": family[0].name,
                    "plans": _plans(member),
                    "coverage_dates": _current_and_upcoming(member)}  # own dates only (step 4)
    if member.relationship == "self":
        result["family"] = [{"name": m.name, "relationship": m.relationship, "plans": _plans(m)}
                            for m in family[1:]]  # Ben: [] (no dependents)
    else:
        result["note"] = "Only the subscriber can see who else is covered on this plan."
    return result


# =============================================================================
# Plan document search (M8 step 5c): RAG as a tool
# =============================================================================
# CONCEPT (AGENTIC RAG vs a RAG PIPELINE): there are two ways to add retrieval to
# an assistant.
#   PIPELINE: search on EVERY message, always paste the results into the prompt.
#     Simple, but "thanks!" or "what's my deductible?" also trigger a document
#     search, and its sections waste tokens or distract the model.
#   AGENTIC (what we do): search is one more TOOL, and the LLM decides when to call
#     it, like get_deductible. "Is IVF covered?" -> search; "status of claim C-1001"
#     -> get_claim_status; "thanks!" -> no tool. This also sidesteps the 5b known
#     limit: one-word messages score unpredictably, but they don't trigger a search.
#   THE RISK: the model may NOT search when it should, and answer from general
#     knowledge instead ("most plans cover..."). The system prompt forbids that, and
#     the M10 evals check it on real conversations.
#
# CONCEPT (QUERY REWRITING): the LLM writes the search query, not the member. Our
# eval (35 questions) measured members' own words, so the tool description asks
# for the member's question as they asked it, made self-contained: after a turn
# about IVF, "is it covered?" becomes "Is IVF covered?". Whether the LLM's queries
# search as well as members' own words is an end-to-end question for M10.
#
# WHAT THE LLM GETS BACK, for Ben asking "Is IVF covered?":
#   {"found": true, "sections": [
#     {"source_id": "SILVER-HMO#fertility-and-assisted-reproductive-technology",
#      "document": "SILVER-HMO", "section": "Fertility and assisted reproductive technology",
#      "text": "... in vitro fertilization (IVF) and egg freezing, is not covered under this plan."},
#     ...]}
#   - source_id is what the LLM cites, [SILVER-HMO#fertility-...], and what step 5d
#     checks: a citation must be a source_id this search actually returned.
#   - NO scores: a cosine like 0.62 means nothing to the model (see 5b: even
#     nonsense scores 0.4-0.5), and it might read it as "62% sure". Data minimization.
#
# CONCEPT (M8 step 5e, "searched_documents": absence of evidence): a search can only
# report what it FOUND. "Nothing about glasses" has two different causes:
#   (a) the member has no vision plan (a fact about their coverage), or
#   (b) their plans exist but don't mention it (a gap in the documents).
# The sections alone can't tell the model which. The 5c real run showed the cost:
# Ben asked "How often can I get new glasses?" and the reply ended with "...any
# vision benefit that applies to your plan". Ben has NO vision plan, but the model
# couldn't know. So every result (found or not) now lists the documents searched,
# by title. For Ben:
#   "searched_documents": ["SILVER-HMO Evidence of Coverage",
#                          "DENTAL-PPO Dental Benefits Summary",
#                          "Member FAQ", "Benefit Programs"]
# No "Vision Benefits Summary" in the list: that's (a). Titles, not IDs, because
# they say what KIND of plan each one is (real plan IDs are often codes like
# "H1234-005"). Cost: about 25 more tokens per search.
# Honest wording (the prompt asks for it): "I don't see a vision plan among your
# plan documents", NOT "you have no vision coverage". We only know what's on file;
# the member could be covered elsewhere (a spouse's employer, say).
# SECURITY: the list comes from documents_for_member(), the same function that
# picks which documents the search covers, so it can't name another member's plan.
#   - Off-topic ("What's the weather in Paris tomorrow?"): hybrid_search returns []
#     (5b), and the model gets {"found": false, "sections": [], "message": ...},
#     which the prompt turns into "I couldn't find that in your plan documents".
MAX_QUERY_CHARS = 500  # a member question, not an essay; also the JSON Schema maxLength


async def search_plan_documents(member_id: str, query: str) -> dict:
    """Find the sections of THIS member's plan documents that answer a question."""
    # Same check as the other tools: unknown member = expected failure, not a crash.
    if member_id not in data.MEMBERS:
        raise ToolError("Member not found.")
    # The query comes from the LLM: untrusted input. The JSON Schema asks for at most
    # 500 characters, but the model can ignore a schema, so we check in code.
    query = query.strip()
    if not query:
        raise ToolError("The search query was empty.", status_code=400)
    if len(query) > MAX_QUERY_CHARS:
        raise ToolError(f"The search query is too long (over {MAX_QUERY_CHARS} characters).",
                        status_code=400)

    # CONCEPT (async + CPU work, the M1 rule "never block the event loop"):
    # hybrid_search is NOT async: it runs the embedding model on the CPU (about 2 ms
    # warm, 0.4 s cold; see policy_search.warm_up). asyncio.to_thread runs it in a
    # worker thread, so the event loop keeps serving other members meanwhile.
    # (The model runs in ONNX Runtime, which releases Python's GIL, so the thread
    # really runs in parallel.)
    # SECURITY: member_id is the LOGGED-IN member (our code passes it in), so
    # documents_for_member() inside hybrid_search picks THEIR plans only.
    # NOTE: run_tool's 2 s timeout stops WAITING for the thread, but can't stop the
    # thread itself (Python can't kill threads). Fine for 2 ms of work.
    hits = await asyncio.to_thread(hybrid_search, member_id, query)
    # 5e: which documents were searched, by title (cached at startup by warm_up).
    searched = [document_title(doc_id) for doc_id in documents_for_member(member_id)]

    if not hits:
        return {"found": False, "searched_documents": searched, "sections": [],
                "message": "Nothing relevant was found in this member's plan documents."}
    return {"found": True, "searched_documents": searched, "sections": [
        {"source_id": hit.chunk.chunk_id, "document": hit.chunk.doc_id,
         "section": hit.chunk.section, "text": hit.chunk.text}
        for hit in hits
    ]}


# PYTHON: Coroutine[Any, Any, T] is the TYPE of an un-awaited coroutine object
# (what you get from calling an async function without awaiting it).
# `def run_tool[T](...)` is Python 3.12 GENERIC syntax: T is a placeholder type, so
# run_tool(get_deductible(...)) is understood to return whatever get_deductible
# returns (a dict). Purely for editors/type checkers; it changes nothing at runtime.
async def run_tool[T](coro: Coroutine[Any, Any, T], timeout_s: float = 2.0) -> T:
    """Run one tool call with a time limit. Every tool call in the agent goes through this.

    CONCEPT: a hung API must never freeze the chat. Real services sometimes stop
    responding without erroring; without a timeout, the member waits forever and
    the server holds that request open.
    """
    try:
        # CONCEPT: `async with asyncio.timeout(...)` is an ASYNC CONTEXT MANAGER
        # (Python 3.11+). If the code inside hasn't finished after timeout_s seconds,
        # asyncio CANCELS it (the awaited coroutine gets a CancelledError at its
        # current `await`) and then raises TimeoutError here.
        #
        # CONCEPT: this only works because the tool `await`s. Cancellation can only
        # happen at an `await` point. A tool stuck in blocking code (time.sleep,
        # requests.get) can't be cancelled, and the timeout fires late or never.
        async with asyncio.timeout(timeout_s):
            return await coro
    except TimeoutError:
        # CONCEPT: convert a low-level error into our ToolError with a member-friendly
        # message. The agent then treats it like any other expected tool failure.
        # `from None` hides the original traceback chain, since this is expected, not a bug.
        raise ToolError("That lookup is taking too long. Please try again.", status_code=504) from None

