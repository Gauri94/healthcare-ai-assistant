"""M8 step 5c: ask the REAL agent plan questions, and see what it searched and cited.

Run from the project folder:   uv run python -m scripts.try_policy_agent

This calls the real LLM through OpenRouter (the key in .env), so it costs a little:
8 questions, about 2 LLM calls each, a fraction of a cent with the default model.
The questions are synthetic, but they still go to an outside service. With no key
configured, every answer comes from the rule-based fallback (mode = fallback).

The tests use a SCRIPTED fake LLM, so they prove our code's guarantees (whose
documents get searched, what goes back to the model). They can't tell us whether a
real model picks the right tool, stays inside the sections and cites them. That's
what this script shows, one question per behaviour:

    question                                     what a good answer does
    Asha  "Is IVF covered?"                       search, GOLD-PPO says covered, cites it
    Ben   "Is IVF covered?"                       search, SILVER-HMO says NOT covered
    Asha  "my tooth needs to be pulled..."        search, Basic services (the step 4 fix)
    Asha  "Is acupuncture covered?"               search finds sections, none mention
                                                  acupuncture: must say it couldn't find it
                                                  (the near-miss layer 5b couldn't catch)
    Ben   "How often can I get new glasses?"      Ben has no vision plan: couldn't find it
    Asha  "What's the weather in Paris tomorrow?" no tool, or search finds nothing: decline
    Asha  "How much of my deductible is left?"    get_deductible, NOT a document search
    Asha  "thanks!"                               no tool at all

Read the replies like a reviewer: is every fact backed by a section that was
returned? Is every [source_id] one of the sources listed above the reply? (Since
step 5d, code checks the second one: see the "cited" and "REMOVED" lines.)

FIRST RUN (2026-12-07, anthropic/claude-haiku-5.5 via OpenRouter, $0.0038 for all 8),
every claim checked by hand against the section text:
  routing      8 of 8 right: a search for the plan questions, get_deductible for the
               deductible, no tool at all for the weather or "thanks!".
  citations    every [source_id] in the replies (11 citations, 6 different sources)
               was one the search had returned.
  grounding    acupuncture and Ben's glasses: "I couldn't find that in your plan
               documents", although the search returned 3 sections each time. This is
               the near-miss layer that 5b's threshold couldn't provide, working.
  one slip     the tooth answer explains oral surgery with examples ("a tooth that's
               broken off below the gum or an impacted tooth") that are in NO section:
               general knowledge, under a REAL citation [DENTAL-PPO#major-services].
               It also leaves out that section's six-month waiting period for major
               services. A citation check can't catch either: that needs a claim-by-
               claim check against the section (LLM-as-judge, M10).
  one gap      Ben's glasses reply ends "...any vision benefit that applies to your
               plan". Ben has NO vision plan, but the model can't know: the tool
               doesn't say which documents it searched.
  query rewriting  the model didn't always pass the member's own words: "How much will
               I pay for a tooth extraction (dental tooth pulled)?" (it added the
               documents' word "extraction"; Basic services came 1st), and for Ben's
               glasses it searched twice, the second time with keywords. Our 35-question
               eval measured members' own words, so LLM-written queries need their
               own end-to-end measurement (M10).
"""

import asyncio

from app import graph_agent, llm_agent
from app.config import get_settings

QUESTIONS = [
    ("M123", "Is IVF covered?"),
    ("M456", "Is IVF covered?"),
    ("M123", "my tooth needs to be pulled, how much will I pay?"),
    ("M123", "Is acupuncture covered?"),
    ("M456", "How often can I get new glasses?"),
    ("M123", "What's the weather in Paris tomorrow?"),
    ("M123", "How much of my deductible is left?"),
    ("M123", "thanks!"),
]
NAMES = {"M123": "Asha", "M456": "Ben"}


async def ask(member_id: str, question: str) -> llm_agent.AgentResult:
    """The same engine choice as the /chat endpoint (AGENT_ENGINE in .env)."""
    if get_settings().agent_engine == "langgraph":
        return await graph_agent.answer(member_id, question)
    return await llm_agent.answer(member_id, question)


async def main() -> None:
    total_cost = 0.0
    for member_id, question in QUESTIONS:
        result = await ask(member_id, question)
        total_cost += result.cost_usd
        print(f"\n=== {NAMES[member_id]} ({member_id}): {question}")
        if result.mode != "llm":
            print(f"    mode: {result.mode} ({result.fallback_reason})")
        if not result.tool_calls:
            print("    tools: none")
        for call in result.tool_calls:
            print(f"    tool: {call.name}({call.args})" + ("" if call.ok else f"  ERROR: {call.error}"))
            # For a document search, show what came back: the sources the reply may cite.
            if call.name == "search_plan_documents" and call.result is not None:
                if call.result["found"]:
                    for section in call.result["sections"]:
                        print(f"        returned: {section['source_id']}")
                else:
                    print("        returned: nothing found")
        print(f"    reply: {result.reply}")
        # M8 step 5d: what the citation check kept and removed.
        if result.citations:
            print("    cited (verified): " + ", ".join(c.source_id for c in result.citations))
        if result.unverified_citations:
            print("    REMOVED (unverified): " + ", ".join(result.unverified_citations))
    print(f"\nTotal LLM cost: ${total_cost:.4f}")
    await llm_agent.close_client()


if __name__ == "__main__":
    asyncio.run(main())
