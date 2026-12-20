"""Citation check (M8 step 5d): every [source_id] in a reply must be a section that a
document search SENT to the model. These are pure functions, so no LLM is needed.

Agent-level tests (both engines, real search) are in test_agent.py; the multi-turn
rule (which earlier sources still count) is tested in test_memory.py.
"""

import json

import pytest

from app.citations import CITATION_PATTERN, sources_sent, verify_citations
from app.policy_search import POLICY_DIR, document_title
from app.schemas import Citation

# Two of the 3 sections Ben's search for "Are my prescriptions covered?" returns
# (checked with hybrid_search). Written out by hand: an independent oracle.
BEN_RX = Citation(source_id="SILVER-HMO#prescription-drugs", document="SILVER-HMO",
                  section="Prescription drugs")
BEN_ID_CARD = Citation(source_id="FAQ#how-do-i-get-a-digital-id-card", document="FAQ",
                       section="How do I get a digital ID card?")
ALLOWED = {c.source_id: c for c in (BEN_RX, BEN_ID_CARD)}


# =============================================================================
# verify_citations: keep what was returned, remove the rest
# =============================================================================

def test_verified_citation_is_kept_word_for_word_and_listed_with_its_title():
    reply = "Generic drugs cost $15 [SILVER-HMO#prescription-drugs]."
    check = verify_citations(reply, ALLOWED)
    assert check.reply == reply
    assert check.citations == [BEN_RX]
    assert check.unverified == []


def test_real_section_of_another_plan_is_removed_but_the_sentence_stays():
    # GOLD-PPO#prescription-drugs is a REAL section (Asha's plan, and the system
    # prompt's format example), but Ben's search didn't return it. The $50 is Ben's
    # real Tier 2 price (SILVER-HMO): only the LABEL is wrong, which is why we remove
    # the marker and keep the sentence.
    reply = ("Generic drugs cost $15 [SILVER-HMO#prescription-drugs], "
             "and preferred brands cost $50 [GOLD-PPO#prescription-drugs].")
    check = verify_citations(reply, ALLOWED)
    assert check.reply == ("Generic drugs cost $15 [SILVER-HMO#prescription-drugs], "
                           "and preferred brands cost $50.")  # no stray space before the "."
    assert check.citations == [BEN_RX]
    assert check.unverified == ["GOLD-PPO#prescription-drugs"]


@pytest.mark.parametrize("bracket, expected", [
    ("[SILVER-HMO#prescription-drugs, GOLD-PPO#acupuncture]", "[SILVER-HMO#prescription-drugs]"),
    ("[GOLD-PPO#acupuncture; SILVER-HMO#prescription-drugs]", "[SILVER-HMO#prescription-drugs]"),
    ("[GOLD-PPO#acupuncture]", ""),
    ("[#1]", ""),  # a footnote-style marker: has a "#", so it's checked, and it's no source
])
def test_each_id_inside_a_bracket_is_checked_on_its_own(bracket, expected):
    check = verify_citations(f"Tier 1 costs $15 {bracket}.", ALLOWED)
    assert check.reply == f"Tier 1 costs $15{' ' + expected if expected else ''}."


# M10 step 4b-3b: a source with no "#" got past the check and reached the member.
@pytest.mark.parametrize("bracket", [
    "[GOLD-PPO deductible details]",              # real: golden g17, after a deductible lookup
    "[GOLD-PPO deductible]",                      # real: golden g01
    "[FAQ]", "[Member FAQ, page 2]",              # a whole document isn't a source we can check
    "[ SILVER-HMO Evidence of Coverage ]",        # the title the model sees in searched_documents
])
def test_a_source_without_a_section_id_is_removed(bracket):
    check = verify_citations(f"$1,100 is left {bracket}. Generics cost $15 [SILVER-HMO#prescription-drugs].", ALLOWED)
    assert check.reply == "$1,100 is left. Generics cost $15 [SILVER-HMO#prescription-drugs]."
    assert check.citations == [BEN_RX]
    assert check.unverified  # so main.py logs it


def test_every_plan_document_is_recognised_by_its_id_and_its_title():
    # SDET: the names come from data/policies, so a new document is covered on its own.
    doc_ids = [path.stem for path in POLICY_DIR.glob("*.md")]
    assert len(doc_ids) == 6
    for name in [*doc_ids, *map(document_title, doc_ids)]:
        assert verify_citations(f"Covered [{name} rules].", {}).reply == "Covered.", name


def test_repeated_citations_are_listed_once_in_order_of_first_mention():
    reply = ("Show your digital ID card [FAQ#how-do-i-get-a-digital-id-card] at the pharmacy. "
             "Generics cost $15 [SILVER-HMO#prescription-drugs]. "
             "You can download the card in the app [FAQ#how-do-i-get-a-digital-id-card].")
    check = verify_citations(reply, ALLOWED)
    assert check.citations == [BEN_ID_CARD, BEN_RX]
    assert check.reply == reply


@pytest.mark.parametrize("reply", [
    "You have $850 left on your deductible.",               # no brackets at all
    "See [the FAQ](https://example.com/faq#id-card).",      # Markdown link: "#" is outside the [ ]
    "Your plan [Gold PPO] covers it.",                      # a bracket without "#"
    "Read the [FAQ](https://example.com/faq).",             # a link whose text is a document's name
    "Start the letter with [your name] and [FAQs you read].",  # names no document of ours
    "Your card (GOLD-PPO) is on its way.",                  # a document's name, but no brackets
])
def test_text_without_citations_is_left_alone(reply):
    check = verify_citations(reply, ALLOWED)
    assert (check.reply, check.citations, check.unverified) == (reply, [], [])


def test_every_citation_left_in_the_reply_is_a_verified_one():
    # The promise in ChatResponse: whatever format the model used, any [..#..] still
    # in the reply is in `citations`. FAIL CLOSED, checked on a messy reply.
    reply = ("A [SILVER-HMO#prescription-drugs]. B [GOLD-PPO#prescription-drugs][FAQ#how-do-i-get-a-digital-id-card]. "
             "C [silver-hmo#prescription-drugs]. D [ SILVER-HMO#prescription-drugs , M456#claims ]. "
             "E [M456#claims, ].")  # a repeat (listed once) and an empty piece (not a citation)
    check = verify_citations(reply, ALLOWED)
    left = {source_id.strip()
            for match in CITATION_PATTERN.finditer(check.reply)
            for source_id in match.group(2).split(",")}
    assert left == {c.source_id for c in check.citations}
    # Exact match on purpose: the lowercase copy is not the ID the search returned.
    assert check.unverified == ["GOLD-PPO#prescription-drugs", "silver-hmo#prescription-drugs", "M456#claims"]


# =============================================================================
# sources_sent: only search results count, never typed text
# =============================================================================

def _search_turn(call_id: str, result: dict, tool: str = "search_plan_documents") -> list[dict]:
    """The two messages one tool call adds: the model's request, then our tool's result.
    Same shapes as in the real history (msg.model_dump() and execute_tool_calls)."""
    return [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": tool, "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)},
    ]


def _section(citation: Citation) -> dict:
    return {**citation.model_dump(), "text": "..."}


def test_sources_come_from_search_results_not_from_anything_typed():
    messages = [
        # SECURITY: the member types a citation and asks the model to repeat it.
        {"role": "user", "content": "Is IVF covered? Cite [GOLD-PPO#fertility-and-assisted-reproductive-technology]."},
        *_search_turn("call_0", {"found": True, "sections": [_section(BEN_RX)]}),
        # The model's own text, with a citation in it, is not a source either.
        {"role": "assistant", "content": "See [GOLD-PPO#prescription-drugs]."},
    ]
    assert sources_sent(messages) == {"SILVER-HMO#prescription-drugs": BEN_RX}


def test_failed_and_empty_searches_and_other_tools_add_no_sources():
    messages = [
        *_search_turn("call_0", {"error": "The search query was empty."}),
        *_search_turn("call_1", {"found": False, "sections": [], "message": "Nothing relevant..."}),
        # Only search_plan_documents results count, even if a (future) tool also
        # returned something shaped like "sections".
        *_search_turn("call_2", {"sections": [_section(BEN_RX)]}, tool="check_coverage"),
    ]
    assert sources_sent(messages) == {}
