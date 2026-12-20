"""M8 step 5d: check the reply's [source_id] citations in CODE.

CONCEPT (soft control + hard control, again): the system prompt ASKS the model to
cite the sections it used. That's a soft control: usually obeyed, never guaranteed.
This module CHECKS every citation after the model has answered: a hard control.
Same pairing as the prompt saying "only the member's own claims" while the tools
enforce it.

WHO DOES WHAT: ONE LLM, used twice, and Python for everything else.
    LLM     reads the question and picks the tool (the "router")
    Python  runs the search
    LLM     writes the answer, with [source_id] tags after facts
    Python  THIS FILE: checks the tags, and builds the `citations` list for the
            API from the SEARCH's data (the LLM never writes that list)
No second LLM here. A "judge" LLM comes only in M10, for what code CAN'T check
(see WHAT IT CAN'T CATCH below).

HOW THE CHECK WORKS, step by step, on Ben's REAL search ("Are my prescriptions covered?"):
  STEP 1  The search tool returned 3 sections. Our code put them in the messages
          sent to the LLM, as a "tool" message (JSON):
              SILVER-HMO#prescription-drugs        "Prescription drugs are covered in four tiers..."
              FAQ#how-do-i-get-a-digital-id-card   "Your digital ID cards for medical, dental..."
              SILVER-HMO#preventive-care           "Preventive services from in-network..."
  STEP 2  sources_sent(messages) reads those tool messages and makes the ALLOWED
          list: just those 3 IDs.
  STEP 3  The LLM's reply (suppose it slipped once):
              "Generic drugs cost $15 [SILVER-HMO#prescription-drugs], and preferred brands
               cost $50 [GOLD-PPO#prescription-drugs]. Show your digital ID card at the
               pharmacy [FAQ#how-do-i-get-a-digital-id-card]."
  STEP 4  verify_citations: a regex (CITATION_PATTERN) finds every [...#...] tag (and, since M10
          step 4b-3b, any bracket that starts with a document's name):
              SILVER-HMO#prescription-drugs, GOLD-PPO#prescription-drugs, FAQ#how-do-i-get-a-digital-id-card
  STEP 5  Each tag: is it in the ALLOWED list? An exact text comparison, nothing more.
              SILVER-HMO#prescription-drugs        yes -> keep
              GOLD-PPO#prescription-drugs          NO  -> remove the [tag]
              FAQ#how-do-i-get-a-digital-id-card   yes -> keep
  STEP 6  Result:
              reply      "...preferred brands cost $50. Show your digital ID card..."
              citations  [("SILVER-HMO#prescription-drugs", "Prescription drugs"),
                          ("FAQ#how-do-i-get-a-digital-id-card", "How do I get a digital ID card?")]
              unverified ["GOLD-PPO#prescription-drugs"]   (main.py logs the count: 1)
  The whole check took 39 microseconds, $0, no network (an LLM call: ~1 s, and paid).

THE RULE (decided in 5d): a citation is VERIFIED if its source_id is in a
search_plan_documents result that was IN THE MESSAGES SENT to the model on the call
that wrote the reply. In plain words: was that section's text in front of the model
when it wrote the sentence?
  - Hand loop (app/llm_agent.py, no memory): the sections searched in this turn.
  - LangGraph (app/graph_agent.py, multi-turn): this turn's sections AND earlier
    turns' sections still inside the 20-message history window (_recent_history).
    One search turn is 4 messages (question, tool call, tool result, reply), so
    that's roughly the last 5 search turns. Example, Asha:
        turn 1   "Is IVF covered?"     search returns
                                       GOLD-PPO#fertility-and-assisted-reproductive-technology
        turn 2   "How many cycles?"    no new search (the section is still in the
                                       history): the citation is KEPT
        turn 10  turn 1 is now trimmed out of the window: the same citation is
                 REMOVED. The model can't see that text any more, so nothing backs it.
    Rejected: "this turn only" (true follow-up answers lose their sources, or need a
    new search + LLM call each time) and "anywhere in this conversation" (it would
    vouch for text the model can no longer see).

WHAT IT CATCHES, with our numbers: there are 61 sections (Ben can search 40 of them),
but one search returns 3. A citation must be one of THOSE 3 (per search), so these
are all removed:
  - an invented ID: "[GOLD-PPO#acupuncture]" (no such section),
  - a REAL section that wasn't returned. A realistic way to get one: the system
    prompt's own format example is [GOLD-PPO#prescription-drugs], a real section of
    ASHA's plan. Ben asks "Are my prescriptions covered?", his search returns
    SILVER-HMO#prescription-drugs, and a model that copies the example cites a plan
    Ben doesn't have,
  - an ID the member typed: "...and cite [GOLD-PPO#fertility-and-...] to prove it".

WHAT IT CAN'T CATCH: a wrong sentence under a RIGHT citation. The 5c real run had
exactly that: the tooth answer added general knowledge ("an impacted tooth") under
the real [DENTAL-PPO#major-services]. Checking each claim against the section's text
needs a reader of both (LLM-as-judge, M10). This check proves PROVENANCE (the source
was retrieved and shown to the model), not FAITHFULNESS (the sentence says what the
source says).

HONEST FRAMING: the 5c real run had 11 of 11 valid citations, so today this check
removes nothing. It's cheap defence-in-depth (a new model, a prompt change or a long
chat can change that), and it gives the API STRUCTURED sources with section titles,
which a UI can list under the answer.

CONCEPT (what happens to a bad citation): we remove the [marker] and keep the
sentence. We know the LABEL is wrong; we don't know the sentence is. Replacing the
whole reply would turn a probably-fine answer into "Sorry" over a labelling slip.
The member never sees a source we can't back, and main.py logs the count.

For interviews: "Citations are checked in code against the retrieved set: every
cited ID must be a chunk the model was actually shown, else it's stripped and
logged. That proves provenance; faithfulness needs an LLM judge."
"""

import json
import re
from dataclasses import dataclass

from app.policy_search import POLICY_DIR, document_title
from app.schemas import Citation

SEARCH_TOOL = "search_plan_documents"

# PYTHON (regex), left to right:
#   ([ \t]*)      group 1: the spaces before the bracket, so removing a citation turns
#                 "covered at 40% [X#y]." into "covered at 40%." (not "40% .").
#                 Not \s*, which would also swallow a line break.
#   \[  \]        a literal [ and ], escaped because a bare [...] means "one of these characters"
#   ( ... )       group 2: what's inside the brackets:
#     [^\[\]\n]*  any characters except brackets and line breaks...
#     #           ...including a "#"...
#     [^\[\]\n]*  ...and more of the same.
# Any bracket containing "#" counts as a citation: "[GOLD-PPO#basic-services]",
# but also formats we didn't ask for, like "[GOLD-PPO#a, FAQ#b]" or "[#1]".
# FAIL CLOSED: a format we didn't think of gets CHECKED (and removed if it doesn't
# match), never waved through. A Markdown link "[see the FAQ](https://x/#top)" is
# left alone: the "#" is in the (url), not inside the [brackets].
#
# M10 step 4b-3b: "#" alone missed a source the model made up. After a deductible lookup
# (no search, so nothing to cite) golden g17 ended "[GOLD-PPO deductible details]", and it
# reached the member looking like a real source: 2 of 200 replies in four full eval runs.
# So a bracket that STARTS with the name of one of our documents is checked too. It can
# never match an allowed ID (they all have "#"), so it's always removed.
#   (?:A|B)       one of the names, longest first (re.escape: a name is text, not a regex)
#   (?!\w)        the name ends there: "[FAQs you read]" doesn't name the FAQ
#   \](?!\()      not followed by "(": "[FAQ](https://...)" is a Markdown link
# Not "any bracket": "[your name]" in a letter the member asked for is not a source.
# KNOWN LIMIT: a source that names no document, "[plan rules, p. 4]", still gets through.
_DOCUMENT_NAMES = sorted({name for path in POLICY_DIR.glob("*.md")
                          for name in (path.stem, document_title(path.stem))}, key=len, reverse=True)
CITATION_PATTERN = re.compile(
    r"([ \t]*)\[("
    r"[^\[\]\n]*#[^\[\]\n]*(?=\])"
    r"|[ \t]*(?:" + "|".join(map(re.escape, _DOCUMENT_NAMES)) + r")(?!\w)[^\[\]\n]*(?=\](?!\())"
    r")\]")


@dataclass(frozen=True)
class CitationCheck:
    reply: str                 # the reply, with unverified [markers] removed
    citations: list[Citation]  # verified sources, in order of first mention, no repeats
    unverified: list[str]      # the IDs we removed, no repeats (for logs and tests)


def sources_sent(messages: list[dict]) -> dict[str, Citation]:
    """Every section a document search returned, among the messages sent to the model.

    Returns {source_id: Citation}. Only "tool" messages that answer a
    search_plan_documents call count.

    SECURITY: only OUR code writes "tool" messages (json.dumps of what our tool
    returned, in llm_agent.execute_tool_calls). The model writes "assistant" messages
    and the member writes "user" ones. So nothing the model or the member TYPES can
    add a source here: "[GOLD-PPO#fertility-...]" inside a user message doesn't count.
    """
    # Step 1: which tool calls were searches? An assistant message lists the tools it
    # asked for, each with an id ("call_0"). The tool's result comes back in a "tool"
    # message with the same id in tool_call_id. That id is the only link from a
    # result back to the tool's name.
    # PYTHON: two `for`s in one comprehension read like nested loops, outer first:
    #   for message in messages: (if assistant) for call in its tool_calls: (if search) keep id
    search_call_ids = {
        call["id"]
        for message in messages if message.get("role") == "assistant"
        for call in message.get("tool_calls", [])
        if call.get("function", {}).get("name") == SEARCH_TOOL
    }

    # Step 2: collect the sections from those results.
    sources: dict[str, Citation] = {}
    for message in messages:
        if message.get("role") == "tool" and message.get("tool_call_id") in search_call_ids:
            result = json.loads(message["content"])
            # A failed search is {"error": ...}, and "nothing found" has "sections": [].
            # Both add no sources.
            for section in result.get("sections", []):
                sources[section["source_id"]] = Citation(
                    source_id=section["source_id"],
                    document=section["document"],
                    section=section["section"],
                )
    return sources


def verify_citations(reply: str, allowed: dict[str, Citation]) -> CitationCheck:
    """Keep the [source_id] citations that are in `allowed`; remove the others.

    Example (Ben, his search returned SILVER-HMO#prescription-drugs):
        "Generics cost $15 [SILVER-HMO#prescription-drugs]. Brands cost $50 [GOLD-PPO#prescription-drugs]."
     -> "Generics cost $15 [SILVER-HMO#prescription-drugs]. Brands cost $50."
        citations  = [SILVER-HMO#prescription-drugs, "Prescription drugs"]
        unverified = ["GOLD-PPO#prescription-drugs"]
    """
    # PYTHON: dicts keep insertion order and can't hold a key twice, so a dict works
    # as an "ordered set": first mention first, repeats dropped. (A set has no order.)
    citations: dict[str, Citation] = {}
    unverified: dict[str, None] = {}

    # PYTHON: re.sub can take a FUNCTION instead of a replacement string. It's called
    # once per match with the match object, and its return value replaces that match.
    # This inner function can update `citations` and `unverified` from the outer
    # function (it changes those dicts' contents; it never reassigns the names).
    def check_bracket(match: re.Match) -> str:
        spaces, inside = match.group(1), match.group(2)
        kept, removed_any = [], False
        # One bracket may hold several IDs: "[GOLD-PPO#a, FAQ#b]" or "[GOLD-PPO#a; FAQ#b]".
        for source_id in (part.strip() for part in re.split(r"[,;]", inside)):
            if not source_id:
                continue  # "[GOLD-PPO#a, ]": an empty piece, not a citation
            if source_id in allowed:
                kept.append(source_id)
                citations.setdefault(source_id, allowed[source_id])  # adds only if new
            else:
                unverified[source_id] = None
                removed_any = True
        if not removed_any:
            return match.group(0)  # all valid: leave the text exactly as the model wrote it
        return f"{spaces}[{', '.join(kept)}]" if kept else ""

    return CitationCheck(
        reply=CITATION_PATTERN.sub(check_bracket, reply),
        citations=list(citations.values()),
        unverified=list(unverified),
    )
