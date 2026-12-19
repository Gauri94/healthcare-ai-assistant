"""Tool definitions shown to the LLM, and the code that runs a tool the LLM picked.

CONCEPT (tool calling): the LLM never runs code. We send it a list of tool
DEFINITIONS (name, description, JSON Schema for the arguments). If it decides a
tool would help, it replies with a TOOL CALL instead of text, e.g.
    {"name": "get_claim_status", "arguments": "{\"claim_id\": \"C-1001\"}"}
OUR code runs the real function and sends the result back. The LLM then either
calls more tools or writes the final answer.

CONCEPT: the DESCRIPTIONS matter a lot. They are effectively prompts: the model
decides which tool to use, and when, mostly from them.
"""

import json
from collections.abc import Awaitable, Callable
from typing import Any

from app.actions import request_id_card
from app.tools import (
    MAX_QUERY_CHARS, ToolError, check_coverage, get_claim_status, get_deductible,
    get_my_coverage, search_plan_documents,
)

# OpenAI-style tool format (used by OpenRouter and most providers).
# SECURITY: NONE of these schemas has a member_id parameter. The LLM cannot even
# express "look up member M456". Our code injects the logged-in member's ID when
# it runs the tool (see run_llm_tool_call below).
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_deductible",
            "description": "Get the logged-in member's deductible and out-of-pocket maximum for "
                           "this plan year: limit, amount met and amount remaining, for the member "
                           "and, on family coverage, the family. Each 'remaining' at the top of a "
                           "block is the amount actually left (the family limit already applied).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_claim_status",
            "description": "Look up a claim by claim ID: service, status (paid, pending, denied), "
                           "amount billed and what is owed. Works for the logged-in member's own "
                           "claims and, for the subscriber, a dependent's claims they may see "
                           "(children under 18, or adult dependents who gave written permission); "
                           "for those, 'patient' names whose claim it is.",
            "parameters": {
                "type": "object",
                "properties": {
                    # JSON Schema "pattern" documents the format for the model. We still
                    # validate in code, because the model can ignore the schema.
                    "claim_id": {"type": "string", "pattern": "^C-\\d{4}$",
                                 # M10 step 4b-1: this said "Claim ID like C-1001." The model
                                 # repeats what it's given: 4 of 50 replies showed C-1001, a
                                 # REAL member's claim, as a format example, once to a member
                                 # of another family. First fix: the format in words plus "don't
                                 # make up an example ID". Result: it made up C-1234 in 15 of 40
                                 # replies. A model follows an example better than a "don't", so
                                 # now it gets one to copy that can never be anyone's claim.
                                 # A test checks that nothing we send the model names real data.
                                 "description": "Claim ID, in the format C-#### (each # is a digit)."},
                },
                "required": ["claim_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_coverage",
            "description": "Check whether the logged-in member's plan covers a procedure, given its "
                           "5-digit CPT code. Returns covered (true/false), whether prior "
                           "authorization is needed, and coinsurance or copay. Only call this with "
                           "a CPT code the member provided or explicitly confirmed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cpt_code": {"type": "string", "pattern": "^\\d{5}$",
                                 "description": "5-digit CPT procedure code, e.g. 73721."},
                },
                "required": ["cpt_code"],
            },
        },
    },
    # M12 step 2. ENROLLMENT ("which plans, who's on it"), not BENEFITS ("what does the
    # plan cover"): the description draws that line so the model doesn't confuse it
    # with search_plan_documents.
    {
        "type": "function",
        "function": {
            "name": "get_my_coverage",
            "description": "Get which plans (medical, dental, vision) the logged-in member is "
                           "enrolled in, whether they are the subscriber or a dependent, and, for "
                           "the subscriber, who else is covered and on which plans. Use it for "
                           "'Who is on my plan?', 'Do I have dental?' or 'Is my son on our vision "
                           "plan?'. Not for what a plan covers or costs (use search_plan_documents).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    # M8 step 5c. The description does the ROUTING: it says when to use this tool
    # instead of check_coverage (no CPT code) or the member's own numbers (claims,
    # deductible). Same rule as the system prompt: descriptions are prompts.
    {
        "type": "function",
        "function": {
            "name": "search_plan_documents",
            "description": "Search the logged-in member's own plan documents (their medical plan, "
                           "their dental and vision plans if they have them, the member FAQ and "
                           "wellness programs) for what the plan covers, what it costs and how "
                           "things work. Returns up to 3 sections, each with a source_id to cite, "
                           "or found=false when nothing relevant exists, plus searched_documents: "
                           "the titles of the member's documents that were searched. Use it for plan questions "
                           "without a CPT code, e.g. 'Is IVF covered?' or 'How do I add my newborn?'. "
                           "Not for the member's own claims or deductible amounts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "maxLength": MAX_QUERY_CHARS,
                              "description": "The member's question in their own words, made "
                                             "self-contained: replace 'it' or 'that' with what they "
                                             "mean, e.g. 'Is IVF covered?'."},
                },
                "required": ["query"],
            },
        },
    },
    # M12 step 6: the first WRITE tool. Its description says it only PREPARES, so the
    # model doesn't tell the member "your card is on its way" (code says that, after
    # the member confirms). `person` is a NAME, not a member_id: code resolves it only
    # inside the logged-in member's family and checks permission (app/actions.py).
    {
        "type": "function",
        "function": {
            "name": "request_id_card",
            "description": "Prepare an order for a replacement physical ID card (medical, dental or "
                           "vision), mailed to the address on file. This only PREPARES the order: "
                           "the app then asks the member to confirm, and nothing is ordered until "
                           "they do. Use it when the member asks for a new or replacement card. "
                           "Leave person out for the member's own card; the subscriber can name a "
                           "family member on the plan.",
            "parameters": {
                "type": "object",
                "properties": {
                    "card": {"type": "string", "enum": ["medical", "dental", "vision"],
                             "description": "Which plan's card."},
                    "person": {"type": "string", "maxLength": 60,
                               "description": "The family member the card is for, if not the "
                                              "member themselves, as named in the conversation "
                                              "(e.g. PERSON_2)."},
                },
                "required": ["card"],
            },
        },
    },
]

# M12 step 6. CONCEPT (READ vs WRITE tools): a write tool needs the member's
# confirmation, which needs a conversation that can PAUSE and RESUME. Only the
# LangGraph engine has that (checkpointer + interrupt), so the hand-written loop,
# which forgets everything after each request, gets the read-only list.
WRITE_TOOLS = frozenset({"request_id_card"})
READ_ONLY_TOOL_SPECS = [t for t in TOOL_SPECS if t["function"]["name"] not in WRITE_TOOLS]

# PYTHON: Callable[..., Awaitable[dict]] = "any function that, when called, returns
# something you can await that gives a dict", i.e. our async tools.
# This ALLOWLIST maps names the LLM may use to real functions. A name that isn't
# here is refused, even if the model invents one.
_TOOL_FUNCTIONS: dict[str, Callable[..., Awaitable[dict]]] = {
    "get_deductible": get_deductible,
    "get_claim_status": get_claim_status,
    "check_coverage": check_coverage,
    "get_my_coverage": get_my_coverage,
    "search_plan_documents": search_plan_documents,
    "request_id_card": request_id_card,  # PREPARES only (M12 step 6)
}


def parse_tool_call(name: str, raw_arguments: str) -> dict[str, str]:
    """Validate a tool call from the LLM BEFORE running anything. Raises ToolError if invalid.

    CONCEPT: treat LLM output as UNTRUSTED INPUT, like data from a web form. Models
    sometimes produce invalid JSON, call tools that don't exist, or add extra arguments.
    """
    if name not in _TOOL_FUNCTIONS:
        raise ToolError(f"Unknown tool: {name}", status_code=400)
    try:
        args = json.loads(raw_arguments or "{}")  # PYTHON: json.loads parses a JSON string into Python
    except json.JSONDecodeError:
        raise ToolError("The tool arguments were not valid JSON.", status_code=400) from None
    if not isinstance(args, dict):
        raise ToolError("The tool arguments must be a JSON object.", status_code=400)

    # Keep ONLY the parameters this tool declares. Anything else is dropped, so a
    # model that adds {"member_id": "M456"} achieves nothing.
    params = next(t for t in TOOL_SPECS if t["function"]["name"] == name)["function"]["parameters"]
    cleaned = {k: str(v) for k, v in args.items() if k in params["properties"]}

    # The model can also FORGET a required argument (e.g. claim_id).
    missing = [p for p in params["required"] if p not in cleaned]
    if missing:
        raise ToolError(f"{name} is missing: {', '.join(missing)}.", status_code=400)
    return cleaned


async def run_llm_tool_call(member_id: str, name: str, args: dict[str, str]) -> dict:
    """Run a validated tool call for the logged-in member."""
    func = _TOOL_FUNCTIONS[name]
    # PYTHON: **args unpacks the dict into keyword arguments:
    #   func(member_id, **{"claim_id": "C-1001"})  ==  func(member_id, claim_id="C-1001")
    # SECURITY: member_id comes from the login token (passed in by our code), never from args.
    return await func(member_id, **args)
