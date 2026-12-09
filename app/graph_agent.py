"""The same agent, built with LangGraph, plus MULTI-TURN MEMORY per conversation.

Select it with AGENT_ENGINE=langgraph in .env (the default). AGENT_ENGINE=loop
uses the hand-written loop in app/llm_agent.py. Both use the same tools,
validation, timeouts, spend cap and fallback.

CONCEPT (LangGraph in one paragraph): you describe your agent as a GRAPH.
  - STATE: a typed dict that flows through the graph (messages, counters...).
  - NODES: plain async functions. Each receives the current state and returns
    ONLY the fields it wants to change (a partial update).
  - EDGES: which node runs next. CONDITIONAL EDGES call a small "router"
    function that looks at the state and picks the next node.
  - REDUCERS: how a node's update is merged into the state. Default = replace
    the value; with operator.add, lists are APPENDED to instead.
  - CHECKPOINTER: saves the state after every step, per THREAD (conversation).
    The next request on the same thread starts from the saved state, which is
    what gives the assistant memory of earlier turns.

Our graph:

    START -> call_model --(tool calls?)--> run_tools --(steps left?)--> call_model ...
                 |                              |
                 +--(text answer / fallback)--> END     +--(step limit)--> step_limit -> END
                                                |
                                                +--(an action to confirm)--> confirm_action -> END
                                                                              (PAUSES here until
                                                                               the member answers)

Print it as a diagram:   uv run python -m scripts.show_graph
"""

import asyncio
import logging
import operator
import uuid
from functools import lru_cache
from typing import Annotated, Literal, TypedDict

import openai
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from openai.types.chat import ChatCompletionMessageFunctionToolCall

from app import actions
from app.budget import tracker
from app.citations import sources_sent, verify_citations
from app.config import get_settings
from app.llm_agent import SYSTEM_PROMPT, AgentResult, _client, _fallback, execute_tool_calls
from app.schemas import Citation, PendingAction, ToolCall
from app.tool_specs import TOOL_SPECS, WRITE_TOOLS
from app.tools import ToolError

logger = logging.getLogger(__name__)

STEP_LIMIT_REPLY = ("Sorry, I couldn't finish answering that. Could you rephrase it, "
                    "or ask one thing at a time?")
# M12 step 6: fixed texts, written by code, for the confirmation flow.
CANCELLED_REPLY = "OK, I haven't ordered anything."
NOT_CONFIRMED_NOTE = "(The request above wasn't confirmed, so nothing was ordered.)"


# =============================================================================
# 1. STATE: everything the graph knows, flowing from node to node
# =============================================================================
# PYTHON: TypedDict describes a dict with fixed, typed keys. LangGraph reads these
# type hints to know the state's shape.
class AgentState(TypedDict):
    # CONCEPT (REDUCER): Annotated[list, operator.add] tells LangGraph to APPEND a
    # node's returned messages to the existing list (old + new), not replace it.
    # Together with the checkpointer, this list is the conversation history across
    # turns: earlier questions, tool calls, tool results and answers.
    messages: Annotated[list[dict], operator.add]

    # The fields below have NO reducer, so an update REPLACES the value.
    # We reset them at the start of every turn (see answer() below).
    member_id: str              # SECURITY: set by OUR code from the login token, every turn
    steps: int                  # LLM calls made in this turn (for the step limit)
    turn_tool_calls: list[dict]  # tool records for this turn's API response
    turn_cost: float            # LLM cost of this turn
    fallback_reason: str | None  # set if we must fall back to the rule-based planner
    reply: str                  # the final answer text for this turn
    citations: list[dict]       # M8 5d: verified sources for this turn's reply (as dicts, like turn_tool_calls)
    unverified_citations: list[str]  # M8 5d: IDs removed from this turn's reply
    # M12 step 6: {"action_id", "proposals", "summary"} while waiting for the member's
    # confirmation; None otherwise. Saved by the checkpointer, so it survives the pause.
    pending_action: dict | None


# =============================================================================
# 2. NODES: async functions that take the state and return a PARTIAL update
# =============================================================================

def _recent_history(messages: list[dict], max_messages: int = 20) -> list[dict]:
    """Keep only the latest messages to send to the LLM.

    CONCEPT (context engineering): history grows every turn, and every message is
    resent (and paid for) on every call. So we cap it. The cut must start at a
    "user" message: starting at a "tool" message whose tool call was cut off
    would be an invalid conversation for the LLM API.
    (A better production approach: SUMMARIZE older turns instead of dropping them.)
    """
    recent = messages[-max_messages:]
    while recent and recent[0].get("role") != "user":
        recent = recent[1:]
    return recent


async def call_model(state: AgentState) -> dict:
    """NODE: ask the LLM what to do next, offering the tools."""
    s = get_settings()

    # Guardrail: spend cap / kill switch, checked before EVERY LLM call.
    if not tracker.can_spend():
        return {"fallback_reason": "daily LLM budget reached"}

    # The slice of history this call sends. Kept in a variable because step 5d checks
    # the reply's citations against EXACTLY these messages: what the model could see.
    # Earlier turns' search results inside this window count; trimmed-out ones don't.
    history = _recent_history(state["messages"])
    try:
        response = await _client().chat.completions.create(
            model=s.llm_model,
            # The system prompt is added at call time and NOT stored in the state,
            # so updating the prompt also applies to old conversations.
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *history],  # type: ignore[list-item]
            tools=TOOL_SPECS,  # type: ignore[arg-type]
            tool_choice="auto",
            temperature=0,
            max_tokens=s.llm_max_tokens,
        )
    except (openai.APIError, TimeoutError) as e:
        return {"fallback_reason": f"LLM error: {type(e).__name__}"}

    cost = 0.0
    if response.usage:
        cost = tracker.record(response.usage.prompt_tokens, response.usage.completion_tokens)
    msg = response.choices[0].message
    message = msg.model_dump(exclude_none=True)

    # CONCEPT: return ONLY what changed. "messages" has the operator.add reducer, so
    # this one message is APPENDED to the history. The other keys are REPLACED.
    update: dict = {
        "messages": [message],
        "steps": state["steps"] + 1,
        "turn_cost": state["turn_cost"] + cost,
    }
    if not msg.tool_calls:
        reply = (msg.content or "").strip() or "Sorry, I couldn't come up with an answer."
        # M8 step 5d: check the citations against the sections in `history`.
        check = verify_citations(reply, sources_sent(history))
        # The CLEANED reply also goes into memory (`message` is the same dict that's in
        # update["messages"]). So the history holds what the member saw, and on the next
        # turn the model never re-reads, and copies, a citation we removed.
        message["content"] = check.reply
        update["reply"] = check.reply
        update["citations"] = [citation.model_dump() for citation in check.citations]
        update["unverified_citations"] = check.unverified
    return update


async def run_tools(state: AgentState) -> dict:
    """NODE: run the tools the LLM asked for (concurrently, validated, with timeouts)."""
    last = state["messages"][-1]
    # The checkpointer stores plain dicts, so we rebuild the SDK's typed tool-call
    # objects that execute_tool_calls() expects. model_validate also checks the shape.
    tool_calls = [ChatCompletionMessageFunctionToolCall.model_validate(tc)
                  for tc in last.get("tool_calls", []) if tc.get("type") == "function"]

    # allow_write=True: this engine can pause for confirmation (confirm_action below).
    tool_messages, records = await execute_tool_calls(state["member_id"], tool_calls, allow_write=True)
    update: dict = {
        "messages": tool_messages,  # appended (reducer)
        # Stored as plain dicts so the checkpointer can save them easily.
        "turn_tool_calls": state["turn_tool_calls"] + [r.model_dump() for r in records],
    }
    # M12 step 6: did a write tool PREPARE something? Then collect the proposals into
    # ONE pending action with ONE new action_id ("cards for me and Meera" = one
    # confirmation for both). The tool messages already went to the history, so the
    # model can see later what was proposed.
    proposals: list[dict] = []
    for r in records:
        if r.ok and r.name in WRITE_TOOLS and r.result and r.result.get("status") == "needs_confirmation" \
                and r.result not in proposals:  # the same card asked for twice -> once
            proposals.append(r.result)
    if proposals:
        items = [p["summary"] for p in proposals]
        summary = (f"Order {items[0]}." if len(items) == 1
                   else "Order:\n" + "\n".join(f"- {item}" for item in items))
        update["pending_action"] = {"action_id": actions.new_action_id(),
                                    "proposals": proposals, "summary": summary}
    return update


async def confirm_action(state: AgentState) -> dict:
    """NODE: PAUSE until the member confirms or cancels, then (maybe) act.

    CONCEPT (HUMAN-IN-THE-LOOP with interrupt): interrupt(value) stops the graph here.
    The checkpointer saves the whole state, ainvoke returns with "__interrupt__", and
    the API sends `value` to the member's app. Minutes later, POST /chat/confirm
    resumes the SAME thread with Command(resume={"approved": ...}); interrupt() then
    RETURNS that value and the node carries on. Nothing is held in memory meanwhile:
    with a database checkpointer, the resume could even land on another server.

    GOTCHA (measured on our LangGraph version): on resume, LangGraph runs this node
    AGAIN FROM ITS FIRST LINE, and interrupt() returns the answer the second time.
    So nothing before interrupt() may change anything (it would happen twice), and
    the order is placed AFTER it, by an idempotent function anyway.
    """
    pending = state["pending_action"]
    assert pending is not None  # after_tools routes here only when it's set
    decision = interrupt({"action_id": pending["action_id"], "summary": pending["summary"]})

    # `is True`, not just truthy: only OUR confirm endpoint resumes, with a real bool.
    if isinstance(decision, dict) and decision.get("approved") is True:
        outcomes = actions.place_id_card_orders(state["member_id"], pending["action_id"],
                                                pending["proposals"])
        reply = actions.describe(outcomes)
    else:
        reply = CANCELLED_REPLY
    # The reply is written by CODE: exact order IDs, no LLM call (no cost, no paraphrase).
    # It goes into the history too, so the next turn's model knows what happened.
    return {"messages": [{"role": "assistant", "content": reply}], "reply": reply,
            "pending_action": None}


async def step_limit(state: AgentState) -> dict:
    """NODE: too many LLM calls this turn. Stop with a polite message."""
    logger.warning("LangGraph agent hit max_agent_steps=%d", get_settings().max_agent_steps)
    # We also add the reply to the history, so the next turn sees a complete exchange.
    return {"reply": STEP_LIMIT_REPLY,
            "messages": [{"role": "assistant", "content": STEP_LIMIT_REPLY}]}


# =============================================================================
# 3. ROUTERS for conditional edges: look at the state, return the next node's name
# =============================================================================
# PYTHON: Literal["a", "b"] means "only these exact strings". LangGraph uses the
# return type hint to know which nodes this router can lead to (for the diagram).

# "__end__" is the value of LangGraph's END constant. We return the literal string
# because END is typed as a plain str, which the type checker can't match to Literal.
def after_model(state: AgentState) -> Literal["run_tools", "__end__"]:
    if state["fallback_reason"]:
        return "__end__"  # answer() will run the rule-based fallback
    if state["messages"][-1].get("tool_calls"):
        return "run_tools"
    return "__end__"  # a plain text answer: done


def after_tools(state: AgentState) -> Literal["confirm_action", "call_model", "step_limit"]:
    if state["pending_action"]:
        return "confirm_action"  # M12 step 6: the member must answer before anything else
    if state["steps"] >= get_settings().max_agent_steps:
        return "step_limit"
    return "call_model"  # let the LLM read the tool results


# =============================================================================
# 4. BUILD AND COMPILE THE GRAPH
# =============================================================================
@lru_cache  # build once, reuse for every request (see app/config.py for lru_cache)
def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("call_model", call_model)
    builder.add_node("run_tools", run_tools)
    builder.add_node("step_limit", step_limit)
    builder.add_node("confirm_action", confirm_action)  # M12 step 6

    builder.add_edge(START, "call_model")                    # always start by asking the LLM
    builder.add_conditional_edges("call_model", after_model)  # tools, or done?
    builder.add_conditional_edges("run_tools", after_tools)   # back to the LLM, or stop?
    builder.add_edge("step_limit", END)
    builder.add_edge("confirm_action", END)  # after the member's answer, the turn is over

    # CONCEPT (CHECKPOINTER): saves the state after every node, keyed by thread_id.
    # InMemorySaver keeps it in this process's memory: lost on restart, and not
    # shared between servers. Production swaps in a persistent one (e.g. the
    # Postgres or Redis checkpointer packages) with no other code changes.
    # Checkpoints also enable time travel (replay from an earlier step) and
    # human-in-the-loop pauses (interrupts), which we may use for human handoff.
    return builder.compile(checkpointer=InMemorySaver())


# =============================================================================
# 5. ENTRY POINT used by the API
# =============================================================================
async def answer(member_id: str, message: str, conversation_id: str | None = None) -> AgentResult:
    s = get_settings()
    conversation_id = conversation_id or str(uuid.uuid4())  # new conversation if none given
    if s.openrouter_api_key is None:
        result = await _fallback(member_id, message, "no API key configured")
        result.conversation_id = conversation_id
        return result

    graph = build_graph()
    config = _config(member_id, conversation_id)

    # M12 step 6: a NEW message while an action waits for confirmation means the member
    # moved on. Close the pending action as if confirm_action had run (as_node), with a
    # note in the history. Without this, LangGraph would start the new turn from START
    # and leave a tool call that never got its answer, and a stale confirm button
    # would still work. (Measured: new input on a paused thread restarts from START.)
    snapshot = await graph.aget_state(config)  # type: ignore[arg-type]
    if snapshot.next:  # non-empty only while paused: every other run ends at END
        await graph.aupdate_state(config, {"messages": [{"role": "assistant", "content": NOT_CONFIRMED_NOTE}],  # type: ignore[arg-type]
                                           "pending_action": None}, as_node="confirm_action")

    # The input for this turn: the new user message is APPENDED to the saved history
    # (reducer), and the per-turn fields are RESET (no reducer, so replaced).
    turn_input: AgentState = {
        "messages": [{"role": "user", "content": message}],
        "member_id": member_id,
        "steps": 0,
        "turn_tool_calls": [],
        "turn_cost": 0.0,
        "fallback_reason": None,
        "reply": "",
        "citations": [],
        "unverified_citations": [],
        "pending_action": None,
    }
    # CONCEPT: ainvoke runs the graph from START until it reaches END, then returns
    # the final state. (astream would yield each step as it happens: useful for M4.)
    final = await graph.ainvoke(turn_input, config)  # type: ignore[arg-type]

    if final.get("__interrupt__"):
        # M12 step 6: PAUSED in confirm_action. The reply is written by CODE from the
        # exact proposal, so what the member reads is what will run if they confirm.
        pending = final["pending_action"]
        result = AgentResult(
            reply=f"Please confirm before I place this order.\n{pending['summary']}\n"
                  f"Nothing is ordered until you confirm.",
            tool_calls=[ToolCall(**tc) for tc in final["turn_tool_calls"]],
            llm_calls=final["steps"],
            cost_usd=final["turn_cost"],
            pending_action=PendingAction(action_id=pending["action_id"], summary=pending["summary"]),
        )
    elif final["fallback_reason"]:
        result = await _fallback(member_id, message, final["fallback_reason"])
        result.cost_usd = final["turn_cost"]
        # CONCEPT: update_state writes into a thread's saved state from OUTSIDE the
        # graph. We record the fallback's reply so the history stays a complete
        # user -> assistant exchange for the next turn.
        await graph.aupdate_state(config, {"messages": [{"role": "assistant", "content": result.reply}]})  # type: ignore[arg-type]
    else:
        result = AgentResult(
            reply=final["reply"],
            tool_calls=[ToolCall(**tc) for tc in final["turn_tool_calls"]],
            llm_calls=final["steps"],
            cost_usd=final["turn_cost"],
            citations=[Citation(**c) for c in final["citations"]],
            unverified_citations=final["unverified_citations"],
        )
    result.conversation_id = conversation_id
    return result


def _config(member_id: str, conversation_id: str) -> dict:
    s = get_settings()
    # CONCEPT (THREADS): the checkpointer keys saved state by thread_id.
    # SECURITY: we put the member_id INSIDE the thread_id. If member M123 sends
    # M456's conversation_id, they get "M123:<id>", a different (empty) thread,
    # never M456's history. The member can choose the conversation, never the owner.
    # The same goes for confirming: M123 can never resume M456's paused action.
    return {
        "configurable": {"thread_id": f"{member_id}:{conversation_id}"},
        # CONCEPT: recursion_limit = max node runs per invocation. LangGraph's own
        # backstop against infinite loops, on top of our max_agent_steps check.
        "recursion_limit": s.max_agent_steps * 2 + 5,
    }


# M12 step 6. CONCEPT (IDEMPOTENT ENDPOINT): the answer to each confirmation is stored
# under (member, action_id). A second confirm, from a double-click or a client retry
# after a timeout, gets the SAME answer back and runs nothing. action_id is the
# IDEMPOTENCY KEY (like Stripe's Idempotency-Key header, but issued by our server).
# The lock makes "already answered? if not, run" one step: without it, two confirms
# arriving together could both see "not yet". (The orders themselves are also keyed
# by action_id in app/actions.py: a second layer, the one a database would enforce.)
# In memory, like the checkpointer: production keeps both in a shared database.
_confirm_lock = asyncio.Lock()
_confirmed: dict[tuple[str, str], AgentResult] = {}


async def confirm(member_id: str, conversation_id: str, action_id: str, approve: bool) -> AgentResult:
    """Resume a paused conversation with the member's answer (POST /chat/confirm)."""
    graph = build_graph()
    config = _config(member_id, conversation_id)
    async with _confirm_lock:
        done = _confirmed.get((member_id, action_id))
        if done is not None:
            return done  # already answered: same reply, nothing runs again

        snapshot = await graph.aget_state(config)  # type: ignore[arg-type]
        pending = snapshot.values.get("pending_action") if snapshot.next else None
        if pending is None or pending["action_id"] != action_id:
            # Unknown, stale (replaced by a newer message) or another member's action.
            # 409 Conflict: the request is valid, but not for the conversation's state.
            raise ToolError("That request isn't waiting for confirmation. It may have been "
                            "replaced by a newer message.", status_code=409)

        final = await graph.ainvoke(Command(resume={"approved": approve}), config)  # type: ignore[arg-type]
        result = AgentResult(reply=final["reply"], mode="action", conversation_id=conversation_id)
        _confirmed[(member_id, action_id)] = result
        return result
