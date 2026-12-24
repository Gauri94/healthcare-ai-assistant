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

M9 step 4b: a conversation is DELETED after 30 minutes without a message (section 6).
"""

import asyncio
import logging
import operator
import time
import uuid
from functools import lru_cache
from typing import Annotated, Literal, TypedDict

import openai
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from openai.types.chat import ChatCompletionMessageFunctionToolCall

from app import actions
from app.audit import log_event
from app.budget import tracker
from app.citations import sources_sent, verify_citations
from app.config import get_settings
from app.llm_agent import (
    SYSTEM_PROMPT, AgentResult, _fallback, chat_completion, execute_tool_calls, final_reply,
)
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
    cut_off: bool               # M10 4b-1b: the model hit the token cap mid-answer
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

    THE CURRENT TURN IS ALWAYS SENT WHOLE (a bug fixed after M11). Before, the cut was
    "the last 20 messages, then skip to the first user message". One turn can be longer
    than 20: 4 rounds of 4 tool calls is 1 + 4 x (1 + 4) = 21 messages, inside the step
    limit. Then no user message was left after the cut, and the model got ONLY the system
    prompt: no question, no tool results. The citation check reads the same slice, so the
    turn's own search results were gone too, and correct citations would be removed.
    Now: the current turn goes whole (max_agent_steps is what bounds its size), and
    earlier turns are added, newest first, only as WHOLE turns while they fit.
    """
    # Where each turn starts: every turn begins with the member's message.
    starts = [i for i, message in enumerate(messages) if message.get("role") == "user"]
    if not starts:
        return []                      # never happens: answer() always adds the question first
    keep_from = starts[-1]             # the current turn, however long
    for start in reversed(starts[:-1]):
        if len(messages) - start > max_messages:
            break                      # this turn would only fit in part: stop before it
        keep_from = start
    return messages[keep_from:]


async def call_model(state: AgentState) -> dict:
    """NODE: ask the LLM what to do next, offering the tools."""
    # Guardrail: spend cap / kill switch, checked before EVERY LLM call.
    if not tracker.can_spend():
        return {"fallback_reason": "daily LLM budget reached"}

    # The slice of history this call sends. Kept in a variable because step 5d checks
    # the reply's citations against EXACTLY these messages: what the model could see.
    # Earlier turns' search results inside this window count; trimmed-out ones don't.
    history = _recent_history(state["messages"])
    try:
        # The system prompt is added at call time and NOT stored in the state, so
        # updating the prompt also applies to old conversations.
        # M9 step 1: through the privacy gateway (the history itself stays real).
        response = await chat_completion(state["member_id"],
                                         [{"role": "system", "content": SYSTEM_PROMPT}, *history],
                                         TOOL_SPECS)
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
        reply, update["cut_off"] = final_reply(response.choices[0])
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
    log_event(logger, "agent hit the step limit", logging.WARNING, max_steps=get_settings().max_agent_steps)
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
    # M9 step 4b: an idle conversation is deleted HERE, before its history is read.
    await _start_activity(_thread_id(member_id, conversation_id))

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
        "cut_off": False,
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
            # M10 step 4b-5: the first sentence gives the STATUS. It was "Please confirm before
            # I place this order", which doesn't say whether the card was ordered (golden g45).
            reply=f"I can place this order, but it isn't placed yet: please confirm it first.\n{pending['summary']}\n"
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
            cut_off=final["cut_off"],
        )
    result.conversation_id = conversation_id
    return result


def _thread_id(member_id: str, conversation_id: str) -> str:
    return f"{member_id}:{conversation_id}"


def _config(member_id: str, conversation_id: str) -> dict:
    s = get_settings()
    # CONCEPT (THREADS): the checkpointer keys saved state by thread_id.
    # SECURITY: we put the member_id INSIDE the thread_id. If member M123 sends
    # M456's conversation_id, they get "M123:<id>", a different (empty) thread,
    # never M456's history. The member can choose the conversation, never the owner.
    # The same goes for confirming: M123 can never resume M456's paused action.
    return {
        "configurable": {"thread_id": _thread_id(member_id, conversation_id)},
        # CONCEPT: recursion_limit = max node runs per invocation. LangGraph's own
        # backstop against infinite loops, on top of our max_agent_steps check.
        "recursion_limit": s.max_agent_steps * 2 + 5,
    }


# M12 step 6. CONCEPT (IDEMPOTENT ENDPOINT): the answer to each confirmation is stored
# under (thread, action_id). (Until M9 step 4b: (member, action_id). The thread holds
# the member too, and lets an answer be deleted with its conversation, section 6.) A second confirm, from a double-click or a client retry
# after a timeout, gets the SAME answer back and runs nothing. action_id is the
# IDEMPOTENCY KEY (like Stripe's Idempotency-Key header, but issued by our server).
# The lock makes "already answered? if not, run" one step: without it, two confirms
# arriving together could both see "not yet". (The orders themselves are also keyed
# by action_id in app/actions.py: a second layer, the one a database would enforce.)
# In memory, like the checkpointer: production keeps both in a shared database.
_confirm_lock = asyncio.Lock()
_confirmed: dict[tuple[str, str], AgentResult] = {}  # (thread_id, action_id) -> answer


async def confirm(member_id: str, conversation_id: str, action_id: str, approve: bool) -> AgentResult:
    """Resume a paused conversation with the member's answer (POST /chat/confirm)."""
    graph = build_graph()
    config = _config(member_id, conversation_id)
    thread_id = _thread_id(member_id, conversation_id)
    # M9 step 4b: after 30 idle minutes the conversation, its paused action and any
    # stored answer are deleted first, so a stale confirm gets the 409 below.
    await _start_activity(thread_id)
    async with _confirm_lock:
        done = _confirmed.get((thread_id, action_id))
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
        _confirmed[(thread_id, action_id)] = result
        return result


# =============================================================================
# 6. RETENTION (M9 step 4b): a conversation is deleted after 30 idle minutes
# =============================================================================
# CONCEPT (STORAGE LIMITATION): keep personal data only as long as its purpose needs
# it. The history's only purpose is to let the member continue a chat, and it holds
# the most sensitive data we have: the member's own words (unredacted: redaction only
# changes the copy sent to the LLM), claims, balances and replies. So:
#   conversation history   30 minutes after the last message, then DELETED
#   audit log (step 4a)    kept long (the platform's log retention), and holds no words
# The long-lived record has no health details; the record with health details is
# short-lived. Before this step the in-memory store also grew without limit: every
# conversation ever started stayed in memory until the server restarted.
#
# CONCEPT (TWO WAYS TO EXPIRE, the same pair Redis uses for keys with a TTL):
#   1. ON ACCESS: answer() and confirm() check their own conversation first, so an
#      expired history is never continued, even if the sweep hasn't run yet.
#   2. SWEEP: a background job (started in app/main.py's lifespan) deletes the idle
#      conversations nobody comes back to. With only (1), those would stay forever.
#
# Idle time counts from the last message RECEIVED (each answer() or confirm() call).
# A turn takes under 2 minutes (at most 5 LLM calls, 20 s timeout each), far less
# than 30, so the sweep can't delete a conversation while it's answering.
#
# KNOWN LIMITS:
#   - In memory, in one process, like the checkpointer. With a database checkpointer
#     the last-activity time must live with the data, across servers: Redis has
#     per-key expiry built in; in SQL, a last_active column and a scheduled DELETE.
#   - Production retention also covers BACKUPS: deleted rows stay in backups until
#     those expire, so the backup schedule is part of the retention policy.
#   - Kept on purpose: placed orders (app/actions.py) are a business record, with
#     their own retention set by the business. They hold no chat text.
#   - The LLM provider's copy of what we sent is step 4c.

def _clock() -> float:
    """Seconds, for measuring idle time. Tests replace this to move time forward
    (CONCEPT: inject the clock, as in app/clock.py).
    PYTHON: time.monotonic only goes forward. time.time follows the system clock,
    which can be changed (by an admin or a time sync), so a conversation could
    expire early or never."""
    return time.monotonic()


_last_active: dict[str, float] = {}  # thread_id -> _clock() when its last message arrived


def _is_idle(thread_id: str, now: float) -> bool:
    last = _last_active.get(thread_id)
    retention_s = get_settings().conversation_retention_minutes * 60
    # ">=": kept for 30 minutes, gone AT 30:00 (tests check 29:59 and 30:00).
    return last is not None and now - last >= retention_s


def _checkpointer() -> BaseCheckpointSaver:
    """The compiled graph's checkpointer (the tests read it too).
    PYTHON: LangGraph types graph.checkpointer as "a saver, True/False, or None"
    (compile() accepts all of those). The isinstance check NARROWS the type, so the
    type checker knows .adelete_thread exists, and it fails loudly if that ever changes."""
    saver = build_graph().checkpointer
    if not isinstance(saver, BaseCheckpointSaver):
        raise RuntimeError("the graph has no checkpointer: conversations can't be deleted")
    return saver


async def _delete_conversation(thread_id: str) -> None:
    # CONCEPT: delete_thread removes EVERY checkpoint of the thread. The checkpointer
    # saves one after each step, so a conversation has many saved copies of its
    # messages (that's what makes time travel possible). All of them go.
    await _checkpointer().adelete_thread(thread_id)
    _last_active.pop(thread_id, None)
    # A stored confirmation answer holds a reply ("ordered a card for Meera Rao..."),
    # so it goes with its conversation. A retry after that gets 409, not the reply.
    for key in [key for key in _confirmed if key[0] == thread_id]:
        del _confirmed[key]


async def _start_activity(thread_id: str) -> None:
    """At the start of answer() and confirm(): expire on access, then restart the 30 minutes."""
    now = _clock()
    if _is_idle(thread_id, now):
        await _delete_conversation(thread_id)
    _last_active[thread_id] = now


async def delete_idle_conversations() -> int:
    """One sweep: delete every conversation idle for 30 minutes or more. Returns how many."""
    now = _clock()
    # PYTHON: list first, then delete: a dict can't change size while it's looped over.
    idle = [thread_id for thread_id in _last_active if _is_idle(thread_id, now)]
    for thread_id in idle:
        await _delete_conversation(thread_id)
    if idle:
        # SECURITY: a count only. The thread IDs would put member IDs and conversation
        # IDs in a line that isn't needed for the audit trail.
        log_event(logger, "idle conversations deleted", count=len(idle))
    return len(idle)


async def delete_idle_conversations_forever() -> None:
    """The background job: one sweep every retention_sweep_seconds, until cancelled."""
    while True:
        await asyncio.sleep(get_settings().retention_sweep_seconds)
        try:
            await delete_idle_conversations()
        except Exception:
            # One failed sweep must not stop the job: data would then be kept forever,
            # with nothing to show it. Logged by type and place (app/audit.py), and the
            # next sweep tries again.
            # PYTHON: `except Exception` does NOT catch asyncio.CancelledError (it's a
            # BaseException), so cancelling the task at shutdown still stops the loop.
            logger.exception("retention sweep failed")
