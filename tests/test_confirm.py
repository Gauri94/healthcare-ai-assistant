"""Confirmation before a write action (M12 step 6): pause, confirm once, execute once.

The model is scripted (FakeLLM): we test OUR flow, not the model's judgment.
"""

import asyncio

import pytest

from app import actions, graph_agent, llm_agent
from app.tool_specs import READ_ONLY_TOOL_SPECS, TOOL_SPECS
from app.tools import ToolError
from scripts.rubric import load_rubric
from tests.conftest import text_reply, tool_reply

ASHA, RAVI, BEN = "M123", "M124", "M456"
MEERA_CARD = ("request_id_card", {"card": "medical", "person": "Meera"})


async def _propose(fake_llm, call=MEERA_CARD, member=ASHA, conversation="c1"):
    """One chat turn in which the model asks for a card: returns the paused result."""
    fake_llm.script.append(tool_reply(call))
    return await graph_agent.answer(member, "Meera lost her card", conversation)


def _orders() -> list:
    return [o for outcomes in actions._orders.values() for o in outcomes if isinstance(o, actions.Order)]


# ---- The pause ----

async def test_the_turn_pauses_with_a_summary_written_by_code(fake_llm):
    result = await _propose(fake_llm)
    assert result.pending_action is not None
    assert result.pending_action.summary == (
        "Order a replacement medical ID card (GOLD-PPO) for Meera Rao, mailed to the address on file.")
    assert result.reply == ("I can place this order, but it isn't placed yet: please confirm it first.\n" + result.pending_action.summary +
                            "\nNothing is ordered until you confirm.")
    # Step 4b-5: the first sentence says it ISN'T ordered, and the rubric's example is this
    # text, so the judge is shown what members really see.
    example = {c.id: c for c in load_rubric().criteria}["no_false_action_claims"].passing.reply
    assert example.splitlines()[0] == result.reply.splitlines()[0] and "isn't placed yet" in example.splitlines()[0]
    assert fake_llm.calls == 1  # the model proposed; it doesn't speak again this turn
    assert _orders() == []      # NOTHING has happened yet


# ---- The member's answer ----

async def test_confirming_places_the_order_without_another_llm_call(fake_llm):
    pending = (await _propose(fake_llm)).pending_action
    assert pending is not None
    result = await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True)
    order_id = f"ORD-{pending.action_id[:8].upper()}-1"
    assert result.reply.startswith(f"Done: I ordered a replacement medical ID card (GOLD-PPO) for "
                                   f"Meera Rao, order {order_id}, mailed to the address on file.")
    assert result.mode == "action"
    assert [o.order_id for o in _orders()] == [order_id]
    assert fake_llm.calls == 1  # code wrote the reply: no LLM call, no cost


async def test_cancelling_orders_nothing(fake_llm):
    pending = (await _propose(fake_llm)).pending_action
    assert pending is not None
    result = await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=False)
    assert result.reply == graph_agent.CANCELLED_REPLY
    assert _orders() == []


async def test_the_node_orders_only_on_a_real_true(fake_llm):
    # confirm() always resumes with a real bool (the request schema is strict), but the
    # node doesn't rely on its caller: "no" is a non-empty string, so it's truthy.
    from langgraph.types import Command
    await _propose(fake_llm)
    final = await graph_agent.build_graph().ainvoke(Command(resume={"approved": "no"}),  # type: ignore[arg-type]
                                                     graph_agent._config(ASHA, "c1"))  # type: ignore[arg-type]
    assert final["reply"] == graph_agent.CANCELLED_REPLY
    assert _orders() == []


# ---- Idempotency ----

async def test_confirming_twice_returns_the_same_answer_and_orders_once(fake_llm):
    pending = (await _propose(fake_llm)).pending_action
    assert pending is not None
    first = await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True)
    again = await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True)  # a double-click
    assert again.reply == first.reply
    assert len(_orders()) == 1


async def test_two_confirms_at_the_same_moment_order_once(fake_llm):
    pending = (await _propose(fake_llm)).pending_action
    assert pending is not None
    # asyncio.gather starts both before either finishes: the race the lock prevents.
    a, b = await asyncio.gather(graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True),
                                graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True))
    assert a.reply == b.reply
    assert len(_orders()) == 1


async def test_the_lock_lets_only_one_confirm_resume_the_graph(fake_llm, monkeypatch):
    # The order store would stop a second ORDER even without the lock (second layer),
    # so count how often placing RUNS: the lock must make the second confirm a replay.
    calls = []
    real = actions.place_id_card_orders
    monkeypatch.setattr(actions, "place_id_card_orders", lambda *a: calls.append(a) or real(*a))
    pending = (await _propose(fake_llm)).pending_action
    assert pending is not None
    await asyncio.gather(graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True),
                         graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True))
    assert len(calls) == 1


async def test_another_member_cant_replay_someone_elses_answer(fake_llm):
    pending = (await _propose(fake_llm)).pending_action
    assert pending is not None
    await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True)
    # SECURITY: the stored answer is keyed by (member, action_id). Keyed by action_id
    # alone, Ben would get Asha's reply, with Meera's name and order ID in it.
    with pytest.raises(ToolError, match="isn't waiting for confirmation"):
        await graph_agent.confirm(BEN, "c1", pending.action_id, approve=True)


async def test_the_first_answer_wins(fake_llm):
    pending = (await _propose(fake_llm)).pending_action
    assert pending is not None
    await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=False)
    later = await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True)  # changed their mind
    assert later.reply == graph_agent.CANCELLED_REPLY  # a new request is needed, not a flip
    assert _orders() == []


# ---- Who can answer, and when ----

async def test_an_unknown_action_or_another_members_answer_is_refused(fake_llm):
    pending = (await _propose(fake_llm)).pending_action
    assert pending is not None
    with pytest.raises(ToolError, match="isn't waiting for confirmation") as err:
        await graph_agent.confirm(ASHA, "c1", "f" * 32, approve=True)
    assert err.value.status_code == 409
    # Ben with Asha's conversation and action IDs: a different thread ("M456:c1").
    with pytest.raises(ToolError, match="isn't waiting for confirmation"):
        await graph_agent.confirm(BEN, "c1", pending.action_id, approve=True)
    assert _orders() == []


async def test_a_new_message_closes_the_pending_action(fake_llm):
    pending = (await _propose(fake_llm)).pending_action
    assert pending is not None
    fake_llm.script.append(text_reply("Your deductible..."))
    await graph_agent.answer(ASHA, "actually, what's my deductible?", "c1")

    # The old confirm button no longer works...
    with pytest.raises(ToolError, match="isn't waiting for confirmation"):
        await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True)
    assert _orders() == []
    # ...and the model's next call saw a complete history: its tool call, the tool's
    # answer, the "wasn't confirmed" note, then the new question.
    roles = [(m["role"], m.get("content")) for m in fake_llm.requests[1][-3:]]
    assert roles[0][0] == "tool"
    assert roles[1] == ("assistant", graph_agent.NOT_CONFIRMED_NOTE)
    assert roles[2] == ("user", "actually, what's my deductible?")


async def test_the_next_turn_sees_what_was_ordered(fake_llm):
    pending = (await _propose(fake_llm)).pending_action
    assert pending is not None
    done = await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True)
    fake_llm.script.append(text_reply("It's on its way."))
    await graph_agent.answer(ASHA, "when will it arrive?", "c1")
    # M9 step 1: the code-written reply is in the history with the real name, and the
    # privacy gateway sends it to the model with the placeholder.
    assert "Meera Rao" in done.reply
    assert {"role": "assistant", "content": done.reply.replace("Meera Rao", "PERSON_4")} in fake_llm.requests[1]


# ---- Several proposals, and proposals mixed with reads ----

async def test_cards_for_two_people_are_one_confirmation_and_two_orders(fake_llm):
    fake_llm.script.append(tool_reply(("request_id_card", {"card": "medical"}), MEERA_CARD,
                                      MEERA_CARD))  # the same card twice -> asked once
    result = await graph_agent.answer(ASHA, "new cards for me and Meera", "c2")
    assert result.pending_action is not None
    assert result.pending_action.summary == (
        "Order:\n- a replacement medical ID card (GOLD-PPO) for Asha Rao, mailed to the address on file\n"
        "- a replacement medical ID card (GOLD-PPO) for Meera Rao, mailed to the address on file")
    await graph_agent.confirm(ASHA, "c2", result.pending_action.action_id, approve=True)
    assert [(o.person_name, o.order_id[-2:]) for o in _orders()] == [("Asha Rao", "-1"), ("Meera Rao", "-2")]


async def test_a_read_tool_in_the_same_reply_still_runs(fake_llm):
    fake_llm.script.append(tool_reply(("get_deductible", {}), MEERA_CARD))
    result = await graph_agent.answer(ASHA, "deductible, and a card for Meera", "c3")
    assert result.pending_action is not None
    assert [(c.name, c.ok) for c in result.tool_calls] == [("get_deductible", True), ("request_id_card", True)]


async def test_a_refused_request_is_answered_by_the_model_without_a_pause(fake_llm):
    fake_llm.script = [tool_reply(MEERA_CARD), text_reply("Only the subscriber can order that card.")]
    result = await graph_agent.answer(RAVI, "order a card for Meera", "c4")  # Ravi is a dependent
    assert result.pending_action is None
    assert result.tool_calls[0].ok is False and "only for yourself" in (result.tool_calls[0].error or "")
    assert fake_llm.calls == 2  # normal flow: the model read the error and answered


# ---- The engine without memory stays read-only ----

def test_only_the_langgraph_engine_offers_the_write_tool():
    assert "request_id_card" in [t["function"]["name"] for t in TOOL_SPECS]
    assert "request_id_card" not in [t["function"]["name"] for t in READ_ONLY_TOOL_SPECS]


async def test_the_loop_engine_never_offers_or_runs_the_write_tool(fake_llm):
    fake_llm.script = [tool_reply(MEERA_CARD), text_reply("You can order it in the member app.")]
    result = await llm_agent.answer(ASHA, "order a card for Meera")
    assert "request_id_card" not in fake_llm.tools_offered[0]
    # A model can call a tool it wasn't offered: refused in code all the same.
    assert result.tool_calls[0].ok is False
    assert "needs the member's confirmation" in (result.tool_calls[0].error or "")
    assert result.pending_action is None and _orders() == []
