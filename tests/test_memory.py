"""LangGraph multi-turn memory: history is remembered per conversation and per member."""

from functools import partial

from app import graph_agent
from app.graph_agent import _recent_history, answer
from tests.conftest import text_reply, tool_reply

IVF = "GOLD-PPO#fertility-and-assisted-reproductive-technology"


# =============================================================================
# M8 step 5d: which sources a LATER turn may cite (rule C: what the model was sent)
# =============================================================================

async def test_follow_up_may_cite_a_section_from_an_earlier_turn_still_in_the_history(fake_llm):
    fake_llm.script = [
        tool_reply(("search_plan_documents", {"query": "Is IVF covered?"})),
        text_reply(f"Yes, IVF is covered at 30% coinsurance [{IVF}]."),
        text_reply(f"Up to three IVF cycles per lifetime [{IVF}]."),  # turn 2: no new search
    ]
    first = await answer("M123", "Is IVF covered?")
    second = await answer("M123", "How many cycles?", first.conversation_id)

    assert second.tool_calls == []  # it answered from turn 1's result, still in its history
    assert second.reply == f"Up to three IVF cycles per lifetime [{IVF}]."
    assert [c.source_id for c in second.citations] == [IVF]


async def test_citation_of_a_section_trimmed_out_of_the_history_is_removed(fake_llm, monkeypatch):
    # A 4-message window instead of 20, so 2 turns are enough to trim turn 1 out
    # (with 20, it takes 10 turns). Turn 2 is then sent only [its own question].
    monkeypatch.setattr(graph_agent, "_recent_history", partial(_recent_history, max_messages=4))
    fake_llm.script = [
        tool_reply(("search_plan_documents", {"query": "Is IVF covered?"})),
        text_reply(f"Yes, IVF is covered at 30% coinsurance [{IVF}]."),
        text_reply(f"Up to three IVF cycles per lifetime [{IVF}]."),
    ]
    first = await answer("M123", "Is IVF covered?")
    second = await answer("M123", "How many cycles?", first.conversation_id)

    assert [c.source_id for c in first.citations] == [IVF]  # turn 1: the window still had it
    # The check agrees with what the model saw: the section text wasn't sent in turn 2...
    assert "up to three IVF cycles" not in str(fake_llm.requests[2])
    # ...so the citation can't be backed by it, and is removed.
    assert second.reply == "Up to three IVF cycles per lifetime."
    assert second.citations == [] and second.unverified_citations == [IVF]


async def test_memory_keeps_the_cleaned_reply_so_a_removed_citation_is_not_repeated(fake_llm):
    fake_llm.script = [text_reply("Acupuncture is covered [GOLD-PPO#acupuncture]."), text_reply("ok")]
    first = await answer("M123", "Is acupuncture covered?")
    await answer("M123", "thanks", first.conversation_id)

    turn_2_request = fake_llm.requests[1]
    assert {"role": "assistant", "content": "Acupuncture is covered."} in turn_2_request
    assert "GOLD-PPO#acupuncture" not in str(turn_2_request)


# =============================================================================
# History basics
# =============================================================================


async def test_second_turn_includes_the_first_turn(fake_llm):
    fake_llm.script = [text_reply("Yes, 73721 is covered."), text_reply("You asked about 73721.")]

    first = await answer("M123", "Is 73721 covered?")
    await answer("M123", "What did I ask first?", first.conversation_id)

    second_request = fake_llm.requests[1]
    contents = [m.get("content") for m in second_request]
    assert "Is 73721 covered?" in contents        # earlier question
    assert "Yes, 73721 is covered." in contents   # earlier answer
    assert contents[-1] == "What did I ask first?"


async def test_new_conversation_starts_empty(fake_llm):
    fake_llm.script = [text_reply("a"), text_reply("b")]
    await answer("M123", "Is 73721 covered?")
    await answer("M123", "hello")  # no conversation_id -> a new conversation

    assert "Is 73721 covered?" not in str(fake_llm.requests[1])


async def test_other_member_cannot_read_a_conversation_by_reusing_its_id(fake_llm):
    # SECURITY: the thread is keyed by member_id + conversation_id.
    fake_llm.script = [text_reply("Your knee MRI is covered."), text_reply("This is your first message.")]
    asha = await answer("M123", "Is my knee MRI 73721 covered?")
    await answer("M456", "What did I ask first?", asha.conversation_id)  # Ben reuses Asha's ID

    bens_request = str(fake_llm.requests[1])
    assert "knee MRI" not in bens_request
    assert "73721" not in bens_request


async def test_fallback_reply_is_saved_so_history_stays_complete(fake_llm, monkeypatch):
    from app import budget
    fake_llm.script = [text_reply("ok")]
    monkeypatch.setattr(budget.tracker, "_spent_usd", 1.0)  # budget reached: turn 1 falls back
    first = await answer("M123", "deductible?")
    monkeypatch.setattr(budget.tracker, "_spent_usd", 0.0)  # budget available again
    await answer("M123", "thanks", first.conversation_id)

    roles = [m["role"] for m in fake_llm.requests[0]]
    assert roles == ["system", "user", "assistant", "user"]  # the fallback answer was recorded


def test_history_trimming_never_starts_with_an_orphaned_tool_message():
    history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
    trimmed = _recent_history(history, max_messages=4)  # a naive cut would start at the tool message
    assert trimmed[0]["role"] == "user"
    assert trimmed == history[4:]
