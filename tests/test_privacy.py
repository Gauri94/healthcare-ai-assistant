"""The privacy gateway (M9 step 1): real names never reach the LLM.

SDET: the FakeLLM records every request EXACTLY as sent, so "did a name leak?" is
a plain string check on what the model received, in both engines.
"""

import copy
import json

import pytest

from app import access, data, graph_agent
from app.tool_specs import TOOL_SPECS
from app.privacy import Pseudonyms, outgoing, pseudonyms_for
from tests.conftest import ask, text_reply, tool_reply

ASHA, RAVI, BEN = "M123", "M124", "M456"
FAMILY_NAMES = ("Asha", "Ravi", "Arjun", "Meera", "Rao")


def _sent(fake_llm) -> str:
    """Everything the model received, in all calls, as one string."""
    return json.dumps(fake_llm.requests, ensure_ascii=False)



# ---- Whose names a member may know ----

@pytest.mark.parametrize("member_id, names", [
    (ASHA, ["Asha Rao", "Ravi Rao", "Arjun Rao", "Meera Rao"]),  # the subscriber: everyone
    (RAVI, ["Asha Rao", "Ravi Rao"]),                            # a dependent: the subscriber and self
    (BEN, ["Ben Ortiz"]),
    ("M999", []),
])
def test_identities_visible_to(member_id, names):
    assert [m.name for m in access.identities_visible_to(member_id)] == names


# ---- The key ----

@pytest.mark.parametrize("text, expected", [
    ("Meera lost her card", "PERSON_4 lost her card"),
    ("Asha Rao and RAVI", "PERSON_1 and PERSON_2"),     # full name wins over first name; any case
    ("meera's claim", "PERSON_4's claim"),
    ("Meera  Rao\nArjun", "PERSON_4\nPERSON_3"),        # extra spaces, line breaks
    ("Is IVF covered on GOLD-PPO?", "Is IVF covered on GOLD-PPO?"),  # no names: unchanged
])
def test_names_become_placeholders(text, expected):
    assert pseudonyms_for(ASHA).pseudonymize(text) == expected


def test_a_name_inside_another_word_is_left_alone():
    assert pseudonyms_for(BEN).pseudonymize("Benefits for Ben, ben ortiz") == "Benefits for PERSON_1, PERSON_1"


@pytest.mark.parametrize("text, expected", [
    ("PERSON_4's card", "Meera Rao's card"),
    ("person_2 is covered", "Ravi Rao is covered"),   # a model may change the case
    ("PERSON_9 and PERSON_41", "PERSON_9 and PERSON_41"),  # outside the key: unchanged
])
def test_placeholders_become_names(text, expected):
    assert pseudonyms_for(ASHA).reidentify(text) == expected


def test_a_dependent_cant_unmask_someone_they_may_not_see():
    ravi = pseudonyms_for(RAVI)
    assert ravi.reidentify("who is PERSON_3?") == "who is PERSON_3?"  # Arjun stays hidden
    assert ravi.pseudonymize("Asha and Meera") == "PERSON_1 and Meera"  # not in Ravi's key (redaction: [NAME])


def test_a_shared_first_name_is_ambiguous_so_only_full_names_are_replaced():
    key = Pseudonyms.from_names(["Sam Lee", "Sam Kim"])
    assert key.pseudonymize("Sam Lee and Sam") == "PERSON_1 and Sam"


def test_names_go_into_tool_arguments_json_escaped():
    key = Pseudonyms.from_names(['Ana "Q" Lee'])
    arguments = key.reidentify('{"person": "PERSON_1"}', json_string=True)
    assert json.loads(arguments) == {"person": 'Ana "Q" Lee'}  # still valid JSON


def test_outgoing_returns_a_copy_and_covers_tool_call_arguments():
    history = [
        {"role": "user", "content": "A card for Meera"},
        {"role": "assistant", "tool_calls": [{"id": "call_0", "type": "function", "function": {
            "name": "request_id_card", "arguments": '{"card": "medical", "person": "Meera Rao"}'}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": '{"person": "Meera Rao"}'},
    ]
    before = copy.deepcopy(history)
    sent = outgoing(history, pseudonyms_for(ASHA))
    assert history == before  # the stored history is untouched
    assert sent[0]["content"] == "A card for PERSON_4"
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == '{"card": "medical", "person": "PERSON_4"}'
    assert sent[2]["content"] == '{"person": "PERSON_4"}'


# ---- End to end: what the model received ----

async def test_names_in_the_message_and_in_tool_results_never_reach_the_model(engine, fake_llm):
    fake_llm.script = [tool_reply(("get_claim_status", {"claim_id": "C-1005"})),
                       text_reply("PERSON_4's well visit (C-1005) is paid; you owe $0.")]
    result = await ask(engine, ASHA, "Is Meera's claim C-1005 paid?")

    sent = _sent(fake_llm)
    assert not any(name in sent for name in FAMILY_NAMES)
    assert fake_llm.requests[0][-1] == {"role": "user", "content": "Is PERSON_4's claim C-1005 paid?"}
    [claim] = fake_llm.tool_results_sent(1)  # call 2 carries the tool result
    assert claim["patient"] == "PERSON_4"             # the tool result went out pseudonymized
    assert claim["service"] == "Pediatric well visit"  # the health detail the answer needs still went
    # The member reads real names.
    assert result.reply == "Meera Rao's well visit (C-1005) is paid; you owe $0."


async def test_a_family_list_from_a_tool_goes_out_as_placeholders(engine, fake_llm):
    fake_llm.script = [tool_reply(("get_my_coverage", {})),
                       text_reply("PERSON_2, PERSON_3 and PERSON_4 are on your plan.")]
    result = await ask(engine, ASHA, "Who is on my plan?")
    assert not any(name in _sent(fake_llm) for name in FAMILY_NAMES)
    assert result.reply == "Ravi Rao, Arjun Rao and Meera Rao are on your plan."


async def test_placeholders_in_tool_arguments_reach_the_tool_as_names(fake_llm):
    fake_llm.script = [tool_reply(("request_id_card", {"card": "medical", "person": "PERSON_4"}))]
    result = await graph_agent.answer(ASHA, "Meera lost her card", "c1")
    assert result.tool_calls[0].args == {"card": "medical", "person": "Meera Rao"}
    assert result.pending_action is not None and "for Meera Rao" in result.pending_action.summary
    assert not any(name in _sent(fake_llm) for name in FAMILY_NAMES)


async def test_the_history_on_our_server_keeps_the_real_names(fake_llm):
    fake_llm.script = [text_reply("Sorry to hear that, PERSON_4 can get a new card."),
                       text_reply("Sure.")]
    await graph_agent.answer(ASHA, "Meera lost her card", "c1")
    config = graph_agent._config(ASHA, "c1")
    stored = (await graph_agent.build_graph().aget_state(config)).values["messages"]  # type: ignore[arg-type]
    assert [m["content"] for m in stored] == ["Meera lost her card",
                                              "Sorry to hear that, Meera Rao can get a new card."]
    # ...and the next call sends that history pseudonymized again.
    await graph_agent.answer(ASHA, "thanks", "c1")
    assert not any(name in json.dumps(fake_llm.requests[1]) for name in FAMILY_NAMES)


async def test_a_dependent_typing_a_placeholder_learns_nothing(engine, fake_llm):
    fake_llm.script = [text_reply("PERSON_3 is someone on the plan.")]
    result = await ask(engine, RAVI, "who is PERSON_3?")
    assert result.reply == "PERSON_3 is someone on the plan."  # not "Arjun Rao ..."


async def test_a_non_ascii_name_is_caught_in_tool_results(engine, fake_llm, monkeypatch):
    # json.dumps writes "José" as "Jos\\u00e9" unless ensure_ascii=False; the gateway,
    # looking for "José", would then miss it.
    meera = data.MEMBERS["M126"]
    monkeypatch.setitem(data.MEMBERS, "M126", meera.model_copy(update={"name": "José Rao"}))
    fake_llm.script = [tool_reply(("get_claim_status", {"claim_id": "C-1005"})), text_reply("Paid.")]
    await ask(engine, ASHA, "Is claim C-1005 paid?")
    assert "Jos" not in _sent(fake_llm)
    assert fake_llm.tool_results_sent(1)[0]["patient"] == "PERSON_4"


async def test_the_model_is_told_how_to_write_placeholders(fake_llm):
    """SDET: a scripted fake LLM can't show that a REAL model follows this; only a run
    with the real model can. What a test CAN pin: the instruction is sent."""
    fake_llm.script = [text_reply("Hi.")]
    await graph_agent.answer(ASHA, "hello", "c1")
    system_prompt = fake_llm.requests[0][0]["content"]
    assert "placeholders like PERSON_1" in system_prompt
    [card_spec] = [t for t in TOOL_SPECS if t["function"]["name"] == "request_id_card"]
    assert "PERSON_2" in card_spec["function"]["parameters"]["properties"]["person"]["description"]
