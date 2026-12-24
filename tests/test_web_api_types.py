"""The UI's copy of the /chat contract (web/src/api.ts, web/src/Chat.tsx) must match
app/schemas.py.

SDET: TypeScript checks the UI against the TYPE it was given, not against the
server. If ChatResponse renames `cut_off`, the UI still compiles; its type guard
then rejects every reply, and the member sees "a reply this page can't read". This
test catches that rename here, in seconds, before any browser test runs.
"""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import ChatRequest, ChatResponse, Citation, ConfirmRequest, PendingAction
from tests.conftest import ASHA, text_reply, tool_reply

WEB_SRC = Path(__file__).resolve().parents[1] / "web" / "src"


def ui_type_fields(name: str) -> list[str]:
    """The field names of `export type <name> = { ... };` in api.ts."""
    source = (WEB_SRC / "api.ts").read_text()
    block = re.search(rf"export type {name} = \{{(?P<body>.*?)\n\}};", source, re.DOTALL)
    assert block, f"type {name} not found in api.ts: did its format change?"
    fields = re.findall(r"^\s*(\w+):", block["body"], re.MULTILINE)
    assert fields, f"no fields found in {name}"
    return fields


def ui_reply_fields() -> list[str]:
    return ui_type_fields("ChatReply")


def test_every_field_the_ui_reads_is_in_chat_response():
    missing = set(ui_reply_fields()) - set(ChatResponse.model_fields)
    assert not missing, f"the UI reads fields the server doesn't send: {sorted(missing)}"


def test_the_uis_citation_type_matches_the_servers():
    # M13 step 3: the Sources list reads all three fields of each citation.
    assert set(ui_type_fields("Citation")) == set(Citation.model_fields)


def test_the_uis_confirm_types_match_the_servers():
    # M13 step 4: the buttons read both fields of pending_action, and the page SENDS a
    # ConfirmBody. ConfirmRequest has extra="forbid", so one extra or misspelled key
    # in the body would make every click a 422.
    assert set(ui_type_fields("PendingAction")) == set(PendingAction.model_fields)
    assert set(ui_type_fields("ConfirmBody")) == set(ConfirmRequest.model_fields)


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("message, mode", [
    ("How much of my deductible is left?", "llm"),   # answered by the (fake) model
    ("I have crushing chest pain", "emergency"),     # a safety rule fires instead
])
def test_every_reply_carries_every_field_the_ui_requires(client, fake_llm, message, mode):
    # The type guard in api.ts REQUIRES each ChatReply field, so a reply that LEAVES
    # ONE OUT (for example if the route were changed to drop None values) would be
    # refused by the page. The emergency reply is built by a different code path,
    # so both are checked as real JSON over HTTP.
    fake_llm.script = [text_reply("You have $850 left.")]
    response = client.post("/chat", headers=ASHA, json={"message": message})
    assert response.status_code == 200
    assert response.json()["mode"] == mode
    missing = set(ui_reply_fields()) - set(response.json())
    assert not missing, f"reply to {message!r} lacks {sorted(missing)}"


@pytest.mark.parametrize("approve, starts", [(True, "Done: I ordered"), (False, "OK, I haven't ordered")])
def test_the_confirm_flow_gives_the_ui_every_field_it_requires(client, fake_llm, approve, starts):
    # The page sends exactly what it was given: conversation_id and action_id from the
    # pending reply, and a JSON boolean from the button. Both replies must pass the
    # type guard, so the confirm reply (built by a different code path) is checked too.
    fake_llm.script = [tool_reply(("request_id_card", {"card": "dental"}))]
    pending = client.post("/chat", headers=ASHA, json={"message": "I lost my dental card"}).json()
    assert not set(ui_reply_fields()) - set(pending)
    assert set(pending["pending_action"]) == set(ui_type_fields("PendingAction"))

    body = {"conversation_id": pending["conversation_id"],
            "action_id": pending["pending_action"]["action_id"], "approve": approve}
    done = client.post("/chat/confirm", headers=ASHA, json=body)
    assert done.status_code == 200
    reply = done.json()
    assert not set(ui_reply_fields()) - set(reply)
    assert reply["reply"].startswith(starts)
    # The page draws buttons whenever pending_action isn't null, and keeps the ID.
    assert (reply["pending_action"], reply["conversation_id"]) == (None, pending["conversation_id"])

    # A second click, even the OTHER button, gets the FIRST answer back: once an
    # action is answered the decision is final. (I predicted a 409 here; it's a 200
    # with the stored reply, graph_agent.confirm's _confirmed map.)
    again = client.post("/chat/confirm", headers=ASHA, json={**body, "approve": not approve})
    assert (again.status_code, again.json()["reply"]) == (200, reply["reply"])


def test_an_action_replaced_by_a_new_message_gets_a_409_the_ui_can_show(client, fake_llm):
    # The member ignores the buttons and types instead: the server cancels the action,
    # and a late click gets a 409 whose detail is a sentence the page shows as it is.
    fake_llm.script = [tool_reply(("request_id_card", {"card": "dental"})), text_reply("Anything else?")]
    pending = client.post("/chat", headers=ASHA, json={"message": "I lost my dental card"}).json()
    client.post("/chat", headers=ASHA, json={"message": "thanks", "conversation_id": pending["conversation_id"]})
    body = {"conversation_id": pending["conversation_id"],
            "action_id": pending["pending_action"]["action_id"], "approve": True}
    late = client.post("/chat/confirm", headers=ASHA, json=body)
    assert late.status_code == 409
    assert late.json()["detail"].startswith("That request isn't waiting for confirmation.")


def test_message_box_limit_matches_the_server():
    source = (WEB_SRC / "Chat.tsx").read_text()
    match = re.search(r"export const MAX_LENGTH = (\d+);", source)
    assert match, "MAX_LENGTH not found in Chat.tsx"
    limits = [m.max_length for m in ChatRequest.model_fields["message"].metadata if hasattr(m, "max_length")]
    assert limits == [int(match[1])]
