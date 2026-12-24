"""API tests: authentication, authorization (IDOR) and input validation over HTTP.

CONCEPT: TestClient calls the FastAPI app in-process, with no real server or
network, so these tests are fast. Using it in a `with` block also runs the app's
lifespan (startup and shutdown), like a real server would.
"""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from app import data, main
from app.auth import FAKE_TOKENS
from app.main import app
from tests.conftest import ASHA, BEN, logged, text_reply, tool_reply


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ---- Authentication: who are you? ----

@pytest.mark.parametrize("headers", [
    {},                                          # no header at all
    {"Authorization": "Bearer wrong-token"},     # unknown token
    {"Authorization": "token-asha"},             # missing "Bearer " scheme
])
def test_requests_without_a_valid_token_get_401(client, headers):
    assert client.get("/me/deductible", headers=headers).status_code == 401
    assert client.post("/chat", headers=headers, json={"message": "hi"}).status_code == 401


def test_each_member_sees_only_their_own_data(client):
    assert client.get("/me/deductible", headers=ASHA).json()["deductible"]["remaining"] == 850.0
    ben = client.get("/me/deductible", headers=BEN).json()
    assert ben["deductible"]["remaining"] == 3100.0
    assert ben["deductible"]["family"] is None  # individual coverage (M12 step 5)
    # M12 step 2: Ravi, on Asha's plan, logs in with their own token and gets their OWN
    # deductible ($300 paid), not the subscriber's ($1,150). Step 5: $1,100 left, not
    # $1,700, because the family's total ($2,900 of $4,000) is closer to its limit.
    ravi = client.get("/me/deductible", headers={"Authorization": "Bearer token-ravi"}).json()
    assert (ravi["deductible"]["individual"]["met"], ravi["deductible"]["remaining"]) == (300.0, 1100.0)


def test_every_login_token_belongs_to_a_real_member():
    # A token pointing at a member who isn't in members.json would log someone in
    # as nobody. Checked here because auth.py and the data file live apart.
    assert set(FAKE_TOKENS.values()) <= set(data.MEMBERS)


# ---- Authorization: IDOR ----

def test_member_cannot_fetch_another_members_claim(client):
    response = client.get("/me/claims/C-2001", headers=ASHA)  # Ben's claim
    assert response.status_code == 404
    assert "Office visit" not in response.text  # none of Ben's data leaks


def test_owner_can_fetch_their_claim(client):
    response = client.get("/me/claims/C-2001", headers=BEN)
    assert response.status_code == 200
    assert response.json()["service"] == "Office visit"


def test_family_claim_rules_apply_to_the_direct_endpoint_too(client):
    # M12 step 3: one rule (access.can_view_claims), every path. Asha:
    meera = client.get("/me/claims/C-1005", headers=ASHA)        # minor: allowed
    assert meera.status_code == 200 and meera.json()["patient"] == "Meera Rao"
    arjun = client.get("/me/claims/C-1004", headers=ASHA)        # adult, no permission
    assert arjun.status_code == 404 and "Urgent care" not in arjun.text
    # Arjun can of course see Arjun's own claim (no "patient": it's their own).
    own = client.get("/me/claims/C-1004", headers={"Authorization": "Bearer token-arjun"})
    assert own.status_code == 200 and own.json()["patient"] is None


# ---- Input validation ----

@pytest.mark.parametrize("path", ["/me/claims/abc", "/me/claims/C-12", "/coverage/7372", "/coverage/abcde"])
def test_malformed_ids_are_rejected_before_any_tool_runs(client, path):
    assert client.get(path, headers=ASHA).status_code == 422


@pytest.mark.parametrize("body", [
    {"message": ""},                                   # empty
    {"message": "x" * 2001},                           # over max_length
    {"message": "my deductible", "member_id": "M456"},  # smuggled identity field
    {"message": "hi", "conversation_id": "../../etc"},  # unsafe characters
    {},                                                # missing message
])
def test_invalid_chat_bodies_get_422(client, body):
    assert client.post("/chat", headers=ASHA, json=body).status_code == 422


# ---- Plumbing ----

def test_health_needs_no_auth(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_root_redirects_to_docs_when_the_ui_isnt_built(client, monkeypatch, tmp_path):
    # M13 step 6: with a built UI, "/" is the page (tests/test_web_serving.py). Pointed at
    # an empty folder, so the result doesn't depend on whether web/dist exists here.
    monkeypatch.setattr(main, "WEB_DIST", tmp_path)
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_chat_response_shape(client, fake_llm):
    fake_llm.script = [text_reply("Hello! How can I help?")]
    data = client.post("/chat", headers=ASHA, json={"message": "hi"}).json()
    assert data["reply"] == "Hello! How can I help?"
    assert data["mode"] == "llm"
    assert data["tool_calls"] == []
    assert data["citations"] == []
    assert data["cost_usd"] > 0
    assert data["request_id"]


def test_chat_returns_verified_citations_and_logs_only_a_count_of_removed_ones(client, fake_llm, caplog):
    fake_llm.script = [
        tool_reply(("search_plan_documents", {"query": "Is IVF covered?"})),
        text_reply("IVF is covered at 30% coinsurance [GOLD-PPO#fertility-and-assisted-reproductive-technology]. "
                   "Acupuncture is too [GOLD-PPO#acupuncture]."),
    ]
    # PYTEST: caplog captures log records during the test; at_level sets the minimum level.
    with caplog.at_level(logging.WARNING, logger="app.main"):
        data = client.post("/chat", headers=ASHA, json={"message": "Is IVF covered?"}).json()

    assert data["reply"] == ("IVF is covered at 30% coinsurance "
                             "[GOLD-PPO#fertility-and-assisted-reproductive-technology]. Acupuncture is too.")
    # Structured sources a UI can show under the answer, with the readable title.
    assert data["citations"] == [{
        "source_id": "GOLD-PPO#fertility-and-assisted-reproductive-technology",
        "document": "GOLD-PPO",
        "section": "Fertility and assisted reproductive technology",
    }]
    [record] = logged(caplog, "unverified citations removed")
    assert (record["count"], record["request_id"]) == (1, data["request_id"])
    # PRIVACY: the invented ID (model-written text) stays out of the logs.
    assert "acupuncture" not in json.dumps(logged(caplog)).lower()


# ---- M12 step 6: confirming an action over HTTP ----

def test_a_card_request_is_confirmed_through_its_own_endpoint(client, fake_llm, caplog):
    fake_llm.script = [tool_reply(("request_id_card", {"card": "dental"}))]
    first = client.post("/chat", headers=ASHA, json={"message": "I lost my dental card"}).json()
    pending = first["pending_action"]
    assert pending["summary"] == ("Order a replacement dental ID card (DENTAL-PPO) for Asha Rao, "
                                  "mailed to the address on file.")
    answer = {"conversation_id": first["conversation_id"], "action_id": pending["action_id"], "approve": True}

    with caplog.at_level(logging.INFO, logger="app.main"):
        done = client.post("/chat/confirm", headers=ASHA, json=answer)
    assert done.status_code == 200
    assert done.json()["reply"].startswith("Done: I ordered a replacement dental ID card (DENTAL-PPO)")
    assert (done.json()["mode"], done.json()["pending_action"]) == ("action", None)
    # Audit line: who decided what, by IDs. No names or card details in the log.
    [record] = logged(caplog, "action answered")
    assert (record["member_id"], record["approve"], record["action_id"]) == ("M123", True, pending["action_id"])
    assert record["request_id"] == done.json()["request_id"] == done.headers["X-Request-ID"]
    written = json.dumps(logged(caplog))
    assert "Asha" not in written and "dental" not in written

    # A retry gets the same answer (idempotent), not a second order.
    assert client.post("/chat/confirm", headers=ASHA, json=answer).json()["reply"] == done.json()["reply"]


@pytest.mark.parametrize("body, status", [
    ({"conversation_id": "c1", "action_id": "f" * 32, "approve": True}, 409),   # nothing waiting
    ({"conversation_id": "c1", "action_id": "not-an-id", "approve": True}, 422),
    ({"conversation_id": "c1", "action_id": "f" * 32, "approve": "yes"}, 422),  # a real bool only
    ({"conversation_id": "c1", "action_id": "f" * 32, "approve": 1}, 422),
    ({"conversation_id": "c1", "action_id": "f" * 32, "approve": True, "member_id": "M456"}, 422),
])
def test_confirm_refuses_bad_or_unknown_answers(client, body, status):
    assert client.post("/chat/confirm", headers=ASHA, json=body).status_code == status


def test_confirm_needs_a_login(client):
    body = {"conversation_id": "c1", "action_id": "f" * 32, "approve": True}
    assert client.post("/chat/confirm", json=body).status_code == 401
