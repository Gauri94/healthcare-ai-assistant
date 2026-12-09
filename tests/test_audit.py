"""Structured audit logs (M9 step 4a): JSON lines, a request ID on each, never the member's words.

SDET: the end-to-end tests send a message full of identifiers through the real API
and then search EVERYTHING that was logged (every logger, as the JSON production
writes) for any piece of it. Absence is the thing under test.
"""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from app import audit
from app.audit import JsonFormatter, log_event
from app.main import app
from tests.conftest import logged, text_reply, tool_reply

ASHA = {"Authorization": "Bearer token-asha"}
LOGGER = logging.getLogger("tests.audit")


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _line(caplog) -> dict:
    [line] = logged(caplog)
    return line


# ---- The format ----

def test_an_event_is_one_json_line_with_its_fields(caplog):
    with caplog.at_level(logging.INFO, logger="tests.audit"):
        log_event(LOGGER, "chat answered", member_id="M123", redactions={"NAME": 1}, duration_ms=41)
    line = _line(caplog)
    assert set(line) == {"time", "level", "logger", "event", "member_id", "redactions", "duration_ms"}
    assert (line["level"], line["logger"], line["event"]) == ("INFO", "tests.audit", "chat answered")
    assert (line["member_id"], line["redactions"], line["duration_ms"]) == ("M123", {"NAME": 1}, 41)
    assert line["time"].endswith("+00:00")  # UTC, so lines from different servers sort together


def test_fields_outside_the_allow_list_are_dropped_by_name(caplog):
    with caplog.at_level(logging.INFO, logger="tests.audit"):
        log_event(LOGGER, "chat answered", member_id="M123", message="Call John at 512-555-0142")
    line = _line(caplog)
    assert "message" not in line and line["dropped_fields"] == ["message"]
    assert "John" not in json.dumps(line)


def test_an_exception_is_logged_by_type_and_place_not_by_message(caplog):
    with caplog.at_level(logging.INFO, logger="tests.audit"):
        try:
            {}["Meera Rao"]
        except KeyError:
            LOGGER.exception("lookup failed")
    line = _line(caplog)
    assert line["error"] == "KeyError" and line["where"].startswith("test_audit.py:")
    assert "Meera" not in json.dumps(line)


def test_the_request_id_is_stamped_when_the_record_is_created(caplog):
    # Formatted AFTER the request's ID is gone, as a log handler may do.
    with caplog.at_level(logging.INFO, logger="tests.audit"):
        token = audit.request_id_var.set("req-1")
        LOGGER.info("inside a request")
        audit.request_id_var.reset(token)
        LOGGER.info("outside any request")
    inside, outside = logged(caplog)
    assert inside["request_id"] == "req-1" and "request_id" not in outside


def test_configure_twice_still_stamps_once():
    audit.configure()
    audit.configure()
    assert logging.getLogRecordFactory() is audit._record_with_request_id
    assert len(logging.getLogger().handlers) == 1
    assert isinstance(logging.getLogger().handlers[0].formatter, JsonFormatter)


# ---- Through the API ----

MESSAGE = "Can my neighbour John Smith pick up Meera's card? Call me at 512-555-0142"


def test_a_chat_turn_leaves_one_audit_record_and_none_of_the_members_words(client, fake_llm, caplog):
    fake_llm.script = [tool_reply(("get_my_coverage", {})), text_reply("Only you or PERSON_4 can pick it up.")]
    with caplog.at_level(logging.INFO):
        response = client.post("/chat", headers=ASHA, json={"message": MESSAGE})
    body = response.json()

    [record] = logged(caplog, "chat answered")
    assert record["request_id"] == body["request_id"] == response.headers["X-Request-ID"]
    assert record["member_id"] == "M123" and record["tools"] == ["get_my_coverage"]
    assert record["redactions"] == {"NAME": 1, "PHONE": 1}   # Meera is pseudonymized, not counted
    assert record["llm_calls"] == 2 and record["duration_ms"] >= 0

    # Everything logged, by every logger, as production writes it:
    written = json.dumps(logged(caplog))
    for piece in ("John", "Smith", "512-555-0142", "Meera", "pick up", "PERSON_4", body["reply"]):
        assert piece not in written


def test_a_line_logged_deep_inside_the_agent_carries_the_requests_id(client, fake_llm, caplog):
    fake_llm.script = [TimeoutError()]  # the provider fails -> the agent falls back, and logs it
    with caplog.at_level(logging.INFO):
        body = client.post("/chat", headers=ASHA, json={"message": "Is 73721 covered?"}).json()
    [fallback] = logged(caplog, "LLM fallback")
    assert fallback["request_id"] == body["request_id"]
    assert fallback["reason"] == "LLM error: TimeoutError"


def test_an_emergency_is_logged_without_the_message(client, fake_llm, caplog):
    with caplog.at_level(logging.INFO):
        body = client.post("/chat", headers=ASHA, json={"message": "my dad passed out and won't wake up"}).json()
    [record] = logged(caplog, "emergency detected")
    assert (record["member_id"], record["rule"], record["request_id"]) == ("M123", "unconscious", body["request_id"])
    assert "passed out" not in json.dumps(logged(caplog))
    assert fake_llm.calls == 0


def test_every_request_gets_its_own_id(client):
    first, second = client.get("/health"), client.get("/health")
    assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]


def test_redacting_a_message_logs_no_warning(caplog):
    # The large model also finds PRODUCT, CARDINAL, ...; unmapped, Presidio warned on
    # EVERY message (seen in step 4a's logs). Noise per message hides real warnings.
    from app import redaction
    with caplog.at_level(logging.WARNING):
        redaction.redact("Can my neighbour John Smith check claim C-1005? Call me at 512-555-0142")
    assert logged(caplog) == []


def test_the_redaction_count_runs_off_the_event_loop(client, fake_llm, monkeypatch):
    # The count runs spaCy again (1 to 2 ms of CPU). On the event loop thread there's a
    # running loop; in asyncio.to_thread's worker there isn't.
    import asyncio
    from app import privacy
    on_loop = []
    real_counts = privacy.redaction_counts

    def spy(member_id, text):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real_counts(member_id, text)

    monkeypatch.setattr(privacy, "redaction_counts", spy)  # main looks it up as privacy.redaction_counts
    fake_llm.script = [text_reply("Hi.")]
    client.post("/chat", headers=ASHA, json={"message": "hello"})
    assert on_loop == [False]
