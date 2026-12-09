"""Retention (M9 step 4b): a conversation is deleted after 30 minutes without a message.

SDET: time is an input here too. A FakeClock replaces graph_agent._clock, so a test
"waits" 30 minutes by moving a number, and the boundary (29:59 vs 30:00) is exact.
"""

import asyncio
import contextlib
import json
import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import actions, config, graph_agent
from app.config import Settings, get_settings
from app.main import app
from app.tools import ToolError
from tests.conftest import logged, text_reply, tool_reply

ASHA, BEN = "M123", "M456"
MEERA_CARD = ("request_id_card", {"card": "medical", "person": "Meera"})


class FakeClock:
    """Stands in for time.monotonic: starts at an arbitrary number, moves only when told."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, *, minutes: float = 0, seconds: float = 0) -> None:
        self.now += minutes * 60 + seconds


@pytest.fixture
def clock(monkeypatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(graph_agent, "_clock", fake)
    return fake


def retention_seconds() -> float:
    return get_settings().conversation_retention_minutes * 60


async def _saved_threads() -> set[str]:
    """Every thread the checkpointer still holds ANY checkpoint for (alist(None) = all)."""
    # PYTHON: RunnableConfig is a TypedDict whose keys are all optional, so Pylance
    # flags config["configurable"] (it could raise KeyError). .get(..., {}) can't.
    # The inner dict is a plain dict[str, Any], so ["thread_id"] is allowed: if it
    # were missing, the KeyError would fail the test, which is what we'd want.
    checkpoints = graph_agent._checkpointer().alist(None)
    return {c.config.get("configurable", {})["thread_id"] async for c in checkpoints}


def _orders() -> list:
    return [o for outcomes in actions._orders.values() for o in outcomes if isinstance(o, actions.Order)]


def test_the_default_retention_is_30_minutes():
    assert Settings().conversation_retention_minutes == 30


# ---- Expire on access ----

# CONCEPT (BOUNDARY VALUES): test both sides of the limit, 1 second apart. A test at
# 10 and 60 minutes would still pass if the code used > instead of >=.
@pytest.mark.parametrize(("idle_seconds", "remembered"), [(-1, True), (0, False)])
async def test_a_conversation_is_remembered_until_30_idle_minutes_then_forgotten(
        fake_llm, clock, idle_seconds, remembered):
    fake_llm.script = [text_reply("Yes, acupuncture is covered."), text_reply("ok")]
    first = await graph_agent.answer(ASHA, "Is acupuncture covered?")

    clock.advance(seconds=retention_seconds() + idle_seconds)  # 29:59 or 30:00
    second = await graph_agent.answer(ASHA, "How many visits?", first.conversation_id)

    sent = json.dumps(fake_llm.requests[1])  # what turn 2 sent the model
    assert ("Is acupuncture covered?" in sent) is remembered
    assert ("Yes, acupuncture is covered." in sent) is remembered
    assert "How many visits?" in sent and second.conversation_id == first.conversation_id


async def test_each_message_restarts_the_30_minutes(fake_llm, clock):
    fake_llm.script = [text_reply("Yes."), text_reply("Twelve."), text_reply("ok")]
    first = await graph_agent.answer(ASHA, "Is acupuncture covered?")
    clock.advance(minutes=20)
    await graph_agent.answer(ASHA, "How many visits?", first.conversation_id)
    clock.advance(minutes=20)  # 40 minutes after the FIRST message, 20 after the last
    await graph_agent.answer(ASHA, "thanks", first.conversation_id)

    assert "Is acupuncture covered?" in json.dumps(fake_llm.requests[2])


# ---- The sweep ----

async def test_the_sweep_deletes_idle_conversations_completely_and_keeps_active_ones(
        fake_llm, clock, caplog):
    fake_llm.script = [text_reply("Yes."), text_reply("Your deductible is $500.")]
    asha = await graph_agent.answer(ASHA, "Is acupuncture covered?")
    clock.advance(minutes=25)
    ben = await graph_agent.answer(BEN, "What's my deductible?")
    assert asha.conversation_id and ben.conversation_id  # also narrows str | None to str
    asha_thread = f"{ASHA}:{asha.conversation_id}"
    ben_thread = f"{BEN}:{ben.conversation_id}"
    assert await _saved_threads() == {asha_thread, ben_thread}

    clock.advance(minutes=5)  # Asha idle 30 minutes, Ben 5
    with caplog.at_level(logging.INFO):
        deleted = await graph_agent.delete_idle_conversations()

    assert deleted == 1
    assert await _saved_threads() == {ben_thread}  # not one checkpoint of Asha's left
    assert asha_thread not in graph_agent._last_active
    [record] = logged(caplog, "idle conversations deleted")
    assert record["count"] == 1
    assert ASHA not in json.dumps(record) and asha.conversation_id not in json.dumps(record)

    assert await graph_agent.delete_idle_conversations() == 0  # nothing else is idle
    assert len(logged(caplog, "idle conversations deleted")) == 1  # and nothing logged


# ---- Confirmations die with their conversation ----

async def test_a_confirmation_after_the_conversation_expired_is_refused_and_orders_nothing(
        fake_llm, clock):
    fake_llm.script = [tool_reply(MEERA_CARD)]
    pending = (await graph_agent.answer(ASHA, "Meera lost her card", "c1")).pending_action
    assert pending is not None

    clock.advance(seconds=retention_seconds())
    with pytest.raises(ToolError) as refused:
        await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True)

    assert refused.value.status_code == 409
    assert _orders() == []


async def test_a_stored_confirmation_answer_is_deleted_with_its_conversation(fake_llm, clock):
    fake_llm.script = [tool_reply(MEERA_CARD)]
    pending = (await graph_agent.answer(ASHA, "Meera lost her card", "c1")).pending_action
    assert pending is not None
    done = await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True)
    assert "Meera Rao" in done.reply  # the stored answer holds health-plan details

    clock.advance(seconds=retention_seconds())
    await graph_agent.delete_idle_conversations()

    assert graph_agent._confirmed == {}
    with pytest.raises(ToolError) as refused:  # a late retry: no reply to replay, nothing runs
        await graph_agent.confirm(ASHA, "c1", pending.action_id, approve=True)
    assert refused.value.status_code == 409
    assert len(_orders()) == 1  # the order itself is a business record: kept


# ---- The background job ----

async def test_the_sweeper_keeps_going_after_a_failed_sweep_and_logs_only_the_error_type(
        monkeypatch, caplog):
    monkeypatch.setenv("RETENTION_SWEEP_SECONDS", "0")
    config.get_settings.cache_clear()
    sweeps = 0

    async def flaky_sweep() -> int:
        nonlocal sweeps
        sweeps += 1
        if sweeps == 1:
            raise RuntimeError("could not reach the store for M123")
        return 0

    monkeypatch.setattr(graph_agent, "delete_idle_conversations", flaky_sweep)
    with caplog.at_level(logging.INFO):
        job = asyncio.create_task(graph_agent.delete_idle_conversations_forever())
        for _ in range(100):  # bounded: a broken loop fails the test instead of hanging it
            if sweeps >= 3:
                break
            await asyncio.sleep(0)
        job.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await job

    assert sweeps >= 3  # the failure didn't stop the job
    assert job.cancelled()  # and cancelling still stops it
    [failure] = logged(caplog, "retention sweep failed")
    assert failure["level"] == "ERROR" and failure["error"] == "RuntimeError"
    assert "M123" not in json.dumps(failure)


async def test_shutting_down_in_the_middle_of_a_sweep_still_stops_the_job(monkeypatch):
    # The cancel lands INSIDE the sweep here (above, it lands in the sleep). A job that
    # caught it (`except BaseException`) would keep running, and shutdown would hang.
    monkeypatch.setenv("RETENTION_SWEEP_SECONDS", "0")
    config.get_settings.cache_clear()
    sweeping = asyncio.Event()

    async def slow_sweep() -> int:
        if not sweeping.is_set():
            sweeping.set()
            await asyncio.Event().wait()  # still waiting on the store when the cancel comes
        return 0

    monkeypatch.setattr(graph_agent, "delete_idle_conversations", slow_sweep)
    job = asyncio.create_task(graph_agent.delete_idle_conversations_forever())
    await sweeping.wait()
    job.cancel()
    # PYTHON: asyncio.wait, not wait_for. On timeout, wait_for cancels the task and WAITS
    # for it, which hangs if the task ignores cancellation; asyncio.wait just returns
    # the task as not done, so the test fails instead.
    done, _ = await asyncio.wait({job}, timeout=1)
    assert job in done and job.cancelled()


def test_the_sweeper_runs_while_the_server_runs_and_stops_at_shutdown():
    with TestClient(app):
        sweeper = app.state.retention_sweeper
        assert not sweeper.done()
    assert sweeper.cancelled()


@pytest.mark.parametrize("minutes", ["0", "-5"])
def test_a_retention_of_zero_or_less_stops_the_server_from_starting(monkeypatch, minutes):
    monkeypatch.setenv("CONVERSATION_RETENTION_MINUTES", minutes)
    with pytest.raises(ValidationError):
        Settings()
