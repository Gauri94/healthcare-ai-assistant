"""M11 step 1: rate limits on /chat and /chat/confirm (app/rate_limit.py).

SDET: the bucket is tested with a FAKE CLOCK, so "an hour later" takes no time and every
number is exact. The API tests use small limits from the environment, the way a deployment
would set them, and two client IPs (httpx can say which address a request comes from).
"""

import logging

import httpx
import pytest
from pydantic import ValidationError

from app import config, rate_limit
from app.main import app
from app.rate_limit import RateLimiter
from tests.conftest import ASHA, BEN, logged, text_reply

RAVI = {"Authorization": "Bearer token-ravi"}


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


# ---- The bucket ----

def test_a_burst_is_allowed_and_the_next_request_is_told_how_long_to_wait():
    clock = Clock()
    limiter = RateLimiter(burst=3, per_hour=60, now=clock)  # a token back every 60 s
    assert [limiter.take("a") for _ in range(3)] == [None, None, None]
    assert limiter.take("a") == 60
    clock.t += 59
    assert limiter.take("a") == 1      # rounded up: never "retry in 0 seconds"
    clock.t += 1
    assert limiter.take("a") is None   # exactly one token came back
    assert limiter.take("a") == 60


def test_an_idle_bucket_refills_only_up_to_the_burst():
    clock = Clock()
    limiter = RateLimiter(burst=3, per_hour=60, now=clock)
    for _ in range(3):
        limiter.take("a")
    clock.t += 24 * 3600               # a day away is not 1,440 saved-up messages
    assert sum(limiter.take("a") is None for _ in range(10)) == 3


def test_each_key_has_its_own_bucket():
    limiter = RateLimiter(burst=1, per_hour=60, now=Clock())
    assert limiter.take("a") is None and limiter.take("a") is not None
    assert limiter.take("b") is None


def test_a_refused_request_takes_no_token():
    # Otherwise a client that keeps retrying would never get a token back.
    clock = Clock()
    limiter = RateLimiter(burst=1, per_hour=3600, now=clock)  # one a second
    limiter.take("a")
    for _ in range(100):
        limiter.take("a")
    clock.t += 1
    assert limiter.take("a") is None


def test_the_number_of_keys_is_bounded_and_the_idlest_key_goes_first():
    # SECURITY: keys come from outside (IPs); a flood of new ones must not grow memory forever.
    limiter = RateLimiter(burst=1, per_hour=60, max_keys=3, now=Clock())
    for key in ("a", "b", "c"):
        limiter.take(key)
    limiter.take("a")                  # "a" was just used, so "b" is now the idlest
    limiter.take("d")
    assert list(limiter._buckets) == ["c", "a", "d"]
    assert limiter.take("b") is None   # forgotten, so it starts full again


def test_give_back_returns_one_token_and_never_more_than_the_burst():
    limiter = RateLimiter(burst=2, per_hour=60, now=Clock())
    limiter.take("a")
    limiter.give_back("a")
    limiter.give_back("a")
    assert limiter._buckets["a"].tokens == 2
    limiter.give_back("never seen")    # no bucket: nothing happens
    assert "never seen" not in limiter._buckets


def test_retry_after_matches_the_settings_default():
    # 60 an hour is one a minute: the wait a visitor sees after their 10 messages.
    limiter = RateLimiter(burst=1, per_hour=60, now=Clock())
    limiter.take("a")
    assert limiter.take("a") == 60
    assert RateLimiter(burst=1, per_hour=60).per_second == pytest.approx(1 / 60)


@pytest.mark.parametrize("name", ["RATE_LIMIT_IP_BURST", "RATE_LIMIT_IP_PER_HOUR",
                                  "RATE_LIMIT_MEMBER_BURST", "RATE_LIMIT_MEMBER_PER_HOUR"])
def test_a_limit_of_zero_is_refused_at_startup(monkeypatch, name):
    monkeypatch.setenv(name, "0")
    config.get_settings.cache_clear()
    with pytest.raises(ValidationError):
        config.get_settings()


# ---- Through the API ----

@pytest.fixture
def small_limits(monkeypatch):
    """2 messages at once per IP, 3 per member, a token back every 10 minutes."""
    for name, value in (("RATE_LIMIT_IP_BURST", "2"), ("RATE_LIMIT_MEMBER_BURST", "3"),
                        ("RATE_LIMIT_IP_PER_HOUR", "6"), ("RATE_LIMIT_MEMBER_PER_HOUR", "6")):
        monkeypatch.setenv(name, value)
    config.get_settings.cache_clear()
    monkeypatch.setattr(rate_limit, "limits", rate_limit.ChatLimits())


def client_from(ip: str) -> httpx.AsyncClient:
    # PYTHON: ASGITransport(client=...) sets request.client, the address the app sees.
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(ip, 50000)), base_url="http://test")


async def test_over_the_ip_limit_a_chat_gets_429_and_costs_nothing(small_limits, fake_llm, caplog):
    fake_llm.default = lambda: text_reply("Here's your answer.")
    async with client_from("203.0.113.7") as client:
        ok = [await client.post("/chat", headers=ASHA, json={"message": "deductible?"}) for _ in range(2)]
        calls_before = fake_llm.calls
        with caplog.at_level(logging.INFO, logger="app.main"):
            refused = await client.post("/chat", headers=ASHA, json={"message": "deductible?"})
    assert [r.status_code for r in ok] == [200, 200]
    assert refused.status_code == 429
    assert refused.headers["Retry-After"] == "600"          # 6 an hour: one every 10 minutes
    assert "call 911" in refused.json()["detail"]            # the safety line even here
    assert fake_llm.calls == calls_before                    # no LLM call for a refused request
    [record] = logged(caplog, "rate limited")
    assert (record["limit"], record["member_id"], record["retry_after_s"]) == ("ip", "M123", 600)
    # PRIVACY: the IP is personal data and never reaches the audit log.
    assert "203.0.113.7" not in caplog.text


async def test_an_emergency_is_answered_even_over_the_limit(small_limits, fake_llm):
    fake_llm.default = lambda: text_reply("Here's your answer.")
    async with client_from("203.0.113.7") as client:
        for _ in range(2):
            await client.post("/chat", headers=ASHA, json={"message": "deductible?"})
        assert (await client.post("/chat", headers=ASHA, json={"message": "deductible?"})).status_code == 429
        urgent = await client.post("/chat", headers=ASHA, json={"message": "I have crushing chest pain"})
    assert urgent.status_code == 200 and urgent.json()["mode"] == "emergency"
    assert "911" in urgent.json()["reply"]


async def test_visitors_on_other_ips_are_not_affected(small_limits, fake_llm):
    fake_llm.default = lambda: text_reply("Here's your answer.")
    async with client_from("203.0.113.7") as first, client_from("198.51.100.4") as second:
        for _ in range(2):
            await first.post("/chat", headers=BEN, json={"message": "hi"})
        assert (await first.post("/chat", headers=BEN, json={"message": "hi"})).status_code == 429
        # The same demo login from another visitor: the IP bucket there is full.
        assert (await second.post("/chat", headers=BEN, json={"message": "hi"})).status_code == 200


async def test_one_member_is_limited_across_ips_without_using_up_the_ip(small_limits, fake_llm):
    fake_llm.default = lambda: text_reply("Here's your answer.")
    ips = ["192.0.2.1", "192.0.2.2", "192.0.2.3", "192.0.2.4"]
    statuses = []
    for ip in ips:                     # a stolen token used from many places
        async with client_from(ip) as client:
            statuses.append((await client.post("/chat", headers=RAVI, json={"message": "hi"})).status_code)
    assert statuses == [200, 200, 200, 429]   # the member's burst is 3
    async with client_from(ips[3]) as client:
        # The member's refusal gave the IP its token back: someone else there can still chat.
        assert (await client.post("/chat", headers=ASHA, json={"message": "hi"})).status_code == 200
        assert (await client.post("/chat", headers=ASHA, json={"message": "hi"})).status_code == 200


async def test_confirming_an_order_is_limited_too(small_limits):
    async with client_from("203.0.113.9") as client:
        body = {"conversation_id": "c1", "action_id": "0" * 32, "approve": True}
        statuses = [(await client.post("/chat/confirm", headers=ASHA, json=body)).status_code for _ in range(3)]
    assert statuses == [409, 409, 429]  # nothing waiting (409), then the bucket is empty


async def test_requests_that_cost_nothing_are_not_limited(small_limits):
    async with client_from("203.0.113.9") as client:
        for _ in range(5):
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/me/deductible", headers=ASHA)).status_code == 200
        bad = [await client.post("/chat", headers=ASHA, json={"message": ""}) for _ in range(5)]
        no_login = [await client.post("/chat", json={"message": "hi"}) for _ in range(5)]
    # Validation (422) and login (401) are checked before the endpoint runs: no token taken.
    assert {r.status_code for r in bad} == {422} and {r.status_code for r in no_login} == {401}
    assert "203.0.113.9" not in rate_limit.limits.by_ip._buckets
