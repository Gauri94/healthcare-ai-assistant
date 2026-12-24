"""M11 step 2: behind a host's proxy, and logs with nothing personal in them (app/main.py, app/audit.py).

SDET: the proxy tests put uvicorn's REAL ProxyHeadersMiddleware in front of the app, the
same code that runs in the container, and send the requests a host's proxy would send:
from the proxy's address (10.0.0.5), with X-Forwarded-For saying who the visitor is. So
each test measures what one FORWARDED_ALLOW_IPS value does, instead of trusting a guide.
"""

import json
import logging
import logging.config
from typing import Any, cast

import httpx
import pytest
from uvicorn.config import LOGGING_CONFIG
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from app import audit
from app import main as app_main
from app.main import app, check_proxy_trust
from tests.conftest import ASHA, logged, text_reply
from tests.test_rate_limit import client_from, small_limits  # noqa: F401  (a fixture)

PROXY = "10.0.0.5"          # the host's proxy: where every connection comes from
UVICORN_DEFAULT = "127.0.0.1,::1"


def proxy_transport(trusted: str, peer: tuple[str, int]) -> httpx.ASGITransport:
    """uvicorn's proxy middleware in front of the app; `peer` is who opened the connection."""
    # PYTHON (TYPE HINTS): uvicorn, Starlette (FastAPI) and httpx each describe "an ASGI
    # app" with their own hints, and Pylance finds them incompatible in both directions
    # (uvicorn's scope is a union of TypedDicts, the others' a plain MutableMapping). When
    # the code runs, all three are the same thing: an async function of (scope, receive,
    # send). cast() only tells the type checker that; it does nothing at runtime.
    behind = cast(Any, ProxyHeadersMiddleware(cast(Any, app), trusted_hosts=trusted))
    return httpx.ASGITransport(app=behind, client=peer)


def through_proxy(trusted: str) -> httpx.AsyncClient:
    """A client whose requests reach the app the way they do on a host."""
    return httpx.AsyncClient(transport=proxy_transport(trusted, (PROXY, 443)), base_url="http://test")


def visitor(ip: str, made_up: str | None = None) -> dict:
    """The headers the proxy sends: it APPENDS the real IP to whatever the visitor sent."""
    forwarded = f"{made_up}, {ip}" if made_up else ip
    return ASHA | {"X-Forwarded-For": forwarded}


def server_log(caplog) -> str:
    """Everything the APP logged. The test's own httpx client logs each URL it calls
    ("HTTP Request: GET http://test/me/claims/C-1001"); that's this test, not the server."""
    return json.dumps([line for line in logged(caplog) if line["logger"] != "httpx"])


async def chat_statuses(client: httpx.AsyncClient, headers: list[dict]) -> list[int]:
    return [(await client.post("/chat", headers=h, json={"message": "hi"})).status_code for h in headers]


# ---- Behind a proxy: which IP the rate limit sees (IP burst 2 in small_limits) ----

async def test_without_trusting_the_proxy_every_visitor_shares_one_bucket(small_limits, fake_llm):
    # The bug this step fixes: uvicorn's default trusts only 127.0.0.1, so it ignores the
    # header, and request.client is the proxy for everyone.
    fake_llm.default = lambda: text_reply("Here's your answer.")
    async with through_proxy(UVICORN_DEFAULT) as client:
        statuses = await chat_statuses(client, [visitor("203.0.113.7")] * 2 + [visitor("198.51.100.4")])
    assert statuses == [200, 200, 429]   # visitor 2 refused for visitor 1's messages


async def test_trusting_the_proxy_range_gives_each_visitor_their_own_bucket(small_limits, fake_llm):
    fake_llm.default = lambda: text_reply("Here's your answer.")
    async with through_proxy("10.0.0.0/8") as client:
        statuses = await chat_statuses(client, [visitor("203.0.113.7")] * 3 + [visitor("198.51.100.4")])
    assert statuses == [200, 200, 429, 200]


async def test_a_made_up_forwarded_ip_does_not_escape_the_limit(small_limits, fake_llm):
    # Uvicorn reads the list from the RIGHT and skips trusted proxies: the first address
    # left is the real visitor, whatever they wrote further left.
    fake_llm.default = lambda: text_reply("Here's your answer.")
    async with through_proxy("10.0.0.0/8") as client:
        statuses = await chat_statuses(client, [visitor("203.0.113.7", made_up=f"192.0.2.{n}")
                                                for n in range(5)])
    assert statuses == [200, 200, 429, 429, 429]


async def test_trusting_every_address_lets_a_made_up_ip_escape_the_ip_limit(small_limits, fake_llm, caplog):
    # Why "*" is refused at startup: with everyone trusted, uvicorn takes the LEFT end,
    # the part the visitor wrote. A new made-up IP per request is a new IP bucket each time.
    fake_llm.default = lambda: text_reply("Here's your answer.")
    async with through_proxy("*") as client:
        with caplog.at_level(logging.WARNING, logger="app.main"):
            statuses = await chat_statuses(client, [visitor("203.0.113.7", made_up=f"192.0.2.{n}")
                                                    for n in range(5)])
    # 3 got through an IP limit of 2. What stopped the rest was the MEMBER limit (3): the
    # second key from step 1 is the backstop. Without it, all 5 would have got through.
    assert statuses == [200, 200, 200, 429, 429]
    assert [line["limit"] for line in logged(caplog, "rate limited")] == ["member", "member"]


async def test_a_direct_connection_cannot_claim_another_ip(small_limits, fake_llm):
    # Someone who reaches the container without the proxy: their address isn't a trusted
    # proxy, so their X-Forwarded-For is ignored.
    fake_llm.default = lambda: text_reply("Here's your answer.")
    transport = proxy_transport("10.0.0.0/8", ("203.0.113.66", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        statuses = await chat_statuses(client, [ASHA | {"X-Forwarded-For": f"192.0.2.{n}"} for n in range(3)])
    assert statuses == [200, 200, 429]


@pytest.mark.parametrize("value", ["*", " * ", "0.0.0.0/0", "10.0.0.0/8, ::/0", "10.0.0.0/8,*"])
def test_the_server_refuses_to_start_when_every_address_is_trusted(value, caplog):
    with caplog.at_level(logging.ERROR, logger="app.main"), pytest.raises(RuntimeError, match="every address"):
        check_proxy_trust(value)
    # The reason is in the log too (an exception is logged by type only, app/audit.py).
    [line] = logged(caplog)
    assert "FORWARDED_ALLOW_IPS" in line["event"]


@pytest.mark.parametrize("value", [None, UVICORN_DEFAULT, "10.0.0.0/8", "10.0.0.0/8,172.16.0.0/12",
                                   "169.254.1.1", "unix-socket-name"])
def test_a_specific_proxy_range_is_accepted(value):
    check_proxy_trust(value)


async def test_the_check_runs_when_the_server_starts(monkeypatch):
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    with pytest.raises(RuntimeError, match="every address"):
        async with app_main.lifespan(app):
            pass


# ---- The request line that replaces uvicorn's access log ----

async def test_each_request_gets_one_line_with_the_route_not_the_path(caplog):
    async with client_from("203.0.113.7") as client:
        with caplog.at_level(logging.INFO, logger="app.main"):
            response = await client.get("/me/claims/C-1001", headers=ASHA)
    assert response.status_code == 200
    [line] = logged(caplog, "request")
    assert (line["method"], line["route"], line["status"]) == ("GET", "/me/claims/{claim_id}", 200)
    assert isinstance(line["duration_ms"], int)
    assert line["request_id"] == response.headers["X-Request-ID"]   # ties it to the chat line
    # PRIVACY: neither the claim ID from the path nor the visitor's IP.
    assert "C-1001" not in server_log(caplog) and "203.0.113.7" not in server_log(caplog)


async def test_refused_requests_get_a_line_with_their_status(small_limits, fake_llm, caplog):
    fake_llm.default = lambda: text_reply("Here's your answer.")
    async with client_from("203.0.113.7") as client:
        with caplog.at_level(logging.INFO, logger="app.main"):
            await client.post("/chat", json={"message": "hi"})                    # no login
            await client.post("/chat", headers=ASHA, json={"message": ""})        # bad body
            for _ in range(3):
                await client.post("/chat", headers=ASHA, json={"message": "hi"})  # 3rd: over the limit
    assert [(line["route"], line["status"]) for line in logged(caplog, "request")] == [
        ("/chat", 401), ("/chat", 422), ("/chat", 200), ("/chat", 200), ("/chat", 429)]


async def test_a_path_no_route_matches_is_not_logged(caplog):
    async with client_from("203.0.113.7") as client:
        with caplog.at_level(logging.INFO, logger="app.main"):
            response = await client.get("/wp-admin/Meera-Rao")
    assert response.status_code == 404
    [line] = logged(caplog, "request")
    assert (line["route"], line["status"]) == ("unmatched", 404)
    assert "Meera" not in server_log(caplog)    # a stranger's path is text they chose


async def test_health_checks_are_not_logged(caplog):
    async with client_from("203.0.113.7") as client:
        with caplog.at_level(logging.INFO, logger="app.main"):
            for _ in range(3):
                assert (await client.get("/health")).status_code == 200
    assert logged(caplog, "request") == []


async def test_a_crash_is_logged_as_status_500_without_the_message(monkeypatch, caplog):
    def broken(member_id):
        raise KeyError("Meera Rao")
    monkeypatch.setattr(app_main, "get_deductible", broken)
    # raise_app_exceptions=False: answer 500 the way the server does, instead of raising here.
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False, client=("203.0.113.7", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        with caplog.at_level(logging.INFO, logger="app.main"):
            response = await client.get("/me/deductible", headers=ASHA)
    assert response.status_code == 500
    [line] = logged(caplog, "request")
    assert (line["route"], line["status"]) == ("/me/deductible", 500)
    assert "Meera" not in server_log(caplog)


# ---- Uvicorn's own loggers ----

@pytest.fixture
def uvicorn_logging(capsys):
    """Set logging up the way uvicorn does before it imports the app, and undo it after.

    SDET: it asks for capsys FIRST, so uvicorn's handlers are created writing into the
    captured stdout and stderr. Created earlier, they'd write somewhere this test can't
    see, and a test checking "nothing leaked" would pass whatever happened (a mutation
    test caught exactly that)."""
    names = ["", "uvicorn", "uvicorn.error", "uvicorn.access"]
    saved = {n: (logging.getLogger(n).handlers[:], logging.getLogger(n).propagate,
                 logging.getLogger(n).disabled, logging.getLogger(n).level) for n in names}
    logging.config.dictConfig(LOGGING_CONFIG)
    yield
    for n, (handlers, propagate, disabled, level) in saved.items():
        lg = logging.getLogger(n)
        lg.handlers[:], lg.propagate, lg.disabled = handlers, propagate, disabled
        lg.setLevel(level)


def test_uvicorns_access_log_is_off_and_its_errors_are_json(uvicorn_logging, capsys):
    audit.configure()                    # what importing app.main does, after uvicorn's setup
    # The line uvicorn would write for one request: the IP and the path with a claim ID.
    logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "203.0.113.7:58492",
                                             "GET", "/me/claims/C-1005", "1.1", 200)
    try:
        raise KeyError("Meera Rao")
    except KeyError:
        logging.getLogger("uvicorn.error").exception("Exception in ASGI application\n")
    captured = capsys.readouterr()
    # Both streams: uvicorn's own handlers write the access log to stdout, the rest to stderr.
    written = captured.out + captured.err
    assert "203.0.113.7" not in written and "C-1005" not in written and "Meera" not in written
    assert captured.err == ""
    [line] = [json.loads(text) for text in captured.out.splitlines()]   # one JSON line: the error
    assert (line["logger"], line["error"]) == ("uvicorn.error", "KeyError")
    assert line["where"].startswith("test_production.py:")
