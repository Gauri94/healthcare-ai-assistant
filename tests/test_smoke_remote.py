"""M11 step 3: the outside smoke test (scripts/smoke_remote.py) fails when the deployment is wrong.

SDET: a smoke test that passes on a broken deployment is worse than none: it says "safe"
when it isn't. Two of its checks only mean something behind HTTPS and a real proxy, so
these tests put a FAKE AZURE INGRESS in front of the real app, built from what Microsoft's
ingress docs describe: http is redirected to https, the proxy connects to the app over
plain http from its own address, sets X-Forwarded-Proto: https, and APPENDS the visitor's
real IP to X-Forwarded-For. Then each check is shown to fail for the one mistake it's for.
"""

from typing import Any, cast

import httpx
import pytest
from starlette.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from app import config
from app.main import app
from scripts import smoke_remote

INGRESS = "100.100.0.9"      # where Azure's proxy connects from (a made-up address in that range)
VISITOR = "203.0.113.7"      # the visitor's real IP, as the proxy saw it


def azure_like(trusted: str, redirect_http: bool = True) -> httpx.Client:
    """The app behind uvicorn's proxy middleware (FORWARDED_ALLOW_IPS=trusted), behind the ingress."""
    # PYTHON (TYPE HINTS): `Any` on purpose. uvicorn types an ASGI scope as its own TypedDicts,
    # and the plain dicts this fake ingress builds (and Starlette's app) don't match them,
    # though at runtime all are the same dict. Same mismatch as in tests/test_production.py.
    behind: Any = ProxyHeadersMiddleware(cast(Any, app), trusted_hosts=trusted)

    async def ingress(scope, receive, send):
        if scope["type"] != "http":
            return await behind(scope, receive, send)
        if scope["scheme"] == "http" and redirect_http:
            host = dict(scope["headers"])[b"host"].decode()
            await send({"type": "http.response.start", "status": 301,
                        "headers": [(b"location", f"https://{host}{scope['path']}".encode())]})
            await send({"type": "http.response.body", "body": b""})
            return
        sent = [value for name, value in scope["headers"] if name == b"x-forwarded-for"]
        headers = [(n, v) for n, v in scope["headers"] if n not in (b"x-forwarded-for", b"x-forwarded-proto")]
        headers += [(b"x-forwarded-for", b", ".join([*sent, VISITOR.encode()])),
                    (b"x-forwarded-proto", b"https")]
        # TLS ends at the ingress: the app gets plain http, from the ingress's address.
        await behind(dict(scope, headers=headers, client=(INGRESS, 40000), scheme="http"), receive, send)

    # Not used as a context manager: that would run the app's startup (loading the models),
    # which these checks don't need. follow_redirects=False, as the script's own client.
    # PYTHON (DUCK TYPING): Starlette's TestClient is built on httpx2, a separate package, so
    # for Pylance it isn't an httpx.Client. The script only calls .get, .post and .base_url,
    # which both have, so it works the same; cast() tells the type checker so.
    return cast(httpx.Client, TestClient(ingress, base_url="https://demo.test", follow_redirects=False))


def failing(checks: dict) -> set[str]:
    return {name for name, passed in checks.items() if passed is False}


def test_a_correct_deployment_passes_every_check():
    checks = smoke_remote.run(azure_like(trusted="100.100.0.0/16"), chat=False)
    assert failing(checks) == set()
    assert None not in checks.values()   # over https nothing is skipped


def test_an_untrusted_proxy_is_caught():
    # FORWARDED_ALLOW_IPS left unset on Azure: uvicorn ignores the proxy's headers, so every
    # visitor is the ingress's one address. The rate-limit check can't see that from one
    # computer (one shared bucket still says 429); the https redirect can.
    checks = smoke_remote.run(azure_like(trusted="127.0.0.1,::1"), chat=False)
    assert failing(checks) == {"the host's proxy is trusted"}


def test_trusting_everyone_is_caught():
    # The server refuses "*" at startup; if that check were ever removed, this one remains.
    checks = smoke_remote.run(azure_like(trusted="*"), chat=False)
    assert failing(checks) == {"a made-up IP doesn't escape the rate limit"}


def test_plain_http_reaching_the_app_is_caught():
    checks = smoke_remote.run(azure_like(trusted="100.100.0.0/16", redirect_http=False), chat=False)
    assert failing(checks) == {"http is sent to https"}


def test_the_script_expects_the_apps_real_ip_burst():
    # If the burst changes in app/config.py, the script must change too, or its rate-limit
    # check would stop short of the limit and fail, or never reach it.
    assert smoke_remote.IP_BURST == config.Settings.model_fields["rate_limit_ip_burst"].default


@pytest.mark.parametrize(("trusted", "code"), [("100.100.0.0/16", 0), ("127.0.0.1,::1", 1)])
def test_the_exit_code_says_whether_every_check_passed(monkeypatch, trusted, code):
    client = azure_like(trusted)
    monkeypatch.setattr(smoke_remote.httpx, "Client", lambda **kwargs: client)
    assert smoke_remote.main(["https://demo.test"]) == code
