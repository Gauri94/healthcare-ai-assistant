"""M11 step 3: check the DEPLOYED app from outside, the way a visitor reaches it.

    uv run python -m scripts.smoke_remote https://<your-app>.azurecontainerapps.io
    uv run python -m scripts.smoke_remote https://... --chat     # + one normal chat (may cost)

CONCEPT (SMOKE TEST FROM OUTSIDE): scripts/smoke_test.sh checks the image on a machine
with no network. That can't see what only exists after deploying: HTTPS, the host's
proxy in front of the app, the settings given to the container. This script goes
through all of that.

COST: $0 by default. It never sends a chat that reaches the LLM: the emergency question
is answered by the free rules, and the rate-limit check uses /chat/confirm, which is
limited by the same buckets but calls no model. --chat adds one normal question: with a
key set, about $0.001.

SIDE EFFECT: the rate-limit check uses up this computer's IP allowance (10), so the
next chats from here get 429 for up to 10 minutes (one message back each minute).
"""

import argparse
import sys

import httpx

ASHA = {"Authorization": "Bearer token-asha"}
BEN = {"Authorization": "Bearer token-ben"}
IP_BURST = 10          # app/config.py rate_limit_ip_burst


def run(client: httpx.Client, chat: bool) -> dict[str, bool | None]:
    """Each check -> True (pass), False (fail) or None (not applicable here).

    SDET: the client is passed in, so tests/test_smoke_remote.py can hand in one that
    reaches the app through a fake Azure ingress, and show each check fail when it should.
    It must not follow redirects: two checks look at the redirect itself.
    """
    https = client.base_url.scheme == "https"
    checks: dict[str, bool | None] = {}
    # The first request may wake the app: scaled to zero, it loads its models first.
    health = client.get("/health")
    checks["health answers"] = (health.status_code, health.json()) == (200, {"status": "ok"})
    checks["every response has a request ID"] = bool(health.headers.get("X-Request-ID"))

    # Plain http must not reach the app: either a redirect to https or no answer.
    if https:
        plain = str(client.base_url.copy_with(scheme="http", path="/health"))
        try:
            insecure = client.get(plain)
            checks["http is sent to https"] = (insecure.is_redirect and
                                               insecure.headers["location"].startswith("https://"))
        except httpx.TransportError:
            checks["http is sent to https"] = True
    else:
        checks["http is sent to https"] = None

    # SECURITY: does uvicorn trust the host's proxy (FORWARDED_ALLOW_IPS)? The proxy sends
    # X-Forwarded-Proto: https with each request. Only a TRUSTED proxy's header is used,
    # and FastAPI builds the redirect for "/health/" from it. Trusted: https://...
    # Not trusted: http://..., and then every visitor shares the proxy's one IP bucket.
    if https:
        slash = client.get("/health/")
        checks["the host's proxy is trusted"] = (slash.is_redirect and
                                                 slash.headers["location"].startswith("https://"))
    else:
        checks["the host's proxy is trusted"] = None

    docs = client.get("/docs")
    checks["the demo page (/docs) loads"] = docs.status_code == 200 and "swagger" in docs.text.lower()
    checks["no login, no data"] = client.get("/me/claims/C-1001").status_code == 401
    checks["a member sees their own claim"] = client.get("/me/claims/C-1001", headers=ASHA).status_code == 200
    checks["another member doesn't"] = client.get("/me/claims/C-1001", headers=BEN).status_code == 404

    urgent = client.post("/chat", headers=ASHA, json={"message": "I have crushing chest pain"})
    body = urgent.json() if urgent.status_code == 200 else {}
    checks["an emergency gets 911"] = body.get("mode") == "emergency" and "911" in body.get("reply", "")

    # BEFORE the rate-limit check, which uses up this IP's allowance (found testing this
    # script: run after it, the chat got a 429).
    if chat:
        answer = client.post("/chat", headers=ASHA, json={"message": "Is LASIK covered?"})
        body = answer.json() if answer.status_code == 200 else {}
        print(f"   chat: status {answer.status_code}, mode {body.get('mode')}, cost ${body.get('cost_usd')}")
        checks["a normal chat answers"] = answer.status_code == 200 and bool(body.get("reply"))

    # Rate limit through the real proxy, with a made-up X-Forwarded-For each time. The proxy
    # puts the real IP on the right; if the app read the made-up left part instead, every
    # request would be a new bucket and no 429 would ever come.
    confirm = {"conversation_id": "smoke", "action_id": "0" * 32, "approve": False}
    statuses, refused = [], None
    for n in range(IP_BURST + 1):
        response = client.post("/chat/confirm", json=confirm,
                               headers=ASHA | {"X-Forwarded-For": f"192.0.2.{n + 1}"})
        statuses.append(response.status_code)
        if response.status_code == 429:
            refused = response
            break
    print(f"   rate limit: {statuses.count(409)} accepted, then {'429' if refused else 'no 429'}")
    checks["a made-up IP doesn't escape the rate limit"] = (
        refused is not None and set(statuses[:-1]) <= {409}
        and int(refused.headers.get("Retry-After", "0")) > 0 and "911" in refused.json()["detail"])
    return checks


def main(argv: list[str] | None = None) -> int:
    # PYTHON: a literal, not __doc__: `python -OO` strips docstrings, so __doc__ can be None.
    parser = argparse.ArgumentParser(description="Check the deployed app from outside, the way a visitor reaches it.")
    parser.add_argument("url", help="the app's address, e.g. https://<name>.<region>.azurecontainerapps.io")
    parser.add_argument("--chat", action="store_true", help="also send one normal chat (with a key: ~$0.001)")
    args = parser.parse_args(argv)
    with httpx.Client(base_url=args.url.rstrip("/"), timeout=90, follow_redirects=False) as client:
        checks = run(client, args.chat)
    for name, passed in checks.items():
        print({True: "PASS", False: "FAIL", None: "SKIP"}[passed], name)
    failed = [name for name, passed in checks.items() if passed is False]
    print(f"\n{len(failed)} failed" if failed else "\nall checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
