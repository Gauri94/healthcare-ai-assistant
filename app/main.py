"""The web API. Start it with:   uv run fastapi dev app/main.py
Then open http://127.0.0.1:8000/docs for interactive docs (Swagger UI).

CONCEPT (FastAPI): FastAPI is an ASYNC web framework. It runs on uvicorn, an
ASGI server that owns the EVENT LOOP (that's why we never call asyncio.run here).
Each incoming request becomes a task on that loop, so while one member's request
awaits a slow tool, the server keeps handling other members' requests.
This is why all the M1 rules matter: one blocking call here stalls EVERYONE.
"""

import asyncio
import contextlib
import ipaddress
import logging
import os
import pathlib
import re
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from app import audit, graph_agent, llm_agent, policy_search, privacy, rate_limit, redaction
from app.audit import log_event
from app.auth import CurrentMember
from app.config import get_settings
from app.safety import SAFETY_NOTE, check_emergency, classify_emergency, load_classifier
from app.schemas import ChatRequest, ChatResponse, ClaimOut, ConfirmRequest, CoverageOut, DeductibleOut
from app.tools import ToolError, check_coverage, get_claim_status, get_deductible, run_tool

# M9 step 4a: every log line is one JSON object on stdout, with the request ID
# (app/audit.py). Before: logging.basicConfig with a free-text format.
audit.configure()
logger = logging.getLogger(__name__)


# CONCEPT (FastAPI): a LIFESPAN function runs setup code before the server starts
# taking requests (before `yield`) and cleanup code when it shuts down (after
# `yield`). Typical uses: open/close DB pools and HTTP clients, load ML models
# into memory once.
# PYTHON: @asynccontextmanager turns an async generator (a function with `yield`)
# into an `async with`-style context manager, which is what FastAPI expects.
@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncGenerator[None]:
    # M11 step 2: refuse a proxy setting that would let anyone pick their own IP.
    check_proxy_trust(os.environ.get("FORWARDED_ALLOW_IPS"))
    # M6: load the emergency classifier ONCE, before the first request.
    #   - FAIL FAST: if the model file is missing, the server refuses to start with
    #     a clear message. Much better than discovering it on a member's chat, or
    #     silently running without part of the safety layer.
    #   - the first member doesn't wait for the file to load.
    load_classifier()
    # M8 step 5c: load the embedding model and build the document search indexes
    # now, for the same two reasons (see policy_search.warm_up).
    policy_search.warm_up()
    # M9 step 2: load the name detector (spaCy) now, for the same two reasons.
    redaction.warm_up()
    # M9 step 4b: the background job that deletes idle conversations (graph_agent, section 6).
    # PYTHON: KEEP a reference to the task. The event loop holds only a weak reference
    # to it, so a task nobody references can be garbage-collected in the middle of its
    # work (a warning in the asyncio docs). app.state keeps it, and tests can check it.
    sweeper = asyncio.create_task(graph_agent.delete_idle_conversations_forever(), name="retention-sweeper")
    fastapi_app.state.retention_sweeper = sweeper
    yield                              # the server runs while we're paused here
    # Shutdown: stop the job (cancel raises CancelledError inside it, at its sleep),
    # wait until it has stopped, then close LLM connections cleanly.
    sweeper.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await sweeper
    await llm_agent.close_client()


app = FastAPI(
    lifespan=lifespan,
    title="Healthcare AI Assistant",
    version="0.3.0",
    description="Member-facing health plan assistant (synthetic data only). "
                "Click **Authorize** and paste a token to log in: `token-asha` (subscriber), "
                "`token-ravi` or `token-arjun` (Asha's dependents) or `token-ben`.",
)


# ---- M11 step 2: BEHIND A PROXY ----
# CONCEPT (REVERSE PROXY): a host never lets visitors reach the container directly. Its
# proxy takes the HTTPS connection and opens a new one to us, so the address we see
# (request.client) is the PROXY's, the same for every visitor. Measured in
# tests/test_production.py: with that, visitor 2 got a 429 because visitor 1 had used
# the one shared bucket. The proxy puts the real address in a header instead:
#     X-Forwarded-For: <what the visitor sent, if anything>, <the visitor's real IP>
# Each proxy APPENDS, so only the right end is written by someone we trust.
#
# Uvicorn reads that header, but only from connections whose address is in
# FORWARDED_ALLOW_IPS (default 127.0.0.1,::1). It walks the list from the RIGHT and
# takes the first address that isn't a trusted proxy: the visitor, however much they
# made up to the left. The value is the host's proxy range, set when deploying (step 3).
#
# SECURITY: FORWARDED_ALLOW_IPS="*" is the setting many guides show, and it's the trap.
# When every address is trusted, uvicorn takes the LEFT end: the part the visitor wrote.
# Then "X-Forwarded-For: <a new made-up IP>" on every request is a fresh rate-limit
# bucket every time (measured: 5 of 5 got through a limit of 2). So the server refuses
# to start with it. "0.0.0.0/0" or "::/0" trusts every address too, and is refused the
# same way. (A --forwarded-allow-ips flag on the command line isn't seen here: the env
# variable is the supported way to set it for this app, as the Dockerfile says.)
def check_proxy_trust(value: str | None) -> None:
    """Raise if FORWARDED_ALLOW_IPS trusts every address, so the server doesn't start."""
    if value is None:
        return                                # uvicorn's default: only this machine
    for entry in (part.strip() for part in value.split(",")):
        if entry == "*" or _is_every_address(entry):
            # Our log formatter keeps an exception's type, not its message (app/audit.py),
            # so the reason goes in a fixed log line of its own first.
            log_event(logger, "refusing to start: FORWARDED_ALLOW_IPS trusts every address, "
                              "set it to the host's proxy range", logging.ERROR)
            raise RuntimeError("FORWARDED_ALLOW_IPS trusts every address, so any visitor could "
                               "write their own IP in X-Forwarded-For and escape the rate limits.")


def _is_every_address(entry: str) -> bool:
    try:
        return ipaddress.ip_network(entry, strict=False).prefixlen == 0
    except ValueError:
        return False                          # a name, not an address: uvicorn compares it as text


def _route_template(request: Request) -> str:
    # The matched route's TEMPLATE ("/me/claims/{claim_id}"), set on the request by the
    # router. None for a path no route matched (a scanner trying /wp-admin): that path
    # is text a stranger chose, so it isn't logged either.
    route = request.scope.get("route")
    return getattr(route, "path", None) or "unmatched"


# CONCEPT (FastAPI): a MIDDLEWARE wraps every request: code before call_next runs
# before the endpoint, code after it runs on the way out. Here (M9 step 4a): give
# the request an ID, so every log line it causes carries the same ID (app/audit.py),
# and return the ID in the X-Request-ID header.
# M11 step 2: it also writes the one "request" line that replaces uvicorn's access log
# (app/audit.py explains why): method, route template, status, time. Never the IP.
@app.middleware("http")
async def request_id_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    request_id = audit.new_request_id()
    token = audit.request_id_var.set(request_id)
    started = time.perf_counter()
    # If the endpoint crashes, call_next raises and Starlette answers 500 after us.
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        # /health is skipped: the container's health check calls it every 30 s, which
        # would be 2,880 identical lines a day.
        if request.url.path != "/health":
            # Logged BEFORE the reset, so the line carries this request's ID.
            log_event(logger, "request", method=request.method, route=_route_template(request),
                      status=status, duration_ms=round(1000 * (time.perf_counter() - started)))
        audit.request_id_var.reset(token)  # the next request mustn't see this ID
    response.headers["X-Request-ID"] = request_id
    return response


def _request_id() -> str:
    # Set by the middleware for every HTTP request; a new one if called without it.
    return audit.current_request_id() or audit.new_request_id()


# CONCEPT (FastAPI): an EXCEPTION HANDLER turns a Python exception into an HTTP
# response in ONE place, instead of try/except in every endpoint. Any endpoint
# whose tool raises ToolError automatically returns e.g.
#   404 {"detail": "No claim C-2001 found on your account."}
# or 504 for a timeout (status_code comes from the ToolError itself).
@app.exception_handler(ToolError)
async def tool_error_handler(request: Request, exc: ToolError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


# ---- M13 step 6: the web UI, served by this same server ----
# CONCEPT (ONE ORIGIN): `npm run build` in web/ writes the page to web/dist/: one
# index.html and hashed files in assets/. Serving them from here puts the page and
# the API on the SAME origin (scheme + host + port), so the browser needs no CORS rule.
# SECURITY: that's why app/main.py has no CORSMiddleware: opening CORS would let other
# websites' pages call this API from a visitor's browser.
# PYTHON: pathlib.Path, not `Path`: that name is FastAPI's path-parameter helper here.
WEB_DIST = pathlib.Path(__file__).resolve().parents[1] / "web" / "dist"

# SECURITY (CONTENT-SECURITY-POLICY): the browser runs only scripts and styles from this
# origin, and connects only back to it. The page draws model-written text, as text
# (web/src/Chat.tsx), and this is the second wall: if a bug ever put that text into the
# page as HTML, an injected <script> or onerror=... would still be refused, and nothing
# could be sent to another site. It works because Vite's build has no inline code
# (checked: index.html only links /assets files). The Playwright tests run the page
# under this policy and fail on any violation.
#   frame-ancestors 'none': no other site may show this page in a frame (clickjacking).
#   base-uri 'none', object-src 'none': two classic ways around a policy, closed.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'none'"
)
PAGE_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    # CONCEPT (CACHE BUSTING): index.html keeps its name, so the browser must ask again
    # each time ("no-cache" = check first). The asset names change with their content
    # (index-BpzP19LQ.js), so those can be kept for a year: a new build has new names.
    "Cache-Control": "no-cache",
    "X-Content-Type-Options": "nosniff",  # a file is only what its Content-Type says
    "Referrer-Policy": "no-referrer",
}
ASSET_HEADERS = {"Cache-Control": "public, max-age=31536000, immutable", "X-Content-Type-Options": "nosniff"}
# SECURITY (PATH TRAVERSAL): an asset name is ASCII letters, digits, "_", "-" and ".",
# never a slash or a backslash, and can't start with a dot. So "../../app/config.py"
# can't name a file outside assets/: it's refused before the disk is touched. Vite's
# names are flat, like index-BpzP19LQ.js.
ASSET_NAME = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*$")


# Without a build (developing the API alone, or the tests), the bare URL still goes to
# the API docs, as it did before the UI existed.
# include_in_schema=False keeps these helper routes out of the /docs page itself.
# CONCEPT (HTTP): a 307 redirect tells the browser "go to this other URL instead".
# WEB_DIST is read at REQUEST time, not at import, so a test can point it at a folder of
# its own (tests/test_web_serving.py).
# HEAD too: uptime monitors and some proxies check a page with HEAD (the headers, no
# body). @app.get alone answers it 405 (measured with curl -I on the image).
@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False, response_model=None)
async def root() -> FileResponse | RedirectResponse:
    index = WEB_DIST / "index.html"
    if index.is_file():
        return FileResponse(index, headers=PAGE_HEADERS)
    return RedirectResponse(url="/docs")


@app.api_route("/assets/{name}", methods=["GET", "HEAD"], include_in_schema=False)
async def web_asset(name: str) -> FileResponse:
    asset = WEB_DIST / "assets" / name
    if not ASSET_NAME.fullmatch(name) or not asset.is_file():
        raise HTTPException(status_code=404, detail="Not Found")
    # FileResponse sets Content-Type from the extension: .js -> text/javascript.
    return FileResponse(asset, headers=ASSET_HEADERS)


# PYTHON: @app.get("/health") is a DECORATOR. It registers the function below as
# the handler for GET requests to /health. The function's return value (a dict)
# is converted to JSON automatically.
#
# CONCEPT (deployment): load balancers and Kubernetes ping /health to decide
# whether this server is alive. Deliberately no auth and no slow work here.
@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


# ---- Direct endpoints: the same tools, without chat ----
# Handy for testing tools in isolation, and they show FastAPI basics:
# path parameters, validation and response models.
#
# SECURITY: the URLs say "/me/...", never "/members/{member_id}/...". With an ID in
# the URL, changing M123 to M456 might show someone else's data. That bug is
# called IDOR (Insecure Direct Object Reference) and it's one of the most common
# API vulnerabilities. Here the member is always taken from the token.

# CONCEPT: response_model=DeductibleOut makes FastAPI validate AND filter the
# output to exactly that model's fields, and documents it in /docs.
@app.get("/me/deductible", response_model=DeductibleOut)
async def my_deductible(member_id: CurrentMember):
    # `member_id: CurrentMember` runs the auth dependency first (app/auth.py).
    # No valid token -> 401 and this function never runs.
    return await run_tool(get_deductible(member_id))


@app.get("/me/claims/{claim_id}", response_model=ClaimOut)
async def my_claim(
    # CONCEPT: {claim_id} in the URL becomes this PATH PARAMETER. Path(pattern=...)
    # validates it with a regex: "/me/claims/abc" gets a 422 before any tool runs.
    claim_id: Annotated[str, Path(pattern=r"^C-\d{4}$", examples=["C-1001"])],
    member_id: CurrentMember,
):
    return await run_tool(get_claim_status(member_id, claim_id))


@app.get("/coverage/{cpt_code}", response_model=CoverageOut)
async def coverage(
    cpt_code: Annotated[str, Path(pattern=r"^\d{5}$", examples=["73721"])],
    member_id: CurrentMember,
):
    return await run_tool(check_coverage(member_id, cpt_code))


# ---- The chat endpoint: the assistant itself ----
# CONCEPT: `body: ChatRequest` tells FastAPI to read the JSON request body and
# validate it with Pydantic. Bad input (empty message, too long, unknown fields
# like member_id) -> automatic 422 with details, and this function never runs.
def _client_ip(request: Request) -> str:
    # SECURITY: request.client is the TCP connection's other end. Behind a trusted proxy,
    # uvicorn has already replaced it with the visitor's address from X-Forwarded-For
    # (see "BEHIND A PROXY" above). Never read X-Forwarded-For here ourselves: anyone can
    # send that header, and a new made-up IP each time escapes the limit.
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(request: Request, member_id: str) -> None:
    """429 Too Many Requests when either bucket is empty (app/rate_limit.py)."""
    try:
        rate_limit.limits.check(_client_ip(request), member_id)
    except rate_limit.RateLimited as limited:
        # PRIVACY: WHICH limit, never the IP. An IP address is personal data (GDPR counts
        # it), and the audit log is the long-lived one (M9 step 4a).
        log_event(logger, "rate limited", logging.WARNING, member_id=member_id,
                  limit=limited.limit, retry_after_s=limited.retry_after_s)
        # CONCEPT (HTTP 429): "Too Many Requests". Retry-After says how many seconds to
        # wait, so a well-behaved client waits instead of retrying at once.
        raise HTTPException(
            status_code=429,
            detail="Too many messages. Please wait a moment and try again. "
                   "If this is an emergency, call 911 or go to the nearest ER now.",
            headers={"Retry-After": str(limited.retry_after_s)},
        ) from None


@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, member_id: CurrentMember, request: Request) -> ChatResponse:
    request_id = _request_id()
    started = time.perf_counter()

    # ---- M6: safety check FIRST, before any LLM or tool ----
    # CONCEPT (guardrail placement): this sits OUTSIDE both agent engines, so it
    # protects them equally and can't be skipped by a model, a prompt injection,
    # an outage or the budget cap. Cost $0, latency ~microseconds.
    emergency = check_emergency(body.message)
    if emergency is not None:
        # SECURITY/PRIVACY: log WHICH rule fired, NOT the message text. Health
        # messages are sensitive (PHI); logs get copied to many systems. The
        # request_id (added to every line) lets support find the case if needed.
        log_event(logger, "emergency detected", logging.WARNING, member_id=member_id,
                  category=emergency.category, rule=emergency.rule, source=emergency.source)
        return ChatResponse(
            reply=emergency.reply,
            tool_calls=[],
            mode="emergency",
            emergency=emergency.category,
            cost_usd=0.0,
            # NOTE: this turn isn't saved into LangGraph memory. That's fine: the
            # member can continue the same conversation afterwards.
            conversation_id=body.conversation_id,
            request_id=request_id,
        )

    # ---- M11 step 1: the RATE LIMIT, AFTER the emergency rules ----
    # SAFETY: the rules cost nothing (no LLM), so a member who is over the limit and
    # types "chest pain" still gets the 911 reply, never a 429. What's limited is the
    # part that costs money: the classifier's CPU and, above all, the LLM.
    _enforce_rate_limit(request, member_id)

    # ---- M6 step 3c: the CLASSIFIER, level 2 of the safety layer ----
    # Rules didn't fire. The classifier may still think it's a possible emergency
    # (a paraphrase like "my dad's lips are turning blue"). It's less precise than
    # the rules, so instead of blocking we answer normally and put the safety note
    # ON TOP. A false alarm costs one sentence; a miss could cost a life.
    #
    # ASYNC NOTE (the M1 rule "never block the event loop"): this is CPU work, 2 to 20 ms
    # (130 ms at worst) since it uses embeddings (M10 step 4b-4; it was 0.2 ms). Called directly, every other
    # member's request would wait for it, so it runs in a thread.
    classification = await asyncio.to_thread(classify_emergency, body.message)
    if classification.flagged:
        # PRIVACY: the score, never the message text (PHI).
        log_event(logger, "possible emergency (classifier)",
                  score=round(classification.score, 3), threshold=classification.threshold)

    # Pick the engine from settings. Both fall back to the rule-based planner by
    # themselves when needed (no key, budget reached, provider error).
    if get_settings().agent_engine == "langgraph":
        result = await graph_agent.answer(member_id, body.message, body.conversation_id)
    else:
        result = await llm_agent.answer(member_id, body.message)

    # The note is added by CODE after the agent answers, so it's there word for word
    # whatever the LLM says, even in fallback mode. (LangGraph memory keeps the
    # agent's reply without the note, which is fine: the note is for the member.)
    reply = f"{SAFETY_NOTE}\n\n{result.reply}" if classification.flagged else result.reply

    # M8 step 5d: citations the check removed (app/citations.py). Worth watching: a
    # rise after a model or prompt change means the model cites worse. Alerting would
    # watch this log line.
    # PRIVACY: the COUNT only. An invented ID is text the model wrote from the
    # conversation, and even a real one names the topic ("...#fertility-...").
    if result.unverified_citations:
        log_event(logger, "unverified citations removed", logging.WARNING,
                  count=len(result.unverified_citations))

    # M9 step 4a: ONE audit record per chat turn: who, what ran, what the privacy
    # gateway removed (counts by kind), how long it took. Never the message or reply.
    # Redaction is spaCy CPU work again (1 to 2 ms), so off the event loop.
    redactions = await asyncio.to_thread(privacy.redaction_counts, member_id, body.message)
    log_event(logger, "chat answered", member_id=member_id, mode=result.mode,
              tools=[call.name for call in result.tool_calls], llm_calls=result.llm_calls,
              redactions=redactions, possible_emergency=classification.flagged,
              cost_usd=round(result.cost_usd, 6),
              duration_ms=round(1000 * (time.perf_counter() - started)))

    # NOTE: returning tool_calls (including raw results) is great for debugging and
    # evals. In production you might hide results from the client and keep them
    # only in server-side traces.
    return ChatResponse(
        reply=reply,
        tool_calls=result.tool_calls,
        citations=result.citations,
        mode=result.mode,
        possible_emergency=classification.flagged,
        cut_off=result.cut_off,
        fallback_reason=result.fallback_reason,
        cost_usd=round(result.cost_usd, 6),
        conversation_id=result.conversation_id,
        request_id=request_id,
        pending_action=result.pending_action,  # M12 step 6: set = waiting for Confirm / Cancel
    )


# ---- M12 step 6: the member's answer to a pending action ----
# CONCEPT: a SEPARATE endpoint, not a chat message. "yes" typed in the chat would be
# text for the LLM to interpret (and a prompt injection could produce it); a button
# press arriving here is a structured, authenticated decision. No LLM call: the
# graph resumes, code places the order (or not) and writes the reply.
# Errors: 422 bad body, 401 no token, 409 nothing waiting with that action_id.
@app.post("/chat/confirm", response_model=ChatResponse)
async def confirm_action(body: ConfirmRequest, member_id: CurrentMember, request: Request) -> ChatResponse:
    request_id = _request_id()
    # No LLM here, but it PLACES ORDERS: the same buckets, so a script can't hammer it.
    _enforce_rate_limit(request, member_id)
    result = await graph_agent.confirm(member_id, body.conversation_id, body.action_id, body.approve)
    # Audit log: WHO decided WHAT, by IDs only (no names, no card details).
    log_event(logger, "action answered", member_id=member_id, approve=body.approve,
              action_id=body.action_id)
    return ChatResponse(reply=result.reply, tool_calls=[], mode=result.mode, cost_usd=0.0,
                        conversation_id=body.conversation_id, request_id=request_id)
