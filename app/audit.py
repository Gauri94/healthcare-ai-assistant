"""Structured audit logs: one JSON object per line, never the member's words (M9 step 4a).

CONCEPT (STRUCTURED LOGS): before, a log line was free text:
    2026-12-09 10:41:02 WARNING app.main: emergency detected: category=medical rule=... request_id=...
Now it's one JSON object per line, which a log platform can filter and count
without parsing sentences:
    {"time": "2026-12-09T10:41:02.120+00:00", "level": "INFO", "logger": "app.main",
     "event": "chat answered", "request_id": "6f1c...", "member_id": "M123", "mode": "llm",
     "tools": ["get_claim_status"], "redactions": {"NAME": 1, "PHONE": 1}, "duration_ms": 41}
"redactions" counts what the privacy gateway removed from the member's message: how
many of each kind, never what they were.

CONCEPT (REQUEST ID): every request gets an ID (main.py's middleware) kept in a
ContextVar. Every log record created while the request runs is stamped with it, even
deep inside the agent, so one ID finds everything one request did. Stamped when the
record is CREATED (a record factory), not when it's formatted: a handler may format
it later, after the request has ended and the ContextVar is reset. It's also
returned to the client (the X-Request-ID header and ChatResponse.request_id), so
support can go from "my chat went wrong" to the right log lines.
PYTHON: a ContextVar is a variable with one value per running request. Each request's
task sees its own; asyncio.to_thread and new tasks get a copy.

SECURITY (what may be in a log). Logs get copied to more places than the database
(log services, backups, people debugging) and are kept longer, so:
  - FIELDS below is an ALLOW-LIST of field names. The member's message, the reply,
    tool arguments and results have no field to go in. An unknown field is dropped,
    and its NAME goes into "dropped_fields" so the mistake shows.
  - An exception is logged as its type and where it happened, not its message:
    KeyError('Meera Rao') would put a name in the log.
  - member_id IS logged, even though it's redacted from the LLM. Different reader:
    the LLM provider doesn't need it; our own audit trail does (who did what, when;
    HIPAA asks for audit controls). Access to the logs is the control there.

UVICORN'S OWN LOGS (M11 step 2). Until then uvicorn wrote two kinds of plain-text lines:
  - the ACCESS LOG, one line per request:
        INFO:     203.0.113.7:58492 - "GET /me/claims/C-1005 HTTP/1.1" 200 OK
    That's the visitor's IP (personal data) and a claim ID, on every request.
  - "Exception in ASGI application" plus a full traceback, whose last line is the
    exception's MESSAGE, e.g. KeyError: 'Meera Rao'.
configure() now switches the access log off and sends uvicorn's other lines through
the JSON formatter below, so a crash is logged as {"error": "KeyError", "where": ...}.
In place of the access log, main.py's middleware writes one "request" line per request:
    {"event": "request", "method": "GET", "route": "/me/claims/{claim_id}", "status": 200, ...}
The route TEMPLATE, not the path: no claim ID, and a scanner's made-up path is just
"unmatched". No IP. It's done in code, not with uvicorn's --no-access-log flag, so it
holds however the server is started (uvicorn, fastapi dev, a host's own command).

KNOWN LIMITS (found running the real server and image):
  - If the app fails to START, Starlette hands uvicorn the whole traceback as text, so
    that one line has the exception's message. No member data exists before the first
    request, and our own startup errors are fixed text.
  - Native code (onnxruntime's C++ core) writes its own warnings straight to stderr,
    outside Python's logging. So stdout is all JSON, stderr may not be. The Docker smoke
    test checks both for IPs and claim IDs.

How long logs are KEPT is set where they're stored, not here (step 4b).

For interviews: "Logs are structured JSON with a request ID carried in a context
variable, so one ID ties together everything a request did. Field names are
allow-listed, so the user's text has nowhere to go, and exceptions are logged by
type and location, because messages can quote data."
"""

import json
import logging
import sys
import traceback
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

# The only field names a log record may carry. Each holds an ID, a count, a name
# from our code, or a number: nothing a member typed or a model wrote.
FIELDS = frozenset({
    "member_id",                        # who (our ID, for the audit trail)
    "mode", "tools", "llm_calls",       # what ran: "llm"/"fallback"/..., tool NAMES only
    "redactions",                       # {"NAME": 1, "PHONE": 1}: counts, not text
    "possible_emergency", "category", "rule", "source", "score", "threshold",  # safety layer
    "count", "reason", "max_steps",     # warnings
    "max_tokens", "kept_any",           # a cut-off reply: the cap, and true/false
    "approve", "action_id",             # the confirm endpoint
    "limit", "retry_after_s",           # M11: which rate limit refused ("ip"/"member"), never the IP
    "method", "route", "status",        # M11 step 2: the request line; the route TEMPLATE, not the path
    "cost_usd", "duration_ms",
})


_default_record_factory = logging.getLogRecordFactory()


def _record_with_request_id(*args, **kwargs) -> logging.LogRecord:
    """Every LogRecord, from any logger, gets the current request's ID."""
    record = _default_record_factory(*args, **kwargs)
    record.request_id = request_id_var.get()
    return record


def new_request_id() -> str:
    return uuid.uuid4().hex


def current_request_id() -> str | None:
    return request_id_var.get()


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields) -> None:
    """Log one event with structured fields.   log_event(logger, "chat answered", mode="llm")

    `event` is a FIXED string written in our code ("chat answered"), never built from data.
    """
    kept = {name: value for name, value in fields.items() if name in FIELDS}
    dropped = sorted(set(fields) - FIELDS)
    if dropped:
        kept["dropped_fields"] = dropped  # the names only, never the values
    logger.log(level, event, extra={"fields": kept})


class JsonFormatter(logging.Formatter):
    """A LogRecord -> one line of JSON."""

    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        request_id = getattr(record, "request_id", None)
        if request_id:
            line["request_id"] = request_id
        line.update(getattr(record, "fields", {}))
        if record.exc_info and record.exc_info[0] is not None:
            # The TYPE and the place, not the message (see SECURITY above).
            frames = traceback.extract_tb(record.exc_info[2])
            line["error"] = record.exc_info[0].__name__
            if frames:
                line["where"] = f"{frames[-1].filename.rsplit('/', 1)[-1]}:{frames[-1].lineno}"
        return json.dumps(line, ensure_ascii=False, default=str)


def configure() -> None:
    """Send every log record of the app to stdout as JSON lines.

    stdout, not a file: where logs go and how long they're kept is the platform's
    job (a container's log driver, a log service), not the app's.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    # Wraps the ORIGINAL factory, so calling configure() twice doesn't stamp twice.
    logging.setLogRecordFactory(_record_with_request_id)

    # M11 step 2: uvicorn sets up its own loggers (with their own plain-text handlers)
    # BEFORE it imports the app, so this runs after that and can undo it.
    # PRIVACY: the access log writes the visitor's IP and the full path (claim IDs).
    # disabled = True drops its records before any handler sees them.
    logging.getLogger("uvicorn.access").disabled = True
    # The rest ("Started server process", "Exception in ASGI application" + traceback)
    # loses its own handler and goes up to the root handler above: JSON, and an
    # exception by type and place, never its message.
    for name in ("uvicorn", "uvicorn.error"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
