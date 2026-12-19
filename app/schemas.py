"""Request and response shapes for the API, defined with Pydantic.

CONCEPT (Pydantic): a BaseModel subclass describes the shape of some data with
type hints. Pydantic then:
  - VALIDATES incoming data (wrong type or too long -> automatic 422 error with
    a clear message, before your code ever runs),
  - CONVERTS types where it safely can (e.g. "240" -> 240.0 for a float field),
  - SERIALIZES outgoing data to JSON,
  - and generates a JSON SCHEMA, which FastAPI turns into the /docs page.

CONCEPT (agents): the same idea powers LLM tool calling and structured output:
you describe a schema, and the model's output is validated against it (M3).

SECURITY: notice that NO request model has a member_id field. Identity comes
only from the login token (app/auth.py).
"""

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    # CONCEPT: extra="forbid" rejects unknown fields with a 422. If a client tries
    # to sneak in {"message": "...", "member_id": "M456"}, the request is refused
    # instead of the field being silently ignored. Loud failure = easier to spot abuse.
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"message": "Is a knee MRI (73721) covered, and how much deductible do I have left?"}]
        },
    )

    # PYTHON/PYDANTIC: Field(...) adds validation rules and docs to one field.
    # max_length caps input size: protects cost (LLM tokens) and blocks giant
    # prompt-injection payloads.
    message: str = Field(min_length=1, max_length=2000, description="What the member typed.")

    # Send back the conversation_id from the previous response to continue a
    # conversation (the assistant remembers earlier turns). Leave it out to start
    # a new one. The pattern limits it to safe characters and a sane length.
    conversation_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class ToolCall(BaseModel):
    """A record of one tool the assistant ran while answering. Useful for debugging,
    tests and evals ("did it call the right tool?")."""

    name: str
    args: dict[str, str]
    ok: bool
    # PYTHON: `dict | None = None` means "a dict, or None, defaulting to None",
    # i.e. an OPTIONAL field. A successful call fills result; a failed one fills error.
    result: dict | None = None
    error: str | None = None


class Citation(BaseModel):
    """One plan-document section the reply cites, checked in code against what the
    search returned (M8 step 5d, app/citations.py). A UI can list these under the
    answer: "Sources: Prescription drugs (SILVER-HMO)"."""

    source_id: str  # "SILVER-HMO#prescription-drugs": matches a [marker] in the reply
    document: str   # "SILVER-HMO"
    section: str    # "Prescription drugs": the section title, readable by a member


class PendingAction(BaseModel):
    """An action waiting for the member's confirmation (M12 step 6).

    A client shows `summary` with Confirm / Cancel buttons and sends the answer to
    POST /chat/confirm with this action_id and the conversation_id.
    """
    action_id: str  # server-issued, one per confirmation; also the idempotency key
    summary: str    # written by CODE from the exact proposal that will run


class ChatResponse(BaseModel):
    reply: str
    tool_calls: list[ToolCall]
    # M8 step 5d: the sections the reply cites, each VERIFIED (it was in a search
    # result sent to the model). Unverified [markers] are removed from `reply`, so
    # every [source_id] left in the reply is in this list. Empty for answers that
    # don't use the plan documents (and in fallback and emergency modes).
    # PYDANTIC: `= []` is safe here: Pydantic copies a mutable default for each new
    # object. A dataclass would share one list between all objects, which is why
    # AgentResult needs field(default_factory=list) instead.
    citations: list[Citation] = []
    # "llm" = answered by the LLM agent; "fallback" = rule-based planner (no key,
    # budget reached, or provider error). fallback_reason says which.
    # "emergency" = a safety RULE fired and returned a fixed reply (M6).
    mode: str
    fallback_reason: str | None = None
    # Set only when mode == "emergency": "medical" (911) or "self_harm" (988).
    # A client app could use it to show a big "Call 911" button.
    emergency: str | None = None
    # M6 step 3c: True when the CLASSIFIER (not the rules) thought this might be an
    # emergency. The member still gets a normal answer, with the safety note on top.
    # Useful for clients (highlight the note) and evals (how often does it fire?).
    possible_emergency: bool = False
    # M10 step 4b-1b: True when the model hit llm_max_tokens before finishing. The reply
    # then holds only complete sentences and says it was cut short.
    cut_off: bool = False
    # CONCEPT (cost observability): what this answer cost. Logged per request, it
    # tells you cost per conversation, which drives model choice and pricing.
    cost_usd: float
    # Pass this back in the next request to continue the same conversation.
    # None with AGENT_ENGINE=loop, which doesn't remember earlier turns.
    conversation_id: str | None = None
    # CONCEPT (observability): a unique ID per request. It goes in logs and traces
    # too, so when a member reports a bad answer, support can find the exact request.
    request_id: str
    # M12 step 6: set when the assistant prepared an action that needs the member's
    # confirmation (a replacement ID card). Nothing has happened yet.
    pending_action: PendingAction | None = None


class ConfirmRequest(BaseModel):
    """The member's answer to a pending action (M12 step 6). POST /chat/confirm.

    SECURITY: a STRUCTURED yes/no from the member's app, sent with their own login.
    Not chat text: the LLM never decides whether the member said yes.
    """
    model_config = ConfigDict(extra="forbid")

    conversation_id: str = Field(max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    action_id: str = Field(pattern=r"^[0-9a-f]{32}$")  # exactly what new_action_id() makes
    # strict: only JSON true or false. Pydantic's default (lax) mode would turn "yes",
    # "on", "1" or 1 into True. A decision to place an order must be explicit.
    approve: bool = Field(strict=True)


# ---- Response models for the direct (non-chat) endpoints ----
# CONCEPT: response_model in FastAPI FILTERS the output to exactly these fields.
# Even if a tool accidentally returned extra internal data, it wouldn't leak to
# the client. Another layer of data minimization.

class LimitProgress(BaseModel):
    limit: float
    met: float
    remaining: float


class LimitStatus(BaseModel):
    """One limit (deductible or OOP max) for the person and, on family coverage, the family."""
    individual: LimitProgress
    family: LimitProgress | None   # None = individual coverage (Ben)
    remaining: float               # what's really left: the smaller of the two


class DeductibleOut(BaseModel):
    # M12 step 5: nested models, so /docs shows the whole shape and FastAPI filters
    # every level (an extra key inside "deductible" would be dropped too).
    plan_id: str
    plan_year: int
    deductible: LimitStatus
    out_of_pocket: LimitStatus


class ClaimOut(BaseModel):
    claim_id: str
    service: str
    status: str
    billed: float
    member_owes: float | None  # None while the claim is still pending
    # M12 step 3: set only for a FAMILY member's claim (whose claim it is). Without
    # this field, response_model would silently drop it from the endpoint's output.
    patient: str | None = None


class CoverageOut(BaseModel):
    cpt_code: str
    covered: bool
    prior_auth: bool | None = None
    coinsurance: float | None = None
    copay: float | None = None
    note: str | None = None
