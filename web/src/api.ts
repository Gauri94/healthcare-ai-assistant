// The one module that talks to the FastAPI server. Components call these
// functions and never build URLs or parse JSON themselves.

export type Health = { status: string };

// The parts of app/schemas.py's ChatResponse that the UI uses. The server sends
// more (tool_calls, cost_usd, ...); extra fields are simply ignored.
// tests/test_web_api_types.py checks every name here exists in ChatResponse, so a
// field renamed on the server can't leave the UI reading `undefined`.
// One plan-document section the reply cites (app/schemas.py Citation). The server
// builds this list from its SEARCH results, never from the model's text, and every
// [source_id] left in `reply` is in it: unverified ones were removed (app/citations.py).
export type Citation = {
  source_id: string; // "SILVER-HMO#prescription-drugs", as written in the reply
  document: string; // "SILVER-HMO"
  section: string; // "Prescription drugs"
};

// An action prepared by the assistant and waiting for the member (app/schemas.py
// PendingAction). Nothing has happened yet: only POST /chat/confirm can place it.
export type PendingAction = {
  action_id: string; // one per confirmation; also the server's idempotency key
  summary: string; // written by CODE from the exact order that will run
};

// The body of POST /chat/confirm (app/schemas.py ConfirmRequest).
export type ConfirmBody = {
  conversation_id: string;
  action_id: string;
  approve: boolean;
};

export type ChatReply = {
  reply: string;
  citations: Citation[];
  pending_action: PendingAction | null;
  mode: string; // "llm", "fallback" or "emergency"
  fallback_reason: string | null;
  emergency: string | null; // "medical" (911) or "self_harm" (988)
  possible_emergency: boolean;
  cut_off: boolean;
  conversation_id: string | null;
  request_id: string;
};

// CONCEPT (ERRORS AS DATA): a failed request becomes an ApiError that carries what
// the screen needs: the status, a sentence a member can read, and the request ID,
// so a bug report can be matched to the server's log line.
export class ApiError extends Error {
  readonly status: number;
  readonly requestId: string | null;

  constructor(status: number, message: string, requestId: string | null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.requestId = requestId;
  }
}

export const UNREACHABLE = "The server couldn't be reached. Check that it's running, then try again.";

export async function getHealth(signal?: AbortSignal): Promise<Health> {
  const response = await fetch("/health", { signal });
  // CONCEPT (HTTP): fetch only throws on network failure. A 500 or 404 is still
  // a "successful" fetch, so the status must be checked by hand.
  if (!response.ok) {
    throw new Error(`/health answered ${response.status}`);
  }
  // TYPESCRIPT: types exist only while compiling, and vanish at runtime. So
  // response.json() can't know the shape and is typed `any`. We take it as
  // `unknown`, which forces a check before use, the same job Pydantic does in
  // Python. A plain `as Health` would compile, and break later, somewhere else.
  const body: unknown = await response.json();
  if (!isHealth(body)) {
    throw new Error("/health returned an unexpected body");
  }
  return body;
}

export async function sendChat(
  token: string,
  message: string,
  conversationId: string | null,
  signal?: AbortSignal,
): Promise<ChatReply> {
  // SECURITY: the token goes in the Authorization header, the only place the
  // server reads identity from. The body has no member ID; the server would
  // refuse one (ChatRequest has extra="forbid").
  const response = await fetch("/chat", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    // A first message has no conversation yet. Leaving the key out (rather than
    // sending null) asks the server to start a new one.
    body: JSON.stringify(
      conversationId === null ? { message } : { message, conversation_id: conversationId },
    ),
    signal,
  });

  return readChatReply(response);
}

// SECURITY: the member's yes or no goes to the server as a STRUCTURED boolean from
// a button, never as chat text, so the model never decides whether they agreed.
export async function sendConfirm(token: string, decision: ConfirmBody, signal?: AbortSignal): Promise<ChatReply> {
  const response = await fetch("/chat/confirm", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(decision),
    signal,
  });
  return readChatReply(response);
}

// Both endpoints answer with a ChatResponse, so one function reads and checks it.
async function readChatReply(response: Response): Promise<ChatReply> {
  const requestId = response.headers.get("X-Request-ID");
  const body: unknown = await response.json().catch(() => null);

  if (!response.ok) {
    throw new ApiError(response.status, errorText(response.status, body), requestId);
  }
  if (!isChatReply(body)) {
    throw new ApiError(response.status, "The server sent a reply this page can't read.", requestId);
  }
  return body;
}

// The sentence shown when a request fails. The server's own words are used where
// they're written for members: the 429 reply ends with what to do in an emergency,
// and a tool error says what wasn't found.
function errorText(status: number, body: unknown): string {
  const detail = detailOf(body);
  if (status === 401) {
    return "Your sign-in wasn't accepted. Switch member and sign in again.";
  }
  if (status === 422) {
    // FastAPI's 422 detail is a list of field errors for developers, not members.
    return "That message couldn't be sent. Messages must be 1 to 2,000 characters.";
  }
  if (detail !== null) {
    return detail;
  }
  // CONCEPT (PROXIES): when the app itself is down, the thing in front of it (Vite
  // in development, the host's ingress when deployed) answers 502 or 503, with no
  // JSON of ours. To the member, that's "can't reach the server", not a server bug.
  if (status === 502 || status === 503) {
    return UNREACHABLE;
  }
  // Every 404 from our API carries a "detail" (FastAPI's own, or a tool's "No claim
  // found"), handled above. A 404 WITHOUT one came from the web server in front:
  // in development, a Vite server running without its proxy (it can lose it when
  // vite.config.ts changes under it, for example during a git switch).
  if (status === 404) {
    return "The page couldn't reach the API. If you're developing, restart the dev server (npm run dev in web/).";
  }
  return `Something went wrong on the server (HTTP ${status}). Please try again.`;
}

function detailOf(body: unknown): string | null {
  if (typeof body === "object" && body !== null && "detail" in body && typeof body.detail === "string") {
    return body.detail;
  }
  return null;
}

// TYPESCRIPT: `value is Health` makes this a TYPE GUARD: where it returns true,
// TypeScript treats the value as a Health from then on.
function isHealth(value: unknown): value is Health {
  return (
    typeof value === "object" &&
    value !== null &&
    "status" in value &&
    typeof value.status === "string"
  );
}

function isChatReply(value: unknown): value is ChatReply {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  // TYPESCRIPT: Record<string, unknown> lets us read any key, and every value is
  // still `unknown`, so each one must be checked before it's trusted.
  const v = value as Record<string, unknown>;
  return (
    typeof v.reply === "string" &&
    Array.isArray(v.citations) &&
    v.citations.every(isCitation) &&
    (v.pending_action === null || isPendingAction(v.pending_action)) &&
    typeof v.mode === "string" &&
    isStringOrNull(v.fallback_reason) &&
    isStringOrNull(v.emergency) &&
    typeof v.possible_emergency === "boolean" &&
    typeof v.cut_off === "boolean" &&
    isStringOrNull(v.conversation_id) &&
    typeof v.request_id === "string"
  );
}

function isCitation(value: unknown): value is Citation {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const v = value as Record<string, unknown>;
  return typeof v.source_id === "string" && typeof v.document === "string" && typeof v.section === "string";
}

function isPendingAction(value: unknown): value is PendingAction {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const v = value as Record<string, unknown>;
  return typeof v.action_id === "string" && typeof v.summary === "string";
}

function isStringOrNull(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}
