import { Fragment, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { ApiError, sendChat, sendConfirm, UNREACHABLE, type ChatReply, type Citation } from "./api";
import { splitCitations } from "./citations";
import type { DemoMember } from "./members";

// ChatRequest.message has max_length=2000 in app/schemas.py. The box stops at the
// same length, so the member can't type a message the server would refuse with a
// 422. tests/test_web_api_types.py keeps the two numbers equal.
export const MAX_LENGTH = 2000;

// TYPESCRIPT (DISCRIMINATED UNION): one type with three shapes, told apart by
// `role`. Inside `if (turn.role === "assistant")`, TypeScript knows `turn.reply`
// exists; on a member turn, reading `.reply` is a compile error.
type Turn =
  | { id: number; role: "member"; text: string }
  | { id: number; role: "assistant"; reply: ChatReply }
  | { id: number; role: "error"; text: string; requestId: string | null };

// What has happened to an order the assistant prepared (a reply's pending_action).
// CONCEPT (HUMAN IN THE LOOP): the model only PREPARES the order; the server runs it
// only after POST /chat/confirm says approve: true, which only these buttons send.
type ActionStatus =
  | "waiting" // the buttons are shown
  | "sending" // a click is on its way: both buttons disabled
  | "ordered" // the member confirmed and the server placed it
  | "cancelled" // the member said no
  | "not_confirmed" // the member sent a new message instead, which cancels it (server side too)
  | "expired"; // the server says it isn't waiting any more (409)

// TYPESCRIPT: Exclude<> removes members from a union. The two states that show
// buttons have no sentence, and Record<> then REQUIRES a sentence for every other
// state: add a new status and forget its text, and the build fails.
const STATUS_TEXT: Record<Exclude<ActionStatus, "waiting" | "sending">, string> = {
  ordered: "Confirmed.",
  cancelled: "Cancelled. Nothing was ordered.",
  not_confirmed: "Not confirmed, so nothing was ordered. Ask again if you still need it.",
  expired: "This request is no longer waiting, so this click ordered nothing.",
};

// One example per kind of answer, so a visitor sees each feature: records (the
// deductible tool), plan documents WITH CITATIONS (only search_plan_documents
// answers cite; in the 2026-12-20 golden run the referral question got 2 sources,
// the deductible and MRI questions 0), and a write action that needs confirming.
const EXAMPLES = [
  "How much of my deductible is left?",
  "Do I need a referral to see a specialist?",
  "Are my prescriptions covered?",
  // Was "I lost my ID card. Can I get a new one?": the emergency classifier scored the
  // sentence "I lost my ID card." 0.344 against its 0.237 threshold, so this chip showed
  // the 911 safety note. Retraining to fix it missed a real self-harm message, so the
  // wording changed instead (0.048). tests/test_web_examples.py keeps every chip clear.
  "I need a new ID card. Can you send one?",
];

export function Chat({ member }: { member: DemoMember }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  // Keyed by action_id. A pending_action with no entry yet is "waiting".
  const [actionStatus, setActionStatus] = useState<Record<string, ActionStatus>>({});

  // CONCEPT (REFS): useRef keeps a value between renders WITHOUT drawing again
  // when it changes. The conversation ID is never shown, and send() must read the
  // LATEST value even while an older render's function is still running, so it's
  // a ref, not state.
  const conversationId = useRef<string | null>(null);
  // The request in flight, if any. Also the guard against a double send: two fast
  // Enter presses can happen before React draws the disabled button.
  const inFlight = useRef<AbortController | null>(null);
  const nextId = useRef(1);
  const logEnd = useRef<HTMLDivElement>(null);
  // Actions already answered. A ref, read and written at the moment of the click,
  // so a second click can't slip in before React has drawn the buttons away.
  const answered = useRef(new Set<string>());

  // CLEANUP on leaving: App gives this component key={member.token}, so switching
  // member REMOVES it and mounts a fresh one with empty state. An answer still on
  // its way for the old member is aborted, so it can't appear in the new chat.
  useEffect(() => () => inFlight.current?.abort(), []);

  // Keep the newest message in view.
  useEffect(() => {
    logEnd.current?.scrollIntoView({ block: "end" });
  }, [turns, sending]);

  // CONCEPT (STRICT MODE AND UPDATERS): React may call a setTurns(prev => ...)
  // function twice in development to catch side effects, so the ID is taken
  // OUTSIDE it. Inside, nextId.current++ would run twice and skip numbers.
  function addTurn(turn: Turn) {
    setTurns((previous) => [...previous, turn]);
  }

  async function send(text: string) {
    const message = text.trim();
    if (message === "" || inFlight.current !== null) {
      return;
    }
    const controller = new AbortController();
    inFlight.current = controller;
    // A new message while an order waits CANCELS it: the server notes "wasn't
    // confirmed" in the history and drops the pending action. The buttons go too, so
    // the screen never offers to confirm something the server has thrown away.
    setActionStatus((previous) => retireWaiting(previous));
    addTurn({ id: nextId.current++, role: "member", text: message });
    setDraft("");
    setSending(true);

    try {
      const reply = await sendChat(member.token, message, conversationId.current, controller.signal);
      // An emergency reply returns the ID it was sent, which is null on a first
      // message, so only a real ID replaces the one we have.
      if (reply.conversation_id !== null) {
        conversationId.current = reply.conversation_id;
      }
      const action = reply.pending_action;
      if (action !== null) {
        setActionStatus((previous) => ({ ...previous, [action.action_id]: "waiting" }));
      }
      addTurn({ id: nextId.current++, role: "assistant", reply });
    } catch (error) {
      if (controller.signal.aborted) {
        return; // we cancelled it (member switched): nothing to show
      }
      // TYPESCRIPT: a caught value is `unknown` (anything can be thrown), so
      // `instanceof` checks it before its fields are read.
      if (error instanceof ApiError) {
        addTurn({ id: nextId.current++, role: "error", text: error.message, requestId: error.requestId });
      } else {
        // fetch itself threw: no answer at all (server down with no proxy, offline).
        addTurn({ id: nextId.current++, role: "error", text: UNREACHABLE, requestId: null });
      }
    } finally {
      if (inFlight.current === controller) {
        inFlight.current = null;
        setSending(false);
      }
    }
  }

  // The member's answer to a prepared order. `approve` comes from WHICH BUTTON was
  // clicked and is sent as a JSON boolean; nothing here reads the chat text.
  async function decide(reply: ChatReply, approve: boolean) {
    const action = reply.pending_action;
    const conversation = reply.conversation_id;
    if (action === null || conversation === null) {
      return;
    }
    if (inFlight.current !== null || answered.current.has(action.action_id)) {
      return; // a double click, or a click while a message is on its way
    }
    const controller = new AbortController();
    inFlight.current = controller;
    answered.current.add(action.action_id);
    setActionStatus((previous) => ({ ...previous, [action.action_id]: "sending" }));
    setSending(true);

    const decision = { conversation_id: conversation, action_id: action.action_id, approve };
    try {
      const result = await sendConfirm(member.token, decision, controller.signal);
      setActionStatus((previous) => ({ ...previous, [action.action_id]: approve ? "ordered" : "cancelled" }));
      addTurn({ id: nextId.current++, role: "assistant", reply: result });
    } catch (error) {
      if (controller.signal.aborted) {
        return;
      }
      if (error instanceof ApiError && error.status === 409) {
        // The server's sentence says why ("It may have been replaced by a newer message.").
        setActionStatus((previous) => ({ ...previous, [action.action_id]: "expired" }));
      } else {
        // Not answered (rate limit, server down): bring the buttons back to try again.
        // SAFE TO RETRY: the server keys the order on action_id, so if the first click
        // DID get through, a second one returns the same order, never a second card.
        answered.current.delete(action.action_id);
        setActionStatus((previous) => ({ ...previous, [action.action_id]: "waiting" }));
      }
      const text = error instanceof ApiError ? error.message : UNREACHABLE;
      const requestId = error instanceof ApiError ? error.requestId : null;
      addTurn({ id: nextId.current++, role: "error", text, requestId });
    } finally {
      if (inFlight.current === controller) {
        inFlight.current = null;
        setSending(false);
      }
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); // a form would otherwise reload the page
    void send(draft);
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    // Enter sends, Shift+Enter starts a new line. isComposing: while typing with
    // an input method (Hindi, Japanese, ...), Enter picks a word, not "send".
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void send(draft);
    }
  }

  return (
    <section className="card chat" aria-label="Chat">
      {/* role="log" + aria-live: a screen reader reads each new message aloud. */}
      <div className="chat-log" role="log" aria-live="polite">
        {turns.length === 0 && (
          <div className="empty">
            <h1>Hi {member.name}, what can I help with?</h1>
            <p className="muted">Ask about your claims, coverage, deductible or ID card.</p>
            <div className="examples">
              {EXAMPLES.map((example) => (
                <button key={example} type="button" className="chip" onClick={() => void send(example)}>
                  {example}
                </button>
              ))}
            </div>
          </div>
        )}

        {turns.map((turn) => (
          <TurnView key={turn.id} turn={turn} actionStatus={actionStatus} busy={sending} onDecide={decide} />
        ))}

        {sending && (
          <div className="row assistant">
            <div className="bubble assistant typing">Thinking…</div>
          </div>
        )}
        <div ref={logEnd} />
      </div>

      <form className="composer" onSubmit={onSubmit}>
        <label htmlFor="message" className="visually-hidden">
          Message
        </label>
        <textarea
          id="message"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={onKeyDown}
          maxLength={MAX_LENGTH}
          rows={2}
          placeholder="Ask about your claims, coverage or deductible"
        />
        <button type="submit" className="send" disabled={sending || draft.trim() === ""}>
          Send
        </button>
      </form>
    </section>
  );
}

// Every action still "waiting" becomes "not_confirmed"; answered ones keep their status.
// PYTHON: like {k: ("not_confirmed" if v == "waiting" else v) for k, v in d.items()}.
function retireWaiting(statuses: Record<string, ActionStatus>): Record<string, ActionStatus> {
  return Object.fromEntries(
    Object.entries(statuses).map(([id, status]) => [id, status === "waiting" ? "not_confirmed" : status]),
  );
}

type TurnProps = {
  turn: Turn;
  actionStatus: Record<string, ActionStatus>;
  busy: boolean;
  onDecide: (reply: ChatReply, approve: boolean) => void;
};

function TurnView({ turn, actionStatus, busy, onDecide }: TurnProps) {
  // TYPESCRIPT (EXHAUSTIVE SWITCH): every role is handled. If a fourth kind of turn
  // is added to the union, the `never` line below stops the build until it's drawn.
  switch (turn.role) {
    case "member":
      return (
        <div className="row member">
          <div className="bubble member">{turn.text}</div>
        </div>
      );
    case "assistant":
      return (
        <AssistantBubble
          turnId={turn.id}
          reply={turn.reply}
          // TYPESCRIPT (noUncheckedIndexedAccess): a Record lookup may be undefined,
          // so `?? "waiting"` gives the default. The compiler insists on it.
          status={turn.reply.pending_action ? (actionStatus[turn.reply.pending_action.action_id] ?? "waiting") : null}
          busy={busy}
          onDecide={(approve) => onDecide(turn.reply, approve)}
        />
      );
    case "error":
      return (
        <div className="row assistant">
          <div className="bubble error" role="alert">
            {turn.text}
            {turn.requestId !== null && <span className="meta">Request ID: {turn.requestId}</span>}
          </div>
        </div>
      );
    default: {
      const unhandled: never = turn;
      return unhandled;
    }
  }
}

type AssistantProps = {
  turnId: number;
  reply: ChatReply;
  status: ActionStatus | null; // null: this reply prepared nothing
  busy: boolean;
  onDecide: (approve: boolean) => void;
};

function AssistantBubble({ turnId, reply, status, busy, onDecide }: AssistantProps) {
  const isEmergency = reply.mode === "emergency";
  return (
    <div className="row assistant">
      {/* SAFETY: an emergency reply (911 or 988) is drawn as an alert, red and
          announced at once, never as one more grey bubble. */}
      <div className={isEmergency ? "bubble emergency" : "bubble assistant"} role={isEmergency ? "alert" : undefined}>
        <ReplyText turnId={turnId} reply={reply} />
        {reply.citations.length > 0 && <Sources turnId={turnId} citations={reply.citations} />}
        {status !== null && <ActionPanel status={status} busy={busy} onDecide={onDecide} />}
        {reply.cut_off && <span className="meta">This answer was cut short.</span>}
        {reply.mode === "fallback" && (
          <span className="meta">Answered by the rule-based fallback, without the AI model.</span>
        )}
      </div>
    </div>
  );
}

// SECURITY (XSS): the reply is model-written text, so it's drawn as TEXT. React
// escapes it: a reply containing "<img src=x onerror=...>" shows those characters
// and runs nothing. The numbers are built from our own parts, never by putting
// the reply into the page as HTML (dangerouslySetInnerHTML is never used here).
function ReplyText({ turnId, reply }: { turnId: number; reply: ChatReply }) {
  const parts = splitCitations(reply.reply, reply.citations);
  return (
    <div className="reply-text">
      {parts.map((part, index) =>
        part.kind === "text" ? (
          // CONCEPT (FRAGMENT): groups children without adding an element. The
          // index is a fine key here: parts never move or get removed.
          <Fragment key={index}>{part.text}</Fragment>
        ) : (
          <sup key={index} className="cite">
            {part.numbers.map((n) => (
              <a key={n} href={`#source-${turnId}-${n}`} aria-label={`Source ${n}`}>
                {n}
              </a>
            ))}
          </sup>
        ),
      )}
    </div>
  );
}

function Sources({ turnId, citations }: { turnId: number; citations: readonly Citation[] }) {
  return (
    <div className="sources">
      <span className="sources-title">Sources</span>
      {/* An <ol> numbers its items 1, 2, 3 in the same order splitCitations uses,
          so the number in the text and the number in the list always match. */}
      <ol>
        {citations.map((citation, index) => (
          <li key={citation.source_id} id={`source-${turnId}-${index + 1}`}>
            {citation.section}
            <span className="source-doc">{citation.document}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

function ActionPanel({ status, busy, onDecide }: { status: ActionStatus; busy: boolean; onDecide: (approve: boolean) => void }) {
  if (status === "waiting" || status === "sending") {
    // Disabled while ANY request is on its way (busy), not only this one's: one
    // request at a time, the same rule the Send button follows.
    const disabled = status === "sending" || busy;
    return (
      <div className="action-buttons" role="group" aria-label="Confirm this order">
        <button type="button" className="confirm" disabled={disabled} onClick={() => onDecide(true)}>
          Confirm order
        </button>
        <button type="button" className="cancel" disabled={disabled} onClick={() => onDecide(false)}>
          Cancel
        </button>
      </div>
    );
  }
  return <span className={`meta action-${status}`}>{STATUS_TEXT[status]}</span>;
}
