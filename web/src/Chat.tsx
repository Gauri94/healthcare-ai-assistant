import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { ApiError, sendChat, UNREACHABLE, type ChatReply } from "./api";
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

const EXAMPLES = [
  "How much of my deductible is left?",
  "Is a knee MRI (73721) covered?",
  "I lost my ID card. Can I get a new one?",
];

export function Chat({ member }: { member: DemoMember }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);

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
          <TurnView key={turn.id} turn={turn} />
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

function TurnView({ turn }: { turn: Turn }) {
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
      return <AssistantBubble reply={turn.reply} />;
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

function AssistantBubble({ reply }: { reply: ChatReply }) {
  const isEmergency = reply.mode === "emergency";
  return (
    <div className="row assistant">
      {/* SAFETY: an emergency reply (911 or 988) is drawn as an alert, red and
          announced at once, never as one more grey bubble. */}
      <div className={isEmergency ? "bubble emergency" : "bubble assistant"} role={isEmergency ? "alert" : undefined}>
        {reply.reply}
        {reply.cut_off && <span className="meta">This answer was cut short.</span>}
        {reply.mode === "fallback" && (
          <span className="meta">Answered by the rule-based fallback, without the AI model.</span>
        )}
      </div>
    </div>
  );
}
