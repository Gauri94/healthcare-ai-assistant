import { useEffect, useState } from "react";
import { getHealth } from "./api";
import { DEMO_MEMBERS, type DemoMember } from "./members";

// TYPESCRIPT: a UNION of string literals. `server` can only ever be one of these
// three words; a typo such as "dwon" is a compile error, not a silent bug.
type ServerState = "checking" | "ok" | "down";

export function App() {
  // CONCEPT (STATE): useState keeps a value between renders. Calling the setter
  // stores the new value and makes React draw the component again.
  // null = nobody signed in yet.
  const [member, setMember] = useState<DemoMember | null>(null);
  const [server, setServer] = useState<ServerState>("checking");

  // CONCEPT (EFFECT): code that talks to the outside world runs in useEffect,
  // after React has drawn the page. The empty [] means "once, when the component
  // appears". The function it returns is the CLEANUP: React calls it when the
  // component goes away. In StrictMode (main.tsx) it goes away once at the start,
  // so the first request is aborted and its late answer can't change the state.
  useEffect(() => {
    const controller = new AbortController();
    getHealth(controller.signal)
      .then(() => setServer("ok"))
      .catch(() => {
        if (!controller.signal.aborted) {
          setServer("down");
        }
      });
    return () => controller.abort();
  }, []);

  return (
    <div className="page">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden="true">+</span>
          <span className="brand-name">Health plan assistant</span>
        </div>
        <div className="topbar-right">
          {member !== null && (
            <div className="who">
              <Avatar member={member} size="small" />
              <span>{member.name}</span>
              <button type="button" className="link-button" onClick={() => setMember(null)}>
                Switch member
              </button>
            </div>
          )}
          <ServerStatus state={server} />
        </div>
      </header>

      <p className="demo-banner">
        Demo with made-up members, claims and plans. Not a real health plan.
      </p>

      <main className="content">
        {member === null ? (
          <MemberPicker onPick={setMember} />
        ) : (
          <Welcome member={member} />
        )}
      </main>
    </div>
  );
}

// CONCEPT (COMPONENTS): each piece of the page is a function that returns markup.
// Its inputs are PROPS, typed like any function's parameters, so App can't pass
// a wrong one: <MemberPicker onPick={42} /> fails to compile.
function MemberPicker({ onPick }: { onPick: (member: DemoMember) => void }) {
  return (
    <section className="card" aria-labelledby="pick-heading">
      <h1 id="pick-heading">Choose a member to sign in as</h1>
      <p className="muted">
        Each member sees only their own claims and plans, and a subscriber sees
        what the plan allows for their family.
      </p>
      <ul className="member-grid">
        {/* CONCEPT (LIST KEYS): React needs a stable `key` for each item in a
            list, to know which one changed. The token is unique, so it works. */}
        {DEMO_MEMBERS.map((demo) => (
          <li key={demo.token}>
            {/* SDET: a real <button> whose text includes the name, so Playwright
                (step 5) can click getByRole("button", { name: /Asha/ }), and a
                keyboard user can reach it with Tab. No test-only IDs needed. */}
            <button type="button" className="member-card" onClick={() => onPick(demo)}>
              <Avatar member={demo} size="large" />
              <span className="member-text">
                <span className="member-name">{demo.name}</span>
                <span className="member-role">{demo.role}</span>
              </span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Welcome({ member }: { member: DemoMember }) {
  return (
    <section className="card" aria-label="Signed in">
      <h1>Hi {member.name}</h1>
      <p className="muted">Signed in as {member.name}: {member.role.toLowerCase()}.</p>
      <h2>What you'll be able to ask</h2>
      <ul className="topics">
        <li>Where a claim is, and what you owe for it</li>
        <li>Whether a procedure is covered by your plan</li>
        <li>How much of your deductible is left</li>
        <li>A replacement ID card, which you confirm before it's ordered</li>
      </ul>
      <p className="coming">The chat window is the next step.</p>
    </section>
  );
}

// TYPESCRIPT: `size` accepts only these two words, so the CSS class built from it
// below always exists.
function Avatar({ member, size }: { member: DemoMember; size: "small" | "large" }) {
  return (
    <span className={`avatar avatar-${size} tone-${member.tone}`} aria-hidden="true">
      {member.name.charAt(0)}
    </span>
  );
}

function ServerStatus({ state }: { state: ServerState }) {
  // SDET: role="status" plus plain words ("Server online"), so a test reads what a
  // person reads, and a screen reader announces the change.
  return (
    <span role="status" className={`status status-${state}`}>
      <span className="dot" aria-hidden="true" />
      {SERVER_TEXT[state]}
    </span>
  );
}

// TYPESCRIPT: Record<ServerState, string> must have a key for EVERY state. Add a
// fourth state to the union above and this line fails to compile until it has
// text for it too.
const SERVER_TEXT: Record<ServerState, string> = {
  checking: "Checking server…",
  ok: "Server online",
  down: "Server offline",
};
