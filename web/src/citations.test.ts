import { describe, expect, it } from "vitest";
import type { Citation } from "./api";
import { splitCitations } from "./citations";

// SDET: unit tests for one pure function, no browser and no server: they run in
// milliseconds (npm test). The replies are real ones from a golden-set run
// (eval_runs/golden-20261220T212841.jsonl), shortened.

const SPECIALIST: Citation = {
  source_id: "GOLD-PPO#specialist-visits",
  document: "GOLD-PPO",
  section: "Specialist visits",
};
const PROVIDER: Citation = {
  source_id: "FAQ#how-do-i-find-an-in-network-provider",
  document: "FAQ",
  section: "How do I find an in-network provider?",
};

describe("splitCitations", () => {
  it("turns each verified marker into its number and drops the space before it", () => {
    const reply =
      "An in-network specialist visit has a $60 copay [GOLD-PPO#specialist-visits]. " +
      "Use Find a Provider in the member app [FAQ#how-do-i-find-an-in-network-provider].";
    expect(splitCitations(reply, [SPECIALIST, PROVIDER])).toEqual([
      { kind: "text", text: "An in-network specialist visit has a $60 copay" },
      { kind: "cite", numbers: [1] },
      { kind: "text", text: ". Use Find a Provider in the member app" },
      { kind: "cite", numbers: [2] },
      { kind: "text", text: "." },
    ]);
  });

  it("gives a section cited twice the same number", () => {
    const reply = "$60 copay [GOLD-PPO#specialist-visits]. Some need approval [GOLD-PPO#specialist-visits].";
    const cites = splitCitations(reply, [SPECIALIST]).filter((part) => part.kind === "cite");
    expect(cites).toEqual([
      { kind: "cite", numbers: [1] },
      { kind: "cite", numbers: [1] },
    ]);
  });

  it("splits a bracket that names several sources, as the server writes it", () => {
    const reply = "See both [GOLD-PPO#specialist-visits, FAQ#how-do-i-find-an-in-network-provider].";
    expect(splitCitations(reply, [SPECIALIST, PROVIDER])).toEqual([
      { kind: "text", text: "See both" },
      { kind: "cite", numbers: [1, 2] },
      { kind: "text", text: "." },
    ]);
  });

  it("shows a source once when one bracket repeats it", () => {
    // The model can write [A, A]; the server keeps every verified entry, repeats too.
    const reply = "Covered [GOLD-PPO#specialist-visits, GOLD-PPO#specialist-visits].";
    expect(splitCitations(reply, [SPECIALIST])).toContainEqual({ kind: "cite", numbers: [1] });
  });

  it("leaves brackets that aren't verified sources exactly as written", () => {
    // [NAME] is a redaction label; the other bracket names a real section that
    // the server did NOT list for this reply. Neither may become a number.
    const reply = "Hello [NAME], see [GOLD-PPO#prescription-drugs] and [GOLD-PPO#specialist-visits, X#y].";
    expect(splitCitations(reply, [SPECIALIST])).toEqual([{ kind: "text", text: reply }]);
  });

  it("returns the reply as one text part when there are no citations", () => {
    expect(splitCitations("Claim C-1001 is paid. You owe: $40.00.", [])).toEqual([
      { kind: "text", text: "Claim C-1001 is paid. You owe: $40.00." },
    ]);
  });

  it("keeps line breaks, which the bubble shows as written", () => {
    const reply = "Covered at 50% [GOLD-PPO#specialist-visits].\n\nYour daughter is on the plan.";
    expect(splitCitations(reply, [SPECIALIST]).at(-1)).toEqual({
      kind: "text",
      text: ".\n\nYour daughter is on the plan.",
    });
  });
});
