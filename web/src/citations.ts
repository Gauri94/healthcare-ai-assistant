import type { Citation } from "./api";

// The reply split into what to draw: plain text, and citation markers turned into
// numbers. "...isn't covered [SILVER-HMO#specialist-visits]." becomes
//   text "...isn't covered", cite [1], text "."
// and the Sources list under the answer shows 1 = Specialist visits (SILVER-HMO).
//
// TYPESCRIPT: another discriminated union, told apart by `kind`.
export type ReplyPart = { kind: "text"; text: string } | { kind: "cite"; numbers: number[] };

// Any [ ... ] on one line. Whether it's a CITATION is decided below, against the
// server's list, never by the pattern alone.
const BRACKET = /\[([^[\]\n]+)\]/g;

export function splitCitations(reply: string, citations: readonly Citation[]): ReplyPart[] {
  // Numbers follow the server's list, which is in first-mention order, so the
  // first source in the text is 1. Citing a section again reuses its number.
  const numberOf = new Map(citations.map((citation, index) => [citation.source_id, index + 1]));
  const parts: ReplyPart[] = [];
  let textStart = 0;

  for (const match of reply.matchAll(BRACKET)) {
    // TYPESCRIPT: with noUncheckedIndexedAccess, match[1] is `string | undefined`,
    // so the compiler makes us say what happens if the group is missing.
    const inside = match[1] ?? "";
    // The server joins the IDs it kept in one bracket with ", " (app/citations.py).
    const numbers = inside.split(",").map((id) => numberOf.get(id.trim()));

    // SAFETY OF MEANING: only a bracket whose EVERY entry is one of the server's
    // verified sources becomes a number. Anything else stays exactly as written:
    // a redaction label like [NAME], or text in brackets the model wrote. The UI
    // never turns a bracket into a source the server didn't vouch for.
    if (numbers.length === 0 || numbers.some((n) => n === undefined)) {
      continue;
    }

    // Drop the space before the marker: "covered [1]" reads as "covered¹".
    let textEnd = match.index;
    while (textEnd > textStart && (reply[textEnd - 1] === " " || reply[textEnd - 1] === "\t")) {
      textEnd -= 1;
    }
    if (textEnd > textStart) {
      parts.push({ kind: "text", text: reply.slice(textStart, textEnd) });
    }
    // TYPESCRIPT: the filter's `n is number` is a type guard, so the result is
    // number[], not (number | undefined)[]. new Set drops repeats: [A, A] -> 1.
    parts.push({ kind: "cite", numbers: [...new Set(numbers.filter((n): n is number => n !== undefined))] });
    textStart = match.index + match[0].length;
  }

  if (textStart < reply.length) {
    parts.push({ kind: "text", text: reply.slice(textStart) });
  }
  return parts;
}
