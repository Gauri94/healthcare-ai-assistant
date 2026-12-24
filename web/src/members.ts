// The made-up members a visitor can sign in as. Each token is one of
// app/auth.py's FAKE_TOKENS; tests/test_web_members.py checks the two lists match,
// so a new demo login can't be left out of the picker (or a removed one kept).
//
// SECURITY: these tokens are in the page on purpose. They are demo logins for
// synthetic data, like a test account printed in a README. A real app would send
// the visitor to an identity provider (Cognito, Entra ID), keep the token it gets
// back in memory or an httpOnly cookie, and never ship tokens in its code.

export type DemoMember = {
  token: string;
  name: string;
  role: string;
  tone: "teal" | "violet" | "amber" | "blue"; // the avatar's color (index.css)
};

// TYPESCRIPT: `readonly DemoMember[]` means code can't push to or change this
// list by mistake; the compiler refuses it.
export const DEMO_MEMBERS: readonly DemoMember[] = [
  { token: "token-asha", name: "Asha", role: "Subscriber, family of four", tone: "teal" },
  { token: "token-ravi", name: "Ravi", role: "Asha's spouse", tone: "violet" },
  { token: "token-arjun", name: "Arjun", role: "Asha's adult child", tone: "amber" },
  { token: "token-ben", name: "Ben", role: "Subscriber, no dependents", tone: "blue" },
];
