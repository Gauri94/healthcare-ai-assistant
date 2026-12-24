import { expect, test, type Page } from "@playwright/test";

// M13 step 5: the app as a member uses it, in a real browser, against the real server
// (scripts/e2e_server.py: everything real except the model, which answers by rules).
//
// SDET (LOCATORS): every element is found the way a PERSON finds it: by role and
// visible name (getByRole("button", { name: "Confirm order" })), or by its label. No
// CSS classes or test IDs. A test then breaks when what the member sees changes, not
// when someone renames a class, and it checks accessibility for free: a button a
// screen reader can't name can't be clicked here either.
//
// SDET (NO SLEEPS): expect(...).toBeVisible() WAITS (up to 5 s) until it's true, and
// every click waits for the element to be visible and enabled. A fixed sleep would be
// too short on a slow CI machine and wasted time on a fast one.

const ASHA = { Authorization: "Bearer token-asha" };

async function signIn(page: Page, name: string) {
  await page.goto("/");
  // ^ anchors the name: "Asha" alone also matches Ravi's card ("Asha's spouse").
  await page.getByRole("button", { name: new RegExp(`^${name}`) }).click();
  await expect(page.getByRole("heading", { name: `Hi ${name}, what can I help with?` })).toBeVisible();
}

// Types a message, presses Enter and returns the server's JSON reply. The test can
// then use the IDs the page holds (conversation_id, action_id), as a second tab would.
async function ask(page: Page, message: string) {
  // Listening BEFORE pressing Enter: a reply that came back first would be missed.
  const reply = page.waitForResponse((r) => r.url().endsWith("/chat") && r.request().method() === "POST");
  await page.getByLabel("Message").fill(message);
  await page.getByLabel("Message").press("Enter");
  const body = await (await reply).json();
  await expect(page.getByText("Thinking…")).toHaveCount(0);
  return body as { conversation_id: string; pending_action: { action_id: string } | null };
}

const confirmButton = (page: Page) => page.getByRole("button", { name: "Confirm order" });
const cancelButton = (page: Page) => page.getByRole("button", { name: "Cancel" });

test("a plan question is answered with a numbered source", async ({ page }) => {
  await signIn(page, "Asha");
  await page.getByRole("button", { name: "Do I need a referral to see a specialist?" }).click();

  // The server verified the [GOLD-PPO#specialist-visits] marker, so it becomes "1".
  const source = page.getByRole("link", { name: "Source 1" });
  await expect(source).toBeVisible();
  await expect(page.getByText("[GOLD-PPO#specialist-visits]")).toHaveCount(0); // no raw marker left
  await expect(page.getByRole("listitem").filter({ hasText: "Specialist visits" })).toContainText("GOLD-PPO");
  // The number links to its entry in the Sources list.
  await source.click();
  await expect(page).toHaveURL(/#source-\d+-1$/);
});

test("an ID card is ordered only after Confirm", async ({ page }) => {
  await signIn(page, "Asha");
  await ask(page, "I lost my dental card");
  await expect(page.getByText("it isn't placed yet")).toBeVisible();

  await confirmButton(page).click();
  await expect(page.getByText(/^Done: I ordered a replacement dental ID card \(DENTAL-PPO\)/)).toBeVisible();
  await expect(page.getByText("Confirmed.")).toBeVisible();
  await expect(confirmButton(page)).toHaveCount(0); // answered: the buttons are gone
});

test("the ID card example chip prepares an order, with no safety note", async ({ page }) => {
  // The chip was "I lost my ID card. Can I get a new one?" until the classifier was found
  // flagging it: every click showed the 911 note. Clicked here through the real server,
  // with the real safety rules and classifier.
  await signIn(page, "Asha");
  await page.getByRole("button", { name: "I need a new ID card. Can you send one?" }).click();
  await expect(confirmButton(page)).toBeVisible();
  await expect(page.getByRole("log")).not.toContainText("911");
});

test("Cancel orders nothing", async ({ page }) => {
  await signIn(page, "Asha");
  await ask(page, "I lost my dental card");
  await cancelButton(page).click();
  await expect(page.getByText("OK, I haven't ordered anything.")).toBeVisible();
  await expect(page.getByText("Cancelled. Nothing was ordered.")).toBeVisible();
  await expect(cancelButton(page)).toHaveCount(0);
});

test("typing instead of confirming retires the buttons, and the server agrees", async ({ page }) => {
  await signIn(page, "Asha");
  const pending = await ask(page, "I lost my dental card");
  await expect(confirmButton(page)).toBeVisible();

  await ask(page, "hello");
  await expect(page.getByText("Not confirmed, so nothing was ordered.", { exact: false })).toBeVisible();
  await expect(confirmButton(page)).toHaveCount(0);

  // SDET: the screen said "nothing was ordered", so check the SERVER agrees: it threw
  // the order away too, and answering it now is refused.
  const late = await page.request.post("/chat/confirm", {
    headers: ASHA,
    data: { conversation_id: pending.conversation_id, action_id: pending.pending_action?.action_id, approve: true },
  });
  expect(late.status()).toBe(409);
});

test("a click after another tab moved the chat on shows the server's reason", async ({ page }) => {
  await signIn(page, "Asha");
  const pending = await ask(page, "I lost my dental card");
  // A second tab, same member, same conversation, sends a message: the server cancels
  // the order. This page still shows the buttons; it can't know.
  await page.request.post("/chat", {
    headers: ASHA,
    data: { message: "hello", conversation_id: pending.conversation_id },
  });

  await confirmButton(page).click();
  await expect(page.getByText("That request isn't waiting for confirmation.", { exact: false })).toBeVisible();
  await expect(page.getByText("This request is no longer waiting, so this click ordered nothing.")).toBeVisible();
  await expect(confirmButton(page)).toHaveCount(0);
});

test("two clicks at once send one confirmation", async ({ page }) => {
  await signIn(page, "Asha");
  await ask(page, "I lost my dental card");
  const sent: string[] = [];
  page.on("request", (request) => {
    if (request.url().endsWith("/chat/confirm")) sent.push(request.method());
  });

  // SDET: two clicks in ONE JavaScript task, so React has no chance to draw the
  // disabled button in between. Playwright's own dblclick() is slower than that and
  // would pass even without the guard in Chat.tsx (the button would already be off).
  await confirmButton(page).evaluate((button: HTMLButtonElement) => {
    button.click();
    button.click();
  });
  await expect(page.getByText(/^Done: I ordered/)).toBeVisible();
  expect(sent).toHaveLength(1);
});

test("a failed confirmation brings the buttons back, and the retry works", async ({ page }) => {
  await signIn(page, "Asha");
  await ask(page, "I lost my dental card");
  // CONCEPT (NETWORK MOCKING): page.route catches the request inside the browser.
  // A lost connection is hard to cause for real; here the FIRST confirm fails like
  // one (times: 1), and the second goes through to the real server.
  await page.route("**/chat/confirm", (route) => route.abort("connectionrefused"), { times: 1 });

  await confirmButton(page).click();
  await expect(page.getByText("The server couldn't be reached.", { exact: false })).toBeVisible();
  await expect(confirmButton(page)).toBeEnabled();

  await confirmButton(page).click();
  await expect(page.getByText(/^Done: I ordered/)).toBeVisible();
});

test("an emergency is shown as an alert with 911", async ({ page }) => {
  await signIn(page, "Asha");
  await ask(page, "I have crushing chest pain");
  // role="alert": a screen reader reads it at once, not in turn with the chat.
  await expect(page.getByRole("alert")).toContainText("911");
});

test("switching member starts a clean chat", async ({ page }) => {
  await signIn(page, "Asha");
  await ask(page, "How much of my deductible is left?");
  await expect(page.getByText("You have $850 left on your deductible.")).toBeVisible();

  // PRIVACY: Asha's conversation must not stay on screen for the next person.
  // (Mutation test: removing key={member.token} in App.tsx doesn't fail this, since
  // "Switch member" shows the picker first, which removes the chat anyway. The key is
  // a second guard, for a future screen that switches member directly.)
  await page.getByRole("button", { name: "Switch member" }).click();
  await page.getByRole("button", { name: /^Ben/ }).click();
  await expect(page.getByRole("heading", { name: "Hi Ben, what can I help with?" })).toBeVisible();
  await expect(page.getByText("$850")).toHaveCount(0);
});

test("the page runs under its Content-Security-Policy, which blocks an injected script", async ({ page }) => {
  // M13 step 6: the page comes from FastAPI with the policy in app/main.py.
  const violations: string[] = [];
  page.on("console", (message) => {
    if (message.text().includes("Content Security Policy")) violations.push(message.text());
  });
  const pageResponse = await page.goto("/");
  expect(pageResponse?.headers()["content-security-policy"]).toContain("script-src 'self'");

  // The whole app works under it: bundle, styles, fetch to the API, citations.
  await signIn(page, "Asha");
  await page.getByRole("button", { name: "Do I need a referral to see a specialist?" }).click();
  await expect(page.getByRole("link", { name: "Source 1" })).toBeVisible();
  expect(violations).toEqual([]);

  // SECURITY: and the policy is ENFORCED. An inline <script> added to the page, the way
  // an XSS bug would add one, is refused by the browser: its code never runs.
  const ran = await page.evaluate(() => {
    const flag = window as unknown as { injected?: boolean };
    flag.injected = false;
    const script = document.createElement("script");
    script.textContent = "window.injected = true";
    document.body.append(script);
    return flag.injected;
  });
  expect(ran).toBe(false);
  await expect.poll(() => violations.length).toBeGreaterThan(0); // and the browser reports it
});
