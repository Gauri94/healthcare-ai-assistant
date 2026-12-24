import { defineConfig, devices } from "@playwright/test";

// M13 step 5: browser tests of the whole app. `npm run e2e` BUILDS the page, starts
// scripts/e2e_server.py (the real app with a FAKE model) on 8002, runs the tests in
// web/e2e/, and stops the server.
// M13 step 6: the tests load the page FROM THAT SERVER, the way it's deployed: the
// built bundle, one origin, and the real Content-Security-Policy (app/main.py). Not
// Vite's dev server, which serves different code and sends no policy.
// COST: $0. The test API has no real key and no way out to the provider.
const SERVER = "http://127.0.0.1:8002";

export default defineConfig({
  testDir: "e2e",
  // *.e2e.ts, not *.spec.ts: Vitest collects *.spec.ts and *.test.ts files, and would
  // try to run these browser tests as unit tests.
  testMatch: "**/*.e2e.ts",
  // SDET (NO RETRIES): a retry turns a flaky test green and hides the flake. A test
  // that fails once here is a bug, in the test or the app, to be found and fixed.
  retries: 0,
  forbidOnly: true, // a forgotten test.only() would quietly skip every other test
  reporter: "list",
  use: {
    baseURL: SERVER,
    // On a failure, keep a trace: every action, the page before and after it, the
    // network calls. `npx playwright show-trace <file>` replays it. CI uploads them.
    trace: "retain-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    command: "uv run --locked python -m scripts.e2e_server --port 8002",
    cwd: "..", // the repo root, where the app is
    url: `${SERVER}/health`,
    // SECURITY: never reuse a server already running on the port. A server someone
    // started by hand might be the real app with the real key; a fresh one is always
    // the fake. If the port is taken, the run stops with an error instead.
    reuseExistingServer: false,
    timeout: 120_000, // the first start loads the embedding and spaCy models
  },
});
