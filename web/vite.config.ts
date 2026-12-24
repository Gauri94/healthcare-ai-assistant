import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Where the API runs. Normally the FastAPI server from `uv run uvicorn app.main:app`
// on 8000. In "e2e" mode (Playwright runs `vite --mode e2e`), the test server from
// scripts/e2e_server.py on 8002: the real app with a fake model, so the browser tests
// can never reach a server that has the real key.
// CONCEPT (MODES): defineConfig can take a function; Vite passes it the --mode it was
// started with ("development" by default), so one file holds both setups.
const API_BY_MODE: Record<string, string> = { e2e: "http://127.0.0.1:8002" };

export default defineConfig(({ mode }) => {
  const API = API_BY_MODE[mode] ?? "http://127.0.0.1:8000";
  return {
    plugins: [react()],
    server: {
      port: 5173,
      strictPort: true, // fail if 5173 is taken, instead of quietly using 5174
      // CONCEPT (DEV PROXY): the page loads from localhost:5173, and its fetch("/chat")
      // goes to 5173 too. Vite forwards these paths to FastAPI on 8000. To the browser
      // it's ONE origin, so no CORS is needed.
      // SECURITY: that's why app/main.py has no CORSMiddleware. Opening CORS would
      // let other websites' pages call this API from a visitor's browser. In step 6,
      // FastAPI serves the built page itself, so production is one origin too.
      // A prefix matches longer paths: "/chat" also covers "/chat/confirm".
      proxy: {
        "/health": API,
        "/chat": API,
        "/me": API,
        "/coverage": API,
      },
    },
  };
});
