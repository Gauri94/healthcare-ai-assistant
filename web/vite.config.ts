import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The FastAPI server from `uv run uvicorn app.main:app` (port 8000).
const API = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true, // fail if 5173 is taken, instead of quietly using 5174
    // CONCEPT (DEV PROXY): the page loads from localhost:5173, and its fetch("/chat")
    // goes to 5173 too. Vite forwards these paths to FastAPI on 8000. To the browser
    // it's ONE origin, so no CORS is needed.
    // SECURITY: that's why app/main.py has no CORSMiddleware. Opening CORS would
    // let other websites' pages call this API from a visitor's browser. In step 6,
    // FastAPI serves the built page itself, so production is one origin too
    // (app/main.py, M13 step 6). The Playwright tests use that built page, not this server.
    // A prefix matches longer paths: "/chat" also covers "/chat/confirm".
    proxy: {
      "/health": API,
      "/chat": API,
      "/me": API,
      "/coverage": API,
    },
  },
});
