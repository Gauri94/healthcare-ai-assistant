import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./index.css";

// TYPESCRIPT: getElementById returns HTMLElement | null. With "strict" on, passing
// it straight to createRoot is a type error, so we check for null first. After the
// check, TypeScript knows `root` is an HTMLElement (this is called NARROWING).
const root = document.getElementById("root");
if (root === null) {
  throw new Error("index.html has no element with id 'root'");
}

// CONCEPT (StrictMode): in development only, React mounts every component, removes
// it, and mounts it again, so effects run twice. That shows effects that don't
// clean up after themselves (see the AbortController in App.tsx).
createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
