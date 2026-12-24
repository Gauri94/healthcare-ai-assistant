// The one module that talks to the FastAPI server. Components call these
// functions and never build URLs or parse JSON themselves.

export type Health = { status: string };

export async function getHealth(signal?: AbortSignal): Promise<Health> {
  const response = await fetch("/health", { signal });
  // CONCEPT (HTTP): fetch only throws on network failure. A 500 or 404 is still
  // a "successful" fetch, so the status must be checked by hand.
  if (!response.ok) {
    throw new Error(`/health answered ${response.status}`);
  }
  // TYPESCRIPT: types exist only while compiling, and vanish at runtime. So
  // response.json() can't know the shape and is typed `any`. We take it as
  // `unknown`, which forces a check before use, the same job Pydantic does in
  // Python. A plain `as Health` would compile, and break later, somewhere else.
  const body: unknown = await response.json();
  if (!isHealth(body)) {
    throw new Error("/health returned an unexpected body");
  }
  return body;
}

// TYPESCRIPT: `value is Health` makes this a TYPE GUARD: where it returns true,
// TypeScript treats the value as a Health from then on.
function isHealth(value: unknown): value is Health {
  return (
    typeof value === "object" &&
    value !== null &&
    "status" in value &&
    typeof value.status === "string"
  );
}
