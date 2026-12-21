// Task 8.7: pure helpers and types for the ask page (ADR-045). The types
// mirror the /api/v1/ai/ask contract (src/nexus/api/schemas_ai.py) key for
// key; every function is side-effect free so node's type stripping can
// execute them in tests (the format/customer/decisions pattern).

export interface AskHit {
  chunk_id: number;
  source: string;
  heading: string;
  text: string;
  score: number;
}

export interface AskSqlResult {
  sql: string;
  columns: string[];
  rows: unknown[][];
  row_count: number;
}

/** The AskState payload the server returns on every status (ADR-044). */
export interface AskState {
  question: string;
  route: string;
  sql?: string | null;
  hits?: AskHit[] | null;
  result?: AskSqlResult | null;
  error?: string | null;
  answer?: string | null;
  provider?: string | null;
  model?: string | null;
}

/** The graph's terminal route → human label (orchestration.py `_route`). */
export function routeLabel(route: string): string {
  if (route === "sql") return "SQL execution";
  if (route === "retrieval") return "Knowledge retrieval";
  if (route === "refuse") return "Refused";
  return `Unknown route (${route})`;
}

/**
 * Discriminates the ask state body from an HTTP error body: 400/503 carry
 * the whole state (ADR-044), 401/403/422 carry FastAPI's {"detail": ...}.
 */
export function isAskState(body: unknown): body is AskState {
  if (typeof body !== "object" || body === null) return false;
  const candidate = body as { question?: unknown; route?: unknown };
  return typeof candidate.question === "string" && typeof candidate.route === "string";
}

/** The detail message of an HTTP error body, or a generic fallback. */
export function detailOf(body: unknown, fallback = "request failed"): string {
  if (typeof body === "object" && body !== null && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
  }
  return fallback;
}

/** Citation form the synthesis prompt asks the model to use: [source#heading]. */
export function citation(hit: AskHit): string {
  return `[${hit.source}#${hit.heading}]`;
}

/**
 * provider/model disclosure for one answer — null when nothing generated
 * it (the deterministic refusal), "offline · none" when the offline
 * provider returned its notice (Rule 4 travels with the text).
 */
export function provenance(state: AskState): string | null {
  if (!state.provider) return null;
  return `${state.provider} · ${state.model ?? "unknown"}`;
}

/** Bounded excerpt of an evidence chunk — the full text stays in the state. */
export function excerpt(text: string, max = 200): string {
  return text.length <= max ? text : `${text.slice(0, max)}…`;
}

/** One warehouse cell for display: null → en dash, scalars verbatim. */
export function cellText(value: unknown): string {
  if (value === null || value === undefined) return "–";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return JSON.stringify(value);
}
