// Task 9.6: pure helpers for the graph explorer page (ADR-050) — id
// encoding, deterministic label/property rendering, and the query layer's
// bounds mirrored for input validation (a parity test pins them against
// nexus.graph.queries, the same contract style as lib/decisions.ts).
//
// Erasable syntax only (no enums/namespaces/imports), so the Python suite
// can execute it directly with node's built-in type stripping — the same
// cross-language check as lib/ask.ts and lib/format.ts.

/** Mirrors queries.DEFAULT_LIMIT — the server's default page size. */
export const DEFAULT_LIMIT = 100;

/** The page's own browse/adjacency page sizes (all <= queries.MAX_ROWS). */
export const LIMIT_OPTIONS = [25, 100, 250, 500];

/** Mirrors queries.MAX_DEPTH — the server's path hop bound. */
export const MAX_DEPTH = 6;

/** Ids containing `#` (Item/Payment composites) must travel as %23. */
export function encodeId(id: string | number): string {
  return encodeURIComponent(String(id));
}

/** The label a node leads with (the API returns labels in model order). */
export function primaryLabel(labels: string[]): string {
  return labels.length > 0 ? labels[0] : "node";
}

/** Detail heading: "Customer 0a1b…" — the id itself, never a fake name. */
export function titleOf(node: { id: string | number; labels: string[] }): string {
  return `${primaryLabel(node.labels)} ${String(node.id)}`;
}

/** Properties sorted by key so the detail table renders deterministically. */
export function propRows(properties: Record<string, unknown>): Array<[string, unknown]> {
  return Object.keys(properties)
    .sort()
    .map((key) => [key, properties[key]] as [string, unknown]);
}

/** Count records sorted by count (desc), then key — "biggest first". */
export function sortedCounts(record: Record<string, number>): Array<[string, number]> {
  return Object.entries(record).sort((left, right) => {
    if (right[1] !== left[1]) {
      return right[1] - left[1];
    }
    return left[0] < right[0] ? -1 : left[0] > right[0] ? 1 : 0;
  });
}

/** Keys of a count record in stable order (label/type pickers). */
export function sortedKeys(record: Record<string, number>): string[] {
  return Object.keys(record).sort();
}
