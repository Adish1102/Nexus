// Task 7.10: pure helpers for the customer intelligence page — scoring-id
// parsing and cohort pivoting.
//
// Erasable syntax only (no enums/namespaces/imports), so the Python suite
// executes the real TS with node's built-in type stripping — the same
// cross-language pattern as lib/format.ts.

/** One row of GET /api/v1/analytics/customers (long format). */
export interface CohortRow {
  cohort_month: string;
  cohort_size: number;
  months_since: number;
  active_customers: number;
  retention_pct: number;
}

/** One display line: a cohort with its retention curve by months_since. */
export interface CohortLine {
  cohort_month: string;
  cohort_size: number;
  /** months_since → retention_pct; months past the data are absent */
  retention: Partial<Record<number, number>>;
}

/**
 * Split free text (commas / spaces / newlines / semicolons) into unique
 * customer ids: trimmed, empties dropped, duplicates removed order-
 * preserving, capped at 500 (the server's batch limit).
 */
export function parseCustomerIds(text: string): string[] {
  const seen = new Set<string>();
  const ids: string[] = [];
  for (const token of text.split(/[\s,;]+/)) {
    const id = token.trim();
    if (id === "" || seen.has(id)) continue;
    seen.add(id);
    ids.push(id);
    if (ids.length === 500) break;
  }
  return ids;
}

/**
 * Pivot long-format cohort rows into one line per cohort (sorted by
 * month), each carrying retention_pct keyed by months_since.
 */
export function pivotCohorts(rows: CohortRow[]): CohortLine[] {
  const byMonth = new Map<string, CohortLine>();
  for (const row of rows) {
    let line = byMonth.get(row.cohort_month);
    if (line === undefined) {
      line = {
        cohort_month: row.cohort_month,
        cohort_size: row.cohort_size,
        retention: {},
      };
      byMonth.set(row.cohort_month, line);
    }
    line.retention[row.months_since] = row.retention_pct;
  }
  return [...byMonth.values()].sort((a, b) =>
    a.cohort_month.localeCompare(b.cohort_month),
  );
}
