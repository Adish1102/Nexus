// Task 7.9: shared display formatting for the NEXUS dashboards — BRL
// currency, integer grouping, percentages and month labels.
//
// Pure functions with erasable syntax only (no enums/namespaces/imports),
// so the Python suite can execute them directly with node's built-in type
// stripping — the same cross-language check pattern as decision_center.js.

const brl = new Intl.NumberFormat("pt-BR", {
  style: "currency",
  currency: "BRL",
});

const integer = new Intl.NumberFormat("pt-BR");

const MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

/** 15843553.24 → "R$ 15.843.553,24" (NBSP after R$, observed on node 24). */
export function formatBrl(value: number): string {
  return brl.format(value);
}

/** 99441 → "99.441" (pt-BR grouping). */
export function formatInt(value: number): string {
  return integer.format(value);
}

/** 8.11 → "8.1%" — fixed digits, never locale-ambiguous. */
export function formatPct(value: number, digits = 1): string {
  return `${value.toFixed(digits)}%`;
}

/** "2016-09-01" → "Sep 2016" (chart axis labels). */
export function formatMonth(isoDay: string): string {
  const parts = isoDay.split("-");
  const monthIndex = Number(parts[1]) - 1;
  return `${MONTHS[monthIndex]} ${parts[0]}`;
}
