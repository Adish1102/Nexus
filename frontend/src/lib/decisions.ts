// Task 7.11: pure helpers for the React decision center — a direct port of
// the honesty layer that dashboards/decision_center.js applies to the same
// P4 records (Task 6.8), now fed by GET /api/v1/recommendations instead of
// the generated recommendations_data.js.
//
// Erasable syntax only (no enums/namespaces), so the Python suite executes
// the real TS with node's type stripping — the same cross-language pattern
// as lib/format.ts and lib/customer.ts.

/** One P4 record as served by the API (schemas.RecommendationRecord). */
export interface Recommendation {
  recommendation_id: string;
  source_engine: "retention" | "inventory" | "campaign";
  recommendation_type: string;
  target_entity: { entity_type: string; entity_id: string };
  priority: {
    source_rank: number;
    source_basis: string;
    priority_percentile: number | null;
    percentile_note: string;
  };
  supporting_metrics: Record<string, unknown>;
  reasoning: string;
  assumptions: string[];
  uncertainty: string;
  limitations: string[];
  global_rank: number;
}

export type Band = "high" | "medium" | "low" | "unranked";

/**
 * The metric-class truth of unified.py, embedded as JSON text so it stays
 * byte-parseable by the Python parity pin
 * (tests/unit/test_frontend.py::test_metric_class_map_matches_the_python_source)
 * AND importable by node without JSON import attributes. If unified.py
 * changes, that test fails — no silent drift.
 */
export const METRIC_CLASSES_JSON = `{
  "churn_risk": {
    "class": "model_prediction",
    "provenance": "model prediction (Platt-calibrated propensity) - not an outcome"
  },
  "priority_score": {
    "class": "model_prediction",
    "provenance": "composite rank score from observed value, model risk and segment (ADR-031) - ordering only, not an outcome"
  },
  "revenue_at_risk_brl": {
    "class": "actual",
    "provenance": "observed revenue in the 60 days before the snapshot - actual history"
  },
  "cost_brl": {
    "class": "estimated_outcome",
    "provenance": "declared parameter x rule table - not an observed spend"
  },
  "expected_benefit_brl": {
    "class": "estimated_outcome",
    "provenance": "declared recovery-rate projection - not a measured effect"
  },
  "units_90d": {
    "class": "actual",
    "provenance": "observed sales in the trailing 90-day window - actual"
  },
  "daily_demand_mean": {
    "class": "actual",
    "provenance": "observed daily demand mean over active days - actual"
  },
  "lead_time_demand_units": {
    "class": "estimated_outcome",
    "provenance": "observed demand mean x declared lead-time proxy - planning estimate"
  },
  "safety_stock_units": {
    "class": "estimated_outcome",
    "provenance": "normal-approximation formula at a declared service level - planning estimate"
  },
  "reorder_point_units": {
    "class": "estimated_outcome",
    "provenance": "lead-time demand + safety stock - planning estimate"
  },
  "list_size": {
    "class": "actual",
    "provenance": "observed customers matching the eligibility rule - actual"
  },
  "conversion_rate_60d": {
    "class": "actual",
    "provenance": "observed 60-day conversion in the eligible population - association only"
  },
  "revenue_60d_total_brl": {
    "class": "actual",
    "provenance": "observed revenue in the 60-day window - actual"
  },
  "conversion_ci95.low": {
    "class": "estimated_outcome",
    "provenance": "lower bound of the confidence interval around the observed rate - interval estimate"
  },
  "conversion_ci95.high": {
    "class": "estimated_outcome",
    "provenance": "upper bound of the confidence interval around the observed rate - interval estimate"
  }
}`;

export const EXCLUDED_NUMERIC_JSON = `{
  "segment_id": "dimension (customer segment label), not a metric",
  "conversion_ci95.level": "declared confidence level parameter, not a metric"
}`;

const CLASSES = JSON.parse(METRIC_CLASSES_JSON) as Record<
  string,
  { class: string; provenance: string }
>;
const EXCLUDED = JSON.parse(EXCLUDED_NUMERIC_JSON) as Record<string, string>;

/** Display labels; "unclassified" can only appear if unified.py grows a
 * metric before this map is updated — labelled, never guessed. */
export const CLASS_LABELS: Record<string, string> = {
  actual: "Actual (observed)",
  model_prediction: "Model prediction",
  estimated_outcome: "Estimated outcome",
  unclassified: "Unclassified (not declared)",
};

/** unified.priority_band: high >= 0.75, medium >= 0.25, low < 0.25,
 * unranked when the percentile is null. Within-engine ordering only. */
export function priorityBand(percentile: number | null): Band {
  if (percentile === null) return "unranked";
  if (percentile >= 0.75) return "high";
  if (percentile >= 0.25) return "medium";
  return "low";
}

/** Display rounding: %.6g (6 significant digits), integers kept exact. */
export function formatNumber(v: unknown): string {
  if (v === null || v === undefined || v === "") return "\u2013";
  if (typeof v !== "number") return String(v);
  if (!isFinite(v)) return String(v);
  if (Number.isInteger(v)) return String(v);
  return String(Number(v.toPrecision(6)));
}

/** "discount_10pct" -> "Discount 10pct". */
export function prettyAction(s: string): string {
  return s
    .split("_")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

/** Field access for filters: segment lives in supporting_metrics, the
 * product facet in target_entity — everything else is top-level. */
export function fieldValue(r: Recommendation, key: string): string {
  let v: unknown;
  if (key === "segment_name") {
    v = r.supporting_metrics.segment_name;
  } else if (key === "product_category") {
    v =
      r.target_entity.entity_type === "product_category"
        ? r.target_entity.entity_id
        : "";
  } else {
    v = (r as unknown as Record<string, unknown>)[key];
  }
  return v === null || v === undefined ? "" : String(v);
}

export interface Filters {
  source_engine?: string;
  recommendation_type?: string;
  segment_name?: string;
  product_category?: string;
  priority_band?: string;
}

/** Transparent client-side filters; empty/missing = no filter. */
export function filterRecords(records: Recommendation[], filters: Filters): Recommendation[] {
  const f = filters;
  return records.filter((r) => {
    if (f.source_engine && r.source_engine !== f.source_engine) return false;
    if (f.recommendation_type && r.recommendation_type !== f.recommendation_type) {
      return false;
    }
    if (f.segment_name && fieldValue(r, "segment_name") !== f.segment_name) return false;
    if (f.product_category && fieldValue(r, "product_category") !== f.product_category) {
      return false;
    }
    if (f.priority_band && priorityBand(r.priority.priority_percentile) !== f.priority_band) {
      return false;
    }
    return true;
  });
}

/** Sorted unique facet values ("" kept — it means "no value"). */
export function facetValues(records: Recommendation[], key: string): string[] {
  const seen = new Set<string>();
  for (const r of records) seen.add(fieldValue(r, key));
  return [...seen].sort();
}

export interface ClassifiedMetric {
  name: string;
  cls: string;
  value: number;
}

/** Flatten numeric leaves into declared-class metrics (mirrors
 * unified.classify_metrics): bools are flags, strings/lists are context,
 * excluded numerics are declared-not-dropped. An unknown numeric is
 * labelled "unclassified" instead of raising — the page must not crash
 * (the Python side fails the export first, so this is belt-and-braces). */
export function classifyMetrics(sm: Record<string, unknown>): ClassifiedMetric[] {
  const out: ClassifiedMetric[] = [];
  const walk = (prefix: string, value: unknown): void => {
    if (typeof value === "boolean") return;
    if (typeof value === "number") {
      if (Object.prototype.hasOwnProperty.call(EXCLUDED, prefix)) return;
      const entry = CLASSES[prefix];
      out.push({
        name: prefix,
        cls: entry === undefined ? "unclassified" : entry.class,
        value,
      });
      return;
    }
    if (value !== null && typeof value === "object") {
      for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
        walk(prefix === "" ? key : `${prefix}.${key}`, child);
      }
    }
  };
  walk("", sm);
  return out;
}

/** Declared provenance for a metric name ("" when not declared). */
export function metricProvenance(name: string): string {
  return CLASSES[name] === undefined ? "" : CLASSES[name].provenance;
}

/** Counts per metric class over the classified metric rows of records. */
export function classCounts(records: Recommendation[]): Record<string, number> {
  const counts: Record<string, number> = {
    actual: 0,
    model_prediction: 0,
    estimated_outcome: 0,
    unclassified: 0,
  };
  for (const r of records) {
    for (const m of classifyMetrics(r.supporting_metrics)) {
      counts[m.cls] = (counts[m.cls] ?? 0) + 1;
    }
  }
  return counts;
}

/** Short business-impact text; every wording states what kind of number it is. */
export function impactText(r: Recommendation): string {
  const m = r.supporting_metrics;
  if (typeof m.expected_benefit_brl === "number") {
    return `Est. benefit: ${formatNumber(m.expected_benefit_brl)} BRL (declared projection)`;
  }
  if (typeof m.revenue_at_risk_brl === "number") {
    return `Rev. at risk: ${formatNumber(m.revenue_at_risk_brl)} BRL (observed history)`;
  }
  if (typeof m.list_size === "number") {
    return `Population: ${formatNumber(m.list_size)} customers (no economic rank)`;
  }
  if (typeof m.reorder_point_units === "number") {
    return `Plan: reorder point ${formatNumber(m.reorder_point_units)} units (no cost data)`;
  }
  return "\u2013";
}

/** First `limit` metric chips as [{label, cls, name}] for a record. */
export function metricChips(
  r: Recommendation,
  limit: number,
): { label: string; cls: string; name: string }[] {
  const metrics = classifyMetrics(r.supporting_metrics);
  const out: { label: string; cls: string; name: string }[] = [];
  for (let i = 0; i < metrics.length && i < limit; i += 1) {
    out.push({
      label: `${metrics[i].name.replace(/[._]/g, " ")} ${formatNumber(metrics[i].value)}`,
      cls: metrics[i].cls,
      name: metrics[i].name,
    });
  }
  if (metrics.length > limit) {
    out.push({ label: `+${metrics.length - limit} more`, cls: "", name: "" });
  }
  return out;
}
