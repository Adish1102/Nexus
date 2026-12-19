import { useEffect, useState } from "react";
import { apiGet, apiPost, ApiError } from "../api/client";
import { formatBrl, formatInt, formatPct, formatMonth } from "../lib/format";
import { parseCustomerIds, pivotCohorts, type CohortRow } from "../lib/customer";

/**
 * Customer intelligence and predictive analytics (Task 7.10): RFM segments
 * (committed evidence, read-only), retention cohorts (warehouse view) and
 * live scoring through POST /api/v1/predictions (analyst role required).
 * Every figure arrives from the API — nothing is computed or hardcoded.
 */

interface SegmentRow {
  segment: number;
  name: string;
  n: number;
  share: number;
  median_recency_days: number;
  median_frequency: number;
  median_monetary_brl: number;
  total_revenue_brl: number;
  revenue_share: number;
  repeat_share: number;
}

interface Segments {
  chosen_k: number;
  population: {
    customers?: number;
    orders_used?: number;
    note?: string;
  };
  segments: SegmentRow[];
  limitations: string[];
  artefact_sha256: string;
  dataset_period: string;
}

interface CohortsPage {
  total: number;
  items: CohortRow[];
}

interface Prediction {
  customer_id: string;
  churn: {
    p_reorder_raw: number;
    p_reorder_calibrated: number;
    churn_risk: number;
    threshold: number;
    predicted_reorder: boolean;
  };
  value: {
    value_pred_60d_brl: number;
    expected_revenue_60d_brl: number;
    decile: number;
  };
  segment: { segment_id: number; segment_name: string };
  profile: {
    recency_days: number;
    frequency_orders: number;
    monetary_total_brl: number;
  };
}

interface Predictions {
  snapshot: string;
  bundle_shas: Record<string, string>;
  requested: number;
  scored: number;
  not_found: string[];
  predictions: Prediction[];
}

function describe(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 401) {
      return "Authentication required (401): no valid session token is present.";
    }
    if (error.status === 403) {
      return "Scoring requires the analyst role (403): this session is read-only.";
    }
    if (error.status === 503) {
      return "Scoring unavailable (503): models or warehouse not reachable.";
    }
    return `Request failed (${error.status}): ${error.message}`;
  }
  return error instanceof Error ? error.message : String(error);
}

export default function CustomersPage() {
  const [segments, setSegments] = useState<Segments | null>(null);
  const [cohorts, setCohorts] = useState<{ total: number; lines: ReturnType<typeof pivotCohorts> } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [idText, setIdText] = useState("");
  const [busy, setBusy] = useState(false);
  const [scoreError, setScoreError] = useState<string | null>(null);
  const [result, setResult] = useState<Predictions | null>(null);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      apiGet<Segments>("/api/v1/customers/segments"),
      apiGet<CohortsPage>("/api/v1/analytics/customers?max_months_since=3&limit=1000"),
    ])
      .then(([seg, coh]) => {
        if (cancelled) return;
        setSegments(seg);
        setCohorts({ total: coh.total, lines: pivotCohorts(coh.items) });
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(describe(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  async function score(): Promise<void> {
    const ids = parseCustomerIds(idText);
    if (ids.length === 0) {
      setScoreError("Enter at least one customer id (comma or newline separated).");
      return;
    }
    setBusy(true);
    setScoreError(null);
    try {
      const payload = await apiPost<Predictions>("/api/v1/predictions", {
        customer_ids: ids,
      });
      setResult(payload);
    } catch (err: unknown) {
      setResult(null);
      setScoreError(describe(err));
    } finally {
      setBusy(false);
    }
  }

  if (error !== null) {
    return (
      <section>
        <h1>Customer intelligence</h1>
        <p className="error">{error}</p>
      </section>
    );
  }

  if (segments === null || cohorts === null) {
    return (
      <section>
        <h1>Customer intelligence</h1>
        <p>Loading segments and cohorts…</p>
      </section>
    );
  }

  return (
    <section>
      <h1>Customer intelligence</h1>
      <p className="lede">
        RFM segmentation, retention cohorts and live model scoring — advice only,
        a human decides.
      </p>

      <div className="section">
        <h2>RFM segments (k = {segments.chosen_k})</h2>
        <div className="cards">
          {segments.segments.map((s) => (
            <div className="card" key={s.segment}>
              <h2>{s.name}</h2>
              <p className="kpi-value">{formatInt(s.n)}</p>
              <p className="kpi-sub">
                {formatPct(s.share * 100, 2)} of customers ·{" "}
                {formatPct(s.revenue_share * 100, 2)} of revenue
              </p>
              <p className="kpi-sub">
                median R {s.median_recency_days.toFixed(0)} d · F{" "}
                {s.median_frequency.toFixed(1)} · M {formatBrl(s.median_monetary_brl)}
              </p>
              <p className="kpi-sub">
                revenue {formatBrl(s.total_revenue_brl)} · repeat share{" "}
                {formatPct(s.repeat_share * 100, 1)}
              </p>
            </div>
          ))}
        </div>
        <p className="kpi-sub">
          population {formatInt(segments.population.customers ?? 0)} customers from{" "}
          {formatInt(segments.population.orders_used ?? 0)} orders ·{" "}
          {segments.dataset_period} · artefact sha {segments.artefact_sha256.slice(0, 16)}…
        </p>
        <p className="kpi-sub">{segments.population.note ?? ""}</p>
        <ul className="honesty">
          {segments.limitations.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </div>

      <div className="section">
        <h2>Retention cohorts (first {cohorts.lines.length} cohorts)</h2>
        <table className="table">
          <thead>
            <tr>
              <th>Cohort</th>
              <th>Customers</th>
              <th>M0</th>
              <th>M1</th>
              <th>M2</th>
              <th>M3</th>
            </tr>
          </thead>
          <tbody>
            {cohorts.lines.map((line) => (
              <tr key={line.cohort_month}>
                <td>{formatMonth(line.cohort_month)}</td>
                <td>{formatInt(line.cohort_size)}</td>
                {[0, 1, 2, 3].map((m) => (
                  <td key={m}>
                    {line.retention[m] === undefined
                      ? "—"
                      : formatPct(line.retention[m], 1)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="kpi-sub">
          {formatInt(cohorts.total)} cohort-month rows from the warehouse view;
          month 0 is always 100% (first orders), later months are observed
          reorders only.
        </p>
      </div>

      <div className="section">
        <h2>Score customers</h2>
        <p className="kpi-sub">
          Paste customer ids (comma or newline separated, up to 500 per batch).
          Scoring needs an analyst or admin session — viewer is read-only.
          Unknown ids are reported, never imputed.
        </p>
        <textarea
          value={idText}
          onChange={(event) => setIdText(event.target.value)}
          placeholder="7b0eaf68a16e4808e5388c67345033c9, …"
          aria-label="customer ids"
        />
        <p>
          <button
            type="button"
            className="button"
            disabled={busy}
            onClick={() => {
              void score();
            }}
          >
            {busy ? "Scoring…" : "Score customers"}
          </button>
        </p>
        {scoreError !== null && <p className="error">{scoreError}</p>}
        {result !== null && (
          <div>
            <p className="kpi-sub">
              requested {result.requested} · scored {result.scored} · snapshot{" "}
              {result.snapshot}
              {result.not_found.length > 0 && (
                <>
                  {" "}
                  · not found (never imputed):{" "}
                  <strong>{result.not_found.join(", ")}</strong>
                </>
              )}
            </p>
            <p>
              {Object.entries(result.bundle_shas).map(([name, sha]) => (
                <span className="chip" key={name}>
                  {name}: {sha.slice(0, 12)}…
                </span>
              ))}
            </p>
            <table className="table">
              <thead>
                <tr>
                  <th>Customer</th>
                  <th>Churn risk</th>
                  <th>Prediction</th>
                  <th>Threshold</th>
                  <th>CLV 60d</th>
                  <th>Exp. revenue 60d</th>
                  <th>Decile</th>
                  <th>Segment</th>
                  <th>Profile R/F/M</th>
                </tr>
              </thead>
              <tbody>
                {result.predictions.map((p) => (
                  <tr key={p.customer_id}>
                    <td>{p.customer_id.slice(0, 12)}…</td>
                    <td>{formatPct(p.churn.churn_risk * 100, 1)}</td>
                    <td>
                      {p.churn.predicted_reorder
                        ? "predicted reorder"
                        : "predicted churn"}
                    </td>
                    <td>{formatPct(p.churn.threshold * 100, 1)}</td>
                    <td>{formatBrl(p.value.value_pred_60d_brl)}</td>
                    <td>{formatBrl(p.value.expected_revenue_60d_brl)}</td>
                    <td>{p.value.decile}</td>
                    <td>{p.segment.segment_name}</td>
                    <td>
                      {p.profile.recency_days} / {p.profile.frequency_orders} /{" "}
                      {formatBrl(p.profile.monetary_total_brl)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="honesty">
              Churn risk = 1 − calibrated reorder probability; the prediction
              flag compares it with the bundle threshold. CLV is the model's
              60-day value estimate, expected revenue applies the hurdle rate —
              both are model outputs, not observed facts.
            </p>
          </div>
        )}
      </div>
    </section>
  );
}
