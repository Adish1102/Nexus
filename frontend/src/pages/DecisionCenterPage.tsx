import { useEffect, useMemo, useState } from "react";
import { apiGet, ApiError } from "../api/client";
import { formatInt } from "../lib/format";
import {
  CLASS_LABELS,
  classifyMetrics,
  classCounts,
  facetValues,
  filterRecords,
  formatNumber,
  impactText,
  metricChips,
  metricProvenance,
  prettyAction,
  priorityBand,
  type Band,
  type Recommendation,
} from "../lib/decisions";

/**
 * Decision center (Task 7.11): the React version of the Phase-6 static
 * dashboards/decision_center.html over the same P4 records, now streamed
 * from GET /api/v1/recommendations instead of the generated data file.
 *
 * The honesty layer is shared with the static one through lib/decisions.ts:
 * declared metric classes only, %.6g display rounding, priority bands are
 * within-engine ordering, every figure comes from the API.
 */

interface Summary {
  summary: {
    total_recommendations: number;
    ranked: number;
    by_source: Record<string, number>;
    by_type: Record<string, number>;
    unranked_population_strategies: number;
  };
}

interface CatalogueEntry {
  engine: string;
  artefact: string;
  sha256: string;
  counts: Record<string, number>;
}

interface Catalogue {
  decisions: CatalogueEntry[];
}

interface RecPage {
  total: number;
  returned: number;
  items: Recommendation[];
}

const PAGE_SIZE = 200; // same display window as the static center
const BAND_ORDER: Band[] = ["high", "medium", "low", "unranked"];

function describe(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 401) return "Authentication required (401).";
    if (error.status === 403) return "Not permitted (403).";
    if (error.status === 503) return "Decision engine unavailable (503).";
    return `Request failed (${error.status}): ${error.message}`;
  }
  return error instanceof Error ? error.message : String(error);
}

export default function DecisionCenterPage() {
  const [summary, setSummary] = useState<Summary | null>(null);
  const [catalogue, setCatalogue] = useState<Catalogue | null>(null);
  const [records, setRecords] = useState<Recommendation[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [source, setSource] = useState("");
  const [type, setType] = useState("");
  const [segment, setSegment] = useState("");
  const [band, setBand] = useState("");
  const [page, setPage] = useState(0);
  const [openId, setOpenId] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const offsets = [0, 1000, 2000];
    Promise.all([
      apiGet<Summary>("/api/v1/summary"),
      apiGet<Catalogue>("/api/v1/decisions"),
      ...offsets.map((offset) =>
        apiGet<RecPage>(`/api/v1/recommendations?limit=1000&offset=${offset}`),
      ),
    ])
      .then(([sum, cat, ...pages]) => {
        if (cancelled) return;
        setSummary(sum);
        setCatalogue(cat);
        setRecords(pages.flatMap((p) => p.items));
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(describe(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const filtered = useMemo(
    () =>
      filterRecords(records, {
        source_engine: source,
        recommendation_type: type,
        segment_name: segment,
        priority_band: band,
      }),
    [records, source, type, segment, band],
  );

  // facets over the loaded set (not the filtered set) — like the static one
  const facets = useMemo(
    () => ({
      source: facetValues(records, "source_engine"),
      type: facetValues(records, "recommendation_type"),
      segment: facetValues(records, "segment_name").filter((v) => v !== ""),
    }),
    [records],
  );

  const counts = useMemo(() => classCounts(filtered), [filtered]);
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, pages - 1);
  const window_ = filtered.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);
  const open = openId === null ? null : records.find((r) => r.recommendation_id === openId) ?? null;

  if (error !== null) {
    return (
      <section>
        <h1>Decision center</h1>
        <p className="error">{error}</p>
      </section>
    );
  }

  if (summary === null || catalogue === null || records.length === 0) {
    return (
      <section>
        <h1>Decision center</h1>
        <p>Loading recommendations…</p>
      </section>
    );
  }

  return (
    <section>
      <h1>Decision center</h1>
      <p className="lede">
        {formatInt(summary.summary.total_recommendations)} recommendations from the
        retention, inventory and campaign engines — advice only, a human decides.
      </p>

      <div className="cards">
        <div className="card">
          <h2>Ranked</h2>
          <p className="kpi-value">{formatInt(summary.summary.ranked)}</p>
          <p className="kpi-sub">priority percentile present</p>
        </div>
        <div className="card">
          <h2>Unranked</h2>
          <p className="kpi-value">
            {formatInt(summary.summary.unranked_population_strategies)}
          </p>
          <p className="kpi-sub">population strategies, no economic rank</p>
        </div>
        {Object.entries(summary.summary.by_source).map(([name, n]) => (
          <div className="card" key={name}>
            <h2>{prettyAction(name)}</h2>
            <p className="kpi-value">{formatInt(n)}</p>
            <p className="kpi-sub">source engine</p>
          </div>
        ))}
      </div>

      <p>
        {catalogue.decisions.map((entry) => (
          <span className="chip" key={entry.engine}>
            {entry.engine}: {entry.sha256.slice(0, 12)}…
          </span>
        ))}
      </p>

      <div className="section">
        <h2>Filters</h2>
        <div className="filters">
          <label>
            Source
            <select value={source} onChange={(e) => { setSource(e.target.value); setPage(0); }}>
              <option value="">all</option>
              {facets.source.map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </label>
          <label>
            Type
            <select value={type} onChange={(e) => { setType(e.target.value); setPage(0); }}>
              <option value="">all</option>
              {facets.type.map((v) => (
                <option key={v} value={v}>{prettyAction(v)}</option>
              ))}
            </select>
          </label>
          <label>
            Segment
            <select value={segment} onChange={(e) => { setSegment(e.target.value); setPage(0); }}>
              <option value="">all</option>
              {facets.segment.map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </label>
          <label>
            Priority band
            <select value={band} onChange={(e) => { setBand(e.target.value); setPage(0); }}>
              <option value="">all</option>
              {BAND_ORDER.map((b) => (
                <option key={b} value={b}>{b}</option>
              ))}
            </select>
          </label>
        </div>

        <p className="kpi-sub">
          showing {formatInt(window_.length)} of {formatInt(filtered.length)} filtered
          ({formatInt(records.length)} loaded) · metric classes in view:{" "}
          {(["actual", "model_prediction", "estimated_outcome", "unclassified"] as const).map(
            (cls) => (
              <span className={`chip cls-${cls}`} key={cls}>
                {CLASS_LABELS[cls]}: {counts[cls] ?? 0}
              </span>
            ),
          )}
        </p>

        <table className="table">
          <thead>
            <tr>
              <th>#</th>
              <th>Engine</th>
              <th>Action</th>
              <th>Target</th>
              <th>Band</th>
              <th>Impact (kind stated)</th>
              <th>Metrics</th>
            </tr>
          </thead>
          <tbody>
            {window_.map((r) => {
              const b = priorityBand(r.priority.priority_percentile);
              return (
                <tr
                  key={r.recommendation_id}
                  onClick={() => setOpenId(r.recommendation_id)}
                >
                  <td>{r.global_rank > 0 ? r.global_rank : "—"}</td>
                  <td>{r.source_engine}</td>
                  <td>{prettyAction(r.recommendation_type)}</td>
                  <td>{r.target_entity.entity_id}</td>
                  <td>
                    <span className={`band band-${b}`}>{b}</span>
                  </td>
                  <td>{impactText(r)}</td>
                  <td>
                    {metricChips(r, 3).map((m) => (
                      <span
                        className={m.cls === "" ? "chip" : `chip cls-${m.cls}`}
                        key={m.label}
                        title={m.cls === "" ? "" : metricProvenance(m.name)}
                      >
                        {m.label}
                      </span>
                    ))}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>

        <p className="kpi-sub">
          <button
            type="button"
            className="button"
            disabled={safePage === 0}
            onClick={() => setPage(safePage - 1)}
          >
            Previous
          </button>{" "}
          page {safePage + 1} of {pages}{" "}
          <button
            type="button"
            className="button"
            disabled={safePage >= pages - 1}
            onClick={() => setPage(safePage + 1)}
          >
            Next
          </button>
        </p>
      </div>

      {open !== null && (
        <div className="section detail">
          <h2>
            {prettyAction(open.recommendation_type)} · {open.target_entity.entity_id}
          </h2>
          <p className="kpi-sub">
            engine {open.source_engine} · rank {open.global_rank} · source rank{" "}
            {open.priority.source_rank} ({open.priority.source_basis}) ·{" "}
            {open.priority.percentile_note}
          </p>
          <p>{open.reasoning}</p>
          <p className="kpi-sub">
            uncertainty: {open.uncertainty}
          </p>
          <ul className="honesty">
            {open.assumptions.map((a) => (
              <li key={a}>assumption: {a}</li>
            ))}
            {open.limitations.map((l) => (
              <li key={l}>limitation: {l}</li>
            ))}
          </ul>
          <h3>Classified metrics</h3>
          <table className="table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Class</th>
                <th>Value (%.6g)</th>
                <th>Declared provenance</th>
              </tr>
            </thead>
            <tbody>
              {classifyMetrics(open.supporting_metrics).map((m) => (
                <tr key={m.name}>
                  <td>{m.name}</td>
                  <td>
                    <span className={`cls-${m.cls}`}>{CLASS_LABELS[m.cls] ?? m.cls}</span>
                  </td>
                  <td>{formatNumber(m.value)}</td>
                  <td className="kpi-sub">{metricProvenance(m.name) || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="honesty">
            Bands are within-engine ordering only; classes are declared in{" "}
            <code>unified.METRIC_CLASSES</code>, never inferred. Every number here
            is an API figure — nothing is computed in the browser.
          </p>
          <p>
            <button type="button" className="button" onClick={() => setOpenId(null)}>
              Close
            </button>
          </p>
        </div>
      )}
    </section>
  );
}
