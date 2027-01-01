import { useEffect, useState } from "react";
import { apiGet, ApiError } from "../api/client";
import { cellText } from "../lib/ask";
import { formatInt } from "../lib/format";
import {
  DEFAULT_LIMIT,
  LIMIT_OPTIONS,
  MAX_DEPTH,
  encodeId,
  primaryLabel,
  propRows,
  sortedCounts,
  sortedKeys,
  titleOf,
} from "../lib/graph";

/**
 * Graph explorer (Task 9.6): the five read-only GETs of ADR-049 rendered
 * as one page — stats overview, label browse, node detail with one-hop
 * adjacency, and a bounded path finder. Labels and relationship types come
 * from /graph/stats at runtime (never typed into the page), ids travel
 * percent-encoded (`#` → %23, ADR-049), and every failure renders the
 * server's own detail — this page never sends Cypher (ADR-048/049).
 */

interface GraphStats {
  nodes: Record<string, number>;
  relationships: Record<string, number>;
}

interface GraphNode {
  id: string | number;
  labels: string[];
  properties: Record<string, unknown>;
}

interface GraphNodeList {
  nodes: GraphNode[];
  row_count: number;
}

interface NeighbourRow {
  relationship: string;
  id: string | number;
  labels: string[];
  properties: Record<string, unknown>;
}

interface NeighbourResponse {
  node: GraphNode;
  neighbours: NeighbourRow[];
  row_count: number;
}

interface PathNode {
  id: string | number;
  labels: string[];
}

interface GraphPath {
  nodes: PathNode[];
  relationships: string[];
  length: number;
}

type Direction = "both" | "out" | "in";

function describe(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 401) {
      return "Authentication required (401): no valid session token is present.";
    }
    if (error.status === 400) {
      // the guard's own detail lists the allowed labels/types — never
      // reproduced here, so the page cannot drift from the server
      return `Guard rejected the request (400): ${error.message}`;
    }
    if (error.status === 404) {
      return `Not found (404): ${error.message}`;
    }
    if (error.status === 422) {
      return `Parameter out of range (422): ${error.message}`;
    }
    if (error.status === 503) {
      return "Graph store unavailable (503): retry once it is back.";
    }
    return `Request failed (${error.status}): ${error.message}`;
  }
  return error instanceof Error ? error.message : String(error);
}

export default function GraphPage() {
  const [stats, setStats] = useState<GraphStats | null>(null);
  const [statsError, setStatsError] = useState<string | null>(null);

  const [label, setLabel] = useState<string | null>(null);
  const [limit, setLimit] = useState<number>(DEFAULT_LIMIT);
  const [browse, setBrowse] = useState<GraphNodeList | null>(null);
  const [browseError, setBrowseError] = useState<string | null>(null);

  const [selected, setSelected] = useState<{ id: string; label: string | null } | null>(null);
  const [jumpId, setJumpId] = useState("");
  const [jumpLabel, setJumpLabel] = useState("");
  const [detail, setDetail] = useState<GraphNode | null>(null);
  const [adjacency, setAdjacency] = useState<NeighbourResponse | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [relFilter, setRelFilter] = useState("");
  const [direction, setDirection] = useState<Direction>("both");

  const [startId, setStartId] = useState("");
  const [startLabel, setStartLabel] = useState("");
  const [endId, setEndId] = useState("");
  const [endLabel, setEndLabel] = useState("");
  const [pathRel, setPathRel] = useState("");
  const [depth, setDepth] = useState<number>(MAX_DEPTH);
  const [graphPath, setGraphPath] = useState<GraphPath | null>(null);
  const [pathError, setPathError] = useState<string | null>(null);
  const [pathBusy, setPathBusy] = useState(false);

  // stats arrive first: they also seed the label/type pickers, so the page
  // never carries a hardcoded copy of the nine labels or nine rel types
  useEffect(() => {
    let cancelled = false;
    apiGet<GraphStats>("/api/v1/graph/stats")
      .then((response) => {
        if (cancelled) return;
        setStats(response);
        setLabel((current) => current ?? sortedKeys(response.nodes)[0] ?? null);
      })
      .catch((err: unknown) => {
        if (!cancelled) setStatsError(describe(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (label === null) return;
    let cancelled = false;
    setBrowse(null);
    setBrowseError(null);
    apiGet<GraphNodeList>(
      `/api/v1/graph/nodes?label=${encodeURIComponent(label)}&limit=${limit}`,
    )
      .then((response) => {
        if (!cancelled) setBrowse(response);
      })
      .catch((err: unknown) => {
        if (!cancelled) setBrowseError(describe(err));
      });
    return () => {
      cancelled = true;
    };
  }, [label, limit]);

  // one selection = the node itself plus its adjacency (two fixed GETs);
  // filters re-run both so props and neighbours always agree
  useEffect(() => {
    if (selected === null) {
      setDetail(null);
      setAdjacency(null);
      return;
    }
    let cancelled = false;
    setDetail(null);
    setAdjacency(null);
    setDetailError(null);
    const id = encodeId(selected.id);
    const labelParam = selected.label === null ? "" : `&label=${encodeURIComponent(selected.label)}`;
    const nodeQuery = selected.label === null ? "" : `?label=${encodeURIComponent(selected.label)}`;
    const neighbourQuery =
      `?direction=${direction}&limit=${limit}` +
      (relFilter === "" ? "" : `&rel_type=${encodeURIComponent(relFilter)}`) +
      labelParam;
    Promise.all([
      apiGet<GraphNode>(`/api/v1/graph/nodes/${id}${nodeQuery}`),
      apiGet<NeighbourResponse>(`/api/v1/graph/nodes/${id}/neighbours${neighbourQuery}`),
    ])
      .then(([node, adjacent]) => {
        if (cancelled) return;
        setDetail(node);
        setAdjacency(adjacent);
      })
      .catch((err: unknown) => {
        if (!cancelled) setDetailError(describe(err));
      });
    return () => {
      cancelled = true;
    };
  }, [selected, direction, limit, relFilter]);

  function openNode(node: { id: string | number; labels: string[] }): void {
    setSelected({
      id: String(node.id),
      label: node.labels.length > 0 ? primaryLabel(node.labels) : null,
    });
  }

  async function findPath(): Promise<void> {
    if (startId.trim().length === 0 || endId.trim().length === 0) {
      setPathError("Enter both node ids — the path finder refuses empty endpoints.");
      return;
    }
    setPathBusy(true);
    setPathError(null);
    setGraphPath(null);
    try {
      const query =
        `?start=${encodeId(startId.trim())}&end=${encodeId(endId.trim())}&max_depth=${depth}` +
        (startLabel === "" ? "" : `&start_label=${encodeURIComponent(startLabel)}`) +
        (endLabel === "" ? "" : `&end_label=${encodeURIComponent(endLabel)}`) +
        (pathRel === "" ? "" : `&rel_type=${encodeURIComponent(pathRel)}`);
      setGraphPath(await apiGet<GraphPath>(`/api/v1/graph/path${query}`));
    } catch (err: unknown) {
      setPathError(describe(err));
    } finally {
      setPathBusy(false);
    }
  }

  const labelOptions = stats === null ? [] : sortedKeys(stats.nodes);
  const relOptions = stats === null ? [] : sortedKeys(stats.relationships);
  const nodeTotal =
    stats === null ? 0 : Object.values(stats.nodes).reduce((sum, count) => sum + count, 0);
  const relTotal =
    stats === null ? 0 : Object.values(stats.relationships).reduce((sum, count) => sum + count, 0);

  return (
    <section>
      <h1>Graph explorer</h1>
      <p className="lede">
        Browse the Olist knowledge graph — read-only, advice only, a human decides.
      </p>

      {statsError !== null && <p className="error">{statsError}</p>}
      {stats === null && statsError === null && <p>Loading graph statistics…</p>}

      {stats !== null && (
        <div className="section">
          <h2>Overview</h2>
          <p className="kpi-sub">
            Counts read from the graph at request time — nothing is hardcoded in
            this page; the pickers below take their labels and relationship
            types from these keys.
          </p>
          <div className="cards">
            <div className="card">
              <h2>Nodes</h2>
              <p className="kpi-value">{formatInt(nodeTotal)}</p>
              <p className="kpi-sub">{labelOptions.length} labels</p>
            </div>
            <div className="card">
              <h2>Relationships</h2>
              <p className="kpi-value">{formatInt(relTotal)}</p>
              <p className="kpi-sub">{relOptions.length} types</p>
            </div>
          </div>
          <table className="table">
            <thead>
              <tr>
                <th>Label</th>
                <th>Nodes</th>
              </tr>
            </thead>
            <tbody>
              {sortedCounts(stats.nodes).map(([name, count]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{formatInt(count)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <table className="table">
            <thead>
              <tr>
                <th>Relationship</th>
                <th>Count</th>
              </tr>
            </thead>
            <tbody>
              {sortedCounts(stats.relationships).map(([name, count]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{formatInt(count)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="section">
        <h2>Browse</h2>
        <div className="filters">
          <label>
            Label
            <select
              value={label ?? ""}
              onChange={(event) => setLabel(event.target.value === "" ? null : event.target.value)}
            >
              {labelOptions.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Rows
            <select
              value={limit}
              onChange={(event) => setLimit(Number(event.target.value))}
            >
              {LIMIT_OPTIONS.map((size) => (
                <option key={size} value={size}>
                  {size}
                </option>
              ))}
            </select>
          </label>
        </div>
        {browseError !== null && <p className="error">{browseError}</p>}
        {browse === null && label !== null && browseError === null && (
          <p>Loading nodes…</p>
        )}
        {browse !== null && (
          <div>
            <p className="kpi-sub">
              {browse.row_count} nodes ordered by natural id — click one to open
              its properties and adjacency.
            </p>
            <table className="table">
              <thead>
                <tr>
                  <th>Node</th>
                  <th>Labels</th>
                </tr>
              </thead>
              <tbody>
                {browse.nodes.map((node) => (
                  <tr
                    key={String(node.id)}
                    onClick={() => {
                      openNode(node);
                    }}
                  >
                    <td>
                      <code>{String(node.id)}</code>
                    </td>
                    <td>{node.labels.join(" · ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="section">
        <h2>Node detail</h2>
        <div className="filters">
          <label>
            Open by id
            <input
              value={jumpId}
              onChange={(event) => setJumpId(event.target.value)}
              placeholder="natural id"
              aria-label="node id"
            />
          </label>
          <label>
            Label
            <select value={jumpLabel} onChange={(event) => setJumpLabel(event.target.value)}>
              <option value="">any</option>
              {labelOptions.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            className="button"
            onClick={() => {
              if (jumpId.trim().length > 0) {
                setSelected({
                  id: jumpId.trim(),
                  label: jumpLabel === "" ? null : jumpLabel,
                });
              }
            }}
          >
            Open
          </button>
        </div>

        {selected !== null && (
          <div>
            <h3>{detail !== null ? titleOf(detail) : String(selected.id)}</h3>
            {detailError !== null && <p className="error">{detailError}</p>}
            {detail !== null && (
              <table className="table">
                <thead>
                  <tr>
                    <th>Property</th>
                    <th>Value</th>
                  </tr>
                </thead>
                <tbody>
                  {propRows(detail.properties).map(([key, value]) => (
                    <tr key={key}>
                      <td>{key}</td>
                      <td>{cellText(value)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}

            <h3>Adjacent nodes</h3>
            <div className="filters">
              <label>
                Relationship
                <select value={relFilter} onChange={(event) => setRelFilter(event.target.value)}>
                  <option value="">any</option>
                  {relOptions.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Direction
                <select
                  value={direction}
                  onChange={(event) => setDirection(event.target.value as Direction)}
                >
                  <option value="both">both</option>
                  <option value="out">out</option>
                  <option value="in">in</option>
                </select>
              </label>
            </div>
            {adjacency !== null && (
              <div>
                <p className="kpi-sub">
                  {adjacency.row_count} neighbours within the server's row cap —
                  click one to hop.
                </p>
                {adjacency.neighbours.length === 0 ? (
                  <p className="kpi-sub">No adjacent node matches this filter.</p>
                ) : (
                  <table className="table">
                    <thead>
                      <tr>
                        <th>Relationship</th>
                        <th>Node</th>
                        <th>Labels</th>
                      </tr>
                    </thead>
                    <tbody>
                      {adjacency.neighbours.map((row, index) => (
                        <tr
                          key={`${row.relationship}#${String(row.id)}#${index}`}
                          onClick={() => {
                            openNode(row);
                          }}
                        >
                          <td>
                            <span className="chip">{row.relationship}</span>
                          </td>
                          <td>
                            <code>{String(row.id)}</code>
                          </td>
                          <td>{row.labels.join(" · ")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="section">
        <h2>Path finder</h2>
        <p className="kpi-sub">
          Undirected shortest path between two natural ids, bounded by max
          depth — a missing endpoint or no path within the bound answers 404
          with the server's own detail, never an empty result.
        </p>
        <div className="filters">
          <label>
            Start id
            <input
              value={startId}
              onChange={(event) => setStartId(event.target.value)}
              placeholder="natural id"
              aria-label="start id"
            />
          </label>
          <label>
            Start label
            <select value={startLabel} onChange={(event) => setStartLabel(event.target.value)}>
              <option value="">any</option>
              {labelOptions.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <label>
            End id
            <input
              value={endId}
              onChange={(event) => setEndId(event.target.value)}
              placeholder="natural id"
              aria-label="end id"
            />
          </label>
          <label>
            End label
            <select value={endLabel} onChange={(event) => setEndLabel(event.target.value)}>
              <option value="">any</option>
              {labelOptions.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Relationship
            <select value={pathRel} onChange={(event) => setPathRel(event.target.value)}>
              <option value="">any</option>
              {relOptions.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Max depth
            <input
              type="number"
              min={1}
              max={MAX_DEPTH}
              value={depth}
              onChange={(event) => {
                const value = Number(event.target.value);
                if (Number.isFinite(value)) {
                  setDepth(Math.min(MAX_DEPTH, Math.max(1, Math.round(value))));
                }
              }}
              aria-label="max depth"
            />
          </label>
          <button
            type="button"
            className="button"
            disabled={pathBusy}
            onClick={() => {
              void findPath();
            }}
          >
            {pathBusy ? "Searching…" : "Find path"}
          </button>
        </div>

        {pathError !== null && <p className="error">{pathError}</p>}
        {graphPath !== null && (
          <div>
            <p>
              <span className="chip">{graphPath.length} hops</span>{" "}
              <span className="chip">
                {graphPath.relationships.length} relationships
              </span>
            </p>
            <ol>
              {graphPath.nodes.map((node, index) => (
                <li key={String(node.id)}>
                  <code>{String(node.id)}</code>{" "}
                  <span className="kpi-sub">({node.labels.join(" · ")})</span>
                  {index < graphPath.relationships.length && (
                    <span>
                      {" —"}
                      <span className="chip">{graphPath.relationships[index]}</span>
                      {"→"}
                    </span>
                  )}
                </li>
              ))}
            </ol>
          </div>
        )}
      </div>

      <p className="honesty">
        Read-only viewer access — fixed queries only: this page never sends
        Cypher, and every count and row comes from the graph at request time.
        Advice only, a human decides.
      </p>
    </section>
  );
}
