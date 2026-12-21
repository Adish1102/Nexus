import { useState } from "react";
import { apiGet, apiPostRaw, ApiError } from "../api/client";
import {
  cellText,
  citation,
  detailOf,
  excerpt,
  isAskState,
  provenance,
  routeLabel,
  type AskSqlResult,
  type AskState,
} from "../lib/ask";

/**
 * The ask page (Task 8.7): a question goes to POST /api/v1/ai/ask
 * (analyst role required) and the rendered route, evidence, SQL result and
 * answer all come from the state the server returns — nothing is computed
 * or hardcoded here (Rule 11), and an offline answer always carries its
 * provider disclosure (Rule 4). Optional explicit SQL bypasses routing;
 * the server's guardrails still apply.
 */

interface SchemaInfo {
  rendered: string;
  tables: number;
  schemas: string[];
}

function describe(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 401) {
      return "Authentication required (401): no valid session token is present.";
    }
    if (error.status === 403) {
      return "Asking requires the analyst role (403): this session is read-only.";
    }
    if (error.status === 503) {
      return "Schema unavailable (503): warehouse not reachable.";
    }
    return `Request failed (${error.status}): ${error.message}`;
  }
  return error instanceof Error ? error.message : String(error);
}

export default function AskPage() {
  const [question, setQuestion] = useState("");
  const [sql, setSql] = useState("");
  const [busy, setBusy] = useState(false);
  const [state, setState] = useState<AskState | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const [schema, setSchema] = useState<SchemaInfo | null>(null);
  const [schemaError, setSchemaError] = useState<string | null>(null);
  const [schemaBusy, setSchemaBusy] = useState(false);

  async function ask(): Promise<void> {
    const trimmed = question.trim();
    if (trimmed.length === 0) {
      setFailure("Enter a question first — the pipeline refuses empty input.");
      return;
    }
    setBusy(true);
    setFailure(null);
    setState(null);
    try {
      const payload =
        sql.trim().length > 0 ? { question: trimmed, sql: sql.trim() } : { question: trimmed };
      const res = await apiPostRaw("/api/v1/ai/ask", payload);
      if (isAskState(res.body)) {
        // 200 answer/refusal AND 400/503 failure both arrive as the state
        setState(res.body);
        if (res.status !== 200 && !res.body.error) {
          setFailure(`Ask failed (${res.status}).`);
        }
      } else if (res.status === 401) {
        setFailure("Authentication required (401): no valid session token is present.");
      } else if (res.status === 403) {
        setFailure("Asking requires the analyst role (403): this session is read-only.");
      } else if (res.status === 422) {
        setFailure("Invalid request (422): question is capped at 4,000 characters.");
      } else {
        setFailure(`Ask failed (${res.status}): ${detailOf(res.body)}`);
      }
    } catch (err: unknown) {
      setFailure(describe(err));
    } finally {
      setBusy(false);
    }
  }

  async function loadSchema(): Promise<void> {
    setSchemaBusy(true);
    setSchemaError(null);
    try {
      setSchema(await apiGet<SchemaInfo>("/api/v1/ai/schema"));
    } catch (err: unknown) {
      setSchemaError(describe(err));
    } finally {
      setSchemaBusy(false);
    }
  }

  return (
    <section>
      <h1>Ask NEXUS</h1>
      <p className="lede">
        Question in, evidence out — advice only, a human decides.
      </p>

      <div className="section">
        <h2>Ask a question</h2>
        <p className="kpi-sub">
          The pipeline routes your question to guarded SQL or to the committed
          knowledge base, then answers from the evidence alone. Asking needs an
          analyst or admin session — viewer is read-only.
        </p>
        <textarea
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Which categories are at stockout risk?"
          aria-label="question"
        />
        <p className="kpi-sub">
          Optional: paste a SELECT to execute it directly (bypasses routing;
          the read-only guardrails still apply).
        </p>
        <textarea
          value={sql}
          onChange={(event) => setSql(event.target.value)}
          placeholder="SELECT …"
          aria-label="explicit SQL"
        />
        <p>
          <button
            type="button"
            className="button"
            disabled={busy}
            onClick={() => {
              void ask();
            }}
          >
            {busy ? "Asking…" : "Ask"}
          </button>
          <button
            type="button"
            className="button"
            disabled={schemaBusy}
            onClick={() => {
              void loadSchema();
            }}
          >
            {schemaBusy ? "Loading schema…" : "Show readable schema"}
          </button>
        </p>
        {failure !== null && <p className="error">{failure}</p>}

        {schema !== null && (
          <div>
            <p className="kpi-sub">
              {schema.tables} readable tables · schemas:{" "}
              {schema.schemas.join(", ") || "none"} — privilege-derived, the
              warehouse role sees exactly this catalog.
            </p>
            <pre>{schema.rendered}</pre>
          </div>
        )}
        {schemaError !== null && <p className="error">{schemaError}</p>}
      </div>

      {state !== null && (
        <div className="section">
          <h2>Answer</h2>
          <p>
            <span className="chip">{routeLabel(state.route)}</span>{" "}
            {provenance(state) !== null && (
              <span className="chip">provider {provenance(state)}</span>
            )}
            {state.provider === "offline" && (
              <span className="chip">not generated by a model</span>
            )}
          </p>
          {state.error !== null && state.error !== undefined && (
            <p className="error">{state.error}</p>
          )}
          {state.answer !== null && state.answer !== undefined && (
            <p>{state.answer}</p>
          )}

          {state.hits !== null && state.hits !== undefined && state.hits.length > 0 && (
            <div>
              <h3>Evidence ({state.hits.length} chunks)</h3>
              <table className="table">
                <thead>
                  <tr>
                    <th>Citation</th>
                    <th>Score</th>
                    <th>Excerpt</th>
                  </tr>
                </thead>
                <tbody>
                  {state.hits.map((hit) => (
                    <tr key={hit.chunk_id}>
                      <td>{citation(hit)}</td>
                      <td>{hit.score.toFixed(4)}</td>
                      <td>{excerpt(hit.text)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {state.result !== null && state.result !== undefined && (
            <div>
              <h3>SQL result ({state.result.row_count} rows)</h3>
              <p className="kpi-sub">
                <code>{state.result.sql}</code>
              </p>
              <SqlTable result={state.result} />
            </div>
          )}

          <p className="honesty">
            Evidence-bounded answers only — the pipeline never invents numbers;
            advice only, a human decides.
          </p>
        </div>
      )}
    </section>
  );
}

function SqlTable({ result }: { result: AskSqlResult }) {
  if (result.rows.length === 0) {
    return <p className="kpi-sub">The query returned no rows.</p>;
  }
  return (
    <table className="table">
      <thead>
        <tr>
          {result.columns.map((column) => (
            <th key={column}>{column}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {result.rows.map((row, rowIndex) => (
          <tr key={rowIndex}>
            {row.map((cell, cellIndex) => (
              <td key={cellIndex}>{cellText(cell)}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
