import { useEffect, useState } from "react";
import { apiGet, ApiError } from "../api/client";

interface Health {
  status: string;
  artefact_present: boolean;
}

interface Ready {
  status: string;
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/**
 * Setup landing page (Task 7.8): proves the app can reach the API through
 * the dev proxy / mounted SPA. The real dashboards arrive in 7.9–7.11.
 */
export default function HomePage() {
  const [health, setHealth] = useState<Health | null>(null);
  const [ready, setReady] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    apiGet<Health>("/health")
      .then((result) => {
        if (!cancelled) setHealth(result);
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(messageOf(err));
      });
    apiGet<Ready>("/health/ready")
      .then((result) => {
        if (!cancelled) setReady(result.status);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        // 503 = degraded (a probe answer, not a failure of the app);
        // anything else (backend down) is surfaced as an error.
        setReady(err instanceof ApiError && err.status === 503 ? "degraded" : null);
        if (!(err instanceof ApiError)) setError(messageOf(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <section>
      <h1>Welcome to NEXUS</h1>
      <p className="lede">
        Enterprise decision intelligence: analytics, predictive models and a ranked
        recommendation stream — advice only, a human decides.
      </p>
      {error !== null && <p className="error">Backend unreachable: {error}</p>}
      <div className="cards">
        <div className="card">
          <h2>API liveness</h2>
          <p>{health === null ? "…" : `status: ${health.status}`}</p>
          <p>
            {health === null
              ? ""
              : `artefact present: ${health.artefact_present ? "yes" : "no — run the Phase-6 CLIs"}`}
          </p>
        </div>
        <div className="card">
          <h2>Readiness</h2>
          <p>{ready === null ? (error === null ? "…" : "unavailable") : `status: ${ready}`}</p>
        </div>
        <div className="card">
          <h2>Explore</h2>
          <p>
            <a href="/docs">Interactive API docs</a>
            <br />
            <a href="/openapi.json">OpenAPI schema</a>
          </p>
        </div>
      </div>
    </section>
  );
}
