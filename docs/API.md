# NEXUS — API Reference

> Backend contract for the NEXUS Decision Intelligence Platform (Tasks 6.7–7.7 and 8.6).
> The machine-readable contract is the OpenAPI schema at `GET /openapi.json`
> (interactive docs at `/docs`); it is pinned by
> `tests/unit/test_api_openapi.py`, so this document and the schema cannot
> drift apart silently.

## Serving

```powershell
uv run python -m nexus.api        # 127.0.0.1:8000 (uvicorn)
```

All endpoints are prefixed with `/api/v1` except the two health probes.
Schema: `GET /openapi.json` · docs: `GET /docs` · redoc: `GET /redoc`.

## Authentication

Three modes, tried in this order on every protected request:

| Mode | Configuration | Principal |
|---|---|---|
| JWT | `NEXUS_JWT_SECRET` (≥ 32 chars) set | database user from `auth.users` with its role |
| Legacy shared token | `NEXUS_API_TOKEN` set | `shared_token`, role `admin` |
| Open | neither set | no principal — pre-7.6 local-dev posture |

When `NEXUS_JWT_SECRET` is configured, requests without a valid token are
rejected (**fail-closed**); with neither mechanism configured the API is
open, exactly as before Task 7.6.

```powershell
# 1. provision an operator (CLI only — there is no HTTP user-management endpoint)
uv run python -m nexus.api.user_admin create-user alice --role analyst
# 2. log in
curl -X POST http://127.0.0.1:8000/api/v1/auth/login `
     -H "Content-Type: application/json" `
     -d "{\"username\":\"alice\",\"password\":\"...\"}"
# -> {"access_token":"<jwt>","token_type":"bearer","role":"analyst","expires_in":28800}
# 3. call protected endpoints
curl http://127.0.0.1:8000/api/v1/summary -H "Authorization: Bearer <jwt>"
```

### Roles

| Role | Reads | `POST /predictions` |
|---|---|---|
| `viewer` | yes | **403** |
| `analyst` | yes | yes |
| `admin` | yes | yes (reserved for future user management) |

Passwords are stored as salted `scrypt` hashes (`scrypt$16384$8$1$…`);
login answers 401 with one indistinguishable message for unknown users and
wrong passwords, 503 while `NEXUS_JWT_SECRET` is unset or shorter than 32
characters.

## Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | public | liveness + artefact presence (byte-stable contract) |
| GET | `/health/ready` | public | readiness: artefact + database checks, 200/503 |
| POST | `/api/v1/auth/login` | public | exchange username/password for a JWT |
| GET | `/api/v1/auth/me` | any | caller principal: username, role, auth mode |
| GET | `/api/v1/summary` | viewer+ | artefact provenance, integrity flags, rules |
| GET | `/api/v1/recommendations` | viewer+ | filter/page the 2,076-record unified stream |
| GET | `/api/v1/recommendations/{recommendation_id}` | viewer+ | one record by id (`retention:customer:<id>`) |
| GET | `/api/v1/dashboard/overview` | viewer+ | executive KPI summary |
| GET | `/api/v1/analytics/sales` | viewer+ | monthly revenue trend (inclusive date window) |
| GET | `/api/v1/analytics/products` | viewer+ | category Pareto (revenue/orders per category) |
| GET | `/api/v1/analytics/customers` | viewer+ | retention cohorts (reorder rates) |
| GET | `/api/v1/analytics/operations` | viewer+ | delivery KPIs by state |
| GET | `/api/v1/customers/segments` | viewer+ | RFM segments from committed evidence |
| GET | `/api/v1/models` | viewer+ | four committed bundles + sha256 provenance |
| GET | `/api/v1/models/{model_id}` | viewer+ | full bundle metadata, features, threshold |
| POST | `/api/v1/predictions` | **analyst+** | score 1–500 customer ids (churn, CLV, decile) |
| GET | `/api/v1/decisions` | viewer+ | catalogue of the five Phase-6 artefacts |
| GET | `/api/v1/decisions/{engine}` | viewer+ | one artefact's provenance + payload |
| POST | `/api/v1/ai/ask` | **analyst+** | run the ask pipeline: RAG retrieval, guarded SQL, offline answer |
| GET | `/api/v1/ai/schema` | viewer+ | readable warehouse schema catalog (privilege-derived) |
| GET | `/api/v1/graph/stats` | viewer+ | node/relationship counts per label and type |
| GET | `/api/v1/graph/nodes` | viewer+ | browse one node label, ordered by natural id |
| GET | `/api/v1/graph/nodes/{node_id}` | viewer+ | one node by natural id (`?label=` narrows the lookup) |
| GET | `/api/v1/graph/nodes/{node_id}/neighbours` | viewer+ | centre node + its adjacency (`rel_type`, `direction`, `limit`) |
| GET | `/api/v1/graph/path` | viewer+ | bounded undirected shortest path between two ids |

Query parameters, request bodies and response models are defined exactly in
the OpenAPI schema; numeric bounds (e.g. `limit ≤ 1000`, `customer_ids`
1–500, `question` ≤ 4000 chars) are enforced by FastAPI and answer 422.

## Error semantics

Every protected operation documents `401`; `POST /predictions` and
`POST /ai/ask` additionally document `403`; the six lookup endpoints
(the three id/engine lookups and the three graph lookups) document `404`; every operation
documents `500` (generic body) and — except `/health` and `/auth/me` — the
dependency-failure codes its handlers can raise:

| Code | Meaning | Body |
|---|---|---|
| 401 | missing/invalid bearer (`WWW-Authenticate: Bearer`) | `{"detail": "..."}` |
| 403 | authenticated but role too low | `{"detail": "requires role analyst or higher"}` |
| 404 | unknown id/engine/model | `{"detail": "<actionable message>"}` |
| 422 | request validation (bounds, types) | FastAPI validation body |
| 500 | unexpected error | generic `{"detail": "internal server error"}` |
| 503 | artefact/warehouse/models unavailable, auth unconfigured | generic `{"detail": "..."}` |

Load-failure mapping is deliberate: missing artefact → 503 (regenerate with
the Phase-6 CLIs), corrupt artefact → 500, unknown id → 404.

`POST /ai/ask` answers `200` with the **ask state** (question, route,
evidence, result, `error`, answer, `provider`/`model`) — an offline
never-generated answer always discloses `provider: "offline"`. Failures
keep the same state body and only change the status: `400` for a statement
the guardrails or the database rejected (`sql failed:`), `503` for an
unavailable knowledge base or provider (`retrieval failed:` /
`synthesis failed:`).

The `/api/v1/graph/*` endpoints are read-only by construction (ADR-048/
049): no caller-supplied Cypher — statements are fixed server-side,
labels and relationship types are validated against the pinned tuples
(`400` with the allowed list in the body), sessions open `READ_ACCESS`,
and rows/time are bounded. Node ids containing `#` (the `Item`/`Payment`
natural-key composites) must be percent-encoded as `%23` in the path.
`503` covers Neo4j unreachable or a failed statement (generic bodies —
the connection detail never leaves the server).

## Verification

```powershell
uv run pytest tests/unit/test_api_openapi.py -q   # OpenAPI contract
uv run pytest tests/integration/test_api.py -q    # live HTTP smoke
uv run pytest -q --cov=nexus.api --cov-report=term-missing   # coverage
```
