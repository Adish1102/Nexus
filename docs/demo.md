# NEXUS — Live demonstration (observed 2027-01-01)

> Every command below was executed in this repository on **2027-01-01** and
> every output block is copied from that run — nothing is illustrative or
> hand-written (Phase 11, Q3: *observed live demo doc*). Doc-vs-code pins live
> in `tests/unit/test_demo_doc.py`; the operational runbook sibling is
> [`monitoring.md`](monitoring.md).

## 0. Preconditions

```powershell
docker compose up -d --wait        # start Neo4j + the api container
docker compose ps --format "{{.Name}} {{.Status}} {{.Ports}}"
```

```text
nexus-api Up 5 hours (healthy) 0.0.0.0:8000->8000/tcp, [::]:8000->8000/tcp
nexus-neo4j Up 5 hours (healthy) 0.0.0.0:7474->7474/tcp, [::]:7474->7474/tcp, 0.0.0.0:7687->7687/tcp, [::]:7687->7687/tcp
```

The warehouse (PostgreSQL) runs on the host; the container reaches it through
`host.docker.internal`, Neo4j through the sibling `bolt://neo4j:7687`
(see [`monitoring.md`](monitoring.md) §1 and the README Deployment section).

## 1. Health probes

```powershell
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/health/ready
```

```text
200 {"status":"ok","artefact_present":true}
200 {"status":"ready","checks":{"recommendation_artefact":{"status":"ok"},"database":{"status":"ok"}}}
```

## 2. The SPA — all six routes over real HTTP

```powershell
# each route fetched from http://127.0.0.1:8000 with Accept: text/html
```

| Route | Status | Body |
|---|---|---|
| `/` (browser, `Accept: text/html`) | 200 `text/html` | SPA, `id="root"` present |
| `/dashboard` | 200 | SPA, `id="root"` present |
| `/customers` | 200 | SPA, `id="root"` present |
| `/decisions` | 200 | SPA, `id="root"` present |
| `/ask` | 200 | SPA, `id="root"` present |
| `/graph` | 200 | SPA, `id="root"` present |

Honesty note: an **API client** (`Accept: */*`, e.g. PowerShell's
`Invoke-WebRequest`) gets the **JSON info root** at `/` instead — that split is
by design and pinned by `test_root_lists_endpoints`:

```json
{"name":"NEXUS decision engine API","version":"0.1.0","docs":"/docs","endpoints":["GET /health","GET /api/v1/summary","GET /api/v1/recommendations","GET /api/v1/recommendations/{recommendation_id}"]}
```

## 3. Recommendations API (the Phase-6 decision engine exposed)

```powershell
curl "http://127.0.0.1:8000/api/v1/recommendations?limit=2"
```

Observed: `total=2076`, `returned=2`; the first record is
`inventory:category:cine_photo` — `reorder_point_plan`, percentile `1.0`,
with its declared `source_basis` ("stockout_risk first, then lead-time demand
desc, then category asc") and the within-engine percentile note carried on the
record. 2,076 = 2,000 retention + 73 inventory + 3 campaign (the exact
`by_source` split is in `GET /api/v1/summary`).

## 4. Knowledge graph (read-only surface)

```powershell
curl http://127.0.0.1:8000/api/v1/graph/stats
```

```json
{"nodes":{"Category":71,"Customer":99441,"Item":112650,"Order":99441,"Payment":103886,"Product":32951,"Review":98673,"Seller":3095,"Zip":19015},"relationships":{"CONTAINS":112650,"FOR_PRODUCT":112650,"IN_CATEGORY":32328,"LIVES_IN":99163,"LOCATED_IN":3088,"PAID":103886,"PLACED":99441,"REVIEWED":98673,"SOLD_BY":112650}}
```

Nine labels, nine relationship types — the ADR-047 projection, served through
the five ADR-049 read-only GETs (no caller Cypher, ever).

## 5. Ask pipeline — two real calls

### 5a. Prose question → retrieval (RAG) route

```powershell
curl -X POST http://127.0.0.1:8000/api/v1/ai/ask -H "Content-Type: application/json" `
     -d '{"question":"How many orders were placed in 2017?"}'
```

Observed: `route=retrieval`, real corpus hits (first: `chunk_id 327`,
`docs/demand_forecasting.md`, heading "Feature leakage contract (18
features)"), `sql=null`, and the **offline** answer:

```text
No language model is configured, so NEXUS did not generate an answer. Set NEXUS_LLM_API_KEY (and NEXUS_LLM_MODEL) to enable live generation; the offline provider never invents text.
```

### 5b. SELECT-typed input → text-to-SQL route

```powershell
curl -X POST http://127.0.0.1:8000/api/v1/ai/ask -H "Content-Type: application/json" `
     -d '{"question":"SELECT customer_state, count(*) AS n FROM analytics.dim_customer GROUP BY customer_state ORDER BY n DESC LIMIT 3"}'
```

Observed: `route=sql` (the router sends SELECT-typed input through all four
guardrail layers of `nexus.ai.text_to_sql`), then:

```json
{"route":"sql","result":{"sql":"SELECT customer_state, count(*) AS n FROM analytics.dim_customer GROUP BY customer_state ORDER BY n DESC LIMIT 3","columns":["customer_state","n"],"rows":[["SP",40296],["RJ",12381],["MG",11252]],"row_count":3},"provider":"offline","model":"none"}
```

The query ran against the live warehouse; the prose answer stayed offline —
`.env` carries `NEXUS_LLM_API_KEY` and `NEXUS_LLM_MODEL` as **empty strings**,
so `get_llm_provider()` selects the offline provider (offline-by-default,
ADR-040) and no text is ever invented. With a key + model configured the same
two calls return model-generated prose over the same evidence.

## 6. Power BI Gate A

```powershell
powerbi-report-author validate "<repo>\powerbi" --pretty
```

```json
{"data":{"result":"succeeded","errorCount":0,"warningCount":0,"reportPath":"<repo>\\powerbi\\nexus.Report"}}
```

## 7. Not demonstrated here (honesty)

- **Gate B** (TabularEditor `te-check.cs`) is unavailable in this environment
  and **Gate C** (Power BI Desktop smoke of the Decision Center page) needs a
  human Desktop session — both are standing disclosures.
- The **GitHub Actions workflow** has never executed here (no runner): its
  commands are the local ones, verified by local runs only.
- **`/ask` with a live LLM** was not demonstrated (no credentials in this
  environment) — the offline path above is the observed behaviour.
- Everything else in this document was executed live on 2027-01-01; re-running
  the commands regenerates the same outputs modulo uptime strings and any
  retrained model provenance shas (business numbers are byte-stable — see
  `docs/monitoring.md` §4).
