"""NEXUS FastAPI application factory (Task 7.2 restructure).

History
-------
Task 6.7 built a minimal read-only app as a single module (user decision
2026-12-16, ADR-036: Phase 7 extends `nexus.api` rather than replacing it).
Task 7.2 split that monolith into `core/` (config, logging, security,
errors), `routes/` (health, recommendations) and `services/` (store) — a
pure code move: `create_app()` keeps its signature and every existing path,
status code, and response body is byte-identical (the 34 Task-6.7 tests are
the safety net).

Endpoints
---------
GET /health                              liveness + artefact presence (no auth)
GET /health/ready                        readiness: artefact + DB checks (no auth)
GET /api/v1/summary                      provenance, integrity, rules (auth)
GET /api/v1/recommendations              filtered + paged P4 records (auth)
GET /api/v1/recommendations/{id}         one record by recommendation_id (auth)
GET /api/v1/dashboard/overview           executive KPI summary (auth, Task 7.3)
GET /api/v1/analytics/sales              monthly revenue trend (auth, Task 7.3)
GET /api/v1/analytics/products           category Pareto (auth, Task 7.3)
GET /api/v1/analytics/customers          retention cohorts (auth, Task 7.3)
GET /api/v1/analytics/operations         delivery KPIs by state (auth, Task 7.3)
GET /api/v1/customers/segments           RFM segments evidence (auth, Task 7.3)
GET /api/v1/models                       4 model bundles + sha256 (auth, Task 7.4)
GET /api/v1/models/{model_id}            one model's full metadata (auth, Task 7.4)
POST /api/v1/predictions                 score customer ids (auth, Task 7.4)
GET /api/v1/decisions                    5 decision artefacts + sha256 (auth, Task 7.5)
GET /api/v1/decisions/{engine}           one artefact payload (auth, Task 7.5)
POST /api/v1/auth/login                  credentials → JWT (public, Task 7.6)
GET /api/v1/auth/me                      caller's role/principal (auth, Task 7.6)
POST /api/v1/ai/ask                      ask pipeline: RAG + Text-to-SQL (analyst+, Task 8.6)
GET /api/v1/ai/schema                    readable warehouse schema (auth, Task 8.6)
GET /api/v1/graph/stats                  per-label / per-type counts (auth, Task 9.5)
GET /api/v1/graph/nodes                  browse one node label by id (auth, Task 9.5)
GET /api/v1/graph/nodes/{node_id}        one node by natural id (auth, Task 9.5)
GET /api/v1/graph/nodes/{node_id}/neighbours  centre node + adjacency (auth, Task 9.5)
GET /api/v1/graph/path                   shortest path between two ids (auth, Task 9.5)

Frontend (Task 7.8, Q3): once `cd frontend && npm install && npm run build`
has produced frontend/dist/index.html, the app mounts it — browser
navigations (Accept: text/html) get the SPA at `/` while API clients keep
the JSON info root byte-identically, deep links fall back to index.html,
and /api misses, missing assets and non-GET methods keep their original
404s. Without a build the API behaves exactly as before (no mount).

Security posture (Task 7.6, ADR-038): JWT auth over database users
(`auth.users`, stdlib scrypt hashing, pyjwt HS256, roles admin/analyst/
viewer — POST /predictions requires analyst+), plus the legacy optional
NEXUS_API_TOKEN shared bearer kept byte-identical for backward
compatibility (role admin). Both mechanisms unset = open, for local
development. NEXUS_JWT_SECRET configured = fail-closed (missing/invalid
bearer → 401). CORS middleware applied only when NEXUS_CORS_ORIGINS lists
explicit origins (no wildcard, no credentials). Otherwise: read-only GETs
plus the scoring POST, strict query validation, generic 500 bodies with
server-side logging, host defaults to 127.0.0.1.

No database tables: the committed `decisions/*.json` artefacts are the
canonical store (ADR-036). Artefacts are read strictly (NaN/Infinity
refused) by reusing `nexus.evaluation.model_reports._load`; filtering
reuses `nexus.prescriptive.unified.filter_recommendations` (Rule 3: reuse).

CLI: uv run python -m nexus.api [--host 127.0.0.1] [--port 8000]
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import FileResponse, Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

from nexus.api.core.config import cors_origin_list, get_settings
from nexus.api.core.errors import register_exception_handlers
from nexus.api.core.security import TOKEN_ENV_VAR
from nexus.api.routes import (
    ai,
    analytics,
    auth,
    decisions,
    graph,
    health,
    inference,
    recommendations,
)
from nexus.api.services.store import (
    DECISIONS_DIR,
    OUTPUT_NAME,
    RecommendationStore,
)
from nexus.prescriptive.retention import REPO_ROOT

__all__ = ["TOKEN_ENV_VAR", "RecommendationStore", "create_app"]

# ---------------------------------------------------------- OpenAPI docs
# Task 7.7: the schema FastAPI generates by default documents shapes but not
# the auth contract or the failure modes. This layer adds, centrally and
# test-pinned (tests/unit/test_api_openapi.py): the bearer security scheme,
# per-operation security requirements, the REAL error codes each endpoint
# can return, and tag descriptions. Paths here are exact — a new endpoint
# must be added to _ERROR_RESPONSES deliberately.

_OPEN_PATHS = frozenset({"/health", "/health/ready", "/api/v1/auth/login"})

_AUTH_401 = (
    "Missing or invalid bearer token — JWT from POST /api/v1/auth/login or the "
    "legacy NEXUS_API_TOKEN shared token; WWW-Authenticate: Bearer"
)
_LOGIN_401 = "Invalid username or password (identical body for unknown users)"
_GENERIC_500 = "Unhandled error — generic body, details logged server-side"
_ARTEFACT_503 = (
    "Recommendation/decision artefact missing or unreadable (regenerate the Phase-6 CLIs)"
)
_WAREHOUSE_503 = "Warehouse unreachable (generic body)"
_MODELS_503 = "Model bundle or metrics artefact unavailable (generic body)"
_GRAPH_503 = "Neo4j unreachable or the statement failed (generic body)"
_GRAPH_400 = (
    "Unknown node label / relationship type, or an id that does not fit the label "
    "(allowed values listed)"
)

_ERROR_RESPONSES: dict[str, dict[str, str]] = {
    "/health": {},
    "/health/ready": {"503": "Degraded: artefact or database check failed"},
    "/api/v1/auth/login": {
        "401": _LOGIN_401,
        "503": "JWT auth not configured (NEXUS_JWT_SECRET < 32 chars) or auth backend unavailable",
    },
    "/api/v1/auth/me": {},
    "/api/v1/summary": {"503": _ARTEFACT_503},
    "/api/v1/recommendations": {"503": _ARTEFACT_503},
    "/api/v1/recommendations/{recommendation_id}": {
        "404": "Unknown recommendation_id (ids look like 'retention:customer:<id>')",
        "503": _ARTEFACT_503,
    },
    "/api/v1/dashboard/overview": {"503": _WAREHOUSE_503},
    "/api/v1/analytics/sales": {"503": _WAREHOUSE_503},
    "/api/v1/analytics/products": {"503": _WAREHOUSE_503},
    "/api/v1/analytics/customers": {"503": _WAREHOUSE_503},
    "/api/v1/analytics/operations": {"503": _WAREHOUSE_503},
    "/api/v1/customers/segments": {"503": _WAREHOUSE_503},
    "/api/v1/models": {"503": _MODELS_503},
    "/api/v1/models/{model_id}": {"404": "Unknown model_id", "503": _MODELS_503},
    "/api/v1/predictions": {
        "403": "Requires role analyst or higher",
        "503": "Warehouse or model bundle unavailable (generic body)",
    },
    "/api/v1/decisions": {"503": _ARTEFACT_503},
    "/api/v1/decisions/{engine}": {
        "404": "Unknown engine id (valid ids listed in the body)",
        "503": _ARTEFACT_503,
    },
    "/api/v1/ai/ask": {
        "400": "SQL rejected by the guardrails or the database (body = the full ask state)",
        "403": "Requires role analyst or higher",
        "503": "Knowledge base or AI provider unavailable (body = the full ask state)",
    },
    "/api/v1/ai/schema": {"503": _WAREHOUSE_503},
    "/api/v1/graph/stats": {"503": _GRAPH_503},
    "/api/v1/graph/nodes": {"400": _GRAPH_400, "503": _GRAPH_503},
    "/api/v1/graph/nodes/{node_id}": {
        "404": "No node with that id (ids containing '#' must be percent-encoded as %23)",
        "503": _GRAPH_503,
    },
    "/api/v1/graph/nodes/{node_id}/neighbours": {
        "400": _GRAPH_400,
        "404": "Unknown centre node id",
        "503": _GRAPH_503,
    },
    "/api/v1/graph/path": {
        "400": _GRAPH_400,
        "404": "No path between those ids within max_depth hops",
        "503": _GRAPH_503,
    },
}


def _nexus_openapi(app: FastAPI) -> dict[str, Any]:
    """App OpenAPI: FastAPI's schema + security scheme, per-op errors, tag docs."""
    if app.openapi_schema is not None:
        return app.openapi_schema
    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    schema.setdefault("components", {})["securitySchemes"] = {
        "BearerAuth": {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "JWT",
            "description": (
                "JWT from POST /api/v1/auth/login (roles admin/analyst/viewer), or the "
                "legacy NEXUS_API_TOKEN shared bearer (role admin). Neither configured "
                "= open local development."
            ),
        }
    }
    schema["tags"] = [
        {"name": "ops", "description": "Liveness and readiness probes (never authenticated)"},
        {"name": "auth", "description": "Login (public) and caller-principal inspection"},
        {
            "name": "recommendations",
            "description": "Unified P4 stream: provenance summary, filters + paging, detail by id",
        },
        {
            "name": "analytics",
            "description": (
                "Warehouse KPIs: executive overview, sales, products, retention cohorts, "
                "delivery, RFM segments"
            ),
        },
        {
            "name": "inference",
            "description": "Committed model bundles (sha256 provenance) and customer scoring",
        },
        {
            "name": "decisions",
            "description": "Phase-6 decision artefacts: catalogue and per-engine payloads",
        },
        {
            "name": "ai",
            "description": (
                "Phase-8 ask pipeline (RAG + Text-to-SQL + LangGraph) and the "
                "privilege-derived warehouse schema catalog"
            ),
        },
        {
            "name": "graph",
            "description": (
                "Phase-9 knowledge graph reads: stats, label browse, node lookup, "
                "adjacency and bounded shortest paths (read-only, ADR-049)"
            ),
        },
    ]
    for path, operations in schema["paths"].items():
        for method, operation in operations.items():
            if method not in ("get", "post"):
                continue
            responses = operation.setdefault("responses", {})
            responses["500"] = {"description": _GENERIC_500}
            if path not in _OPEN_PATHS:
                operation["security"] = [{"BearerAuth": []}]
                responses["401"] = {"description": _AUTH_401}
            for code, description in _ERROR_RESPONSES.get(path, {}).items():
                responses[code] = {"description": description}
    app.openapi_schema = schema
    return schema


# ------------------------------------------------------ Frontend hosting
# Task 7.8 (Q3, user-confirmed): FastAPI mounts the built SPA at
# frontend/dist — one origin in production, no CORS needed. The mount only
# exists when the build does, so a fresh clone (or any pre-7.8 test) keeps
# the exact API-only behaviour. Guarded by tests/unit/test_frontend.py.

FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"


class _SpaStaticFiles(StaticFiles):
    """Static host for the built SPA: deep links fall back to index.html.

    Everything that must NOT become a page keeps its original response:
    unknown /api paths (JSON 404), missing build assets (a dot in the last
    path segment, e.g. /assets/*.js), anything under /assets/, and
    non-GET/HEAD methods (404, not the 405 StaticFiles would raise — that
    is what an unknown path answered before the mount existed).
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        if scope["method"] not in ("GET", "HEAD"):
            raise StarletteHTTPException(status_code=404)
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404:
                raise
            # StaticFiles.get_path normalizes with os.path — on Windows that
            # means backslashes, so map separators before matching.
            clean = path.lstrip("/").replace("\\", "/")
            last_segment = clean.rsplit("/", 1)[-1]
            if (
                clean in ("api", "assets")
                or clean.startswith(("api/", "assets/"))
                or "." in last_segment
            ):
                raise  # unknown API path or missing asset → unchanged 404
            if self.directory is not None:
                index = Path(self.directory) / "index.html"
                if index.is_file():
                    return FileResponse(index)
            raise


def create_app(
    artefact_path: Path | None = None,
    frontend_dist: Path | None = None,
) -> FastAPI:
    """App factory. `artefact_path` defaults to the committed unified artefact;
    tests point it at a temp file. `frontend_dist` defaults to the built SPA
    (Task 7.8); tests point it at a temp directory."""
    path = artefact_path if artefact_path is not None else DECISIONS_DIR / OUTPUT_NAME
    dist = frontend_dist if frontend_dist is not None else FRONTEND_DIST
    store = RecommendationStore(path)

    app = FastAPI(
        title="NEXUS decision engine API",
        version="0.1.0",
        description=(
            "Read-only exposure of the Task-6.6 unified recommendation stream "
            "(P4): one schema, deterministic ranking, evidence attached. "
            "Advice only — a human decides."
        ),
    )
    app.state.store = store

    # Task 7.6: explicit origins only (no wildcard, no credentials) —
    # empty NEXUS_CORS_ORIGINS = no middleware, byte-identical to before.
    origins = cors_origin_list(get_settings().nexus_cors_origins)
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
        )

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(recommendations.router)
    app.include_router(analytics.router)
    app.include_router(inference.router)
    app.include_router(decisions.router)
    app.include_router(ai.router)
    app.include_router(graph.router)

    @app.get("/", include_in_schema=False)
    def root(request: Request) -> Any:
        index = dist / "index.html"
        if index.is_file() and "text/html" in request.headers.get("accept", ""):
            # Task 7.8 (Q3): browser navigations get the built SPA; API
            # clients (Accept: */* or application/json) keep the JSON info
            # root byte-identically — test_root_lists_endpoints pins it.
            return FileResponse(index)
        return {
            "name": "NEXUS decision engine API",
            "version": "0.1.0",
            "docs": "/docs",
            "endpoints": [
                "GET /health",
                "GET /api/v1/summary",
                "GET /api/v1/recommendations",
                "GET /api/v1/recommendations/{recommendation_id}",
            ],
        }

    # Task 7.8: SPA deep links (registered after the routes above, so the
    # API and docs always win); absent until `npm run build` has run.
    if (dist / "index.html").is_file():
        app.mount("/", _SpaStaticFiles(directory=str(dist), html=True), name="frontend")

    register_exception_handlers(app)

    # Task 7.7: documented auth contract + real error codes (see layer above)
    app.openapi = lambda: _nexus_openapi(app)  # type: ignore[method-assign]

    return app
