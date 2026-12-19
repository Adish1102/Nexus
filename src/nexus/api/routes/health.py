"""Health-check routers (Task 7.2).

GET /health        liveness + artefact presence — byte-identical to Task 6.7
                   (existing tests assert its exact JSON body; probes depend
                   on that shape, so it is never extended in place).
GET /health/ready  readiness with dependency checks: artefact loadable and
                   database reachable. 200 "ready" / 503 "degraded".
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from nexus.api.schemas import HealthResponse
from nexus.api.services.store import load_or_raise
from nexus.db.connection import get_engine

router = APIRouter(tags=["ops"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Liveness probe (never authenticated): 200 + whether the artefact file exists."""
    store = request.app.state.store
    return HealthResponse(
        status="ok",
        artefact_present=store.artefact_path.exists(),
    )


def _artefact_check(request: Request) -> dict[str, Any]:
    try:
        load_or_raise(request.app.state.store)
    except Exception:  # HTTPException(503/500) or unexpected load failure
        return {"status": "error"}
    return {"status": "ok"}


def _database_check() -> dict[str, Any]:
    try:
        with get_engine().connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        return {"status": "ok"}
    except Exception:  # a down DB must degrade, not crash the probe
        return {"status": "unavailable"}


@router.get("/health/ready")
def ready(request: Request) -> JSONResponse:
    """Readiness: 200 only when artefact and database are both usable."""
    checks = {
        "recommendation_artefact": _artefact_check(request),
        "database": _database_check(),
    }
    is_ready = all(c["status"] == "ok" for c in checks.values())
    body = {
        "status": "ready" if is_ready else "degraded",
        "checks": checks,
    }
    return JSONResponse(status_code=200 if is_ready else 503, content=body)
