"""Decision-artefact routers (Task 7.5).

GET /api/v1/decisions               catalogue of the five Phase-6 artefacts
GET /api/v1/decisions/{engine}      one artefact, big record array omitted

Both behind the same optional bearer token. Errors: 404 unknown engine,
503 artefact missing (regenerate), 500 present but unreadable — generic
bodies only.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from nexus.api.core.auth import require_auth
from nexus.api.schemas_decisions import DecisionDetailResponse, DecisionsResponse
from nexus.api.services import decisions as decisions_service

auth = [Depends(require_auth)]

router = APIRouter(prefix="/api/v1", dependencies=auth, tags=["decisions"])


@router.get("/decisions", response_model=DecisionsResponse)
def list_decisions() -> dict[str, Any]:
    """Catalogue of the five Phase-6 artefacts: engine, task, path, sha256, size and counts."""
    return decisions_service.catalogue()


@router.get("/decisions/{engine}", response_model=DecisionDetailResponse)
def decision_detail(engine: str) -> dict[str, Any]:
    """One artefact's provenance + payload; multi-MB record arrays are omitted.

    Records stream via GET /api/v1/recommendations instead.
    """
    # 404 / 503 / 500 are raised as HTTPException inside the service,
    # mirroring services/store.load_or_raise's mapping.
    return decisions_service.detail(engine)
