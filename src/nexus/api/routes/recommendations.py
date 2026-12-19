"""Recommendation routers (Task 7.2) — the Task-6.7 /api/v1 surface, verbatim.

Paths, query validation, auth dependencies, response models, and error
mapping are unchanged from the Task-6.7 monolith; only the code location
moved (routes are now routers instead of inline `create_app` closures). The
Task-7.5 `/api/v1/decisions/*` surface mounts separately.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from nexus.api.core.auth import require_auth
from nexus.api.schemas import (
    EntityType,
    RecommendationListResponse,
    RecommendationRecord,
    SourceEngine,
    SummaryResponse,
)
from nexus.api.services.store import RecommendationStore, load_or_raise

auth = [Depends(require_auth)]

router = APIRouter(prefix="/api/v1", dependencies=auth, tags=["recommendations"])


def store_for(request: Request) -> RecommendationStore:
    """Per-request store access with load-time error mapping (503/500)."""
    return load_or_raise(request.app.state.store)


@router.get("/summary", response_model=SummaryResponse)
def summary(request: Request) -> dict[str, object]:
    """Provenance, integrity flags, rules and declared assumptions of the unified artefact."""
    return store_for(request).summary()


@router.get("/recommendations", response_model=RecommendationListResponse)
def list_recommendations(
    request: Request,
    source_engine: Annotated[SourceEngine | None, Query()] = None,
    recommendation_type: Annotated[str | None, Query(min_length=1)] = None,
    entity_type: Annotated[EntityType | None, Query()] = None,
    min_priority_percentile: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, object]:
    """Filter and page the 2,076-record unified stream (filters combine with AND).

    A `min_priority_percentile` threshold excludes unranked campaign
    objectives — the declared `filter_recommendations` semantics.
    """
    total, items = store_for(request).query(
        source_engine=source_engine,
        recommendation_type=recommendation_type,
        entity_type=entity_type,
        min_priority_percentile=min_priority_percentile,
        limit=limit,
        offset=offset,
    )
    return {
        "total": total,
        "returned": len(items),
        "offset": offset,
        "limit": limit,
        "items": items,
    }


@router.get("/recommendations/{recommendation_id}", response_model=RecommendationRecord)
def get_recommendation(
    recommendation_id: str,
    request: Request,
) -> dict[str, object]:
    """One record by id (ids look like `retention:customer:<id>`); 404 if unknown."""
    record = store_for(request).get(recommendation_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"unknown recommendation_id {recommendation_id!r} — ids look "
                "like 'retention:customer:<id>'; list them via "
                "GET /api/v1/recommendations"
            ),
        )
    return record
