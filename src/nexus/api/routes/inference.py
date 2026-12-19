"""Model inventory and scoring routers (Task 7.4; role guard Task 7.6).

Endpoints (behind bearer auth; scoring additionally requires role analyst+):
GET  /api/v1/models              the four committed bundles + sha256 + headline
GET  /api/v1/models/{model_id}   full metadata (bundle keys, features, metrics)
POST /api/v1/predictions         score customer ids (churn / CLV / segment)

Unknown model id → 404; bundle/metrics/warehouse failure → 503 with a
generic body (no paths or connection details leak).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from nexus.api.core.auth import require_auth, require_role
from nexus.api.schemas_inference import (
    ModelDetailResponse,
    ModelsResponse,
    PredictionRequest,
    PredictionsResponse,
)
from nexus.api.services import inference

auth = [Depends(require_auth)]

router = APIRouter(prefix="/api/v1", dependencies=auth, tags=["inference"])


def _unavailable(exc: inference.ModelUnavailable) -> HTTPException:
    return HTTPException(status_code=503, detail=str(exc))


@router.get("/models", response_model=ModelsResponse)
def list_models() -> dict[str, Any]:
    """The four committed bundles: id, paths, sha256 of exact bytes, snapshot, headline metrics."""
    try:
        return inference.list_models()
    except inference.ModelUnavailable as exc:
        raise _unavailable(exc) from exc


@router.get("/models/{model_id}", response_model=ModelDetailResponse)
def model_detail(model_id: str) -> dict[str, Any]:
    """Full metadata: documented bundle keys, feature names, threshold, config, evidence payload."""
    try:
        return inference.model_detail(model_id)
    except inference.UnknownModel as exc:
        raise HTTPException(status_code=404, detail="unknown model_id") from exc
    except inference.ModelUnavailable as exc:
        raise _unavailable(exc) from exc


@router.post(
    "/predictions",
    response_model=PredictionsResponse,
    dependencies=[Depends(require_role("analyst"))],  # viewer is read-only
)
def predictions(request: PredictionRequest) -> dict[str, Any]:
    """Score 1-500 customer ids: churn probabilities, CLV value/decile, RFM segment.

    Ids are deduplicated order-preserving; unknown ids are reported in
    `not_found` and never imputed. Requires role analyst or higher.
    """
    try:
        return inference.score_customers(request.customer_ids)
    except inference.ModelUnavailable as exc:
        raise _unavailable(exc) from exc
