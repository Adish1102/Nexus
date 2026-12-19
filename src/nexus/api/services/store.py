"""RecommendationStore — lazily loaded, in-memory view of the unified artefact.

Moved verbatim from the Task-6.7 `app.py` monolith in Task 7.2 (no behavior
change): strict load via `nexus.evaluation.model_reports._load` (refuses
NaN/Infinity), filtering via `nexus.prescriptive.unified.filter_recommendations`
(Rule 3: reuse), sha256 recorded at load. The artefacts are the canonical
store (ADR-036) — no database mirror.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from nexus.evaluation.model_reports import _load
from nexus.prescriptive.retention import DECISIONS_DIR, sha256_file
from nexus.prescriptive.unified import OUTPUT_NAME, filter_recommendations

logger = logging.getLogger(__name__)

UNIFIED_TASK_ID = "6.6_unified_recommendation_engine"
REGENERATE_HINT = "run `uv run python -m nexus.prescriptive.unified` first"


class RecommendationStore:
    """Lazily loaded, in-memory view of the unified artefact (read-only)."""

    def __init__(self, artefact_path: Path) -> None:
        self.artefact_path = artefact_path
        self._payload: dict[str, Any] | None = None
        self._records: list[dict[str, Any]] = []
        self._by_id: dict[str, dict[str, Any]] = {}
        self._sha256: str = ""

    @property
    def loaded(self) -> bool:
        return self._payload is not None

    @property
    def sha256(self) -> str:
        return self._sha256

    def load(self) -> None:
        payload = _load(self.artefact_path)  # refuses NaN/Infinity literals
        if payload.get("task") != UNIFIED_TASK_ID:
            raise ValueError(
                f"unexpected artefact task {payload.get('task')!r}, "
                f"expected {UNIFIED_TASK_ID!r}"
            )
        records = list(payload["recommendations"])
        by_id = {r["recommendation_id"]: r for r in records}
        if len(by_id) != len(records):
            raise ValueError("duplicate recommendation_id in artefact")
        self._payload = payload
        self._records = records
        self._by_id = by_id
        self._sha256 = sha256_file(self.artefact_path)
        logger.info(
            "loaded %d recommendations from %s (sha256 %s...)",
            len(records),
            self.artefact_path,
            self._sha256[:12],
        )

    def ensure_loaded(self) -> None:
        if not self.loaded:
            self.load()

    def query(
        self,
        *,
        source_engine: str | None = None,
        recommendation_type: str | None = None,
        entity_type: str | None = None,
        min_priority_percentile: float | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Filter (reused from Task 6.6) then paginate; returns (total, page)."""
        self.ensure_loaded()
        filtered = filter_recommendations(
            self._records,
            source_engine=source_engine,
            recommendation_type=recommendation_type,
            entity_type=entity_type,
            min_priority_percentile=min_priority_percentile,
        )
        total = len(filtered)
        return total, filtered[offset : offset + limit]

    def get(self, recommendation_id: str) -> dict[str, Any] | None:
        self.ensure_loaded()
        return self._by_id.get(recommendation_id)

    def summary(self) -> dict[str, Any]:
        """Everything except the record bodies, plus the artefact's own sha."""
        self.ensure_loaded()
        payload = dict(self._payload or {})
        payload.pop("recommendations", None)
        payload["artefact_sha256"] = self._sha256
        return payload


def load_or_raise(store: RecommendationStore) -> RecommendationStore:
    """Ensure the store is loaded, mapping load failures to HTTP errors.

    503 = artefact file missing (regenerate it); 500 = present but unreadable
    (wrong task, corrupt, duplicate ids). Byte-identical to the Task-6.7
    `_load_or_raise` behavior.
    """
    try:
        store.ensure_loaded()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"recommendation artefact unavailable — {REGENERATE_HINT}",
        ) from exc
    except (ValueError, OSError) as exc:
        logger.error("artefact unreadable at %s: %s", store.artefact_path, exc)
        raise HTTPException(
            status_code=500,
            detail="recommendation artefact unreadable — regenerate it",
        ) from exc
    return store


__all__ = [
    "DECISIONS_DIR",
    "OUTPUT_NAME",
    "RECOMMENDATION_STORE_ATTR",
    "REGENERATE_HINT",
    "UNIFIED_TASK_ID",
    "RecommendationStore",
    "load_or_raise",
]

# Name under which create_app() exposes the store on app.state (unchanged).
RECOMMENDATION_STORE_ATTR = "store"
