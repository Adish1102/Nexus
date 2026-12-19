"""Decision-artefact service (Task 7.5).

Serves the five committed Phase-6 decision artefacts as read-only API
payloads — the canonical JSON files are the store (ADR-036), no database
mirror. Two endpoints:

- ``catalogue()``  — one row per artefact: engine id, task, relative path,
  sha256 of the exact bytes, size, record counts (computed from observed
  list keys only) and the artefact's own ``summary`` (absent for the
  strategy evaluation → null).
- ``detail(engine)`` — provenance envelope + the full payload with the
  multi-megabyte ``recommendations`` array REMOVED (retention 4.5 MB /
  unified 5.7 MB). Raw unified records are already served, paginated, by
  ``GET /api/v1/recommendations``; raw retention records are deliberately
  not re-served (their operative fields — intervention, cost, benefit,
  risk, segment — are carried by the unified records, and probabilities
  per customer come from ``POST /api/v1/predictions``).

Error mapping mirrors ``services/store.load_or_raise``: missing file → 503
with the regenerate hint, present-but-unreadable (corrupt, NaN, wrong
shape) → 500 with a generic body. Unknown engine id → 404 listing the
valid ids (they are public contract).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from fastapi import HTTPException

from nexus.evaluation.model_reports import _load
from nexus.prescriptive.retention import DECISIONS_DIR, sha256_file

logger = logging.getLogger(__name__)

REGENERATE_HINT = "run the Phase-6 decision CLIs first (see README)"

# engine id -> committed artefact; records = key holding the big array
DECISION_ARTEFACTS: dict[str, dict[str, str | None]] = {
    "retention": {"file": "retention_recommendations.json", "records": "recommendations"},
    "inventory": {"file": "inventory_recommendations.json", "records": None},
    "campaign": {"file": "campaign_recommendations.json", "records": None},
    "unified": {"file": "unified_recommendations.json", "records": "recommendations"},
    "strategy-evaluation": {
        "file": "retention_strategy_evaluation.json",
        "records": None,
    },
}

# Count keys observed in the committed artefacts (len() of these lists only).
_COUNT_KEYS = (
    "recommendations",
    "categories",
    "campaign_objectives",
    "strategy_comparison",
)

_CACHE: dict[str, tuple[dict[str, Any], str, int]] = {}
_CACHE_LOCK = threading.Lock()


def reset_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def _load_artefact(engine: str) -> tuple[dict[str, Any], str, int]:
    """(payload, sha256, bytes) with store-compatible error mapping."""
    spec = DECISION_ARTEFACTS[engine]
    path = DECISIONS_DIR / str(spec["file"])
    if engine not in _CACHE:
        try:
            payload = _load(path)  # strict: refuses NaN/Infinity literals
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"decision artefact unavailable — {REGENERATE_HINT}",
            ) from exc
        except (ValueError, OSError) as exc:
            logger.error("decision artefact unreadable at %s: %s", path, exc)
            raise HTTPException(
                status_code=500,
                detail="decision artefact unreadable — regenerate it",
            ) from exc
        with _CACHE_LOCK:
            _CACHE[engine] = (payload, sha256_file(path), path.stat().st_size)
    return _CACHE[engine]


def _counts(payload: dict[str, Any]) -> dict[str, int]:
    return {k: len(payload[k]) for k in _COUNT_KEYS if k in payload}


def _row(engine: str) -> dict[str, Any]:
    payload, sha, size = _load_artefact(engine)
    return {
        "engine": engine,
        "task": payload["task"],
        "artefact": f"decisions/{DECISION_ARTEFACTS[engine]['file']}",
        "sha256": sha,
        "bytes": size,
        "counts": _counts(payload),
        "summary": payload.get("summary"),
    }


def catalogue() -> dict[str, Any]:
    return {"decisions": [_row(engine) for engine in DECISION_ARTEFACTS]}


def detail(engine: str) -> dict[str, Any]:
    if engine not in DECISION_ARTEFACTS:
        raise HTTPException(
            status_code=404,
            detail=(
                f"unknown engine {engine!r} — valid ids: "
                + ", ".join(sorted(DECISION_ARTEFACTS))
            ),
        )
    payload, sha, size = _load_artefact(engine)
    body = dict(payload)
    records_key = DECISION_ARTEFACTS[engine]["records"]
    if records_key:
        body.pop(records_key, None)  # served elsewhere, paginated (see module doc)
    return {
        **_row(engine),
        "payload": body,
    }
