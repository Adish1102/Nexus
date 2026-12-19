"""Model metadata and scoring service (Task 7.4).

Two responsibilities:

1. **Inventory/detail** over the four committed `joblib` bundles
   (`churn`, `clv`, `forecast`, `rfm`) — read-only metadata + sha256 of the
   exact bytes served (the "pin what you serve" idea from
   `docs/training_inference_workflow.md` §4; registry alias lookups are NOT
   called here — they need a live MLflow client, deferred to a later task).
2. **Customer scoring** for the three customer-level models (churn, CLV,
   RFM segment): the *same* pipeline Phase 6 uses in
   `prescriptive.retention.compute_decisions` — same builders, same bundle
   keys, same formulas — reimplemented here as thin orchestration so the
   Phase-6 engine is never imported or modified (Rule 12: the decision
   engine stays untouched; equivalence is pinned by an integration test
   asserting API scores == `decisions/retention_recommendations.json`
   values to 1e-12).

Scoring snapshot is the historical `ChurnConfig().snapshot` (2018-06-01,
midnight instant) — the warehouse is static, so the scored population is
computed once per process and cached (immutable by construction; a lock
prevents duplicate concurrent builds).

Failures map to `ModelUnavailable` → HTTP 503 with a generic body; unknown
model ids are a separate `UnknownModel` → 404.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from nexus.db.connection import get_engine
from nexus.evaluation.model_reports import _load
from nexus.ml.churn import (
    ChurnConfig,
    build_features,
    build_matrix,
    load_churn_data,
    positive_proba,
)
from nexus.ml.clv import (
    apply_platt_calibrator,
    assign_deciles,
    hurdle_scores,
    predict_value,
)
from nexus.ml.rfm import build_rfm
from nexus.prescriptive.retention import sha256_file

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[4] / "models"

# model_id -> committed artefacts (bundle required; metrics = evidence JSON)
MODEL_SPECS: dict[str, dict[str, str]] = {
    "churn": {"bundle": "churn_model.joblib", "metrics": "churn_metrics.json"},
    "clv": {"bundle": "clv_model.joblib", "metrics": "clv_metrics.json"},
    "forecast": {"bundle": "forecast_model.joblib", "metrics": "forecast_metrics.json"},
    "rfm": {"bundle": "rfm_model.joblib", "metrics": "rfm_segments.json"},
}


class ModelUnavailable(RuntimeError):
    """Bundle/metrics/warehouse unreachable — routes map this to HTTP 503."""


class UnknownModel(KeyError):
    """No such model_id — routes map this to HTTP 404."""


# --------------------------------------------------------------- caching

_BUNDLE_CACHE: dict[str, Any] = {}
_FRAMES_LOCK = threading.Lock()
_SCORED_FRAME: pd.DataFrame | None = None
_SCORED_PROVENANCE: dict[str, Any] | None = None


def reset_caches() -> None:
    """Drop loaded bundles and the scored population (tests / re-scoring)."""
    global _SCORED_FRAME, _SCORED_PROVENANCE
    with _FRAMES_LOCK:
        _BUNDLE_CACHE.clear()
        _SCORED_FRAME = None
        _SCORED_PROVENANCE = None


def _engine() -> Engine:
    try:
        return get_engine()
    except SQLAlchemyError as exc:
        raise ModelUnavailable("database unreachable") from exc


def load_bundle(model_id: str) -> dict[str, Any]:
    """Load (and cache) one committed bundle; missing/corrupt → 503."""
    if model_id not in MODEL_SPECS:
        raise UnknownModel(model_id)
    if model_id not in _BUNDLE_CACHE:
        path = MODELS_DIR / MODEL_SPECS[model_id]["bundle"]
        try:
            _BUNDLE_CACHE[model_id] = joblib.load(path)
        except (OSError, ValueError, EOFError) as exc:
            logger.error("bundle %s unavailable: %s", path.name, exc)
            raise ModelUnavailable(f"bundle {path.name} unavailable") from exc
    return _BUNDLE_CACHE[model_id]


def _metrics_payload(model_id: str) -> dict[str, Any]:
    name = MODEL_SPECS[model_id]["metrics"]
    if not name:
        return {}
    try:
        return _load(MODELS_DIR / name)
    except (ValueError, OSError) as exc:
        logger.error("metrics %s unavailable: %s", name, exc)
        raise ModelUnavailable(f"metrics {name} unavailable") from exc


# ------------------------------------------------------- inventory/detail


def _headline(model_id: str, bundle: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Small, observed-key summary per model (no invented fields)."""
    if model_id == "churn":
        return {
            "best_model": metrics["best_model"],
            "selection_metric": metrics["selection_metric"],
            "positive_class": metrics["positive_class"],
            "threshold": float(bundle["threshold"]),
        }
    if model_id == "clv":
        return {
            "propensity_model": bundle["propensity_name"],
            "value_model": bundle["value_name"],
            "contract": metrics["contract"],
        }
    if model_id == "forecast":
        return {
            "best_model": metrics["best_model"],
            "selection_metric": metrics["selection_metric"],
            "mase_scale": metrics["mase_scale"],
        }
    return {  # rfm
        "chosen_k": int(bundle["chosen_k"]),
        "segments": len(metrics["segments"]),
    }


def _snapshot_of(model_id: str, bundle: dict[str, Any]) -> str | None:
    if model_id in ("churn", "clv"):
        return str(bundle["config"]["snapshot"])
    if model_id == "rfm":
        return str(bundle["temporal_config"]["snapshot"])
    return None  # forecast has its own window, not the scoring snapshot


def list_models() -> dict[str, Any]:
    models: list[dict[str, Any]] = []
    for model_id, spec in MODEL_SPECS.items():
        bundle = load_bundle(model_id)
        metrics = _metrics_payload(model_id)
        models.append(
            {
                "model_id": model_id,
                "bundle": f"models/{spec['bundle']}",
                "bundle_sha256": sha256_file(MODELS_DIR / spec["bundle"]),
                "metrics": f"models/{spec['metrics']}" if spec["metrics"] else None,
                "snapshot": _snapshot_of(model_id, bundle),
                "headline": _headline(model_id, bundle, metrics),
            }
        )
    return {"models": models}


def model_detail(model_id: str) -> dict[str, Any]:
    if model_id not in MODEL_SPECS:
        raise UnknownModel(model_id)
    bundle = load_bundle(model_id)
    metrics = _metrics_payload(model_id)
    spec = MODEL_SPECS[model_id]
    return {
        "model_id": model_id,
        "bundle": f"models/{spec['bundle']}",
        "bundle_sha256": sha256_file(MODELS_DIR / spec["bundle"]),
        "metrics": f"models/{spec['metrics']}" if spec["metrics"] else None,
        "snapshot": _snapshot_of(model_id, bundle),
        "headline": _headline(model_id, bundle, metrics),
        "bundle_keys": sorted(bundle),
        "feature_names": list(bundle.get("feature_names", [])),
        "threshold": float(bundle["threshold"]) if "threshold" in bundle else None,
        "config": bundle.get("config") or bundle.get("temporal_config"),
        "metrics_payload": metrics,
    }


# --------------------------------------------------------------- scoring


def _build_scored_frame() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Full-population scores — identical pipeline to Phase 6 (see module
    docstring). Returns (frame indexed by customer id, provenance)."""
    temporal = ChurnConfig()
    churn_b = load_bundle("churn")
    clv_b = load_bundle("clv")
    rfm_b = load_bundle("rfm")

    # All three bundles must share the scoring snapshot they were trained on
    # (same guard compute_decisions applies).
    for name, snapshot in (
        ("churn_model.joblib", str(churn_b["config"]["snapshot"])),
        ("clv_model.joblib", str(clv_b["config"]["snapshot"])),
        ("rfm_model.joblib", str(rfm_b["temporal_config"]["snapshot"])),
    ):
        if snapshot != str(temporal.snapshot):
            raise ModelUnavailable(f"{name} snapshot {snapshot} != {temporal.snapshot}")

    segments = _metrics_payload("rfm")["segments"]
    segment_names = {int(s["segment"]): str(s["name"]) for s in segments}

    try:
        data = load_churn_data(_engine(), temporal)
        features = build_features(data["orders"], data["items"], data["payments"], temporal)

        # -- churn risk: raw from the churn bundle, level from CLV's Platt ----
        X_churn = build_matrix(
            features, churn_b["state_categories"], pd.Series(churn_b["fill_values"])
        )
        p_raw_churn = positive_proba(churn_b["model"], X_churn[churn_b["feature_names"]])

        X_clv = build_matrix(
            features, clv_b["state_categories"], pd.Series(clv_b["fill_values"])
        )
        clv_cols = clv_b["feature_names"]
        p_raw_clv = positive_proba(clv_b["propensity_model"], X_clv[clv_cols])
        p_calibrated = apply_platt_calibrator(clv_b["platt_calibrator"], p_raw_clv)
        value_pred = predict_value(clv_b["value_model"], X_clv[clv_cols])
        expected = hurdle_scores(p_calibrated, value_pred)

        # -- segment: bundle scaler + kmeans (rfm_matrix refits — never at
        #    scoring time; rebuild the raw features with its formula) --------
        rfm = build_rfm(data["orders"], temporal)
        raw_matrix = pd.DataFrame(
            {
                "recency_days": rfm["recency_days"].astype(float),
                "log1p_frequency": np.log1p(rfm["frequency_orders"].astype(float)),
                "log1p_monetary": np.log1p(rfm["monetary_total"].astype(float)),
            },
            index=rfm.index,
        )
        scaled = rfm_b["scaler"].transform(raw_matrix[rfm_b["feature_names"]])
        X_segment = pd.DataFrame(
            scaled, index=raw_matrix.index, columns=rfm_b["feature_names"]
        )
        segment = pd.Series(
            rfm_b["kmeans"].predict(X_segment), index=rfm.index, name="segment_id"
        )
    except ModelUnavailable:
        raise
    except (SQLAlchemyError, ValueError) as exc:
        logger.error("scoring pipeline failed: %s", exc)
        raise ModelUnavailable("scoring pipeline unavailable") from exc

    frame = pd.DataFrame(index=features.index)
    frame["p_reorder_raw"] = p_raw_churn
    frame["p_reorder_calibrated"] = p_calibrated
    frame["churn_risk"] = 1.0 - p_calibrated
    frame["value_pred_60d_brl"] = value_pred
    frame["expected_revenue_60d_brl"] = expected
    frame["decile"] = assign_deciles(expected)  # 0 = top, equal-count
    aligned = segment.reindex(frame.index)
    if aligned.isna().any():
        raise ModelUnavailable("segment assignment missing for scored customers")
    frame["segment_id"] = aligned.astype(int)
    frame["segment_name"] = frame["segment_id"].map(segment_names)
    if frame["segment_name"].isna().any():
        raise ModelUnavailable("segment name missing in rfm_segments.json")
    frame["recency_days"] = rfm["recency_days"].reindex(frame.index).astype(int)
    frame["frequency_orders"] = rfm["frequency_orders"].reindex(frame.index).astype(int)
    frame["monetary_total_brl"] = rfm["monetary_total"].reindex(frame.index).astype(float)

    provenance = {
        "snapshot": str(temporal.snapshot),
        "threshold": float(churn_b["threshold"]),
        "bundle_shas": {
            mid: sha256_file(MODELS_DIR / MODEL_SPECS[mid]["bundle"])
            for mid in ("churn", "clv", "rfm")
        },
    }
    return frame, provenance


def _scored() -> tuple[pd.DataFrame, dict[str, Any]]:
    global _SCORED_FRAME, _SCORED_PROVENANCE
    if _SCORED_FRAME is None:
        with _FRAMES_LOCK:
            if _SCORED_FRAME is None:  # double-checked: build once
                _SCORED_FRAME, _SCORED_PROVENANCE = _build_scored_frame()
    return _SCORED_FRAME, _SCORED_PROVENANCE  # type: ignore[return-value]


def score_customers(customer_ids: list[str]) -> dict[str, Any]:
    """Score the requested customers (deduped, order-preserving).

    Unknown ids are reported in `not_found`, never imputed or defaulted.
    """
    frame, provenance = _scored()

    seen: set[str] = set()
    ordered: list[str] = []
    for cid in customer_ids:
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)

    found = [cid for cid in ordered if cid in frame.index]
    not_found = [cid for cid in ordered if cid not in frame.index]

    predictions: list[dict[str, Any]] = []
    threshold = provenance["threshold"]
    for cid in found:
        row = frame.loc[cid]
        predictions.append(
            {
                "customer_id": cid,
                "churn": {
                    "p_reorder_raw": float(row["p_reorder_raw"]),
                    "p_reorder_calibrated": float(row["p_reorder_calibrated"]),
                    "churn_risk": float(row["churn_risk"]),
                    "threshold": threshold,
                    "predicted_reorder": bool(row["p_reorder_raw"] >= threshold),
                },
                "value": {
                    "value_pred_60d_brl": float(row["value_pred_60d_brl"]),
                    "expected_revenue_60d_brl": float(row["expected_revenue_60d_brl"]),
                    "decile": int(row["decile"]),
                },
                "segment": {
                    "segment_id": int(row["segment_id"]),
                    "segment_name": str(row["segment_name"]),
                },
                "profile": {
                    "recency_days": int(row["recency_days"]),
                    "frequency_orders": int(row["frequency_orders"]),
                    "monetary_total_brl": float(row["monetary_total_brl"]),
                },
            }
        )

    return {
        "snapshot": provenance["snapshot"],
        "bundle_shas": provenance["bundle_shas"],
        "requested": len(customer_ids),
        "scored": len(predictions),
        "not_found": not_found,
        "predictions": predictions,
    }
