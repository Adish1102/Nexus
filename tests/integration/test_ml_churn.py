"""Integration tests for nexus.ml.churn against the live warehouse.

Anchors below are OBSERVED values from real runs of
`uv run python -m nexus.ml.churn` (2026-12-13), not aspirations.
The pipeline runs once per module (fixture) because training four
candidates takes ~90s.

Headline reality encoded here: Olist is ~96.6% one-time buyers, so the
reorder event is below 1% in every cohort — a rare-event problem where
AP must be read against the base rate.
"""

import json
from pathlib import Path

import joblib
import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.db.connection import get_engine
from nexus.ml.churn import MODELS_DIR, run_churn_task

# Observed cohort anchors (entity-disjoint, chronological, midnight cuts)
TRAIN_N, TRAIN_POS = 26_666, 89
VAL_N, VAL_POS = 17_295, 57
TEST_N, TEST_POS = 33_847, 171
TEST_BASE = TEST_POS / TEST_N  # 0.005052146423612137
STATE_CATEGORIES = ["SP", "RJ", "MG", "RS", "PR", "SC"]


def _reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - skip on any connection failure
        return False


@pytest.fixture(scope="module")
def engine() -> Engine:
    eng = get_engine()
    if not _reachable(eng):
        pytest.skip("PostgreSQL not reachable")
    return eng


@pytest.fixture(scope="module")
def payload(engine: Engine) -> dict:
    """Run the full task once; every test reads this result."""
    return run_churn_task(engine)


def test_cohort_anchors_match_observed_warehouse(payload: dict) -> None:
    cohorts = payload["cohorts"]
    assert cohorts["train"]["n"] == TRAIN_N
    assert cohorts["train"]["will_reorder_n"] == TRAIN_POS
    assert cohorts["val"]["n"] == VAL_N
    assert cohorts["val"]["will_reorder_n"] == VAL_POS
    assert cohorts["test"]["n"] == TEST_N
    assert cohorts["test"]["will_reorder_n"] == TEST_POS
    # midnight-instant cutoff semantics (documented in ChurnConfig):
    # train acquisitions stop before the cutoff day itself
    assert cohorts["train"]["first_order_max"] == "2017-09-29"
    assert cohorts["test"]["first_order_min"] == "2017-12-31"
    assert cohorts["test"]["first_order_max"] == "2018-05-31"


def test_rare_event_base_rate_is_the_structural_finding(payload: dict) -> None:
    """Every cohort's reorder rate is < 1% — the defining constraint."""
    for name in ("train", "val", "test"):
        rate = payload["cohorts"][name]["will_reorder_rate"]
        assert rate < 0.01, name
    assert payload["cohorts"]["val"]["will_reorder_rate"] == pytest.approx(
        VAL_POS / VAL_N
    )
    assert "rare-event" in payload["rare_event_note"]


def test_metric_polarity_positive_class_is_will_reorder(payload: dict) -> None:
    """Regression guard for the polarity bug: if metrics scored
    is_inactive (99.5% base rate) the baseline AP would be ~0.995."""
    base = payload["candidates"]["majority_baseline"]
    for split in ("validation", "test"):
        res = base[split]
        assert res["avg_precision"] == pytest.approx(res["base_rate_reorder"])
        assert res["roc_auc"] == 0.5
    assert base["test"]["base_rate_reorder"] == pytest.approx(TEST_BASE)
    assert payload["positive_class"] == "will_reorder"
    # no candidate can look "excellent" at a 0.5% base rate
    for name, cand in payload["candidates"].items():
        for split in ("validation", "test"):
            assert cand[split]["avg_precision"] < 0.5, f"{name}/{split}"


def test_selection_uses_validation_ap_only(payload: dict) -> None:
    val_aps = {
        name: cand["validation"]["avg_precision"]
        for name, cand in payload["candidates"].items()
    }
    expected = max(val_aps, key=val_aps.get)
    assert payload["best_model"] == expected == "logistic_regression"
    assert "test never used" in payload["selection_metric"]


def test_best_model_beats_baseline_on_both_splits(payload: dict) -> None:
    best = payload["candidates"][payload["best_model"]]
    base = payload["candidates"]["majority_baseline"]
    assert best["validation"]["avg_precision"] > base["validation"]["avg_precision"]
    assert best["test"]["avg_precision"] > base["test"]["avg_precision"]
    # observed: val AP 0.0156 vs base 0.0033 (~4.7x); test AP 0.0086 vs 0.0051
    assert best["validation"]["avg_precision"] == pytest.approx(0.0156, abs=1e-3)
    assert best["test"]["lift_at_k_reorder"] > 1.0
    assert best["test"]["precision_at_k_reorder"] > TEST_BASE


def test_every_candidate_reports_consistent_metrics(payload: dict) -> None:
    assert set(payload["candidates"]) == {
        "majority_baseline",
        "logistic_regression",
        "random_forest",
        "lightgbm",
    }
    for name, cand in payload["candidates"].items():
        for split, n, positives in (
            ("validation", VAL_N, VAL_POS),
            ("test", TEST_N, TEST_POS),
        ):
            res = cand[split]
            assert res["n"] == n, f"{name}/{split}"
            # threshold chosen on validation is frozen for test
            if split == "test":
                assert res["threshold"] == cand["validation"]["threshold"], name
            cm = res["confusion_matrix"]
            assert sum(sum(row) for row in cm) == n, f"{name}/{split}"
            assert cm[1][0] + cm[1][1] == positives, f"{name}/{split} positives"
            for key in ("avg_precision", "roc_auc", "f1", "balanced_accuracy"):
                assert 0.0 <= res[key] <= 1.0, f"{name}/{split}/{key}"
            assert 0.0 <= res["threshold"] <= 1.0, name


def test_inactive_targeting_is_undiscriminating(payload: dict) -> None:
    """Structural evidence: at a 99.5% inactive base rate, ranking by
    P(inactive) gives lift ~1.0 — 'target the inactive' has no
    discriminative content; only P(reorder) ranking is informative."""
    best = payload["candidates"][payload["best_model"]]
    assert 0.99 <= best["test"]["lift_at_k_inactive"] <= 1.01
    assert best["test"]["lift_at_k_reorder"] > 1.0


def test_state_categories_fitted_on_train_only(payload: dict) -> None:
    assert payload["state_categories_train_only"] == STATE_CATEGORIES


def test_artifacts_are_loadable_and_self_consistent(payload: dict) -> None:
    model_path = Path(payload["artifacts"]["model_path"])
    metrics_path = Path(payload["artifacts"]["metrics_path"])
    assert model_path.exists() and metrics_path.exists()
    assert model_path.parent == MODELS_DIR

    bundle = joblib.load(model_path)
    assert bundle["model_name"] == payload["best_model"]
    assert bundle["feature_names"] == payload["artifacts"]["feature_names"]
    assert len(bundle["feature_names"]) == payload["artifacts"]["n_features"] == 21
    assert bundle["threshold"] == pytest.approx(
        payload["candidates"][payload["best_model"]]["validation"]["threshold"]
    )
    assert str(bundle["config"]["snapshot"]) == "2018-06-01"
    assert bundle["selection_metric"] == "validation avg_precision"

    on_disk = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert on_disk["best_model"] == payload["best_model"]
    assert on_disk == payload
