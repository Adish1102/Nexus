"""Integration tests for nexus.explainability against the live warehouse.

Anchors below are OBSERVED values from real runs of
`uv run python -m nexus.explainability.shap_explain` (2026-12-14), not
aspirations. The full task runs once per module (fixture).

Contracts verified here:
  1. explains the SAVED bundles — Phase-4 evidence files must come back
     byte-identical (read-only guard);
  2. additivity gate < 1e-6 for every SHAP model (observed <= 2.5e-13);
  3. importance shares sum to 1; RFM distance shares too;
  4. determinism — a second execution produces a byte-identical JSON.
"""

import hashlib
import json
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.db.connection import get_engine
from nexus.explainability.shap_explain import (
    ADDITIVITY_TOL,
    MODELS_DIR,
    REPORT_PATH,
    run_explain_task,
)

# Observed anchors (real run, 2026-12-14)
CHURN_TEST_N, CHURN_TRAIN_N = 33_847, 26_666
FORECAST_TEST_N, FORECAST_TRAIN_N = 60, 360
RFM_POPULATION_N = 77_808
RFM_CLUSTER_SIZES = [75_435, 2_373]
CHURN_TOP_FEATURE, CHURN_TOP_SHARE = "recency_days", 0.3678
VALUE_TOP_FEATURE, VALUE_TOP_SHARE = "monetary_total", 0.3224
FORECAST_TOP_FEATURE, FORECAST_TOP_SHARE = "lag_1", 0.3075
RFM_TOP_FEATURE, RFM_TOP_SHARE = "recency_days", 0.5551
RFM_FREQ_SHARE_CEILING = 0.01  # degenerate dimension must stay tiny
N_FIGURES = 8

EVIDENCE_FILES = [
    MODELS_DIR / "churn_metrics.json",
    MODELS_DIR / "clv_metrics.json",
    MODELS_DIR / "forecast_metrics.json",
    MODELS_DIR / "rfm_segments.json",
]


def _reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - skip on any connection failure
        return False


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def engine() -> Engine:
    eng = get_engine()
    if not _reachable(eng):
        pytest.skip("PostgreSQL not reachable")
    return eng


@pytest.fixture(scope="module")
def evidence_before() -> dict[str, str]:
    return {str(path): _sha256(path) for path in EVIDENCE_FILES}


@pytest.fixture(scope="module")
def payload(engine: Engine, evidence_before: dict[str, str]) -> dict:
    """Run the full task once; every test reads this result."""
    result = run_explain_task(engine)
    # read-only guard: Phase-4 evidence must be untouched by Task 5.2
    after = {str(path): _sha256(path) for path in EVIDENCE_FILES}
    assert after == evidence_before, "Phase-4 evidence files were modified"
    return result


# ----------------------------------------------------------------- structure
def test_all_five_sections_present(payload: dict) -> None:
    assert payload["task"] == "model_explainability"
    assert set(payload["models"]) == {
        "churn",
        "clv_propensity",
        "clv_value",
        "forecast",
        "rfm",
    }
    assert payload["shap_version"] == "0.51.0"


def test_explains_saved_cohorts(payload: dict) -> None:
    models = payload["models"]
    assert models["churn"]["explained"] == {"cohort": "test", "n": CHURN_TEST_N}
    assert models["churn"]["background"] == {"cohort": "train", "n": CHURN_TRAIN_N}
    assert models["forecast"]["explained"] == {
        "cohort": "test split",
        "n": FORECAST_TEST_N,
    }
    assert models["forecast"]["background"] == {
        "cohort": "train split",
        "n": FORECAST_TRAIN_N,
    }
    assert models["rfm"]["explained"]["n"] == RFM_POPULATION_N


# -------------------------------------------------------------- correctness
def test_additivity_gate_holds_for_every_shap_model(payload: dict) -> None:
    for name in ("churn", "clv_propensity", "clv_value", "forecast"):
        error = payload["models"][name]["additivity_max_abs_error"]
        assert error < ADDITIVITY_TOL, f"{name}: {error}"
        # observed magnitudes are ~1e-13; anything near the tolerance
        # means the explainer/output pairing silently changed
        assert error < 1e-8, f"{name} additivity suspiciously large: {error}"
    assert "additivity_max_abs_error" not in payload["models"]["rfm"]


def test_clv_propensity_is_bit_for_bit_the_churn_model(payload: dict) -> None:
    """Task 4.6 proved the metrics coincide; SHAP must coincide too."""
    assert (
        payload["models"]["clv_propensity"]["global_importance"]
        == payload["models"]["churn"]["global_importance"]
    )


# -------------------------------------------------------------- importance
def _shares(payload: dict, name: str) -> list[tuple[str, float]]:
    rows = payload["models"][name]["global_importance"]
    key = "share" if "share" in rows[0] else "mean_share"
    return [(row["feature"], row[key]) for row in rows]


def test_importance_shares_sum_to_one(payload: dict) -> None:
    for name in ("churn", "clv_propensity", "clv_value", "forecast", "rfm"):
        rows = payload["models"][name]["global_importance"]
        key = "share" if "share" in rows[0] else "mean_share"
        assert sum(row[key] for row in rows) == pytest.approx(1.0), name


def test_observed_top_features(payload: dict) -> None:
    churn_top = _shares(payload, "churn")[0]
    assert churn_top == (CHURN_TOP_FEATURE, pytest.approx(CHURN_TOP_SHARE, abs=1e-3))
    value_top = _shares(payload, "clv_value")[0]
    assert value_top == (VALUE_TOP_FEATURE, pytest.approx(VALUE_TOP_SHARE, abs=1e-3))
    forecast_top = _shares(payload, "forecast")[0]
    assert forecast_top == (
        FORECAST_TOP_FEATURE,
        pytest.approx(FORECAST_TOP_SHARE, abs=1e-3),
    )
    rfm_top = _shares(payload, "rfm")[0]
    assert rfm_top == (RFM_TOP_FEATURE, pytest.approx(RFM_TOP_SHARE, abs=1e-3))


def test_rfm_frequency_degeneracy_visible_in_shares(payload: dict) -> None:
    """The ~97% single-order population must keep log1p_frequency tiny."""
    shares = dict(_shares(payload, "rfm"))
    assert shares["log1p_frequency"] < RFM_FREQ_SHARE_CEILING


def test_rfm_clusters_match_segments_payload(payload: dict) -> None:
    clusters = payload["models"]["rfm"]["per_cluster"]
    assert [c["n"] for c in clusters] == RFM_CLUSTER_SIZES
    assert sum(c["n"] for c in clusters) == RFM_POPULATION_N
    # every cluster's own shares also sum to 1
    for cluster in clusters:
        assert sum(r["mean_share"] for r in cluster["global_importance"]) == (
            pytest.approx(1.0)
        )


# ------------------------------------------------------------------ outputs
def test_local_examples_present_and_sized(payload: dict) -> None:
    models = payload["models"]
    assert len(models["churn"]["local_examples"]) == 5
    assert len(models["clv_value"]["local_examples"]) == 5
    assert len(models["forecast"]["local_examples"]) == 3
    assert len(models["rfm"]["local_examples"]) == 2  # one per cluster
    for example in models["churn"]["local_examples"]:
        assert example["contributions"][0]["feature"]
        assert 0.0 <= example["p_reorder"] <= 1.0


def test_json_artefact_written_and_nan_free(payload: dict) -> None:
    path = Path(payload["artifacts"]["json_path"])
    text_content = path.read_text(encoding="utf-8")
    assert "NaN" not in text_content and "Infinity" not in text_content
    reloaded = json.loads(text_content)
    assert reloaded["task"] == "model_explainability"


def test_report_written_with_all_sections(payload: dict) -> None:
    report = Path(payload["artifacts"]["report_path"])
    assert report == REPORT_PATH
    content = report.read_text(encoding="utf-8")
    for heading in (
        "# Model Explainability",
        "## 1. Customer churn",
        "## 2. CLV propensity",
        "## 3. CLV value model",
        "## 4. Demand forecast",
        "## 5. RFM segments",
        "## Reproducibility",
        "Additivity evidence",
    ):
        assert heading in content, heading
    # performance references are quoted read-only from Phase 4
    assert "READ-ONLY reference" in content


def test_eight_figures_written(payload: dict) -> None:
    figures = payload["artifacts"]["figures"]
    assert len(figures) == N_FIGURES
    for name in figures:
        path = Path(name)
        assert path.exists() and path.stat().st_size > 0, name
        assert path.suffix == ".png"


def test_rfm_explainer_documented_as_not_shap(payload: dict) -> None:
    rfm = payload["models"]["rfm"]
    assert "distance-contribution" in rfm["explainer"]
    assert "refused" in rfm["explainer"]
    assert payload["protocol"]["platt"].startswith("monotone")


# ------------------------------------------------------------ determinism
def test_second_execution_is_byte_identical(engine: Engine) -> None:
    first = (MODELS_DIR / "shap_explanations.json").read_bytes()
    run_explain_task(engine)
    second = (MODELS_DIR / "shap_explanations.json").read_bytes()
    assert first == second, "SHAP evidence JSON is not deterministic"
