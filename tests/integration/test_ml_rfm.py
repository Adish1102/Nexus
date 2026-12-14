"""Integration tests for nexus.ml.rfm against the live warehouse.

Anchors below are OBSERVED values from real runs of
`uv run python -m nexus.ml.rfm` (2026-12-14), not aspirations.
The pipeline runs once per module (fixture) because K selection fits
10 KMeans models.

Headline observations encoded here:
  * population = 77,808 — identical to Task 4.3's eligible customers
    (shared loader, shared temporal contract);
  * overall reorders = 317 = Task 4.3's 89 + 57 + 171 — the two tasks
    must agree by construction, and this test proves they do;
  * chosen k = 2 with a decisive silhouette (0.71 vs 0.40 at k=3): the
    dominant structure of this customer base is one-time vs repeat;
  * Cramér's V = 0.026 — significant (p ~ 9e-13) but tiny: with n=78k
    the effect size, not the p-value, is the story.
"""

import json
from pathlib import Path

import joblib
import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.db.connection import get_engine
from nexus.ml.rfm import CLUSTER_FEATURES, render_markdown, run_rfm_task

CUSTOMERS_N = 77_808
ORDERS_USED = 80_450
SINGLE_ORDER_N = 75_435
REPEAT_N = 2_373
OVERALL_REORDERS = 317  # == Task 4.3's 89 + 57 + 171
CHOSEN_K = 2
SEGMENT_N = [75_435, 2_373]
SEGMENT_REORDERS = [285, 32]
CHI_SQUARE = 51.0602
CRAMERS_V = 0.026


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
    return run_rfm_task(engine)


def test_population_matches_task_4_3_contract(payload: dict) -> None:
    """Shared loader + shared snapshot => identical population."""
    assert payload["population"]["customers"] == CUSTOMERS_N
    assert payload["population"]["orders_used"] == ORDERS_USED
    assert payload["snapshot"] == "2018-06-01"


def test_frequency_degeneracy_is_measured_not_hidden(payload: dict) -> None:
    deg = payload["frequency_degeneracy"]
    assert deg["customers_with_orders_ge_2"] == REPEAT_N
    assert deg["share_single_order"] == pytest.approx(SINGLE_ORDER_N / CUSTOMERS_N)
    distribution = {row["score"]: row["n"] for row in deg["f_score_distribution"]}
    # hand-verified rank-percentile result: one-timers -> bin 3, repeats -> 5
    assert distribution == {3: SINGLE_ORDER_N, 5: REPEAT_N}


def test_k_selection_table_and_rule(payload: dict) -> None:
    selection = payload["selection"]
    assert [row["k"] for row in selection] == list(range(2, 11))
    silhouettes = {row["k"]: row["silhouette"] for row in selection}
    assert payload["chosen_k"] == CHOSEN_K
    # decisive win, not a coin flip: 0.71 at k=2 vs 0.40 at k=3
    assert silhouettes[2] == pytest.approx(0.7126, abs=1e-3)
    assert silhouettes[2] == max(silhouettes.values())
    assert silhouettes[3] == pytest.approx(0.3960, abs=1e-3)
    assert silhouettes[3] < silhouettes[2] - 0.2
    for row in selection:
        assert -1.0 <= row["silhouette"] <= 1.0
        assert row["calinski_harabasz"] > 0
        assert row["davies_bouldin"] > 0
    assert "silhouette" in payload["selection_rule"]
    assert "ties -> smaller k" in payload["selection_rule"]


def test_segment_profiles_are_structurally_consistent(payload: dict) -> None:
    segments = payload["segments"]
    assert [seg["n"] for seg in segments] == SEGMENT_N
    assert sum(seg["n"] for seg in segments) == CUSTOMERS_N
    assert sum(seg["share"] for seg in segments) == pytest.approx(1.0)
    assert sum(seg["revenue_share"] for seg in segments) == pytest.approx(1.0)
    # the k=2 split IS one-time vs repeat buyers
    seg0, seg1 = segments
    assert seg0["repeat_share"] == 0.0
    assert seg1["repeat_share"] == 1.0
    assert seg0["median_frequency"] == 1.0
    assert seg1["median_frequency"] == 2.0
    # deterministic rule-derived names (population-median quadrants)
    assert seg0["name"] == "Recent · Low-value"
    assert seg1["name"] == "Recent · High-value · Repeat-heavy"
    # observed medians
    assert seg0["median_recency_days"] == pytest.approx(178, abs=1)
    assert seg1["median_recency_days"] == pytest.approx(161, abs=1)
    assert seg0["median_monetary_brl"] == pytest.approx(104.42, abs=0.01)
    assert seg1["median_monetary_brl"] == pytest.approx(221.93, abs=0.01)
    assert seg0["revenue_share"] == pytest.approx(0.943, abs=0.001)


def test_validation_cross_task_agreement(payload: dict) -> None:
    """The overall count must equal Task 4.3's positives (89+57+171)."""
    validation = payload["validation"]
    assert validation["overall_n"] == CUSTOMERS_N
    assert validation["overall_reorder_n"] == OVERALL_REORDERS
    assert validation["overall_rate"] == pytest.approx(OVERALL_REORDERS / CUSTOMERS_N)
    per_segment = {row["segment"]: row for row in validation["per_segment"]}
    assert per_segment[0]["reorder_n"] == SEGMENT_REORDERS[0]
    assert per_segment[1]["reorder_n"] == SEGMENT_REORDERS[1]
    # repeat buyers reorder ~3.5x as often in the next 60 days
    assert per_segment[1]["reorder_rate"] == pytest.approx(0.0135, abs=0.0005)
    assert per_segment[1]["reorder_rate"] > 3 * per_segment[0]["reorder_rate"]
    for row in validation["per_segment"]:
        assert 0.0 <= row["ci_low"] <= row["reorder_rate"] <= row["ci_high"] <= 1.0
        assert row["n"] == SEGMENT_N[row["segment"]]


def test_validation_test_result_carries_effect_size_and_assumptions(
    payload: dict,
) -> None:
    test = payload["validation"]["test"]
    assert test["test"] == "Chi-square test of independence"
    assert test["statistic"] == pytest.approx(CHI_SQUARE, abs=0.01)
    assert test["pvalue"] == pytest.approx(8.958e-13, rel=0.01)
    assert test["effect_size_name"] == "cramers_v"
    assert test["effect_size"] == pytest.approx(CRAMERS_V, abs=0.001)
    # significant but TINY — the effect size is the story, not the p-value
    assert test["significant"] is True
    assert test["verdict"] == "reject H0"
    assert test["effect_size"] < 0.1  # negligible-to-small association
    assert test["assumptions"]
    assert any("expected count" in item for item in test["assumptions"])


def test_artifacts_are_loadable_and_self_consistent(payload: dict) -> None:
    model_path = Path(payload["artifacts"]["model_path"])
    metrics_path = Path(payload["artifacts"]["metrics_path"])
    report_path = Path(payload["artifacts"]["report_path"])
    assert model_path.exists() and metrics_path.exists() and report_path.exists()

    bundle = joblib.load(model_path)
    assert bundle["chosen_k"] == payload["chosen_k"]
    assert bundle["feature_names"] == CLUSTER_FEATURES
    assert bundle["rfm_columns"] == [
        "recency_days",
        "frequency_orders",
        "monetary_total",
    ]
    assert bundle["kmeans"].n_clusters == payload["chosen_k"]
    assert bundle["kmeans"].random_state == 42
    assert bundle["scaler"].mean_.shape == (3,)
    assert bundle["config"]["k_max"] == 10
    assert bundle["temporal_config"]["snapshot"] == "2018-06-01"

    on_disk = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert on_disk == payload  # JSON round-trip fidelity (tuples -> lists fix)

    # report is a pure function of the payload: regenerate and compare
    text_on_disk = report_path.read_text(encoding="utf-8")
    assert text_on_disk == render_markdown(payload)
    assert "nan" not in text_on_disk.lower()


def test_report_states_contract_and_no_bare_nan(payload: dict) -> None:
    md = render_markdown(payload)
    assert "**Association, not a causal effect**" in md
    assert "2018-06-01" in md
    assert "## Limitations" in md
    assert "317 / 77,808" in md
    assert "cramers_v = 0.026" in md
    # deterministic: same payload -> identical bytes
    assert render_markdown(payload) == md
