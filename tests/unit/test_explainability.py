"""Unit tests for nexus.explainability.shap_explain (no database).

Synthetic models with hand-computed expectations. The three critical
contracts get the most attention:
  1. additivity — sum(SHAP) + expected must equal the model output;
  2. refusal — unsupervised/non-linear estimators are never forced
     through SHAP;
  3. deterministic, NaN-free JSON output.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nexus.explainability.shap_explain import (
    ADDITIVITY_TOL,
    _additivity_error,
    _scalar_expected,
    bar_figure,
    distance_contributions,
    explain_linear,
    explain_tree,
    format_summary,
    global_importance,
    linear_parts,
    local_contributions,
    render_markdown,
    write_json,
)


def _linear_pipeline(task: str = "clf") -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    """Fit a small scaler+linear pipeline; return (model, train, test)."""
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        rng.normal(size=(200, 4)), columns=["f_a", "f_b", "f_c", "f_d"]
    )
    if task == "clf":
        y = (X["f_a"] + 0.5 * X["f_b"] > 0).astype(int)
        model = Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=0)),
            ]
        )
    else:
        y = 2.0 * X["f_a"] - X["f_c"] + rng.normal(size=200)
        model = Pipeline(
            steps=[("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]
        )
    model.fit(X, y)
    return model, X.iloc[:150], X.iloc[150:]


# ------------------------------------------------------------- explainers
def test_linear_parts_returns_scaler_and_estimator() -> None:
    model, _, _ = _linear_pipeline()
    scaler, estimator = linear_parts(model)
    assert isinstance(scaler, StandardScaler)
    assert hasattr(estimator, "coef_")


def test_linear_parts_rejects_non_pipeline() -> None:
    with pytest.raises(TypeError, match="expected sklearn Pipeline"):
        linear_parts(LogisticRegression())


def test_linear_parts_rejects_non_linear_final_estimator() -> None:
    pipeline = Pipeline(
        steps=[("scale", StandardScaler()), ("km", KMeans(n_clusters=2, n_init=2))]
    )
    with pytest.raises(TypeError, match="not a linear final estimator"):
        linear_parts(pipeline)


def test_explain_linear_additivity_holds_exactly() -> None:
    model, train, test = _linear_pipeline("clf")
    result = explain_linear(model, train, test)
    assert result["values"].shape == test.shape
    assert result["additivity_max_abs_error"] < ADDITIVITY_TOL
    assert np.isfinite(result["expected_value"])


def test_explain_linear_ridge_uses_predict_output() -> None:
    model, train, test = _linear_pipeline("reg")
    result = explain_linear(model, train, test)
    assert result["additivity_max_abs_error"] < ADDITIVITY_TOL


def test_explain_tree_additivity_holds() -> None:
    rng = np.random.default_rng(11)
    X = pd.DataFrame(rng.normal(size=(120, 3)), columns=["a", "b", "c"])
    y = X["a"] * 2 + rng.normal(size=120)
    model = LGBMRegressor(n_estimators=20, random_state=0, verbose=-1)
    model.fit(X, y)
    result = explain_tree(model, X)
    assert result["values"].shape == X.shape
    assert result["additivity_max_abs_error"] < ADDITIVITY_TOL


def test_explain_tree_refuses_unsupervised_model() -> None:
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
    km = KMeans(n_clusters=2, n_init=2, random_state=0).fit(X)
    with pytest.raises(TypeError, match="not tree-explainable"):
        explain_tree(km, X)


def test_additivity_error_raises_above_tolerance() -> None:
    values = np.ones((5, 3))
    with pytest.raises(AssertionError, match="additivity violated"):
        _additivity_error(values, expected=0.0, output=np.full(5, 100.0))


def test_scalar_expected_rejects_non_finite() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        _scalar_expected(np.array([np.nan]))
    assert _scalar_expected(np.array([1.5])) == 1.5
    # 2-vector: last entry (positive class) wins
    assert _scalar_expected(np.array([0.1, 0.9])) == 0.9


# ------------------------------------------------------------ aggregations
def test_global_importance_hand_computed() -> None:
    # feature a: |1|, |3| -> mean 2 ; feature b: |-2|, |4| -> mean 3
    values = np.array([[1.0, -2.0], [3.0, 4.0]])
    rows = global_importance(values, ["a", "b"])
    assert [row["feature"] for row in rows] == ["b", "a"]  # descending
    assert rows[0]["mean_abs_shap"] == pytest.approx(3.0)
    assert rows[0]["share"] == pytest.approx(0.6)
    assert rows[1]["share"] == pytest.approx(0.4)
    assert rows[0]["mean_signed_shap"] == pytest.approx(1.0)  # (-2 + 4) / 2
    assert sum(row["share"] for row in rows) == pytest.approx(1.0)


def test_global_importance_stable_ties_keep_column_order() -> None:
    values = np.ones((4, 3))
    rows = global_importance(values, ["x", "y", "z"])
    assert [row["feature"] for row in rows] == ["x", "y", "z"]


def test_global_importance_rejects_shape_mismatch_and_all_zero() -> None:
    with pytest.raises(ValueError, match="shape"):
        global_importance(np.ones((2, 3)), ["a", "b"])
    with pytest.raises(ValueError, match="all-zero"):
        global_importance(np.zeros((2, 2)), ["a", "b"])
    with pytest.raises(ValueError, match="non-finite"):
        global_importance(np.array([[np.nan, 1.0]]), ["a", "b"])


def test_local_contributions_top_k_with_raw_values() -> None:
    names = ["a", "b", "c"]
    shap_row = np.array([0.5, -3.0, 1.0])
    feature_row = np.array([10.0, 20.0, 30.0])
    rows = local_contributions(shap_row, feature_row, names, top_k=2)
    assert len(rows) == 2
    assert rows[0] == {"feature": "b", "value": 20.0, "shap": -3.0}
    assert rows[1]["feature"] == "c"


def test_local_contributions_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        local_contributions(np.ones(3), np.ones(2), ["a", "b", "c"])


# -------------------------------------------------- distance decomposition
def test_distance_contributions_hand_computed() -> None:
    # customer 0 at [3, 4] vs centroid [0, 0]: squared 9 and 16 of 25
    matrix = np.array([[3.0, 4.0]])
    centers = np.array([[0.0, 0.0]])
    labels = np.array([0])
    shares = distance_contributions(matrix, centers, labels)
    assert shares[0, 0] == pytest.approx(9 / 25)
    assert shares[0, 1] == pytest.approx(16 / 25)
    assert shares.sum(axis=1) == pytest.approx(1.0)


def test_distance_contributions_row_at_centroid_is_zero_not_nan() -> None:
    matrix = np.array([[1.0, 1.0], [2.0, 2.0]])
    centers = np.array([[1.0, 1.0]])
    labels = np.array([0, 0])
    shares = distance_contributions(matrix, centers, labels)
    assert np.isfinite(shares).all()
    assert shares[0].sum() == 0.0  # exactly at centroid -> no contributor
    assert shares[1].sum() == pytest.approx(1.0)


def test_distance_contributions_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        distance_contributions(np.ones((2, 3)), np.ones((2, 2)), np.array([0, 1]))
    with pytest.raises(ValueError, match="labels length"):
        distance_contributions(np.ones((2, 3)), np.ones((2, 3)), np.array([0]))


# ------------------------------------------------------------------ output
def test_write_json_is_deterministic_and_nan_free(tmp_path: Path) -> None:
    payload = {"task": "x", "value": np.float64(1.5), "count": np.int64(3)}
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    write_json(first, payload)
    write_json(second, payload)
    assert first.read_bytes() == second.read_bytes()
    assert "NaN" not in first.read_text(encoding="utf-8")
    assert json.loads(first.read_text(encoding="utf-8"))["value"] == 1.5


def test_write_json_refuses_nan(tmp_path: Path) -> None:
    with pytest.raises(ValueError):  # allow_nan=False
        write_json(tmp_path / "bad.json", {"v": float("nan")})


def test_bar_figure_writes_png(tmp_path: Path) -> None:
    path = tmp_path / "chart.png"
    bar_figure(["a", "b"], [1.0, -2.0], "t", path, signed=True)
    assert path.exists() and path.stat().st_size > 0


def test_bar_figure_rejects_unaligned_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="aligned"):
        bar_figure(["a"], [1.0, 2.0], "t", tmp_path / "x.png")


def test_format_summary_handles_share_and_mean_share_keys() -> None:
    # regression: RFM rows carry `mean_share`, the others `share`
    payload = {
        "shap_version": "0.51.0",
        "models": {
            "rfm": {
                "global_importance": [
                    {"feature": "recency_days", "mean_share": 0.555},
                ],
            },
            "churn": {
                "global_importance": [
                    {"feature": "recency_days", "share": 0.3678},
                ],
                "additivity_max_abs_error": 1e-15,
            },
        },
        "artifacts": {"json_path": "j.json", "report_path": None, "figures": []},
    }
    out = format_summary(payload)
    assert "recency_days (55.5%)" in out
    assert "recency_days (36.8%)" in out
    assert "additivity 1.0e-15" in out


def test_render_markdown_contains_required_sections() -> None:
    # minimal payload exercising every section branch
    def section(extra: dict | None = None) -> dict:
        base = {
            "global_importance": [
                {"feature": "f", "mean_abs_shap": 1.0,
                 "mean_signed_shap": 0.5, "share": 1.0}
            ],
            "figures": {"global": "g.png", "local": "l.png"},
            "performance_reference": {"best_model": "m"},
            "limitations": ["lim"],
        }
        base.update(extra or {})
        return base

    rfm_section = section(
        {
            "global_importance": [{"feature": "f", "mean_share": 1.0}],
            "figures": {"global": "g.png"},
            "performance_reference": {
                "chosen_k": 2, "overall_reorder_rate": 0.004,
                "frequency_degeneracy_share": 0.96,
            },
            "per_cluster": [
                {"cluster": 0, "segment_name": "s", "n": 10,
                 "global_importance": [{"feature": "f", "mean_share": 1.0}]}
            ],
            "local_examples": [
                {"cluster": 0, "segment_name": "s", "customer_id": "c",
                 "raw_rfm": {"recency_days": 1, "frequency_orders": 1,
                             "monetary_total_brl": 2.0},
                 "contributions": [{"feature": "f", "value": 0.0, "share": 1.0}]}
            ],
        }
    )
    payload = {
        "shap_version": "0.51.0",
        "protocol": {k: "p" for k in
                     ("linear", "tree", "rfm", "platt", "additivity_gate")},
        "models": {
            "churn": section({
                "model_name": "logistic_regression",
                "additivity_max_abs_error": 1e-15,
                "units": "log-odds",
                "local_examples": [
                    {"customer_id": "c1", "p_reorder": 0.5,
                     "contributions": [{"feature": "f", "value": 1.0,
                                        "shap": 0.1}]}
                ],
                "performance_reference": {
                    "best_model": "logistic_regression",
                    "validation_avg_precision": 0.01,
                    "test_avg_precision": 0.008,
                    "test_base_rate_reorder": 0.005,
                },
            }),
            "clv_propensity": section({
                "model_name": "logistic_regression",
                "additivity_max_abs_error": 1e-15,
                "units": "log-odds",
                "performance_reference": {
                    "best_model": "logistic_regression",
                    "validation_avg_precision": 0.01,
                    "test_avg_precision": 0.008,
                },
            }),
            "clv_value": section({
                "model_name": "lightgbm_value",
                "additivity_max_abs_error": 1e-13,
                "units": "BRL",
                "local_examples": [
                    {"customer_id": "c1", "combined_score_brl": 10.0,
                     "p_reorder_calibrated": 0.1, "value_pred_brl": 100.0,
                     "value_contributions": [{"feature": "f", "value": 1.0,
                                             "shap": 0.1}],
                     "propensity_contributions": [{"feature": "f", "value": 1.0,
                                                  "shap": 0.1}]}
                ],
                "performance_reference": {
                    "best_model": "lightgbm_value",
                    "test_mae_brl": 104.0, "baseline_test_mae_brl": 107.0,
                    "train_positives": 89, "test_positives": 171,
                    "combined_spearman": -0.006,
                    "combined_top_decile_lift": 1.06,
                },
            }),
            "forecast": section({
                "model_name": "ridge",
                "additivity_max_abs_error": 1e-14,
                "units": "orders/day",
                "local_examples": [
                    {"date": "2018-07-01", "forecast_orders": 100.0,
                     "contributions": [{"feature": "f", "value": 1.0,
                                        "shap": 0.1}]}
                ],
                "performance_reference": {
                    "best_model": "ridge", "validation_mae": 26.0,
                    "test_mae": 30.0, "test_mase": 1.0,
                },
            }),
            "rfm": rfm_section,
        },
        "artifacts": {
            "metrics_read_only": ["m.json"],
            "metrics_limitations_quoted": {
                "clv": ["clv-lim"], "forecast": ["fc-lim"], "rfm": ["rfm-lim"],
            },
            "figures": ["f1.png"],
        },
    }
    report = render_markdown(payload)
    for heading in (
        "# Model Explainability",
        "## Method and correctness contract",
        "## 1. Customer churn",
        "## 2. CLV propensity",
        "## 3. CLV value model",
        "## 4. Demand forecast",
        "## 5. RFM segments",
        "## Reproducibility",
    ):
        assert heading in report, heading
    assert "clv-lim" in report and "fc-lim" in report and "rfm-lim" in report
    assert "distance decomposition (NOT SHAP)" in report
