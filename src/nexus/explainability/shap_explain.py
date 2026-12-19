"""Explainability for the Phase-4 models — Task 5.2 (SHAP integration).

Business problem: before retention, inventory or CLV decisions are made
off these scores, a stakeholder must be able to ask "why this customer /
this day?" and get a correct, reproducible answer.

Design contract (every rule here is unit-tested):

1. We explain the SAVED artefacts (`models/*.joblib`) — never a
   retrained copy — so the explanations describe exactly the model that
   scores production rows.
2. Linear pipelines (churn, CLV propensity, forecast ridge) are
   explained with `shap.LinearExplainer` on the pipeline's FINAL
   estimator fed SCALED features: shap refuses sklearn Pipelines
   (InvalidModelError, verified), and because StandardScaler is a
   diagonal affine map, attributions in scaled space map 1:1 onto the
   raw feature names. Units: log-odds (decision_function) for logistic,
   orders/day for ridge.
3. The SHAP background (baseline) is the TRAIN cohort only — the
   distribution the model was fitted on. Test rows are what we explain,
   never what we explain against.
4. The CLV value model (LightGBM) uses `shap.TreeExplainer` — exact,
   no sampling — with outputs in BRL on the raw (unclipped) prediction;
   scoring clips at 0 (predict_value), SHAP does not.
5. The Platt calibrator is a monotone 1-D map on a scalar: no
   per-feature output exists to attribute. Documented as N/A, never
   forced through SHAP.
6. RFM (KMeans) is unsupervised: there is no output function to
   attribute, so SHAP is REFUSED (TypeError) and a distance-contribution
   decomposition is used instead — each customer's per-feature share of
   the squared distance to the assigned centroid (shares sum to 1).
7. Correctness gate: every explained model records
   `additivity_max_abs_error` = max |sum(SHAP) + expected − model output|
   (observed ~1e-13; asserted < 1e-6 in tests). A failure raises.
8. Artefacts are deterministic: no timestamps, stable sorts,
   `allow_nan=False`, byte-identical across reruns (verified by hash).

Artefacts (Task 5.2):
    models/shap_explanations.json   global + local explanations (evidence)
    docs/model_explainability.md    human-readable report
    docs/figures/*.png              8 charts (5 global, 3 local)

CLI:  uv run python -m nexus.explainability.shap_explain
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
from sqlalchemy.engine import Engine

from nexus.ml.churn import (
    MODELS_DIR,
    ChurnConfig,
    build_features,
    build_matrix,
    load_churn_data,
    positive_proba,
    split_cohorts,
)
from nexus.ml.clv import apply_platt_calibrator, hurdle_scores, predict_value
from nexus.ml.forecast import (
    ForecastConfig,
    build_series,
    load_daily_counts,
    split_dates,
)
from nexus.ml.forecast import (
    build_features as build_forecast_features,
)
from nexus.ml.rfm import build_rfm, rfm_matrix

matplotlib.use("Agg")  # headless-safe before any figure is created

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_PATH = PROJECT_ROOT / "docs" / "model_explainability.md"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"

ADDITIVITY_TOL = 1e-6
LOCAL_TOP_K = 8
POSITIVE_COLOR = "#2e7d32"
NEGATIVE_COLOR = "#c62828"


# ------------------------------------------------------------- correctness
def _scalar_expected(value: Any) -> float:
    arr = np.asarray(value, dtype=float).ravel()
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("non-finite or empty SHAP expected value")
    # binary classifiers may expose a 2-vector; last entry = positive class
    return float(arr[-1])


def _additivity_error(values: np.ndarray, expected: float, output: np.ndarray) -> float:
    error = float(np.max(np.abs(values.sum(axis=1) + expected - output)))
    if not np.isfinite(error) or error > ADDITIVITY_TOL:
        raise AssertionError(
            f"SHAP additivity violated: max error {error:.3e} > {ADDITIVITY_TOL:.0e}"
        )
    return error


# --------------------------------------------------------------- explainers
def linear_parts(pipeline: Any) -> tuple[Any, Any]:
    """(scaler, final linear estimator) — shap refuses sklearn Pipelines."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"expected sklearn Pipeline, got {type(pipeline).__name__}")
    scaler, estimator = pipeline[0], pipeline[-1]
    if not hasattr(estimator, "coef_"):
        raise TypeError(
            f"{type(estimator).__name__} is not a linear final estimator — "
            "SHAP attribution for this model family needs a different explainer"
        )
    return scaler, estimator


def explain_linear(
    pipeline: Any, background_raw: pd.DataFrame, explain_raw: pd.DataFrame
) -> dict[str, Any]:
    """Exact LinearExplainer values in the estimator's output units.

    Background = TRAIN rows only (the fitted distribution); explained =
    the requested cohort. Additivity is asserted against the final
    estimator's own output on the scaled matrix.
    """
    scaler, estimator = linear_parts(pipeline)
    background = np.asarray(scaler.transform(background_raw), dtype=float)
    matrix = np.asarray(scaler.transform(explain_raw), dtype=float)
    explainer = shap.LinearExplainer(estimator, background)
    values = np.asarray(explainer(matrix).values, dtype=float)
    if values.shape != matrix.shape:
        raise ValueError(f"unexpected SHAP shape {values.shape} for {matrix.shape}")
    if not np.isfinite(values).all():
        raise ValueError("non-finite SHAP values")
    expected = _scalar_expected(explainer.expected_value)
    if hasattr(estimator, "decision_function"):
        output = np.asarray(estimator.decision_function(matrix), dtype=float)
    else:
        output = np.asarray(estimator.predict(matrix), dtype=float)
    return {
        "values": values,
        "expected_value": expected,
        "additivity_max_abs_error": _additivity_error(values, expected, output),
    }


def explain_tree(model: Any, explain_raw: pd.DataFrame) -> dict[str, Any]:
    """Exact TreeExplainer values (LightGBM) in the model's output units."""
    try:
        explainer = shap.TreeExplainer(model)
    except Exception as exc:  # noqa: BLE001 - re-raised with model-family guidance
        raise TypeError(
            f"{type(model).__name__} is not tree-explainable — unsupervised or "
            "unsupported estimators must not be forced through SHAP"
        ) from exc
    values = np.asarray(explainer(explain_raw).values, dtype=float)
    if values.shape != explain_raw.shape:
        raise ValueError(f"unexpected SHAP shape {values.shape} for {explain_raw.shape}")
    if not np.isfinite(values).all():
        raise ValueError("non-finite SHAP values")
    expected = _scalar_expected(explainer.expected_value)
    output = np.asarray(model.predict(explain_raw), dtype=float)
    return {
        "values": values,
        "expected_value": expected,
        "additivity_max_abs_error": _additivity_error(values, expected, output),
    }


def distance_contributions(
    matrix: np.ndarray, centers: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """Per-feature share of the squared distance to the assigned centroid.

    Rows sum to 1; a customer exactly at a centroid gets all-zero shares
    (no feature contributes — documented, not a NaN).
    """
    matrix = np.asarray(matrix, dtype=float)
    centers = np.asarray(centers, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if matrix.ndim != 2 or centers.ndim != 2 or matrix.shape[1] != centers.shape[1]:
        raise ValueError("matrix/centers shape mismatch")
    if labels.shape != (matrix.shape[0],):
        raise ValueError("labels length mismatch")
    diff2 = (matrix - centers[labels]) ** 2
    total = diff2.sum(axis=1, keepdims=True)
    return np.divide(diff2, total, out=np.zeros_like(diff2), where=total > 0)


# ------------------------------------------------------------ aggregations
def global_importance(values: np.ndarray, feature_names: list[str]) -> list[dict[str, Any]]:
    """Mean |SHAP| per feature, descending; ties keep column order (stable)."""
    if values.ndim != 2 or values.shape[1] != len(feature_names):
        raise ValueError(f"shape {values.shape} vs {len(feature_names)} features")
    if not np.isfinite(values).all():
        raise ValueError("non-finite SHAP values")
    mean_abs = np.abs(values).mean(axis=0)
    mean_signed = values.mean(axis=0)
    total = float(mean_abs.sum())
    if total <= 0:
        raise ValueError("all-zero SHAP values — nothing to rank")
    rows = [
        {
            "feature": str(name),
            "mean_abs_shap": float(ma),
            "mean_signed_shap": float(ms),
            "share": float(ma / total),
        }
        for name, ma, ms in zip(feature_names, mean_abs, mean_signed, strict=True)
    ]
    rows.sort(key=lambda row: -row["mean_abs_shap"])
    return rows


def local_contributions(
    values_row: np.ndarray,
    feature_row: np.ndarray,
    feature_names: list[str],
    top_k: int = LOCAL_TOP_K,
) -> list[dict[str, Any]]:
    """Top-|SHAP| features for one row with RAW feature values (readable)."""
    values_row = np.asarray(values_row, dtype=float)
    feature_row = np.asarray(feature_row, dtype=float)
    if values_row.shape != feature_row.shape or values_row.shape != (len(feature_names),):
        raise ValueError("row shape mismatch")
    order = np.argsort(-np.abs(values_row), kind="stable")[:top_k]
    return [
        {
            "feature": str(feature_names[i]),
            "value": float(feature_row[i]),
            "shap": float(values_row[i]),
        }
        for i in order
    ]


# ------------------------------------------------------------------ figures
def bar_figure(
    labels: list[str],
    values: list[float],
    title: str,
    path: Path,
    *,
    signed: bool = False,
    xlabel: str = "mean |SHAP|",
) -> None:
    """Horizontal bar chart; signed=True colours by contribution direction."""
    if not labels or len(labels) != len(values):
        raise ValueError("labels/values must be non-empty and aligned")
    path.parent.mkdir(parents=True, exist_ok=True)
    if signed:
        colors = [POSITIVE_COLOR if v >= 0 else NEGATIVE_COLOR for v in values]
    else:
        colors = ["#1565c0"] * len(values)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels[::-1], values[::-1], color=colors[::-1])
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("wrote %s", path)


# ------------------------------------------------------- read-only metrics
def _performance_references(out_dir: Path) -> dict[str, Any]:
    """Headline numbers quoted READ-ONLY from the Phase-4 evidence files."""
    churn_m = json.loads((out_dir / "churn_metrics.json").read_text(encoding="utf-8"))
    clv_m = json.loads((out_dir / "clv_metrics.json").read_text(encoding="utf-8"))
    fc_m = json.loads((out_dir / "forecast_metrics.json").read_text(encoding="utf-8"))
    rfm_m = json.loads((out_dir / "rfm_segments.json").read_text(encoding="utf-8"))

    best = churn_m["best_model"]
    churn_c = churn_m["candidates"][best]
    prop_best = clv_m["propensity"]["best"]
    prop_c = clv_m["propensity"]["candidates"][prop_best]
    val_best = clv_m["value"]["best"]
    fc_best = fc_m["best_model"]
    return {
        "churn": {
            "source": "models/churn_metrics.json",
            "best_model": best,
            "validation_avg_precision": churn_c["validation"]["avg_precision"],
            "test_avg_precision": churn_c["test"]["avg_precision"],
            "test_base_rate_reorder": churn_c["test"]["base_rate_reorder"],
            "rare_event_note": churn_m["rare_event_note"],
        },
        "clv_propensity": {
            "source": "models/clv_metrics.json",
            "best_model": prop_best,
            "validation_avg_precision": prop_c["validation"]["avg_precision"],
            "test_avg_precision": prop_c["test"]["avg_precision"],
            "note": "bit-for-bit reproduction of Task 4.3 (proven in Task 4.6)",
        },
        "clv_value": {
            "source": "models/clv_metrics.json",
            "best_model": val_best,
            "test_mae_brl": clv_m["value"]["test"][val_best]["mae"],
            "baseline_test_mae_brl": clv_m["value"]["test"]["mean_value"]["mae"],
            "test_positives": clv_m["value"]["test_positives"],
            "train_positives": clv_m["value"]["train_positives"],
            "combined_spearman": clv_m["combined"]["spearman"],
            "combined_top_decile_lift": clv_m["combined"]["top_decile_lift"],
        },
        "forecast": {
            "source": "models/forecast_metrics.json",
            "best_model": fc_best,
            "validation_mae": fc_m["candidates"]["validation"][fc_best]["mae"],
            "test_mae": fc_m["candidates"]["test"][fc_best]["mae"],
            "test_mase": fc_m["candidates"]["test"][fc_best]["mase"],
            "protocol": fc_m["protocol"],
        },
        "rfm": {
            "source": "models/rfm_segments.json",
            "chosen_k": rfm_m["chosen_k"],
            "overall_reorder_rate": rfm_m["validation"]["overall_rate"],
            "segments": [
                {"segment": s["segment"], "name": s["name"]} for s in rfm_m["segments"]
            ],
            "frequency_degeneracy_share": rfm_m["frequency_degeneracy"][
                "share_single_order"
            ],
        },
        "_metrics_limitations": {
            "clv": clv_m["limitations"],
            "forecast": fc_m["limitations"],
            "rfm": rfm_m["limitations"],
        },
    }


# ---------------------------------------------------------------- sections
def _explain_churn_section(
    bundle: dict[str, Any],
    X: dict[str, pd.DataFrame],
    cohorts: dict[str, pd.Index],
    performance: dict[str, Any],
    figures_dir: Path,
) -> dict[str, Any]:
    feature_names = bundle["feature_names"]
    explained = explain_linear(bundle["model"], X["train"], X["test"])
    scores = positive_proba(bundle["model"], X["test"])
    top = np.argsort(-scores, kind="stable")[:5]
    local = [
        {
            "customer_id": str(X["test"].index[i]),
            "p_reorder": float(scores[i]),
            "contributions": local_contributions(
                explained["values"][i], X["test"].iloc[i].to_numpy(), feature_names
            ),
        }
        for i in top
    ]
    importance = global_importance(explained["values"], feature_names)
    global_fig = figures_dir / "shap_churn_global.png"
    local_fig = figures_dir / "shap_churn_local.png"
    bar_figure(
        [row["feature"] for row in importance[:10]],
        [row["mean_abs_shap"] for row in importance[:10]],
        "Churn model — global feature importance (test cohort)",
        global_fig,
    )
    first = local[0]
    bar_figure(
        [row["feature"] for row in first["contributions"]],
        [row["shap"] for row in first["contributions"]],
        f"Churn — top test customer {first['customer_id'][:12]}… "
        f"(p={first['p_reorder']:.3f})",
        local_fig,
        signed=True,
        xlabel="SHAP (log-odds)",
    )
    return {
        "artefact": str(MODELS_DIR / "churn_model.joblib"),
        "estimator": f"Pipeline(StandardScaler, {type(bundle['model'][-1]).__name__})",
        "model_name": bundle["model_name"],
        "explainer": "shap.LinearExplainer on the final estimator, train background",
        "units": "log-odds of P(will_reorder)",
        "background": {"cohort": "train", "n": int(len(cohorts["train"]))},
        "explained": {"cohort": "test", "n": int(len(cohorts["test"]))},
        "expected_value": explained["expected_value"],
        "additivity_max_abs_error": explained["additivity_max_abs_error"],
        "global_importance": importance,
        "local_examples": local,
        "figures": {"global": str(global_fig), "local": str(local_fig)},
        "performance_reference": performance["churn"],
        "limitations": [
            "SHAP explains the MODEL's behaviour, not causal effects on customers",
            "rare event (<1% base rate): a large log-odds contribution moves a "
            "still-small probability — read contributions against the base rate",
            "background is the train cohort (first order <= 2017-09-30); "
            "explanations are deviations from that population's expected output",
        ],
    }


def _explain_clv_sections(
    bundle: dict[str, Any],
    X: dict[str, pd.DataFrame],
    cohorts: dict[str, pd.Index],
    performance: dict[str, Any],
    figures_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    feature_names = bundle["feature_names"]
    propensity = bundle["propensity_model"]
    value_model = bundle["value_model"]

    # --- propensity (same contract as churn, separate saved artefact) ---
    prop = explain_linear(propensity, X["train"], X["test"])
    prop_importance = global_importance(prop["values"], feature_names)
    prop_global_fig = figures_dir / "shap_clv_propensity_global.png"
    bar_figure(
        [row["feature"] for row in prop_importance[:10]],
        [row["mean_abs_shap"] for row in prop_importance[:10]],
        "CLV propensity — global feature importance (test cohort)",
        prop_global_fig,
    )

    # --- value model (tree, BRL) ---
    val = explain_tree(value_model, X["test"])
    val_importance = global_importance(val["values"], feature_names)
    val_global_fig = figures_dir / "shap_clv_value_global.png"
    bar_figure(
        [row["feature"] for row in val_importance[:10]],
        [row["mean_abs_shap"] for row in val_importance[:10]],
        "CLV value model — global feature importance (test cohort, BRL)",
        val_global_fig,
    )

    # --- combined score: top-5 customers, both component explanations ---
    p_raw = positive_proba(propensity, X["test"])
    p_cal = apply_platt_calibrator(bundle["platt_calibrator"], p_raw)
    v_pred = predict_value(value_model, X["test"])
    combined = hurdle_scores(p_cal, v_pred)
    top = np.argsort(-combined, kind="stable")[:5]
    local = [
        {
            "customer_id": str(X["test"].index[i]),
            "combined_score_brl": float(combined[i]),
            "p_reorder_calibrated": float(p_cal[i]),
            "value_pred_brl": float(v_pred[i]),
            "propensity_contributions": local_contributions(
                prop["values"][i], X["test"].iloc[i].to_numpy(), feature_names
            ),
            "value_contributions": local_contributions(
                val["values"][i], X["test"].iloc[i].to_numpy(), feature_names
            ),
        }
        for i in top
    ]
    val_local_fig = figures_dir / "shap_clv_value_local.png"
    first = local[0]
    bar_figure(
        [row["feature"] for row in first["value_contributions"]],
        [row["shap"] for row in first["value_contributions"]],
        f"CLV value — top combined-score customer {first['customer_id'][:12]}… "
        f"(score={first['combined_score_brl']:.1f} BRL)",
        val_local_fig,
        signed=True,
        xlabel="SHAP (BRL)",
    )

    propensity_section = {
        "artefact": str(MODELS_DIR / "clv_model.joblib") + " [propensity_model]",
        "estimator": f"Pipeline(StandardScaler, {type(propensity[-1]).__name__})",
        "model_name": bundle["propensity_name"],
        "explainer": "shap.LinearExplainer on the final estimator, train background",
        "units": "log-odds of P(reorder)",
        "background": {"cohort": "train", "n": int(len(cohorts["train"]))},
        "explained": {"cohort": "test", "n": int(len(cohorts["test"]))},
        "expected_value": prop["expected_value"],
        "additivity_max_abs_error": prop["additivity_max_abs_error"],
        "global_importance": prop_importance,
        "figures": {"global": str(prop_global_fig)},
        "performance_reference": performance["clv_propensity"],
        "limitations": [
            "bit-for-bit the Task 4.3 model — identical coefficients, so its "
            "explanations coincide with the churn model's",
            "Platt calibrator is a monotone 1-D map: it rescales the LEVEL "
            "only, has no per-feature output, and is therefore not explained",
            "SHAP explains the MODEL, not causal effects; rare event (<1%)",
        ],
    }
    value_section = {
        "artefact": str(MODELS_DIR / "clv_model.joblib") + " [value_model]",
        "estimator": type(value_model).__name__,
        "model_name": bundle["value_name"],
        "explainer": "shap.TreeExplainer (exact, no sampling)",
        "units": "BRL of raw E[revenue | reorder] prediction (unclipped)",
        "background": {"cohort": "n/a (tree_path_dependent)", "n": 0},
        "explained": {"cohort": "test", "n": int(len(cohorts["test"]))},
        "expected_value": val["expected_value"],
        "additivity_max_abs_error": val["additivity_max_abs_error"],
        "global_importance": val_importance,
        "local_examples": local,
        "figures": {"global": str(val_global_fig), "local": str(val_local_fig)},
        "performance_reference": performance["clv_value"],
        "limitations": [
            f"trained on only {performance['clv_value']['train_positives']} "
            "reorderers — explanations describe behaviour on thin support",
            "test MAE edge over the mean baseline is not distinguishable "
            "(CI spans 0, Task 4.6): importance ranks features of a model "
            "whose ranking contribution is unproven",
            "scoring clips predictions at 0 BRL; SHAP explains the raw "
            "output, so sum of contributions can imply a negative value",
        ],
    }
    return propensity_section, value_section


def _explain_forecast_section(
    bundle: dict[str, Any],
    engine: Engine,
    performance: dict[str, Any],
    figures_dir: Path,
) -> dict[str, Any]:
    config = ForecastConfig(**bundle["config"])
    raw = load_daily_counts(engine)
    series = build_series(raw, config)
    features, _target = build_forecast_features(series, config)
    splits = split_dates(config)

    def _slice(bounds: tuple[Any, Any]) -> pd.DataFrame:
        mask = (features.index >= pd.Timestamp(bounds[0])) & (
            features.index <= pd.Timestamp(bounds[1])
        )
        return features.loc[mask]

    X_train = _slice(splits["train"])
    X_test = _slice(splits["test"])
    if list(X_test.columns) != bundle["feature_names"]:
        raise AssertionError("rebuilt forecast features differ from the saved bundle")

    explained = explain_linear(bundle["model"], X_train, X_test)
    feature_names = bundle["feature_names"]
    predictions = np.asarray(bundle["model"].predict(X_test), dtype=float)
    top = np.argsort(-predictions, kind="stable")[:3]
    local = [
        {
            "date": str(X_test.index[i].date()),
            "forecast_orders": float(predictions[i]),
            "contributions": local_contributions(
                explained["values"][i], X_test.iloc[i].to_numpy(), feature_names
            ),
        }
        for i in top
    ]
    importance = global_importance(explained["values"], feature_names)
    global_fig = figures_dir / "shap_forecast_global.png"
    local_fig = figures_dir / "shap_forecast_local.png"
    bar_figure(
        [row["feature"] for row in importance[:10]],
        [row["mean_abs_shap"] for row in importance[:10]],
        "Forecast (ridge) — global feature importance (test window)",
        global_fig,
    )
    first = local[0]
    bar_figure(
        [row["feature"] for row in first["contributions"]],
        [row["shap"] for row in first["contributions"]],
        f"Forecast — highest test day {first['date']} "
        f"({first['forecast_orders']:.0f} orders)",
        local_fig,
        signed=True,
        xlabel="SHAP (orders/day)",
    )
    return {
        "artefact": str(MODELS_DIR / "forecast_model.joblib"),
        "estimator": f"Pipeline(StandardScaler, {type(bundle['model'][-1]).__name__})",
        "model_name": bundle["best_model"],
        "explainer": "shap.LinearExplainer on the final estimator, train background",
        "units": "orders/day (one-day-ahead point forecast)",
        "background": {"cohort": "train split", "n": int(len(X_train))},
        "explained": {"cohort": "test split", "n": int(len(X_test))},
        "expected_value": explained["expected_value"],
        "additivity_max_abs_error": explained["additivity_max_abs_error"],
        "global_importance": importance,
        "local_examples": local,
        "figures": {"global": str(global_fig), "local": str(local_fig)},
        "performance_reference": performance["forecast"],
        "limitations": [
            "walk-forward one-day-ahead protocol: contributions explain "
            "day-ahead forecasts, not fixed-origin multi-step forecasts",
            "calendar features are known in advance but demand shocks "
            "(Black Friday) are not predictable from them — see report",
            "single series, one marketplace (2017-2018)",
        ],
    }


def _explain_rfm_section(
    bundle: dict[str, Any],
    orders: pd.DataFrame,
    config: ChurnConfig,
    segment_names: dict[int, str],
    performance: dict[str, Any],
    figures_dir: Path,
) -> dict[str, Any]:
    rfm = build_rfm(orders, config)
    matrix, refit_scaler = rfm_matrix(rfm)
    saved_scaler = bundle["scaler"]
    if not (
        np.allclose(refit_scaler.mean_, saved_scaler.mean_)
        and np.allclose(refit_scaler.scale_, saved_scaler.scale_)
    ):
        raise AssertionError("refitted RFM scaler differs from the saved bundle scaler")
    if list(matrix.columns) != bundle["feature_names"]:
        raise AssertionError("rebuilt RFM features differ from the saved bundle")

    kmeans = bundle["kmeans"]
    labels = np.asarray(kmeans.predict(matrix), dtype=int)
    shares = distance_contributions(
        matrix.to_numpy(), kmeans.cluster_centers_, labels
    )
    mean_share = shares.mean(axis=0)
    rows = sorted(
        (
            {"feature": str(name), "mean_share": float(share)}
            for name, share in zip(matrix.columns, mean_share, strict=True)
        ),
        key=lambda row: -row["mean_share"],
    )

    per_cluster: list[dict[str, Any]] = []
    exemplar_local: list[dict[str, Any]] = []
    raw = matrix.to_numpy()
    for cluster in range(int(bundle["chosen_k"])):
        members = np.flatnonzero(labels == cluster)
        cluster_share = shares[members].mean(axis=0)
        per_cluster.append(
            {
                "cluster": cluster,
                "segment_name": segment_names.get(cluster, f"segment {cluster}"),
                "n": int(members.size),
                "global_importance": sorted(
                    (
                        {
                            "feature": str(name),
                            "mean_share": float(share),
                        }
                        for name, share in zip(
                            matrix.columns, cluster_share, strict=True
                        )
                    ),
                    key=lambda row: -row["mean_share"],
                ),
            }
        )
        # medoid-style exemplar: customer closest to this centroid
        dist = ((raw[members] - kmeans.cluster_centers_[cluster]) ** 2).sum(axis=1)
        exemplar = int(members[np.argmin(dist)])
        cid = matrix.index[exemplar]
        exemplar_local.append(
            {
                "cluster": cluster,
                "segment_name": segment_names.get(cluster, f"segment {cluster}"),
                "customer_id": str(cid),
                "distance_to_centroid": float(dist.min()),
                "raw_rfm": {
                    "recency_days": int(rfm.loc[cid, "recency_days"]),
                    "frequency_orders": int(rfm.loc[cid, "frequency_orders"]),
                    "monetary_total_brl": float(rfm.loc[cid, "monetary_total"]),
                },
                "contributions": [
                    {
                        "feature": str(name),
                        "value": float(raw[exemplar, j]),
                        "share": float(shares[exemplar, j]),
                    }
                    for j, name in enumerate(matrix.columns)
                ],
            }
        )

    global_fig = figures_dir / "rfm_distance_global.png"
    bar_figure(
        [row["feature"] for row in rows],
        [row["mean_share"] for row in rows],
        "RFM segments — mean distance-contribution share (not SHAP)",
        global_fig,
        xlabel="mean share of squared distance to centroid",
    )
    return {
        "artefact": str(MODELS_DIR / "rfm_model.joblib"),
        "estimator": f"KMeans(k={bundle['chosen_k']}) on StandardScaler RFM matrix",
        "explainer": (
            "distance-contribution decomposition — SHAP is refused for "
            "unsupervised models (no output function to attribute)"
        ),
        "units": "share of squared Euclidean distance in standardised space",
        "explained": {"cohort": "full population at snapshot", "n": int(len(matrix))},
        "global_importance": rows,
        "per_cluster": per_cluster,
        "local_examples": exemplar_local,
        "figures": {"global": str(global_fig)},
        "performance_reference": performance["rfm"],
        "limitations": [
            "not SHAP: shares describe GEOMETRY (distance to centroid), not "
            "an output attribution — magnitudes are not comparable to SHAP",
            "descriptive segmentation: associations only, no causal claim",
            "frequency dimension is degenerate (~97% single-order customers)",
            "contributions are computed in standardised/log1p space; the "
            "value column shows the raw RFM figure for readability",
        ],
    }


# ---------------------------------------------------------------- runner
def run_explain_task(
    engine: Engine,
    out_dir: Path = MODELS_DIR,
    report_path: Path | None = REPORT_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Explain all four Phase-4 artefacts: load SAVED bundles -> rebuild
    feature matrices with each bundle's recorded preprocessing state ->
    exact SHAP (or distance decomposition) -> persist JSON + report +
    figures. Never retrains, never rewrites the Phase-4 evidence files."""
    churn_bundle = joblib.load(out_dir / "churn_model.joblib")
    clv_bundle = joblib.load(out_dir / "clv_model.joblib")
    forecast_bundle = joblib.load(out_dir / "forecast_model.joblib")
    rfm_bundle = joblib.load(out_dir / "rfm_model.joblib")

    # shared temporal contract — both bundles must record the same config
    if churn_bundle["config"] != clv_bundle["config"]:
        raise AssertionError("churn and CLV bundles record different configs")
    if churn_bundle["state_categories"] != clv_bundle["state_categories"]:
        raise AssertionError("churn and CLV bundles record different state categories")
    if churn_bundle["fill_values"] != clv_bundle["fill_values"]:
        raise AssertionError("churn and CLV bundles record different fill values")
    config = ChurnConfig(**churn_bundle["config"])
    if str(config.snapshot) != rfm_bundle["temporal_config"]["snapshot"]:
        raise AssertionError("RFM bundle snapshot differs from the churn config")

    data = load_churn_data(engine, config)
    features = build_features(data["orders"], data["items"], data["payments"], config)
    cohorts = split_cohorts(features, config)
    X = {
        name: build_matrix(
            features.loc[idx],
            churn_bundle["state_categories"],
            pd.Series(churn_bundle["fill_values"]),
        )
        for name, idx in cohorts.items()
    }
    if list(X["train"].columns) != churn_bundle["feature_names"]:
        raise AssertionError("rebuilt feature columns differ from the churn bundle")

    performance = _performance_references(out_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    churn_section = _explain_churn_section(
        churn_bundle, X, cohorts, performance, figures_dir
    )
    propensity_section, value_section = _explain_clv_sections(
        clv_bundle, X, cohorts, performance, figures_dir
    )
    forecast_section = _explain_forecast_section(
        forecast_bundle, engine, performance, figures_dir
    )
    segment_names = {
        int(entry["segment"]): entry["name"]
        for entry in performance["rfm"]["segments"]
    }
    rfm_section = _explain_rfm_section(
        rfm_bundle,
        data["orders"],
        config,
        segment_names,
        performance,
        figures_dir,
    )

    metrics_limitations = performance.pop("_metrics_limitations")
    payload: dict[str, Any] = {
        "task": "model_explainability",
        "shap_version": shap.__version__,
        "protocol": {
            "artefacts": "explains the SAVED models/*.joblib bundles — no retraining",
            "background": "TRAIN cohort only for linear explainers (baseline = the "
            "distribution the model was fitted on)",
            "linear": "shap.LinearExplainer on the pipeline's final estimator over "
            "scaled features (shap refuses sklearn Pipelines; the scaler is a "
            "diagonal affine map, so attributions map 1:1 to raw feature names)",
            "tree": "shap.TreeExplainer (exact, tree_path_dependent) for the "
            "LightGBM value model",
            "rfm": "distance-contribution decomposition — KMeans has no output "
            "function to attribute; SHAP is refused by design",
            "platt": "monotone 1-D map on a scalar — no per-feature output; N/A",
            "additivity_gate": (
                f"max |sum(SHAP) + expected - model output| asserted < {ADDITIVITY_TOL:.0e} "
                "for every explained model"
            ),
            "units": {
                "churn/clv_propensity": "log-odds",
                "clv_value": "BRL (raw, unclipped)",
                "forecast": "orders/day",
                "rfm": "share of squared distance",
            },
        },
        "models": {
            "churn": churn_section,
            "clv_propensity": propensity_section,
            "clv_value": value_section,
            "forecast": forecast_section,
            "rfm": rfm_section,
        },
        "artifacts": {},
    }

    figures = sorted(str(p) for p in figures_dir.glob("*.png"))
    json_path = out_dir / "shap_explanations.json"
    payload["artifacts"] = {
        "json_path": str(json_path),
        "report_path": str(report_path) if report_path else None,
        "figures": figures,
        "metrics_read_only": [
            str(out_dir / "churn_metrics.json"),
            str(out_dir / "clv_metrics.json"),
            str(out_dir / "forecast_metrics.json"),
            str(out_dir / "rfm_segments.json"),
        ],
        "metrics_limitations_quoted": metrics_limitations,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(json_path, payload)
    logger.info("wrote %s", json_path)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_markdown(payload), encoding="utf-8")
        logger.info("wrote %s", report_path)
    return payload


# ------------------------------------------------------------------ output
def _json_default(obj: Any) -> Any:
    """numpy scalars -> python scalars; anything else fails loudly."""
    if isinstance(obj, np.integer | np.floating | np.bool_):
        return obj.item()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Deterministic write: no NaN ever reaches disk (allow_nan=False)."""
    path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(_fmt(cell) for cell in row) + " |" for row in rows]
    return lines


def _performance_lines(perf: dict[str, Any]) -> list[str]:
    if "validation_avg_precision" in perf:
        return _table(
            ["metric", "value"],
            [
                ["best model", perf["best_model"]],
                ["validation AP", perf["validation_avg_precision"]],
                ["test AP", perf["test_avg_precision"]],
                ["test base rate (reorder)", perf.get("test_base_rate_reorder", "n/a")],
            ],
        )
    if "test_mae_brl" in perf:
        return _table(
            ["metric", "value"],
            [
                ["best value model", perf["best_model"]],
                ["test MAE (BRL)", perf["test_mae_brl"]],
                ["baseline test MAE (BRL)", perf["baseline_test_mae_brl"]],
                ["train / test positives", f"{perf['train_positives']} / {perf['test_positives']}"],
                ["combined Spearman", perf["combined_spearman"]],
                ["combined top-decile lift", perf["combined_top_decile_lift"]],
            ],
        )
    if "test_mae" in perf:
        return _table(
            ["metric", "value"],
            [
                ["best model", perf["best_model"]],
                ["validation MAE", perf["validation_mae"]],
                ["test MAE", perf["test_mae"]],
                ["test MASE", perf["test_mase"]],
            ],
        )
    return _table(
        ["metric", "value"],
        [
            ["chosen k", perf["chosen_k"]],
            ["overall reorder rate", perf["overall_reorder_rate"]],
            [
                "single-order share",
                perf.get("frequency_degeneracy_share", "n/a"),
            ],
        ],
    )


def _importance_table(importance: list[dict[str, Any]], top: int = 10) -> list[str]:
    return _table(
        ["feature", "mean |SHAP|", "signed mean", "share"],
        [
            [row["feature"], row["mean_abs_shap"], row["mean_signed_shap"], row["share"]]
            for row in importance[:top]
        ],
    )


def _contribution_table(contributions: list[dict[str, Any]]) -> list[str]:
    if "share" in contributions[0]:
        return _table(
            ["feature", "value", "share"],
            [
                [row["feature"], row["value"], row["share"]]
                for row in contributions
            ],
        )
    return _table(
        ["feature", "value", "SHAP"],
        [
            [row["feature"], row["value"], row["shap"]]
            for row in contributions
        ],
    )


def render_markdown(payload: dict[str, Any]) -> str:
    """Human-readable report: performance (read-only refs), important
    features, limitations, embedded figures, reproducibility."""
    models = payload["models"]
    artifacts = payload["artifacts"]
    lines: list[str] = [
        "# Model Explainability — SHAP (Task 5.2)",
        "",
        "> Generated by `uv run python -m nexus.explainability.shap_explain` — "
        "deterministic (no timestamps), byte-identical across reruns.",
        "> Performance numbers are READ-ONLY references from the Phase-4 "
        "evidence files; this task never rewrites them.",
        "",
        "## Method and correctness contract",
        "",
        "- **Artefacts explained:** the saved `models/*.joblib` bundles — no retraining.",
        "- **Background:** train cohort only for linear explainers.",
        f"- **Linear models:** {payload['protocol']['linear']}",
        f"- **Tree model:** {payload['protocol']['tree']}",
        f"- **RFM:** {payload['protocol']['rfm']}",
        f"- **Platt calibrator:** {payload['protocol']['platt']}",
        f"- **Additivity gate:** {payload['protocol']['additivity_gate']}",
        f"- **shap version:** {payload['shap_version']}",
        "",
        "### Additivity evidence (observed)",
        "",
    ]
    lines += _table(
        ["model", "max |sum(SHAP) + expected − output|", "units"],
        [
            [
                name,
                section["additivity_max_abs_error"],
                section["units"],
            ]
            for name, section in models.items()
            if "additivity_max_abs_error" in section
        ],
    )
    lines += [""]

    # ---- churn ----
    churn = models["churn"]
    lines += [
        "## 1. Customer churn — "
        f"`{churn['model_name']}`",
        "",
        "### Performance (reference: `models/churn_metrics.json`)",
        "",
        *_performance_lines(churn["performance_reference"]),
        "",
        "### Global feature importance (test cohort)",
        "",
        *_importance_table(churn["global_importance"]),
        "",
        f"![Churn global importance](figures/{Path(churn['figures']['global']).name})",
        "",
        "### Local explanation — highest-risk test customer",
        "",
        f"customer `{churn['local_examples'][0]['customer_id']}`, "
        f"P(reorder) = {churn['local_examples'][0]['p_reorder']:.4f} "
        "(business view: inactivity risk = 1 − p)",
        "",
        *_contribution_table(churn["local_examples"][0]["contributions"]),
        "",
        f"![Churn local]({'figures/' + Path(churn['figures']['local']).name})",
        "",
        "### Limitations",
        "",
        *[f"- {item}" for item in churn["limitations"]],
        "",
    ]

    # ---- clv propensity ----
    prop = models["clv_propensity"]
    lines += [
        "## 2. CLV propensity — "
        f"`{prop['model_name']}`",
        "",
        "### Performance (reference: `models/clv_metrics.json`)",
        "",
        *_performance_lines(prop["performance_reference"]),
        "",
        "### Global feature importance (test cohort)",
        "",
        *_importance_table(prop["global_importance"]),
        "",
        f"![CLV propensity global importance]({'figures/' + Path(prop['figures']['global']).name})",
        "",
        "### Limitations",
        "",
        *[f"- {item}" for item in prop["limitations"]],
        "",
    ]

    # ---- clv value ----
    value = models["clv_value"]
    lines += [
        "## 3. CLV value model — "
        f"`{value['model_name']}`",
        "",
        "### Performance (reference: `models/clv_metrics.json`)",
        "",
        *_performance_lines(value["performance_reference"]),
        "",
        "### Global feature importance (test cohort, BRL)",
        "",
        *_importance_table(value["global_importance"]),
        "",
        f"![CLV value global importance]({'figures/' + Path(value['figures']['global']).name})",
        "",
        "### Local explanation — top combined-score customer",
        "",
        f"customer `{value['local_examples'][0]['customer_id']}`, "
        f"combined score = {value['local_examples'][0]['combined_score_brl']:.2f} BRL "
        f"(p = {value['local_examples'][0]['p_reorder_calibrated']:.4f}, "
        f"value = {value['local_examples'][0]['value_pred_brl']:.2f} BRL)",
        "",
        "Value-model contributions:",
        "",
        *_contribution_table(value["local_examples"][0]["value_contributions"]),
        "",
        "Propensity contributions:",
        "",
        *_contribution_table(value["local_examples"][0]["propensity_contributions"]),
        "",
        f"![CLV value local]({'figures/' + Path(value['figures']['local']).name})",
        "",
        "### Limitations",
        "",
        *[f"- {item}" for item in value["limitations"]],
        *[f"- {item}" for item in artifacts["metrics_limitations_quoted"]["clv"]],
        "",
    ]

    # ---- forecast ----
    forecast = models["forecast"]
    lines += [
        "## 4. Demand forecast — "
        f"`{forecast['model_name']}`",
        "",
        "### Performance (reference: `models/forecast_metrics.json`)",
        "",
        *_performance_lines(forecast["performance_reference"]),
        "",
        "### Global feature importance (test window)",
        "",
        *_importance_table(forecast["global_importance"]),
        "",
        f"![Forecast global importance]({'figures/' + Path(forecast['figures']['global']).name})",
        "",
        "### Local explanation — highest test day",
        "",
        f"date `{forecast['local_examples'][0]['date']}`, "
        f"forecast = {forecast['local_examples'][0]['forecast_orders']:.1f} orders",
        "",
        *_contribution_table(forecast["local_examples"][0]["contributions"]),
        "",
        f"![Forecast local]({'figures/' + Path(forecast['figures']['local']).name})",
        "",
        "### Limitations",
        "",
        *[f"- {item}" for item in forecast["limitations"]],
        *[f"- {item}" for item in artifacts["metrics_limitations_quoted"]["forecast"]],
        "",
    ]

    # ---- rfm ----
    rfm = models["rfm"]
    lines += [
        "## 5. RFM segments — distance decomposition (NOT SHAP)",
        "",
        "### Performance (reference: `models/rfm_segments.json`)",
        "",
        *_performance_lines(rfm["performance_reference"]),
        "",
        "### Global feature importance (mean share of squared distance)",
        "",
        *_table(
            ["feature", "mean share"],
            [[row["feature"], row["mean_share"]] for row in rfm["global_importance"]],
        ),
        "",
        "",
        f"![RFM distance shares]({'figures/' + Path(rfm['figures']['global']).name})",
        "",
        "### Per-cluster shares",
        "",
    ]
    for cluster in rfm["per_cluster"]:
        lines += [
            f"**Cluster {cluster['cluster']} — {cluster['segment_name']}** "
            f"(n = {cluster['n']})",
            "",
            *_table(
                ["feature", "mean share"],
                [
                    [row["feature"], row["mean_share"]]
                    for row in cluster["global_importance"]
                ],
            ),
            "",
        ]
    lines += [
        "### Local explanation — exemplar per cluster (closest to centroid)",
        "",
    ]
    for example in rfm["local_examples"]:
        lines += [
            f"**Cluster {example['cluster']} — {example['segment_name']}**: "
            f"customer `{example['customer_id']}` "
            f"(recency {example['raw_rfm']['recency_days']} d, "
            f"frequency {example['raw_rfm']['frequency_orders']}, "
            f"monetary {example['raw_rfm']['monetary_total_brl']:.2f} BRL)",
            "",
            *_contribution_table(example["contributions"]),
            "",
        ]
    lines += [
        "### Limitations",
        "",
        *[f"- {item}" for item in rfm["limitations"]],
        *[f"- {item}" for item in artifacts["metrics_limitations_quoted"]["rfm"]],
        "",
    ]

    # ---- reproducibility ----
    lines += [
        "## Reproducibility",
        "",
        "- Command: `uv run python -m nexus.explainability.shap_explain`",
        f"- shap {payload['shap_version']}; deterministic (no timestamps, stable "
        "sorts, `allow_nan=False`) — two consecutive runs are byte-identical",
        "- Evidence JSON: `models/shap_explanations.json`",
        "- Metrics referenced read-only:",
        *[f"  - `{path}`" for path in artifacts["metrics_read_only"]],
        "- Figures:",
        *[f"  - `{path}`" for path in artifacts["figures"]],
        "",
    ]
    return "\n".join(lines)


def format_summary(payload: dict[str, Any]) -> str:
    """Compact terminal summary for the CLI."""
    lines = [f"== model explainability (shap {payload['shap_version']}) =="]
    for name, section in payload["models"].items():
        # RFM rows carry `mean_share` (distance geometry), the rest `share`
        top3 = ", ".join(
            f"{row['feature']} ({row.get('share', row.get('mean_share', 0.0)) * 100:.1f}%)"
            for row in section["global_importance"][:3]
        )
        additivity = section.get("additivity_max_abs_error")
        add_txt = f"additivity {additivity:.1e}" if additivity is not None else "n/a"
        lines.append(f"{name:<16} {add_txt:<20} top: {top3}")
    lines.append(f"wrote {payload['artifacts']['json_path']}")
    if payload["artifacts"]["report_path"]:
        lines.append(f"wrote {payload['artifacts']['report_path']}")
    lines.append(f"figures: {len(payload['artifacts']['figures'])} png")
    return "\n".join(lines)


def main() -> None:
    """CLI entry point: uv run python -m nexus.explainability.shap_explain"""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    from nexus.db.connection import get_engine  # deferred: unit tests need no DB

    payload = run_explain_task(get_engine())
    print()
    print(format_summary(payload))


if __name__ == "__main__":
    main()
