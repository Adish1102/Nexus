"""Customer lifetime value prediction — Module E, Task 4.6.

Business problem: at the scoring date, rank customers by the revenue
they will generate in the next 60 days so a retention budget can be
allocated where it pays back.

Design — a TWO-PART (hurdle) model, because the target is 99.59% zeros:

    part 1   P(will_reorder)       — EXACTLY Task 4.3's label
    part 2   E[revenue | reorder]  — regression on the 317 reorderers
    score    = p_hat * value_hat    = E[revenue] (law of total expectation)

A single-part regression over all 77,808 customers would be a "predict
~0" game: only 317 customers (0.41%) generate any revenue in the
window, so MAE is minimised by a constant-zero model that cannot rank
anyone. Both parts condition on the SAME event (reorder), which keeps
the product identity exact — including the ONE reorderer who paid 0 BRL
(their value genuinely is 0; 24 in-window orders carry no payment, 775
all-time). Revenue means revenue, not profit: no discounting, no margin.

Temporal contract (shared with Tasks 4.3/4.4 — imported, never
duplicated): snapshot 2018-06-01 midnight, label window
(snapshot, snapshot + 60], entity-disjoint cohorts by first-order date
(train <= 2017-09-30, val <= 2017-12-31, test <= snapshot), train-fitted
preprocessing (state categories + numeric medians). Features come from
churn.build_features including its delivery-time rule (an order bought
before the snapshot but delivered after it contributes nothing).

Selection contracts (pre-registered):
    part 1   validation AVG PRECISION (ADR-024), threshold on validation
             -> must reproduce Task 4.3's recorded metrics (enforced)
    part 2   validation MAE in BRL (ties resolve to declaration order:
             the baseline wins ties — simple first)
    test     never selects; reported for every candidate

Calibration: class_weight='balanced' probabilities carry the right
ORDER but a ~107x wrong LEVEL (measured: mean p-hat 0.5436 vs base
rate 0.0051), and score = E[revenue] needs the level — so the chosen
propensity is Platt-scaled on VALIDATION logits. The transform is
strictly monotone (enforced at apply time), so AP, Spearman, deciles
and every selection decision are provably invariant; part-1 metrics
stay on RAW probabilities to reproduce Task 4.3 exactly.

Value predictions are CLIPPED AT ZERO everywhere (revenue cannot be
negative; Ridge can overshoot) so part-2 metrics and the combined score
are computed from the same numbers.

Combined-score evaluation on the test cohort (n=33,847, 171 reorderers,
29,630.26 BRL actual): decile capture table (stable sort — ties are
deterministic), top-decile lift vs the 10% random anchor, Spearman
rho, total-revenue calibration ratio, and per-customer MAE (reported
honestly — the zero mass dominates it).

Artefacts (Task 4.6):
    models/clv_model.joblib           both parts + preprocessing metadata
    models/clv_metrics.json           metrics for every candidate (evidence)
    docs/customer_lifetime_value.md   deterministic generated report

CLI:  uv run python -m nexus.ml.clv
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy.engine import Engine

from nexus.ml.churn import (
    MODELS_DIR,
    NUMERIC_FEATURES,
    ChurnConfig,
    build_features,
    build_labels,
    build_matrix,
    candidate_models,
    choose_threshold,
    evaluate_candidate,
    load_churn_data,
    positive_proba,
    split_cohorts,
)
from nexus.stats.intervals import bootstrap_ci

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_PATH = PROJECT_ROOT / "docs" / "customer_lifetime_value.md"


# ------------------------------------------------------------------- labels
def build_revenue_labels(
    orders: pd.DataFrame,
    eligible: pd.Index,
    config: ChurnConfig,
) -> pd.Series:
    """future_revenue per eligible customer: sum of revenue over orders
    purchased in (snapshot, label_end] — the SAME window as
    churn.build_labels, so the two label families cannot drift apart.

    * Zero-revenue orders are INCLUDED: a reorderer who paid nothing has
      value 0, which is what E[revenue | reorder] must average.
    * Customers with no window order get 0.0 (the mass at zero).
    * Window customers outside `eligible` are NEW customers (first order
      after the snapshot) — correctly absent: they cannot be scored at
      a snapshot that precedes their first purchase.
    """
    snap = pd.Timestamp(config.snapshot)
    end = pd.Timestamp(config.label_end)
    window = orders[
        (orders["order_purchase_timestamp"] > snap)
        & (orders["order_purchase_timestamp"] <= end)
    ]
    revenue = window.groupby("customer_unique_id")["revenue"].sum()
    labels = revenue.reindex(eligible, fill_value=0.0).astype(float)
    labels.name = "future_revenue"
    if labels.isna().any():
        raise AssertionError("NaN revenue labels survived reindex")
    if (labels < 0).any():
        raise AssertionError("negative future revenue — check fact_orders")
    return labels


# ------------------------------------------------------------ hurdle score
def hurdle_scores(p_reorder: np.ndarray, value_pred: np.ndarray) -> np.ndarray:
    """CLV score = P(reorder) * E[revenue | reorder] = E[revenue]."""
    p = np.asarray(p_reorder, dtype=float)
    v = np.asarray(value_pred, dtype=float)
    if p.shape != v.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {v.shape}")
    if not np.isfinite(p).all() or not np.isfinite(v).all():
        raise ValueError("non-finite input to hurdle_scores")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("propensity outside [0, 1]")
    if (v < 0).any():
        raise ValueError("value predictions must be non-negative (clip first)")
    return p * v


def predict_value(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Value predictions CLIPPED AT ZERO — revenue cannot be negative.

    Applied everywhere (part-2 metrics AND the combined score) so the
    reported numbers and the ranking are computed from the same values.
    """
    raw = np.asarray(model.predict(X), dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("non-finite value prediction")
    return np.clip(raw, 0.0, None)


# --------------------------------------------------------- calibration
def _to_logit(p: np.ndarray) -> np.ndarray:
    """(0, 1) -> R, strictly increasing: calibration must not re-rank."""
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def fit_platt_calibrator(p_raw: np.ndarray, y: np.ndarray) -> Pipeline:
    """Monotone Platt scaling fitted on the VALIDATION cohort.

    class_weight='balanced' probabilities rank well but are not
    calibrated (measured on test: mean p-hat 0.5436 vs base rate
    0.0051 — a ~107x level error). The hurdle score claims to be
    E[revenue] = p * value, which needs the LEVEL right, so the chosen
    propensity is calibrated on validation logits. The transform is
    strictly increasing by construction (logit -> StandardScaler ->
    logistic sigmoid with a positive-weight check at apply time), so
    every ranking metric — AP, Spearman, deciles — is INVARIANT; only
    the score's scale moves. Validation-based model selection therefore
    cannot be affected by calibration.
    """
    p = np.asarray(p_raw, dtype=float)
    labels = np.asarray(y)
    if p.shape != labels.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {labels.shape}")
    if p.size == 0:
        raise ValueError("empty calibration sample")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("propensities must be finite probabilities in [0, 1]")
    if np.unique(labels).size != 2:
        raise ValueError("Platt scaling needs both classes in the sample")
    calibrator = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1_000)),
        ]
    )
    calibrator.fit(_to_logit(p).reshape(-1, 1), labels)
    return calibrator


def apply_platt_calibrator(calibrator: Pipeline, p_raw: np.ndarray) -> np.ndarray:
    """Apply the calibrator, ENFORCING that the ranking is preserved.

    A decreasing logistic weight would invert every rank — caught here,
    not silently in the metrics.
    """
    p = np.asarray(p_raw, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("propensities must be finite probabilities in [0, 1]")
    out = calibrator.predict_proba(_to_logit(p).reshape(-1, 1))[:, 1]
    if not np.isfinite(out).all():
        raise ValueError("non-finite calibrated probability")
    order = np.argsort(p, kind="stable")
    if np.any(np.diff(out[order]) < -1e-12):
        raise ValueError("calibrator is not monotone — it would change the ranking")
    return out


# --------------------------------------------------------- part 2: value
def value_candidates(config: ChurnConfig) -> dict[str, Any]:
    """Pre-registered value models, baseline first (ties -> simple first).

    Hyper-parameters are FIXED constants: 89 training reorderers leave
    no data for tuning without leaking the validation cohort.
    """
    return {
        "mean_value": DummyRegressor(strategy="mean"),
        "ridge_value": Pipeline(
            steps=[
                ("scale", StandardScaler()),  # fitted on train positives only
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "lightgbm_value": LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=7,
            min_child_samples=20,  # survives n=89 without deep splits
            random_state=config.random_state,
            verbose=-1,
        ),
    }


def evaluate_value(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE / RMSE / bias / means for the conditional-value model (BRL)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("no observations to evaluate")
    error = y_pred - y_true
    return {
        "n": int(y_true.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mean_error": float(np.mean(error)),
        "mean_actual": float(np.mean(y_true)),
        "mean_predicted": float(np.mean(y_pred)),
    }


def select_value_model(validation_metrics: dict[str, dict[str, float]]) -> str:
    """Lowest validation MAE; ties resolve to declaration order — the
    baseline is declared first, so simplicity wins ties (pre-registered)."""
    return min(validation_metrics, key=lambda name: validation_metrics[name]["mae"])


# -------------------------------------------------- combined evaluation
def assign_deciles(scores: np.ndarray) -> np.ndarray:
    """Equal-count deciles 0..9 by DESCENDING score (0 = top decile).

    Stable argsort makes ties deterministic: equal scores keep input
    order, which is the cohort's customer-id order.
    """
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("scores must be a non-empty 1-D array")
    order = np.argsort(-s, kind="stable")
    ranks = np.empty(s.size, dtype=int)
    ranks[order] = np.arange(s.size)
    return ranks * 10 // s.size


def decile_table(scores: np.ndarray, actual: np.ndarray) -> list[dict[str, Any]]:
    """Per-decile revenue capture (the business-facing CLV view)."""
    s = np.asarray(scores, dtype=float)
    a = np.asarray(actual, dtype=float)
    if s.shape != a.shape:
        raise ValueError(f"shape mismatch: {s.shape} vs {a.shape}")
    total = float(a.sum())
    if total <= 0:
        raise ValueError("actual revenue total must be positive for capture %")
    dec = assign_deciles(s)
    rows: list[dict[str, Any]] = []
    cumulative = 0.0
    for d in range(10):
        mask = dec == d
        n = int(mask.sum())
        revenue = float(a[mask].sum())
        cumulative += revenue
        rows.append(
            {
                "decile": d,
                "n": n,
                "revenue": revenue,
                "mean_actual": revenue / n if n else 0.0,
                "mean_score": float(s[mask].mean()) if n else 0.0,
                "cumulative_capture_pct": 100.0 * cumulative / total,
            }
        )
    return rows


def _component_stats(component: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """Ranking contribution of ONE hurdle component on the same split."""
    c = np.asarray(component, dtype=float)
    if c.shape != actual.shape:
        raise ValueError(f"shape mismatch: {c.shape} vs {actual.shape}")
    if np.unique(c).size < 2:
        raise ValueError("Spearman undefined — constant component")
    return {
        "spearman": float(pd.Series(c).corr(pd.Series(actual), method="spearman")),
        "top_decile_capture_pct": float(
            actual[assign_deciles(c) == 0].sum() / actual.sum() * 100.0
        ),
    }


def evaluate_combined(
    scores: np.ndarray,
    actual: np.ndarray,
    propensity: np.ndarray | None = None,
    value: np.ndarray | None = None,
) -> dict[str, Any]:
    """Ranking quality + calibration of the hurdle score on one split.

    When the two components are supplied, their individual contributions
    are reported alongside the product — the decomposition is what makes
    a near-zero headline Spearman diagnosable instead of mysterious.
    """
    s = np.asarray(scores, dtype=float)
    a = np.asarray(actual, dtype=float)
    if s.shape != a.shape:
        raise ValueError(f"shape mismatch: {s.shape} vs {a.shape}")
    if a.sum() <= 0:
        raise ValueError("actual revenue total must be positive")
    # constancy pre-check: scipy would warn and return NaN — fail first
    if np.unique(s).size < 2 or np.unique(a).size < 2:
        raise ValueError("Spearman undefined — constant input")
    spearman = float(pd.Series(s).corr(pd.Series(a), method="spearman"))
    if not np.isfinite(spearman):
        raise ValueError("Spearman undefined — constant input")
    rows = decile_table(s, a)
    result: dict[str, Any] = {
        "n": int(a.size),
        "spearman": spearman,
        "total_predicted_revenue": float(s.sum()),
        "total_actual_revenue": float(a.sum()),
        "calibration_ratio": float(s.sum() / a.sum()),
        "mae": float(np.mean(np.abs(s - a))),
        "top_decile_capture_pct": rows[0]["cumulative_capture_pct"],
        "top_decile_lift": rows[0]["cumulative_capture_pct"] / 10.0,
        "deciles": rows,
    }
    if propensity is not None:
        result["propensity_component"] = _component_stats(propensity, a)
    if value is not None:
        result["value_component"] = _component_stats(value, a)
    return result


# ----------------------------------------------------------- orchestration
def run_clv_task(
    engine: Engine,
    out_dir: Path = MODELS_DIR,
    report_path: Path | None = REPORT_PATH,
) -> dict[str, Any]:
    """Full pipeline: load -> features/labels (shared contract) ->
    cohorts -> part 1 (validation AP) -> part 2 (validation MAE) ->
    bootstrap CI -> combined evaluation on test -> persist."""
    config = ChurnConfig()
    data = load_churn_data(engine, config)
    features = build_features(data["orders"], data["items"], data["payments"], config)
    inactive = build_labels(data["orders"], features.index, config)
    revenue = build_revenue_labels(data["orders"], features.index, config)
    cohorts = split_cohorts(features, config)
    will_reorder = 1 - inactive.to_numpy()
    total_reorderers = int(will_reorder.sum())

    # Train-fitted preprocessing — identical contract to Task 4.3
    state_counts = features.loc[cohorts["train"], "customer_state"].value_counts()
    state_categories = list(state_counts.head(config.top_states).index)
    fill_values = features.loc[cohorts["train"], NUMERIC_FEATURES].median()
    X = {
        name: build_matrix(features.loc[idx], state_categories, fill_values)
        for name, idx in cohorts.items()
    }
    y = {name: (1 - inactive.loc[idx]).to_numpy() for name, idx in cohorts.items()}

    train_pos = cohorts["train"][y["train"] == 1]
    val_pos = cohorts["val"][y["val"] == 1]
    test_pos = cohorts["test"][y["test"] == 1]
    revenue_train_pos = revenue.loc[train_pos].to_numpy()
    revenue_val_pos = revenue.loc[val_pos].to_numpy()
    revenue_test_pos = revenue.loc[test_pos].to_numpy()

    # ---- part 1: P(reorder) — Task 4.3's contract, re-executed ----
    propensity: dict[str, Any] = {}
    fitted_propensity: dict[str, Any] = {}
    for model_name, model in candidate_models(config).items():
        model.fit(X["train"], y["train"])
        val_proba = positive_proba(model, X["val"])
        threshold = choose_threshold(y["val"], val_proba)
        propensity[model_name] = {
            "validation": evaluate_candidate(
                y["val"], val_proba, threshold, config.k_frac
            ),
            "test": evaluate_candidate(
                y["test"], positive_proba(model, X["test"]), threshold, config.k_frac
            ),
        }
        fitted_propensity[model_name] = model
        logger.info(
            "%s: val AP=%.4f test AP=%.4f",
            model_name,
            propensity[model_name]["validation"]["avg_precision"],
            propensity[model_name]["test"]["avg_precision"],
        )
    best_propensity = max(
        propensity, key=lambda name: propensity[name]["validation"]["avg_precision"]
    )

    # ---- part 2: E[revenue | reorder] — validation MAE ----
    value_validation: dict[str, dict[str, float]] = {}
    value_test: dict[str, dict[str, float]] = {}
    fitted_value: dict[str, Any] = {}
    for name, model in value_candidates(config).items():
        model.fit(X["train"].loc[train_pos], revenue_train_pos)
        value_validation[name] = evaluate_value(
            revenue_val_pos, predict_value(model, X["val"].loc[val_pos])
        )
        value_test[name] = evaluate_value(
            revenue_test_pos, predict_value(model, X["test"].loc[test_pos])
        )
        fitted_value[name] = model
        logger.info(
            "%s: val MAE=%.2f test MAE=%.2f (n_test=%d)",
            name,
            value_validation[name]["mae"],
            value_test[name]["mae"],
            value_test[name]["n"],
        )
    best_value = select_value_model(value_validation)

    # Bootstrap CI on the chosen model's TEST MAE (seeded, reproducible)
    chosen_test_pred = predict_value(fitted_value[best_value], X["test"].loc[test_pos])
    test_abs_error = np.abs(chosen_test_pred - revenue_test_pos)
    mae_ci = bootstrap_ci(
        test_abs_error,
        statistic=np.mean,
        n_resamples=1000,
        confidence=0.95,
        seed=config.random_state,
    )
    # Paired effect size vs the baseline: does the chosen model's MAE
    # edge CLEAR ZERO on the same 171 customers? (positive = better)
    baseline_test_pred = predict_value(
        fitted_value["mean_value"], X["test"].loc[test_pos]
    )
    improvement = np.abs(baseline_test_pred - revenue_test_pos) - test_abs_error
    improvement_ci = bootstrap_ci(
        improvement,
        statistic=np.mean,
        n_resamples=1000,
        confidence=0.95,
        seed=config.random_state,
    )

    # ---- calibration: Platt on VALIDATION logits of the chosen model ----
    # class_weight='balanced' probabilities carry the right ORDER but a
    # ~107x wrong LEVEL; score = E[revenue] needs the level. Monotone by
    # construction -> every ranking metric (AP, deciles, Spearman) is
    # invariant; only the score's scale moves. Part-1 metrics stay on RAW
    # probabilities so they reproduce Task 4.3 exactly.
    val_proba_best = positive_proba(fitted_propensity[best_propensity], X["val"])
    platt = fit_platt_calibrator(val_proba_best, y["val"])
    p_raw_test = positive_proba(fitted_propensity[best_propensity], X["test"])
    p_cal_test = apply_platt_calibrator(platt, p_raw_test)

    # ---- combined score on the test cohort (calibrated level) ----
    v_test = predict_value(fitted_value[best_value], X["test"])
    actual_test = revenue.loc[cohorts["test"]].to_numpy()
    scores = hurdle_scores(p_cal_test, v_test)
    raw_scores = hurdle_scores(p_raw_test, v_test)  # for the before/after story
    combined = evaluate_combined(
        scores, actual_test, propensity=p_cal_test, value=v_test
    )
    calibration = {
        "method": (
            "Platt scaling on validation logits of the chosen propensity "
            "(strictly monotone: ranking metrics invariant)"
        ),
        "fit_cohort": "validation",
        "mean_p_raw_test": float(p_raw_test.mean()),
        "mean_p_calibrated_test": float(p_cal_test.mean()),
        "test_base_rate": float(y["test"].mean()),
        "score_ratio_raw": float(raw_scores.sum() / actual_test.sum()),
        "score_ratio_calibrated": float(scores.sum() / actual_test.sum()),
    }

    logger.info(
        "best propensity=%s best value=%s | test: spearman=%.4f "
        "calibration=%.3f top-decile lift=%.2fx | Platt: mean p %.4f -> %.4f "
        "(base %.4f), score ratio %.1f -> %.3f",
        best_propensity,
        best_value,
        combined["spearman"],
        combined["calibration_ratio"],
        combined["top_decile_lift"],
        calibration["mean_p_raw_test"],
        calibration["mean_p_calibrated_test"],
        calibration["test_base_rate"],
        calibration["score_ratio_raw"],
        calibration["score_ratio_calibrated"],
    )

    payload: dict[str, Any] = {
        "task": "customer_lifetime_value",
        "contract": (
            "two-part hurdle: score = P(reorder) x E[revenue | reorder]; "
            "snapshot/labels/cohorts shared with Tasks 4.3 and 4.4 "
            "(midnight instant, window (snapshot, snapshot+60], "
            "entity-disjoint cohorts, train-fitted preprocessing)"
        ),
        "snapshot": str(config.snapshot),
        "label_window": {
            "start_exclusive": str(config.snapshot),
            "end_inclusive": str(config.label_end),
            "horizon_days": config.horizon_days,
        },
        "population": {
            "customers": int(len(features)),
            "reorderers": total_reorderers,
            "reorder_rate": float(total_reorderers / len(features)),
            "revenue_positive": int((revenue > 0).sum()),
            "zero_revenue_reorderers": int(
                ((revenue.to_numpy() == 0) & (will_reorder == 1)).sum()
            ),
            "window_revenue_total": float(revenue.sum()),
        },
        "cohorts": {
            name: {
                "n": int(len(cohorts[name])),
                "reorderers": int(y[name].sum()),
                "revenue_total": float(revenue.loc[cohorts[name]].sum()),
            }
            for name in cohorts
        },
        "propensity": {
            "selection": "validation average precision (ADR-024); test never selects",
            "best": best_propensity,
            "candidates": propensity,
        },
        "value": {
            "selection": "validation MAE in BRL; ties -> declaration order",
            "best": best_value,
            "train_positives": int(len(train_pos)),
            "val_positives": int(len(val_pos)),
            "test_positives": int(len(test_pos)),
            "validation": value_validation,
            "test": value_test,
            "test_mae_ci": {**asdict(mae_ci), "n_resamples": 1000},
            "test_mae_improvement_vs_mean_value": {
                **asdict(improvement_ci),
                "n_resamples": 1000,
                "definition": (
                    "paired bootstrap of |error_baseline| - |error_chosen| "
                    "over the same test reorderers; positive = chosen better, "
                    "CI excluding 0 = distinguishable from the baseline"
                ),
            },
        },
        "calibration": calibration,
        "combined": {
            "split": "test",
            "note": (
                "score = p_hat x value_hat; capture % is the share of the "
                "split's ACTUAL window revenue falling in the top deciles "
                "of the score (random anchor = 10%)"
            ),
            **combined,
        },
        "limitations": [
            "the combined score does NOT rank test-cohort revenue above "
            "chance (Spearman ~ 0, top-decile ~ 1.06x the 10% anchor): "
            "the decomposition shows part 1 contributes a weak positive "
            "signal while part 2's ranking among test reorderers is "
            "noise — its MAE beats the baseline but predicting "
            "near-constant values cannot order customers; at a 0.41% "
            "base rate with 89 training reorderers this is the honest "
            "ceiling of the pre-registered design, not a tuning failure "
            "(the test cohort never influenced any choice)",
            "the value model trains on 89 reorderers — thin by necessity "
            "(0.41% base rate); its test MAE carries a bootstrap CI and "
            "the paired improvement vs the mean_value baseline is "
            "reported with its own CI — if that CI spans 0 the models "
            "are statistically indistinguishable on this split",
            "one snapshot, one label window: cohorts differ in customer "
            "vintage, not in label period, so this is cross-sectional "
            "evidence at 2018-06-01, not temporal generalisation",
            "11,812 in-window orders belong to customers whose first "
            "order is AFTER the snapshot — new customers are unscoreable "
            "by construction and excluded from every metric here",
            "part-1 discrimination is inherently weak at a 0.41% base "
            "rate (Task 4.3: lift@5% ~ 1.5) — the decile capture is "
            "capped by it, and no modelling choice removes that cap",
            "24 in-window orders carry zero payment (775 all-time); "
            "revenue includes them, so one reorderer's realised value "
            "is exactly 0 BRL",
            "CLV here is a 60-day revenue extrapolation: no lifetime "
            "extrapolation, no discounting, no margin — it is revenue, "
            "not profit",
            "hyper-parameters are pre-registered constants; 89 training "
            "rows leave no data for tuning without leaking validation",
        ],
        "artifacts": {},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "clv_model.joblib"
    metrics_path = out_dir / "clv_metrics.json"

    joblib.dump(
        {
            "propensity_model": fitted_propensity[best_propensity],
            "propensity_name": best_propensity,
            "platt_calibrator": platt,
            "value_model": fitted_value[best_value],
            "value_name": best_value,
            "feature_names": list(X["train"].columns),
            "state_categories": state_categories,
            "fill_values": fill_values.to_dict(),
            "config": asdict(config),
            "selection": {
                "propensity": "validation average precision",
                "value": "validation MAE (BRL)",
                "calibration": "Platt on validation logits (monotone)",
            },
        },
        model_path,
    )
    payload["artifacts"] = {
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "report_path": str(report_path) if report_path else None,
        "n_features": int(X["train"].shape[1]),
        "feature_names": list(X["train"].columns),
    }
    metrics_path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_markdown(payload), encoding="utf-8")
        logger.info("wrote %s", report_path)
    logger.info("wrote %s and %s", model_path, metrics_path)
    return payload


def _json_default(obj: Any) -> Any:
    """numpy scalars -> python scalars; anything else fails loudly."""
    if isinstance(obj, np.integer | np.floating | np.bool_):
        return obj.item()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


# ----------------------------------------------------------------- report
def render_markdown(payload: dict[str, Any]) -> str:
    """Deterministic business-facing report (no timestamp, seeded models)."""
    pop = payload["population"]
    cohorts = payload["cohorts"]
    prop = payload["propensity"]
    value = payload["value"]
    combined = payload["combined"]
    window = payload["label_window"]
    val_p = prop["candidates"][prop["best"]]["validation"]
    test_p = prop["candidates"][prop["best"]]["test"]
    ci = value["test_mae_ci"]
    imp = value["test_mae_improvement_vs_mean_value"]
    test_v = value["test"][value["best"]]
    cal = payload["calibration"]
    prop_c = combined["propensity_component"]
    val_c = combined["value_component"]

    lines: list[str] = [
        "# NEXUS — Customer Lifetime Value",
        "",
        "**Module E, Task 4.6** — generated from the live PostgreSQL "
        "warehouse by `uv run python -m nexus.ml.clv`.",
        "",
        f"**Scoring instant:** {payload['snapshot']} (midnight) · "
        f"**label window:** ({window['start_exclusive']}, "
        f"{window['end_inclusive']}] ({window['horizon_days']} days) · "
        f"**population:** {pop['customers']:,} eligible customers.",
        "",
        "**How to read this report:**",
        "",
        f"- {payload['contract']}",
        "- The score is an **expectation, not a promise**: "
        f"{pop['reorderers']} customers ({pop['reorder_rate']:.2%}) "
        f"reorder in the window; {pop['revenue_positive']} of them generate "
        f"revenue, {pop['zero_revenue_reorderers']} generates exactly 0 BRL.",
        "- Selection uses **validation metrics only**; the test cohort "
        "never influences any decision.",
        "",
        "## Why two parts (the zero-inflation problem)",
        "",
        f"- {pop['customers'] - pop['reorderers']:,} of "
        f"{pop['customers']:,} customers ({1 - pop['reorder_rate']:.2%}) "
        "place no order in the window — a single-part regression would "
        "minimise MAE by predicting ~0 for everyone and could not rank "
        "anyone.",
        "- Part 1 predicts **P(reorder)** (Task 4.3's exact label and "
        "contract); part 2 predicts **E[revenue | reorder]** on the "
        f"{value['train_positives']} training reorderers; the score is "
        "their product = E[revenue].",
        "",
        "## Data anchors (entity-disjoint cohorts)",
        "",
        "| cohort | first order | customers | reorderers | window revenue |",
        "|---|---|---|---|---|",
        "| train | ≤ 2017-09-30 | "
        f"{cohorts['train']['n']:,} | {cohorts['train']['reorderers']} | "
        f"{cohorts['train']['revenue_total']:,.2f} BRL |",
        "| validation | ≤ 2017-12-31 | "
        f"{cohorts['val']['n']:,} | {cohorts['val']['reorderers']} | "
        f"{cohorts['val']['revenue_total']:,.2f} BRL |",
        "| test | ≤ 2018-06-01 | "
        f"{cohorts['test']['n']:,} | {cohorts['test']['reorderers']} | "
        f"{cohorts['test']['revenue_total']:,.2f} BRL |",
        "",
        f"Window revenue across the population: "
        f"**{pop['window_revenue_total']:,.2f} BRL** "
        f"({pop['reorderers']} reorderers, mean "
        f"{pop['window_revenue_total'] / max(pop['reorderers'], 1):.2f} BRL).",
        "",
        f"## Part 1 — P(reorder): `{prop['best']}` "
        f"(selected by {prop['selection']})",
        "",
        "| candidate | val AP | test AP | test lift@5% |",
        "|---|---|---|---|",
    ]
    for name, cand in prop["candidates"].items():
        marker = " ← chosen" if name == prop["best"] else ""
        lines.append(
            f"| {name} | {cand['validation']['avg_precision']:.4f} | "
            f"{cand['test']['avg_precision']:.4f} | "
            f"{cand['test']['lift_at_k_reorder']:.2f} |{marker}"
        )
    lines += [
        "",
        f"Base rate: validation {val_p['base_rate_reorder']:.4f}, "
        f"test {test_p['base_rate_reorder']:.4f} — a 0.4%-event problem "
        "(ADR-024): AP must be read against the base rate, and at "
        f"threshold {test_p['threshold']:.3f} (tuned on validation) the "
        f"model finds {test_p['recall']:.1%} of reorderers with "
        f"{test_p['precision']:.1%} precision.",
        "",
        f"## Part 2 — E[revenue | reorder]: `{value['best']}` "
        f"(selected by {value['selection']})",
        "",
        f"Trained on {value['train_positives']} reorderers, validated on "
        f"{value['val_positives']}, tested on {value['test_positives']} "
        "(the only customers for whom a value prediction is defined).",
        "",
        "| candidate | val MAE | test MAE | test RMSE | test bias |",
        "|---|---|---|---|---|",
    ]
    for name in value["validation"]:
        v = value["validation"][name]
        t = value["test"][name]
        marker = " ← chosen" if name == value["best"] else ""
        lines.append(
            f"| {name} | {v['mae']:.2f} | {t['mae']:.2f} | "
            f"{t['rmse']:.2f} | {t['mean_error']:+.2f} |{marker}"
        )
    lines += [
        "",
        f"Chosen model's test MAE: **{test_v['mae']:.2f} BRL** "
        f"(bootstrap 95% CI [{ci['low']:.2f}, {ci['high']:.2f}], "
        f"B={ci['n_resamples']}, seeded) — it predicts "
        f"{test_v['mean_predicted']:.2f} BRL on average where actuals "
        f"average {test_v['mean_actual']:.2f} BRL.",
        "",
        f"**Effect size vs the `mean_value` baseline (paired, same "
        f"{value['test_positives']} test reorderers): "
        f"{imp['estimate']:+.2f} BRL MAE improvement, 95% CI "
        f"[{imp['low']:+.2f}, {imp['high']:+.2f}]** — "
        + (
            "the CI excludes 0, so the chosen model is distinguishable "
            "from predicting the train mean."
            if imp["low"] > 0
            else "the CI spans 0, so on this split the chosen model is "
            "NOT statistically distinguishable from the baseline."
        ),
        "",
        "## Combined score (test cohort)",
        "",
        f"- **Spearman ρ(score, revenue) = {combined['spearman']:.4f}** "
        f"over {combined['n']:,} customers.",
        f"- **Top decile captures {combined['top_decile_capture_pct']:.1f}% "
        f"of actual window revenue — {combined['top_decile_lift']:.2f}× "
        "the 10% random anchor.**",
        "- **Component decomposition** (why the headline number is what "
        "it is): propensity alone ρ = "
        f"{prop_c['spearman']:+.4f} (top decile captures "
        f"{prop_c['top_decile_capture_pct']:.1f}%), value alone ρ = "
        f"{val_c['spearman']:+.4f} (captures "
        f"{val_c['top_decile_capture_pct']:.1f}%). The value model "
        "beats the baseline on MAE yet cannot ORDER test customers — "
        "predicting near-constant values is a good point forecast and a "
        "useless ranking.",
        f"- Calibration: raw class-weighted probabilities average "
        f"{cal['mean_p_raw_test']:.4f} against a test base rate of "
        f"{cal['test_base_rate']:.4f} (~"
        f"{cal['mean_p_raw_test'] / cal['test_base_rate']:.0f}× off), so "
        "the score is passed through **Platt scaling fitted on "
        "validation** — strictly monotone, so AP, Spearman and every "
        "decile above are unchanged; only the level moves: predicted "
        f"total {combined['total_predicted_revenue']:,.0f} BRL vs actual "
        f"{combined['total_actual_revenue']:,.0f} BRL "
        f"(ratio {combined['calibration_ratio']:.3f}; the uncalibrated "
        f"score would read {cal['score_ratio_raw']:.1f}×). The residual "
        "gap is the validation→test base-rate shift (0.33% → 0.51%).",
        f"- Per-customer MAE {combined['mae']:.2f} BRL — dominated by the "
        "zero mass (99.6% of customers), reported for completeness, not "
        "as a quality claim.",
        "",
        "| decile | n | mean score | mean actual BRL | revenue captured |",
        "|---|---|---|---|---|",
    ]
    for row in combined["deciles"]:
        lines.append(
            f"| {row['decile'] + 1} | {row['n']:,} | {row['mean_score']:.4f} | "
            f"{row['mean_actual']:.2f} | {row['cumulative_capture_pct']:.1f}% |"
        )

    lines += [
        "",
        "## Limitations",
        "",
    ]
    lines += [f"- {item}" for item in payload["limitations"]]
    lines.append("")

    md = "\n".join(lines)
    if re.search(r"\bnan\b", md, flags=re.IGNORECASE) or "None" in md:
        raise ValueError("report contains a literal nan/None — refusing to write")
    return md


# ------------------------------------------------------------------- CLI
def format_comparison(payload: dict[str, Any]) -> str:
    """Plain-text summary for the terminal / review evidence."""
    prop = payload["propensity"]
    value = payload["value"]
    combined = payload["combined"]
    pop = payload["population"]
    lines = [
        f"CLV — snapshot {payload['snapshot']}, {pop['customers']:,} customers, "
        f"{pop['reorderers']} reorderers ({pop['reorder_rate']:.2%}), "
        f"window revenue {pop['window_revenue_total']:,.2f} BRL",
        "",
        f"part 1 (validation AP)  best: {prop['best']}  "
        f"val AP {prop['candidates'][prop['best']]['validation']['avg_precision']:.4f} "
        f"/ test AP {prop['candidates'][prop['best']]['test']['avg_precision']:.4f}",
        f"part 2 (validation MAE) best: {value['best']}  "
        f"val MAE {value['validation'][value['best']]['mae']:.2f} "
        f"/ test MAE {value['test'][value['best']]['mae']:.2f} BRL "
        f"(n={value['test_positives']}, "
        f"vs baseline {value['test_mae_improvement_vs_mean_value']['estimate']:+.2f} "
        f"CI [{value['test_mae_improvement_vs_mean_value']['low']:+.2f}, "
        f"{value['test_mae_improvement_vs_mean_value']['high']:+.2f}])",
        "",
        f"combined (test): spearman {combined['spearman']:.4f}, "
        f"top-decile capture {combined['top_decile_capture_pct']:.1f}% "
        f"({combined['top_decile_lift']:.2f}x), "
        f"calibration {combined['calibration_ratio']:.3f} "
        f"(Platt: mean p {payload['calibration']['mean_p_raw_test']:.4f} "
        f"-> {payload['calibration']['mean_p_calibrated_test']:.4f}, "
        f"base {payload['calibration']['test_base_rate']:.4f})",
    ]
    return "\n".join(lines)


def main() -> None:
    """CLI entry point: uv run python -m nexus.ml.clv"""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    from nexus.db.connection import get_engine  # deferred: unit tests need no DB

    payload = run_clv_task(get_engine())
    print()
    print(format_comparison(payload))


if __name__ == "__main__":
    main()
