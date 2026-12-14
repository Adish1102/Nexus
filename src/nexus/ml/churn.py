"""Customer inactivity (churn) prediction — Module E, Task 4.3.

Business problem: at a scoring date, identify customers who will place
no order in the next horizon so retention activity can target them.

Design (the leakage contract — every rule here is unit-tested):

1. Features use only orders PURCHASED at or before the snapshot.
2. Delivery-derived features (late share, avg days) use only orders
   DELIVERED at or before the snapshot — an order bought before the
   snapshot but delivered after it carries information that did not
   exist at scoring time.
3. The label uses only orders in (snapshot, snapshot + horizon].
4. Train / validation / test cohorts are entity-disjoint by
   construction: split on the customer's FIRST order date.
5. State categories and numeric fill values are fitted on TRAIN only.
6. The model never sees customer identifiers.

The model learns P(will_reorder); the business targets
P(inactive) = 1 - P(will_reorder). Positive class for all metrics is
the minority `will_reorder` class.

Artefacts (Task 4.3):
    models/churn_model.joblib    best model + preprocessing metadata
    models/churn_metrics.json    metrics for every candidate (evidence)

CLI:  uv run python -m nexus.ml.churn
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"

NUMERIC_FEATURES: list[str] = [
    "recency_days",
    "tenure_days",
    "frequency_orders",
    "monetary_total",
    "monetary_mean",
    "monetary_max",
    "n_items_total",
    "share_orders_weekend",
    "share_orders_late",
    "avg_delivery_days",
    "has_delivered_order",
    "n_distinct_categories",
    "n_distinct_sellers",
    "avg_payment_installments",
]

METADATA_COLUMNS = ["customer_state", "first_purchase", "last_purchase"]


@dataclass(frozen=True)
class ChurnConfig:
    """All temporal knobs in one auditable place.

    Date semantics: every cutoff is a MIDNIGHT INSTANT (00:00). The same
    convention governs features, labels and cohorts, which is what keeps
    them mutually consistent — e.g. train_cutoff = 2017-09-30 means
    "first purchase <= 2017-09-30 00:00", so an acquisition during the
    calendar day of a cutoff belongs to the NEXT cohort (documented, not
    an off-by-one: cohorts stay entity-disjoint and chronological).

    snapshot      scoring instant (midnight); features freeze here
    horizon_days  label window length after the snapshot
    train_cutoff  first_order <= this instant -> train cohort
    val_cutoff    (train_cutoff, val_cutoff] -> validation cohort
                  (val_cutoff, snapshot]     -> test cohort
    """

    snapshot: date = date(2018, 6, 1)
    horizon_days: int = 60
    train_cutoff: date = date(2017, 9, 30)
    val_cutoff: date = date(2017, 12, 31)
    k_frac: float = 0.05
    random_state: int = 42
    top_states: int = 6

    @property
    def label_end(self) -> date:
        """Inclusive end of the label window (snapshot + horizon)."""
        return self.snapshot + timedelta(days=self.horizon_days)


# --------------------------------------------------------------------- data

def load_churn_data(engine: Engine, config: ChurnConfig) -> dict[str, pd.DataFrame]:
    """Load order-grain, item-grain and payment-grain frames.

    orders span up to label_end (features take <= snapshot, labels take
    the window after it); items and payments stop at the snapshot
    because they only feed features.
    """
    orders_sql = text(
        """
        SELECT fo.order_id,
               dc.customer_unique_id,
               dc.customer_state,
               fo.order_purchase_timestamp,
               fo.order_delivered_customer_date,
               fo.delivery_days,
               fo.late_flag,
               fo.revenue,
               fo.n_items
        FROM analytics.fact_orders fo
        JOIN analytics.dim_customer dc ON dc.customer_key = fo.customer_key
        WHERE fo.order_purchase_timestamp <= :label_end
        """
    )
    items_sql = text(
        """
        SELECT foi.order_id,
               dp.category_name_en,
               ds.seller_id
        FROM analytics.fact_order_items foi
        JOIN analytics.fact_orders fo ON fo.order_id = foi.order_id
        JOIN analytics.dim_product dp ON dp.product_key = foi.product_key
        JOIN analytics.dim_seller ds ON ds.seller_key = foi.seller_key
        WHERE fo.order_purchase_timestamp <= :snapshot
        """
    )
    payments_sql = text(
        """
        SELECT fp.order_id, fp.payment_installments
        FROM analytics.fact_payments fp
        JOIN analytics.fact_orders fo ON fo.order_id = fp.order_id
        WHERE fo.order_purchase_timestamp <= :snapshot
        """
    )
    params = {"snapshot": pd.Timestamp(config.snapshot),
              "label_end": pd.Timestamp(config.label_end)}
    with engine.connect() as conn:
        orders = pd.read_sql(orders_sql, conn, params=params)
        items = pd.read_sql(items_sql, conn, params=params)
        payments = pd.read_sql(payments_sql, conn, params=params)
    logger.info(
        "loaded orders=%d items=%d payments=%d",
        len(orders), len(items), len(payments),
    )
    return {"orders": orders, "items": items, "payments": payments}


# --------------------------------------------------------------- features

def build_features(
    orders: pd.DataFrame,
    items: pd.DataFrame,
    payments: pd.DataFrame,
    config: ChurnConfig,
) -> pd.DataFrame:
    """Per-customer feature frame (index = customer_unique_id).

    Leakage rules enforced here (see module docstring): only purchases
    <= snapshot contribute, and delivery statistics additionally require
    delivery <= snapshot.
    """
    snap = pd.Timestamp(config.snapshot)
    past = orders[orders["order_purchase_timestamp"] <= snap].copy()
    if past.empty:
        raise ValueError("no orders at or before the snapshot")

    past["is_weekend_order"] = past["order_purchase_timestamp"].dt.day_of_week >= 5
    grouped = past.groupby("customer_unique_id")
    features = pd.DataFrame(
        {
            "recency_days": (snap - grouped["order_purchase_timestamp"].max()).dt.days,
            "tenure_days": (snap - grouped["order_purchase_timestamp"].min()).dt.days,
            "frequency_orders": grouped.size().astype(int),
            "monetary_total": grouped["revenue"].sum(),
            "monetary_mean": grouped["revenue"].mean(),
            "monetary_max": grouped["revenue"].max(),
            "n_items_total": grouped["n_items"].sum(),
            "share_orders_weekend": grouped["is_weekend_order"].mean(),
            "customer_state": grouped["customer_state"].last(),
            "first_purchase": grouped["order_purchase_timestamp"].min(),
            "last_purchase": grouped["order_purchase_timestamp"].max(),
        }
    )

    # Delivery facts exist only once delivered: filter by DELIVERY time,
    # not purchase time (an order delivered after the snapshot must not
    # contribute its late flag or duration).
    delivered = past[
        past["order_delivered_customer_date"].notna()
        & (past["order_delivered_customer_date"] <= snap)
    ]
    if delivered.empty:
        raise ValueError("no orders delivered at or before the snapshot")
    by_customer = delivered.groupby("customer_unique_id")
    delivery_feats = pd.DataFrame(
        {
            "share_orders_late": by_customer["late_flag"].mean(),
            "avg_delivery_days": by_customer["delivery_days"].mean(),
            "has_delivered_order": 1.0,
        }
    )
    features = features.join(delivery_feats)
    # Customers with nothing delivered yet: no late info, flagged as such
    # (structural absence, not a zero measurement).
    features["share_orders_late"] = features["share_orders_late"].fillna(0.0)
    features["avg_delivery_days"] = features["avg_delivery_days"].fillna(0.0)
    features["has_delivered_order"] = features["has_delivered_order"].fillna(0.0)

    # Item- and payment-grain facts for purchases <= snapshot only
    cust_items = items.merge(
        past[["order_id", "customer_unique_id"]], on="order_id", how="inner"
    )
    features = features.join(
        cust_items.groupby("customer_unique_id")
        .agg(
            n_distinct_categories=("category_name_en", "nunique"),
            n_distinct_sellers=("seller_id", "nunique"),
        )
    )
    cust_pay = payments.merge(
        past[["order_id", "customer_unique_id"]], on="order_id", how="inner"
    )
    features = features.join(
        cust_pay.groupby("customer_unique_id")["payment_installments"].mean()
        .rename("avg_payment_installments")
    )
    features[NUMERIC_FEATURES] = features[NUMERIC_FEATURES].astype(float)
    return features


def build_labels(
    orders: pd.DataFrame,
    eligible: pd.Index,
    config: ChurnConfig,
) -> pd.Series:
    """is_inactive per eligible customer: 1 = no order in the window.

    Window is (snapshot, label_end] — strictly after the snapshot so no
    feature-order can double as a label-order.
    """
    snap = pd.Timestamp(config.snapshot)
    end = pd.Timestamp(config.label_end)
    window = orders[
        (orders["order_purchase_timestamp"] > snap)
        & (orders["order_purchase_timestamp"] <= end)
    ]
    active = set(window["customer_unique_id"])
    labels = pd.Series(
        [0 if cid in active else 1 for cid in eligible],
        index=eligible,
        name="is_inactive",
        dtype=int,
    )
    return labels


def split_cohorts(features: pd.DataFrame, config: ChurnConfig) -> dict[str, pd.Index]:
    """Entity-disjoint chronological cohorts by first-order date."""
    first = features["first_purchase"]
    train = features.index[first <= pd.Timestamp(config.train_cutoff)]
    val = features.index[
        (first > pd.Timestamp(config.train_cutoff))
        & (first <= pd.Timestamp(config.val_cutoff))
    ]
    test = features.index[
        (first > pd.Timestamp(config.val_cutoff))
        & (first <= pd.Timestamp(config.snapshot))
    ]
    for name, idx in (("train", train), ("val", val), ("test", test)):
        if len(idx) == 0:
            raise ValueError(f"{name} cohort is empty — adjust ChurnConfig dates")
    overlap = set(train) & set(val) | set(train) & set(test) | set(val) & set(test)
    if overlap:
        raise AssertionError(f"cohorts are not entity-disjoint: {len(overlap)} shared")
    if not (features.loc[train, "first_purchase"].max()
            < features.loc[val, "first_purchase"].min()
            <= features.loc[val, "first_purchase"].max()
            < features.loc[test, "first_purchase"].min()):
        raise AssertionError("cohorts are not chronologically ordered")
    return {"train": train, "val": val, "test": test}


def build_matrix(
    features: pd.DataFrame,
    state_categories: list[str],
    fill_values: pd.Series | None = None,
) -> pd.DataFrame:
    """Numeric features (+ train-fitted fill) + state one-hot.

    `state_categories` must come from TRAIN only; unseen states map to
    "other". Columns are built explicitly (not get_dummies) so every
    split returns the identical column set in the identical order —
    sklearn rejects mismatched matrices at predict time.
    """
    numeric = features[NUMERIC_FEATURES].astype(float)
    if fill_values is None:
        fill_values = numeric.median()
    numeric = numeric.fillna(fill_values)

    state = features["customer_state"].where(
        features["customer_state"].isin(state_categories), "other"
    )
    dummies = pd.DataFrame(
        {f"state_{s}": (state == s).astype(float) for s in [*state_categories, "other"]},
        index=features.index,
    )
    return pd.concat([numeric, dummies], axis=1)


# ------------------------------------------------------------- candidates

def candidate_models(config: ChurnConfig) -> dict[str, Any]:
    """Baseline first, then increasing capacity.

    class_weight='balanced' compensates for the ~0.4% minority base rate
    (89 reorderers in 26,666 training rows);
    probabilities from weighted models are NOT calibrated — ranking
    metrics are unaffected, and the operating threshold is tuned on the
    validation cohort rather than assumed to be 0.5.
    """
    return {
        "majority_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1_000,
                        class_weight="balanced",
                        random_state=config.random_state,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=config.random_state,
            n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=config.random_state,
            verbose=-1,
        ),
    }


def positive_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    """P(will_reorder) — column located via classes_, never assumed."""
    idx = list(model.classes_).index(1)
    return model.predict_proba(X)[:, idx]


def choose_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Threshold maximising F1 for the reorder class.

    Deterministic 0.001 grid over [0.001, 0.999], first maximum wins.
    The grid must reach far below 0.01: under a <1% base rate the
    F1-optimal threshold can legitimately sit in the per-mille range
    (a 0.01 floor produced a boundary solution for one candidate).
    Integer-indexed grid avoids float accumulation in np.arange.
    Chosen on VALIDATION predictions only — the test set never
    influences the operating point.
    """
    grid = np.arange(1, 1000) / 1000.0
    scores = [f1_score(y_true, proba >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def precision_at_k(y_true: np.ndarray, proba: np.ndarray, k_frac: float) -> tuple[float, int]:
    """Precision among the k highest-probability customers (reorder view)."""
    n = len(y_true)
    k = max(1, int(round(n * k_frac)))
    top = np.argsort(-proba, kind="stable")[:k]
    return float(y_true[top].mean()), k


def evaluate_candidate(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    k_frac: float,
) -> dict[str, Any]:
    """Full metric set for one candidate on one split.

    Two targeting views are reported because the business uses both:
    - top-K by P(reorder)  -> who deserves loyalty rewards
    - top-K by P(inactive) -> who deserves win-back activity
    Accuracy is computed (via balanced accuracy / confusion matrix) but
    is never the headline: at ~90% inactive base rate a model predicting
    'everyone inactive' would score ~90% accuracy and be useless.
    """
    if len(np.unique(y_true)) < 2:
        raise ValueError("split contains a single class — ROC-AUC undefined")
    y_pred = (proba >= threshold).astype(int)
    base_reorder = float(np.mean(y_true))
    base_inactive = 1.0 - base_reorder

    p_reorder, k = precision_at_k(y_true, proba, k_frac)
    at_risk = np.argsort(proba, kind="stable")[:k]  # lowest P(reorder)
    p_inactive = float((1 - y_true[at_risk]).mean())

    return {
        "n": int(len(y_true)),
        "base_rate_reorder": base_reorder,
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "avg_precision": float(average_precision_score(y_true, proba)),
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "k": int(k),
        "precision_at_k_reorder": p_reorder,
        "lift_at_k_reorder": p_reorder / base_reorder if base_reorder > 0 else float("nan"),
        "precision_at_k_inactive": p_inactive,
        "lift_at_k_inactive": p_inactive / base_inactive if base_inactive > 0 else float("nan"),
    }


# ------------------------------------------------------------- orchestration

def run_churn_task(engine: Engine, out_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Full pipeline: load -> features -> labels -> split -> train ->
    tune threshold on validation -> evaluate on test -> persist.

    Model selection uses VALIDATION average precision only; test metrics
    are reported for every candidate but never used to pick the winner.
    """
    config = ChurnConfig()
    data = load_churn_data(engine, config)
    features = build_features(data["orders"], data["items"], data["payments"], config)
    labels = build_labels(data["orders"], features.index, config)
    cohorts = split_cohorts(features, config)

    # Train-fitted preprocessing state (categories + medians)
    state_counts = (
        features.loc[cohorts["train"], "customer_state"].value_counts()
    )
    state_categories = list(state_counts.head(config.top_states).index)
    fill_values = features.loc[cohorts["train"], NUMERIC_FEATURES].median()

    X = {
        name: build_matrix(features.loc[idx], state_categories, fill_values)
        for name, idx in cohorts.items()
    }
    # Positive class for ALL metrics = will_reorder (the minority event the
    # model must find). is_inactive is the business framing (1 = no order),
    # so will_reorder = 1 - is_inactive. Scoring on is_inactive would make
    # AP look ~0.995 — trivially "excellent" at a 99.5% base rate.
    y = {name: (1 - labels.loc[idx]).to_numpy() for name, idx in cohorts.items()}
    for name in cohorts:
        logger.info(
            "cohort %s: n=%d will_reorder=%d rate=%.4f",
            name, len(cohorts[name]), int(y[name].sum()), float(np.mean(y[name])),
        )

    results: dict[str, Any] = {}
    fitted: dict[str, Any] = {}
    for model_name, model in candidate_models(config).items():
        model.fit(X["train"], y["train"])
        val_proba = positive_proba(model, X["val"])
        threshold = choose_threshold(y["val"], val_proba)
        results[model_name] = {
            "validation": evaluate_candidate(
                y["val"], val_proba, threshold, config.k_frac
            ),
            "test": evaluate_candidate(
                y["test"], positive_proba(model, X["test"]), threshold, config.k_frac
            ),
        }
        fitted[model_name] = model
        logger.info(
            "%s: val AP=%.4f test AP=%.4f (base=%.4f)",
            model_name,
            results[model_name]["validation"]["avg_precision"],
            results[model_name]["test"]["avg_precision"],
            results[model_name]["test"]["base_rate_reorder"],
        )

    best_model = max(
        results,
        key=lambda name: results[name]["validation"]["avg_precision"],
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "churn_model.joblib"
    metrics_path = out_dir / "churn_metrics.json"

    joblib.dump(
        {
            "model": fitted[best_model],
            "model_name": best_model,
            "feature_names": list(X["train"].columns),
            "state_categories": state_categories,
            "fill_values": fill_values.to_dict(),
            "threshold": results[best_model]["validation"]["threshold"],
            "config": asdict(config),
            "selection_metric": "validation avg_precision",
        },
        model_path,
    )

    payload: dict[str, Any] = {
        "task": "customer_inactivity_churn",
        "label": "is_inactive (1 = no order in horizon); metrics use the "
                 "minority positive class will_reorder = 1 - is_inactive",
        "positive_class": "will_reorder",
        "config": {k: str(v) for k, v in asdict(config).items()},
        "cohorts": {
            name: {
                "n": int(len(idx)),
                "first_order_min": str(features.loc[idx, "first_purchase"].min().date()),
                "first_order_max": str(features.loc[idx, "first_purchase"].max().date()),
                "will_reorder_n": int(y[name].sum()),
                "will_reorder_rate": float(np.mean(y[name])),
            }
            for name, idx in cohorts.items()
        },
        "state_categories_train_only": state_categories,
        "candidates": results,
        "best_model": best_model,
        "selection_metric": "validation avg_precision (test never used for selection)",
        "rare_event_note": (
            "This is a rare-event problem: the reorder base rate is below 1% "
            "in every cohort (Olist is ~96.6% one-time buyers). Read AP "
            "against base_rate_reorder, prefer lift@K over accuracy, and "
            "treat ROC-AUC as secondary under this imbalance."
        ),
        "artifacts": {
            "model_path": str(model_path),
            "metrics_path": str(metrics_path),
            "n_features": int(X["train"].shape[1]),
            "feature_names": list(X["train"].columns),
        },
    }
    metrics_path.write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    logger.info("wrote %s and %s", model_path, metrics_path)
    return payload


def format_comparison(metrics: dict[str, Any]) -> str:
    """Plain-text comparison table for the terminal / review evidence."""
    header = (
        f"{'model':<22} {'val AP':>8} {'test ROC-AUC':>13} {'test AP':>9} "
        f"{'P@5%(re)':>10} {'lift(re)':>9} {'P@5%(inact)':>12} "
        f"{'F1':>7} {'bal.acc':>8}"
    )
    lines = [header, "-" * len(header)]
    for name, res in metrics["candidates"].items():
        t = res["test"]
        lines.append(
            f"{name:<22} {res['validation']['avg_precision']:>8.4f} "
            f"{t['roc_auc']:>13.4f} {t['avg_precision']:>9.4f} "
            f"{t['precision_at_k_reorder']:>10.4f} {t['lift_at_k_reorder']:>9.2f} "
            f"{t['precision_at_k_inactive']:>12.4f} "
            f"{t['f1']:>7.4f} {t['balanced_accuracy']:>8.4f}"
        )
    lines.append("")
    lines.append(f"best (by validation AP): {metrics['best_model']}")
    best_test = metrics["candidates"][metrics["best_model"]]["test"]
    lines.append(f"test base rate (reorder): {best_test['base_rate_reorder']:.4f}")
    return "\n".join(lines)


def main() -> None:
    """CLI entry point: uv run python -m nexus.ml.churn"""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    from nexus.db.connection import get_engine  # deferred: unit tests need no DB

    metrics = run_churn_task(get_engine())
    print()
    print(format_comparison(metrics))


if __name__ == "__main__":
    main()
