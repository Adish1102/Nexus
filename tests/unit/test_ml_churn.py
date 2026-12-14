"""Unit tests for nexus.ml.churn (no database required).

Synthetic frames with hand-computed expectations. The two critical
leakage rules get the most attention:
  1. orders after the snapshot never contribute to features;
  2. delivery facts count only if DELIVERED by the snapshot.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from nexus.ml.churn import (
    NUMERIC_FEATURES,
    ChurnConfig,
    build_features,
    build_labels,
    build_matrix,
    candidate_models,
    choose_threshold,
    evaluate_candidate,
    positive_proba,
    precision_at_k,
    split_cohorts,
)

CONFIG = ChurnConfig()  # snapshot 2018-06-01, horizon 60 -> label end 2018-07-31


def _orders() -> pd.DataFrame:
    """A, B, C, D, E with carefully placed dates.

    cust_a  train 2017-03-01; second order 2018-05-15 delivered AFTER
            the snapshot (its late flag must NOT be counted); a third
            order 2018-09-01 is outside both features and label window.
    cust_e  val cohort (first order 2017-11-20).
    cust_b  test; reorders inside the label window -> active.
    cust_c  test; never reorders -> inactive; no payment rows.
    cust_d  test; not yet delivered at snapshot; state unseen in train.
    """
    return pd.DataFrame(
        {
            "order_id": ["o_a1", "o_a2", "o_a3", "o_e1", "o_b1", "o_b2",
                         "o_c1", "o_d1"],
            "customer_unique_id": ["cust_a", "cust_a", "cust_a", "cust_e",
                                   "cust_b", "cust_b", "cust_c", "cust_d"],
            "customer_state": ["SP", "SP", "SP", "SP", "RJ", "RJ", "BA", "XX"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2017-03-01", "2018-05-15", "2018-09-01", "2017-11-20",
                 "2018-02-10", "2018-06-15", "2018-04-01", "2018-05-20"]
            ),
            "order_delivered_customer_date": pd.to_datetime(
                ["2017-03-10", "2018-06-20", None, "2017-11-30",
                 "2018-02-20", None, "2018-04-10", None]
            ),
            "delivery_days": [9.0, 36.0, None, 10.0, 10.0, None, 9.0, None],
            "late_flag": [True, False, None, False, False, None, False, None],
            "revenue": [100.0, 200.0, 999.0, 80.0, 150.0, 60.0, 120.0, 70.0],
            "n_items": [1, 2, 5, 1, 1, 1, 2, 1],
        }
    )


def _items() -> pd.DataFrame:
    # o_a3 carries cat_z/seller_99: it must never be counted (post-snapshot)
    return pd.DataFrame(
        {
            "order_id": ["o_a1", "o_a2", "o_a3", "o_e1", "o_b1", "o_c1", "o_d1"],
            "category_name_en": ["cat_a", "cat_a", "cat_z", "cat_a", "cat_b",
                                 "cat_c", "cat_c"],
            "seller_id": ["s1", "s1", "s99", "s1", "s2", "s3", "s3"],
        }
    )


def _payments() -> pd.DataFrame:
    # o_a3 has installments=99 (post-snapshot) and cust_c has none at all
    return pd.DataFrame(
        {
            "order_id": ["o_a1", "o_a2", "o_a3", "o_e1", "o_b1", "o_d1"],
            "payment_installments": [10, 5, 99, 4, 3, 2],
        }
    )


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    return build_features(_orders(), _items(), _payments(), CONFIG)


# ---------------------------------------------------------------- features


def test_features_ignore_orders_after_snapshot(features: pd.DataFrame) -> None:
    a = features.loc["cust_a"]
    assert a["frequency_orders"] == 2  # 2018-09-01 order excluded
    assert a["recency_days"] == 17  # last purchase 2018-05-15
    assert a["tenure_days"] == (date(2018, 6, 1) - date(2017, 3, 1)).days
    assert a["monetary_total"] == 300.0  # 100 + 200, NOT 1299
    assert a["n_items_total"] == 3  # 1 + 2, NOT 8
    # post-snapshot payment/item rows must not leak in
    assert a["avg_payment_installments"] == 7.5  # mean(10, 5), NOT mean(10,5,99)
    assert a["n_distinct_categories"] == 1  # cat_a only, NOT cat_z
    assert a["n_distinct_sellers"] == 1  # s1 only, NOT s99


def test_delivery_features_require_delivery_by_snapshot(features: pd.DataFrame) -> None:
    """cust_a's 2018-05-15 order was delivered 2018-06-20 (after the
    snapshot): its 36 days / not-late status must not be counted."""
    a = features.loc["cust_a"]
    assert a["share_orders_late"] == 1.0  # only the 2017 delivery counts
    assert a["avg_delivery_days"] == 9.0  # NOT (9 + 36) / 2
    assert a["has_delivered_order"] == 1.0
    # cust_d bought before the snapshot but was never delivered
    d = features.loc["cust_d"]
    assert d["has_delivered_order"] == 0.0
    assert d["share_orders_late"] == 0.0
    assert d["avg_delivery_days"] == 0.0


def test_labels_use_only_the_horizon_window(features: pd.DataFrame) -> None:
    labels = build_labels(_orders(), features.index, CONFIG)
    assert labels["cust_b"] == 0  # order 2018-06-15 inside window -> active
    assert labels["cust_a"] == 1  # 2018-09-01 is OUTSIDE the window
    assert labels["cust_c"] == 1
    assert labels["cust_d"] == 1
    assert labels["cust_e"] == 1
    assert labels.name == "is_inactive"


def test_features_frame_has_no_identifiers_as_features(features: pd.DataFrame) -> None:
    """Identifiers and raw timestamps are metadata, never model inputs."""
    assert "order_id" not in features.columns
    for col in NUMERIC_FEATURES:
        assert col in features.columns
    assert set(["customer_state", "first_purchase", "last_purchase"]).issubset(
        features.columns
    )


# ------------------------------------------------------------------ cohorts


def test_cohorts_are_entity_disjoint_and_chronological(features: pd.DataFrame) -> None:
    cohorts = split_cohorts(features, CONFIG)
    assert set(cohorts["train"]) == {"cust_a"}
    assert set(cohorts["val"]) == {"cust_e"}
    assert set(cohorts["test"]) == {"cust_b", "cust_c", "cust_d"}
    # pairwise disjoint
    assert not (set(cohorts["train"]) & set(cohorts["val"]))
    assert not (set(cohorts["train"]) & set(cohorts["test"]))
    assert not (set(cohorts["val"]) & set(cohorts["test"]))


def test_split_rejects_empty_cohort() -> None:
    feats = build_features(_orders(), _items(), _payments(), CONFIG)
    bad = ChurnConfig(train_cutoff=date(2016, 1, 1),
                      val_cutoff=date(2016, 6, 1))
    with pytest.raises(ValueError, match="empty"):
        split_cohorts(feats, bad)


# ------------------------------------------------------------------ matrix


def test_matrix_state_categories_come_from_train(features: pd.DataFrame) -> None:
    cohorts = split_cohorts(features, CONFIG)
    # train contains only SP -> categories ["SP"]; RJ/BA/XX -> "other"
    state_categories = list(
        features.loc[cohorts["train"], "customer_state"].value_counts()
        .head(CONFIG.top_states).index
    )
    assert state_categories == ["SP"]

    matrices = {
        name: build_matrix(features.loc[idx], state_categories)
        for name, idx in cohorts.items()
    }
    # identical column sets in identical order across splits
    assert matrices["train"].columns.tolist() == matrices["test"].columns.tolist()
    assert "state_SP" in matrices["test"].columns
    assert matrices["test"].loc["cust_d", "state_other"] == 1.0  # XX unseen
    assert matrices["test"].loc["cust_b", "state_SP"] == 0.0


def test_matrix_fills_missing_values_from_train_medians(features: pd.DataFrame) -> None:
    cohorts = split_cohorts(features, CONFIG)
    fill_values = features.loc[cohorts["train"], NUMERIC_FEATURES].median()
    X_test = build_matrix(features.loc[cohorts["test"]], ["SP"], fill_values)
    # cust_c has no payment rows -> NaN filled with the TRAIN median (7.5)
    assert X_test.loc["cust_c", "avg_payment_installments"] == 7.5
    assert not X_test.isna().any().any()


# --------------------------------------------------------------- candidates


def _random_xy(n: int = 300, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(n, len(NUMERIC_FEATURES))), columns=NUMERIC_FEATURES
    )
    # minority class 1 with separable signal (leak-free synthetic target)
    y = (X["recency_days"] + rng.normal(0, 0.5, n) > 0).astype(int)
    y[: n // 3] = 0
    return X, y


def test_all_candidates_fit_and_predict_reorder_probability() -> None:
    X, y = _random_xy()
    assert set(np.unique(y)) == {0, 1}
    for name, model in candidate_models(CONFIG).items():
        model.fit(X, y)
        proba = positive_proba(model, X)
        assert proba.shape == (len(X),), name
        assert np.all((proba >= 0) & (proba <= 1)), name


def test_choose_threshold_is_deterministic_and_tunable() -> None:
    y = np.array([0] * 90 + [1] * 10)
    proba = np.array([0.05] * 90 + [0.8] * 10)
    thr = choose_threshold(y, proba)
    assert thr == choose_threshold(y, proba)  # deterministic
    assert 0.05 < thr <= 0.8  # perfectly separating band
    best_f1 = float(((proba >= thr) == y).mean())  # perfect split -> F1 = 1
    assert best_f1 == pytest.approx(1.0)


def test_choose_threshold_reaches_below_one_percent() -> None:
    """Rare-event probabilities sit below 0.01 — the grid must reach them.

    With the old 0.01 floor this case hit the boundary and returned a
    threshold that predicts nothing (F1 = 0).
    """
    y = np.array([0] * 20 + [1] * 5)
    proba = np.array([0.001] * 20 + [0.005] * 5)
    thr = choose_threshold(y, proba)
    # first F1 maximum: any t in (0.001, 0.005] separates perfectly,
    # and the grid must be able to express values below the old 0.01 floor
    assert 0.001 < thr <= 0.005
    assert thr < 0.01
    assert f1_score(y, proba >= thr, zero_division=0) == pytest.approx(1.0)


def test_precision_at_k_and_lift() -> None:
    y = np.array([0, 0, 0, 0, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    p_at_k, k = precision_at_k(y, proba, k_frac=0.05)
    assert k == 1
    assert p_at_k == 1.0


def test_evaluate_candidate_perfect_ranking() -> None:
    y = np.array([0, 0, 0, 0, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    res = evaluate_candidate(y, proba, threshold=0.5, k_frac=0.05)
    assert res["roc_auc"] == pytest.approx(1.0)
    assert res["avg_precision"] == pytest.approx(1.0)
    assert res["f1"] == pytest.approx(1.0)
    assert res["base_rate_reorder"] == pytest.approx(0.2)
    assert res["precision_at_k_reorder"] == pytest.approx(1.0)
    assert res["lift_at_k_reorder"] == pytest.approx(5.0)  # 1.0 / 0.2
    assert res["precision_at_k_inactive"] == pytest.approx(1.0)  # bottom-K all 0
    assert res["confusion_matrix"] == [[4, 0], [0, 1]]


def test_evaluate_rejects_single_class_split() -> None:
    with pytest.raises(ValueError, match="single class"):
        evaluate_candidate(
            np.zeros(10, dtype=int), np.linspace(0, 1, 10), 0.5, 0.05
        )
