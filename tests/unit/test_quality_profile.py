"""Unit tests for quality_profile — fixture-based, no real data."""

import pandas as pd

from nexus.ingestion.quality_profile import (
    category_coverage,
    date_violations,
    iqr_outliers,
    missing_by_status,
    money_reconciliation,
)


def _orders(**overrides) -> pd.DataFrame:
    base = {
        "order_status": ["delivered", "canceled"],
        "order_purchase_timestamp": ["2018-01-01 10:00:00", "2018-01-02 10:00:00"],
        "order_approved_at": ["2018-01-01 11:00:00", None],
        "order_delivered_carrier_date": ["2018-01-03 09:00:00", None],
        "order_delivered_customer_date": ["2018-01-05 09:00:00", None],
        "order_estimated_delivery_date": ["2018-01-04 00:00:00", "2018-01-10 00:00:00"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_missing_by_status_groups_structural_nulls() -> None:
    result = missing_by_status(_orders())
    by_col = {m.column: m for m in result}
    # delivered date missing only for canceled order (structural)
    assert by_col["order_delivered_customer_date"].total_missing == 1
    assert by_col["order_delivered_customer_date"].by_status == {"canceled": 1}
    assert by_col["order_purchase_timestamp"].total_missing == 0


def test_category_coverage_counts_nulls_and_unmatched() -> None:
    products = pd.DataFrame(
        {"product_category_name": ["beleza", "eletronico", None, "xyz_nao_existe"]}
    )
    translation = pd.DataFrame({"product_category_name": ["beleza", "eletronico"]})
    cov = category_coverage(products, translation)
    assert cov.n_products == 4
    assert cov.n_null_category == 1
    assert cov.n_matched == 2
    assert cov.unmatched_categories == ["xyz_nao_existe"]


def test_date_violations_detects_late_and_out_of_order() -> None:
    orders = _orders(
        order_status=["delivered", "delivered"],
        order_purchase_timestamp=["2018-01-01 10:00:00", "2018-01-01 10:00:00"],
        order_approved_at=["2018-01-01 11:00:00", "2018-01-01 09:00:00"],
        order_delivered_carrier_date=["2018-01-03 09:00:00", "2018-01-01 08:00:00"],
        order_delivered_customer_date=["2018-01-05 09:00:00", "2018-01-02 08:00:00"],
        order_estimated_delivery_date=["2018-01-04 00:00:00", "2018-01-10 00:00:00"],
    )
    dv = date_violations(orders)
    assert dv.n_delivered == 2
    assert dv.delivered_after_estimated == 1  # first order arrived after estimate
    assert dv.approved_before_purchase == 1  # second order approved before purchase
    assert dv.carrier_before_approved == 1  # second: carrier before (bad) approval
    assert dv.delivered_before_purchase == 0


def test_money_reconciliation_exact_and_close_matches() -> None:
    items = pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2"],
            "price": [10.0, 5.0, 20.0],
            "freight_value": [5.0, 0.0, 5.0],
        }
    )
    payments = pd.DataFrame(
        {"order_id": ["o1", "o2"], "payment_value": [20.0, 24.5]}
    )
    mr = money_reconciliation(items, payments, tolerance=1.0)
    assert mr.n_orders_compared == 2
    assert mr.n_exact_match == 1  # o1: 20.0 == 20.0
    assert mr.n_within_1_brl == 2  # o2: 25.0 vs 24.5 -> diff 0.5
    assert mr.max_abs_diff == 0.5


def test_iqr_outliers_flags_extreme_value() -> None:
    s = pd.Series([10.0, 11.0, 9.0, 10.5, 10.2, 1000.0])
    scan = iqr_outliers(s, "x")
    assert scan.n == 6
    assert scan.n_outliers == 1
    assert scan.max_value == 1000.0
    assert scan.n_missing == 0


def test_iqr_outliers_counts_missing() -> None:
    scan = iqr_outliers(pd.Series([1.0, None, 2.0]), "y")
    assert scan.n == 2
    assert scan.n_missing == 1
