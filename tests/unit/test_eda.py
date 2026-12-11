"""Unit tests for EDA computations — fixture-based."""

import pandas as pd

from nexus.analytics.eda import (
    delivery_performance,
    late_vs_review_score,
    monthly_revenue,
    orders_per_customer,
    revenue_concentration,
    top_categories,
)


def _orders() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4"],
            "customer_id": ["c1", "c2", "c1", "c3"],
            "order_purchase_timestamp": [
                "2018-01-15 10:00:00",
                "2018-01-20 11:00:00",
                "2018-02-01 09:00:00",
                "2018-02-10 12:00:00",
            ],
            "order_delivered_customer_date": [
                "2018-01-25 10:00:00",
                "2018-02-15 11:00:00",
                None,
                "2018-02-12 12:00:00",
            ],
            "order_estimated_delivery_date": [
                "2018-01-30 00:00:00",
                "2018-02-10 00:00:00",
                "2018-02-20 00:00:00",
                "2018-02-11 00:00:00",
            ],
        }
    )


def _items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4"],
            "product_id": ["p1", "p2", "p1", "p3"],
            "price": [100.0, 50.0, 75.0, 200.0],
            "freight_value": [10.0, 5.0, 10.0, 20.0],
        }
    )


def test_monthly_revenue_groups_by_purchase_month() -> None:
    out = monthly_revenue(_orders(), _items())
    assert list(out["month"]) == ["2018-01", "2018-02"]
    # Jan: o1 (110) + o2 (55) = 165; Feb: o3 (85) + o4 (220) = 305
    assert list(out["revenue"]) == [165.0, 305.0]
    assert list(out["n_orders"]) == [2, 2]


def test_orders_per_customer_uses_unique_id() -> None:
    customers = pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3"],
            "customer_unique_id": ["u1", "u2", "u1"],  # c1 and c3 same person
        }
    )
    out = orders_per_customer(customers, _orders())
    # u1 has 2 orders (o1, o3), u2 has 1 (o2), u3? c3=u1... wait c3->u1
    # customers: c1->u1, c2->u2, c3->u1 => u1: o1,o3,o4 = 3 orders; u2: o2 = 1
    by_orders = dict(zip(out["n_orders"], out["n_customers"], strict=True))
    assert by_orders == {1: 1, 3: 1}


def test_revenue_concentration_top_10_pct() -> None:
    customers = pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3"],
            "customer_unique_id": ["u1", "u2", "u3"],
        }
    )
    result = revenue_concentration(_orders(), _items(), customers, top_pct=0.34)
    # 3 customers, top 34% -> k=1; highest revenue customer = c3 (220)
    assert result["n_customers"] == 3
    assert result["n_top_customers"] == 1
    total = 110 + 55 + 85 + 220
    assert result["revenue_share"] == round(220 / total, 4)


def test_delivery_performance_skips_undelivered() -> None:
    out = delivery_performance(_orders())
    row = out.iloc[0]
    assert row["n_delivered"] == 3  # o3 not delivered
    # o1: 10 days, o2: 26 days, o4: 2 days -> mean 12.67
    assert row["mean_days"] == 12.67
    # late: o2 delivered Feb 15 > est Feb 10; o4 Feb 12 > Feb 11 -> 2 of 3
    assert row["late_n"] == 2
    assert row["late_pct"] == 66.67


def test_top_categories_fills_unmapped() -> None:
    products = pd.DataFrame(
        {"product_id": ["p1", "p2", "p3"],
         "product_category_name": ["beleza", "sem_traducao", None]}
    )
    translation = pd.DataFrame(
        {"product_category_name": ["beleza"],
         "product_category_name_english": ["beauty_and_health"]}
    )
    out = top_categories(_items(), products, translation, n=5)
    cats = set(out["category_en"])
    assert "beauty_and_health" in cats
    assert "other_unmapped" in cats  # covers both untranslated and null


def test_late_vs_review_returns_both_groups() -> None:
    reviews = pd.DataFrame(
        {
            "review_id": ["r1", "r2", "r3"],
            "order_id": ["o1", "o2", "o4"],
            "review_score": [5, 1, 4],
            "review_answer_timestamp": [
                "2018-02-01", "2018-03-01", "2018-03-05"
            ],
        }
    )
    out = late_vs_review_score(_orders(), reviews)
    by_group = dict(zip(out["is_late"], out["mean_score"], strict=True))
    # o1 on_time score 5; o2 late score 1; o4 late score 4 -> late mean 2.5
    assert by_group["on_time"] == 5.0
    assert by_group["late"] == 2.5
