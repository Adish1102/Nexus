"""Integration guards for Task 7.3 — analytics API against the live warehouse.

Skips when PostgreSQL is unreachable (project pattern). Anchors are observed
Phase-1/3 facts: revenue 15,843,553.24 BRL, 99,441 orders, 96,096 distinct
ordering customers (= first-order count from Task 4.3), 96,476 delivered /
7,827 late / 8.11% national late rate.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine

from nexus.api import create_app
from nexus.api.schemas_analytics import OverviewResponse
from nexus.db.connection import get_engine

REVENUE_TOTAL = 15_843_553.24
ORDERS_TOTAL = 99_441
CUSTOMERS_TOTAL = 96_096
DELIVERED = 96_476
LATE = 7_827
LATE_PCT = 8.11


def _reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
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
def client(engine: Engine) -> TestClient:
    return TestClient(create_app())


def _paged(client: TestClient, url: str) -> list[dict]:
    """Fetch every page of an endpoint in order."""
    items: list[dict] = []
    offset = 0
    while True:
        page = client.get(f"{url}&limit=1000&offset={offset}").json()
        if not page["items"]:
            break
        items.extend(page["items"])
        offset += 1000
    return items


# ------------------------------------------------------------- overview


def test_overview_matches_observed_phase_1_3_anchors(client):
    r = client.get("/api/v1/dashboard/overview")
    assert r.status_code == 200
    body = OverviewResponse.model_validate(r.json())  # response contract
    assert body.revenue_brl == REVENUE_TOTAL
    assert body.orders == ORDERS_TOTAL
    assert body.aov_brl == round(REVENUE_TOTAL / ORDERS_TOTAL, 2)
    assert body.customers_with_orders == CUSTOMERS_TOTAL
    assert body.delivery.delivered_orders == DELIVERED
    assert body.delivery.late_orders == LATE
    assert body.delivery.late_pct == LATE_PCT
    assert body.dataset_period.startswith("2016-09")


def test_overview_never_double_counts_revenue(client):
    """The anti-aggregation guard: monthly-grain overview revenue must equal
    the category-grain view total (same facts, different partition)."""
    overview = client.get("/api/v1/dashboard/overview").json()
    category_revenue = sum(
        row["revenue"] for row in _paged(client, "/api/v1/analytics/products?")
    )
    assert category_revenue == pytest.approx(REVENUE_TOTAL, abs=0.01)
    assert overview["revenue_brl"] == pytest.approx(category_revenue, abs=0.01)


def test_overview_national_delivery_equals_state_rollup(client):
    """The 'ALL' row must equal the state-row recompute (percentages are
    never summed — counts are)."""
    ops = client.get("/api/v1/analytics/operations?include_total=false").json()
    rows = _paged(client, "/api/v1/analytics/operations?")
    all_row = next(r for r in rows if r["customer_state"] == "ALL")
    delivered = sum(r["delivered_orders"] for r in ops["items"])
    late = sum(r["late_orders"] for r in ops["items"])
    assert all_row["delivered_orders"] == delivered == DELIVERED
    assert all_row["late_orders"] == late == LATE
    assert all_row["late_pct"] == round(100.0 * late / delivered, 2) == LATE_PCT


# ---------------------------------------------------------------- sales


def test_sales_full_series_and_anchors(client):
    rows = _paged(client, "/api/v1/analytics/sales?")
    assert len(rows) == 28
    assert rows[0]["month"] == "2016-09-01"
    assert rows[0]["mom_growth_pct"] is None  # no prior month → null, not 0
    assert rows[-1]["cumulative_revenue"] == pytest.approx(REVENUE_TOTAL, abs=0.01)
    assert sum(r["revenue"] for r in rows) == pytest.approx(REVENUE_TOTAL, abs=0.01)


def test_sales_date_window_filter(client):
    r = client.get("/api/v1/analytics/sales?month_from=2017-01-01&month_to=2017-03-31")
    assert r.status_code == 200
    assert r.json()["total"] == 3
    # empty result is a valid empty state, not an error
    r = client.get("/api/v1/analytics/sales?month_from=2012-01-01&month_to=2012-12-31")
    assert r.status_code == 200
    assert r.json()["total"] == 0 and r.json()["items"] == []


def test_sales_responses_are_deterministic(client):
    a = client.get("/api/v1/analytics/sales")
    b = client.get("/api/v1/analytics/sales")
    assert a.content == b.content


# ------------------------------------------------------------- products


def test_products_ranks_are_contiguous_and_sorted(client):
    rows = _paged(client, "/api/v1/analytics/products?")
    assert len(rows) == 73
    assert [r["revenue_rank"] for r in rows] == list(range(1, 74))
    revenues = [r["revenue"] for r in rows]
    assert revenues == sorted(revenues, reverse=True)
    assert rows[0]["category"] == "health_beauty"
    assert rows[0]["revenue"] == pytest.approx(1_441_248.07, abs=0.01)
    assert rows[-1]["cumulative_pct"] == pytest.approx(100.0, abs=0.01)


def test_products_min_revenue_filter_is_monotonic(client):
    full = client.get("/api/v1/analytics/products?limit=1000").json()["total"]
    filtered = client.get(
        "/api/v1/analytics/products?min_revenue_brl=10000&limit=1000"
    ).json()
    assert 0 < filtered["total"] < full
    assert all(r["revenue"] >= 10000 for r in filtered["items"])


# ------------------------------------------------------------ customers


def test_customers_month_zero_is_exactly_100_pct(client):
    rows = _paged(client, "/api/v1/analytics/customers?max_months_since=0")
    assert len(rows) == 25  # cohorts Sep-2016..Oct-2016 minus the 2016-11 gap
    assert all(r["retention_pct"] == 100.0 for r in rows)
    assert sum(r["cohort_size"] for r in rows) == CUSTOMERS_TOTAL


def test_customers_cohort_and_month_filters(client):
    r = client.get(
        "/api/v1/analytics/customers?cohort_month=2017-06-01&max_months_since=2"
    )
    body = r.json()
    assert r.status_code == 200
    assert body["total"] == 3
    first = body["items"][0]
    assert first["cohort_month"] == "2017-06-01"
    assert first["cohort_size"] == 3139
    assert first["months_since"] == 0
    assert first["active_customers"] == 3139  # month 0 = full cohort
    assert body["items"][1]["active_customers"] == 15  # month-1 actives


# ----------------------------------------------------------- operations


def test_operations_has_all_states_plus_total(client):
    rows = _paged(client, "/api/v1/analytics/operations?")
    assert len(rows) == 28  # 27 states + 'ALL'
    assert rows[0]["customer_state"] == "AL"  # sorted by late_pct desc
    assert rows[0]["late_pct"] == pytest.approx(23.93, abs=0.01)
    r = client.get("/api/v1/analytics/operations?include_total=false&limit=1000")
    assert r.json()["total"] == 27
    assert all(row["customer_state"] != "ALL" for row in r.json()["items"])


# ------------------------------------------------------------- segments


def test_segments_match_the_committed_evidence(client):
    r = client.get("/api/v1/customers/segments")
    assert r.status_code == 200
    body = r.json()
    assert body["chosen_k"] == 2
    assert [s["n"] for s in body["segments"]] == [75435, 2373]
    assert body["population"]["customers"] == 77808
    assert body["validation"]["overall_n"] == 77808
