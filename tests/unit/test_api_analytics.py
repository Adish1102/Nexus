"""Unit guards for Task 7.3 — analytics API (no database required).

Covers: serializer correctness (NaN → null, dates → ISO, Decimal → float),
month-window filtering, pagination slicing, request validation (422), the
segments endpoint from committed evidence (no DB), auth on the new router,
and 503 mapping when the database layer fails.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from nexus.api import create_app
from nexus.api.app import TOKEN_ENV_VAR
from nexus.api.services import analytics
from nexus.api.services.analytics import _apply_month_window, _page, frame_records

# ----------------------------------------------------------- serializer


def test_frame_records_converts_dates_and_numeric_types():
    df = pd.DataFrame(
        {
            "month": [date(2016, 9, 1)],
            "ts": [pd.Timestamp("2017-01-01")],
            "dt": [datetime(2018, 10, 1, 0, 0)],
            "count": [pd.Series([42]).iloc[0]],  # numpy int64
            "money": [Decimal("12.50")],
            "pct": [8.11],
        }
    )
    (row,) = frame_records(df)
    assert row["month"] == "2016-09-01"
    assert row["ts"] == "2017-01-01"
    assert row["dt"] == "2018-10-01"
    assert row["count"] == 42 and isinstance(row["count"], int)
    assert row["money"] == 12.5 and isinstance(row["money"], float)
    assert row["pct"] == 8.11


def test_frame_records_maps_nan_and_nat_to_none_never_imputes():
    df = pd.DataFrame({"growth": [float("nan"), 1.5], "when": [pd.NaT, pd.Timestamp("2017-01-01")]})
    rows = frame_records(df)
    assert rows[0]["growth"] is None and rows[0]["when"] is None
    assert rows[1]["growth"] == 1.5


def test_month_window_is_inclusive_on_both_bounds():
    df = pd.DataFrame(
        {"month": [date(2016, 12, 1), date(2017, 1, 1), date(2017, 3, 1), date(2017, 4, 1)]}
    )
    out = _apply_month_window(df, "month", date(2017, 1, 1), date(2017, 3, 1))
    assert [str(m) for m in out["month"]] == ["2017-01-01", "2017-03-01"]
    # one-sided bounds
    assert len(_apply_month_window(df, "month", date(2017, 1, 1), None)) == 3
    assert len(_apply_month_window(df, "month", None, date(2016, 12, 1))) == 1
    # no bounds → untouched
    assert len(_apply_month_window(df, "month", None, None)) == 4


def test_page_slices_and_handles_beyond_end():
    records = [{"i": i} for i in range(5)]
    page = _page(records, limit=2, offset=2)
    assert page == {
        "total": 5, "returned": 2, "offset": 2, "limit": 2,
        "items": [{"i": 2}, {"i": 3}],
    }
    beyond = _page(records, limit=2, offset=99)
    assert beyond["total"] == 5 and beyond["returned"] == 0 and beyond["items"] == []


# ------------------------------------------------------- request validation


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


@pytest.mark.parametrize(
    "url",
    [
        "/api/v1/analytics/sales?month_from=not-a-date",
        "/api/v1/analytics/sales?month_from=2018-01-01&month_to=2017-01-01",
        "/api/v1/analytics/sales?limit=0",
        "/api/v1/analytics/sales?limit=1001",
        "/api/v1/analytics/sales?offset=-1",
        "/api/v1/analytics/products?min_revenue_brl=-1",
        "/api/v1/analytics/customers?cohort_month=2017-13-45",
        "/api/v1/analytics/customers?max_months_since=61",
        "/api/v1/analytics/operations?include_total=maybe",
    ],
)
def test_invalid_query_is_rejected_with_422(client, url):
    assert client.get(url).status_code == 422


# ------------------------------------------- segments (committed evidence)


def test_segments_serves_committed_evidence_without_a_database(client):
    r = client.get("/api/v1/customers/segments")
    assert r.status_code == 200
    body = r.json()
    assert body["chosen_k"] == 2
    assert [s["n"] for s in body["segments"]] == [75435, 2373]
    assert set(body) == {
        "chosen_k", "population", "segments", "validation",
        "limitations", "artefact_sha256", "dataset_period",
    }
    assert body["artefact_sha256"] == analytics.sha256_file(analytics.RFM_SEGMENTS_PATH)


def test_new_router_is_behind_the_bearer_token(client, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "secret-token")
    assert client.get("/api/v1/dashboard/overview").status_code == 401
    assert client.get("/api/v1/customers/segments").status_code == 401
    r = client.get(
        "/api/v1/customers/segments", headers={"Authorization": "Bearer secret-token"}
    )
    assert r.status_code == 200


# -------------------------------------------------------- 503 degradation


def test_database_failure_maps_to_503_without_leaking_details(
    client, monkeypatch
):
    def _boom(*_args, **_kwargs):
        raise SQLAlchemyError("connection refused: nexus_admin@secret-host")

    monkeypatch.setattr(analytics, "run_query", _boom)
    r = client.get("/api/v1/dashboard/overview")
    assert r.status_code == 503
    assert "secret-host" not in r.text
    assert "connection refused" not in r.text
    assert client.get("/api/v1/analytics/sales").status_code == 503
