"""Analytics service layer (Task 7.3).

Wraps the six Phase-3 `sql/analytics/*.sql` result sets (via the existing
`nexus.analytics.sql_runner` — Rule 3: reuse) behind typed, validated
functions for the API.

Grain / double-count contract (the aggregation rule this task must uphold):
- revenue and orders come ONLY from `01_revenue_trends` (one row per
  calendar month) or `05_category_performance` (one row per category) —
  each is a complete, non-overlapping partition of the same
  `fact_orders.revenue` / `fact_order_items` totals. Never sum across the
  two views in one figure; `overview()` picks the monthly grain and the
  integration tests assert both grains reconcile to the same total
  (observed 15,843,553.24 BRL).
- customer counts come ONLY from cohort month-0 rows of
  `02_customer_retention_cohorts` (exactly one row per cohort).
- national delivery KPIs come from the `customer_state = 'ALL'` ROLLUP row
  of `03_delivery_kpis_by_state` — never from summing state rows (late
  percentages are not additive).

Database failures are mapped to `AnalyticsUnavailable` so routes can
return 503 without leaking connection details. The segments endpoint reads
the committed Phase-4 evidence file (no database needed).
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from nexus.analytics.sql_runner import ANALYTICS_DIR, run_query
from nexus.db.connection import get_engine
from nexus.evaluation.model_reports import _load
from nexus.prescriptive.retention import sha256_file

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[4] / "models"
RFM_SEGMENTS_PATH = MODELS_DIR / "rfm_segments.json"

SALES_SQL = ANALYTICS_DIR / "01_revenue_trends.sql"
COHORTS_SQL = ANALYTICS_DIR / "02_customer_retention_cohorts.sql"
DELIVERY_SQL = ANALYTICS_DIR / "03_delivery_kpis_by_state.sql"
SELLERS_SQL = ANALYTICS_DIR / "04_seller_scorecard.sql"
CATEGORIES_SQL = ANALYTICS_DIR / "05_category_performance.sql"
CSAT_SQL = ANALYTICS_DIR / "06_monthly_csat.sql"

# Observed dataset period (Phase-1/3 evidence): first/last purchase months.
DATASET_PERIOD = "2016-09 to 2018-10 purchases (Olist historical dataset)"


class AnalyticsUnavailable(RuntimeError):
    """Database (or view) unreachable — routes map this to HTTP 503."""


def _engine() -> Engine:
    try:
        return get_engine()
    except SQLAlchemyError as exc:
        raise AnalyticsUnavailable("database unreachable") from exc


def _query(path: Path) -> pd.DataFrame:
    """Run one analytics SQL file; map connection errors to 503."""
    try:
        return run_query(_engine(), path)
    except (SQLAlchemyError, OSError) as exc:
        logger.error("analytics query failed for %s: %s", path.name, exc)
        raise AnalyticsUnavailable(f"query {path.name} failed") from exc


def frame_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame → JSON-safe records: dates → ISO, numpy → python,
    Decimal → float, NaN/NaT → None (missing values become null, never imputed)."""
    out: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for key, value in row.items():
            if value is None:
                clean[key] = None
            elif isinstance(value, (list, tuple, dict)):
                clean[key] = value  # containers pass through untouched
            elif pd.isna(value):  # NaN / NaT / pd.NA scalar → null
                clean[key] = None
            elif isinstance(value, pd.Timestamp):
                clean[key] = value.date().isoformat()
            elif isinstance(value, Decimal):
                clean[key] = float(value)
            elif hasattr(value, "item"):  # numpy scalar → python scalar
                try:
                    native = value.item()
                except (AttributeError, ValueError):
                    native = value
                clean[key] = None if isinstance(native, float) and pd.isna(native) else native
            elif isinstance(value, datetime):  # datetime before date (subclass)
                clean[key] = value.date().isoformat()
            elif isinstance(value, date):
                clean[key] = value.isoformat()
            else:
                clean[key] = value
        out.append(clean)
    return out


def _apply_month_window(
    df: pd.DataFrame,
    column: str,
    month_from: date | None,
    month_to: date | None,
) -> pd.DataFrame:
    """Filter a month/date column on inclusive bounds (validated dates)."""
    if month_from is None and month_to is None:
        return df
    series = pd.to_datetime(df[column])
    mask = pd.Series(True, index=df.index)
    if month_from is not None:
        mask &= series >= pd.Timestamp(month_from)
    if month_to is not None:
        mask &= series <= pd.Timestamp(month_to)
    return df[mask]


def _page(
    records: list[dict[str, Any]], limit: int, offset: int
) -> dict[str, Any]:
    return {
        "total": len(records),
        "returned": len(records[offset : offset + limit]),
        "offset": offset,
        "limit": limit,
        "items": records[offset : offset + limit],
    }


# --------------------------------------------------------------- overview


def overview() -> dict[str, Any]:
    """Executive KPI summary — each figure from exactly one grain (see
    module docstring): revenue/orders from the monthly trend view,
    customers from cohort month-0 rows, delivery from the 'ALL' rollup,
    CSAT weighted across the monthly CSAT view."""
    sales = _query(SALES_SQL)
    cohorts = _query(COHORTS_SQL)
    delivery = _query(DELIVERY_SQL)
    csat = _query(CSAT_SQL)

    revenue_total = round(float(sales["revenue"].sum()), 2)
    orders_total = int(sales["n_orders"].sum())
    month0 = cohorts[cohorts["months_since"] == 0]
    customers_total = int(month0["cohort_size"].sum())

    national = delivery[delivery["customer_state"] == "ALL"]
    if national.empty:
        raise AnalyticsUnavailable("delivery ROLLUP row missing")
    nat = national.iloc[0]

    # CSAT: order-weighted mean of the view's monthly averages (each monthly
    # avg_score is rounded to 3 dp in the view — declared in `basis`).
    weights = csat["n_scored_orders"].astype(float)
    csat_avg = round(float((csat["avg_score"] * weights).sum() / weights.sum()), 3)
    month_index = pd.to_datetime(csat["month_start"])
    latest = csat.loc[month_index.idxmax()]

    return {
        "revenue_brl": revenue_total,
        "orders": orders_total,
        "aov_brl": round(revenue_total / orders_total, 2) if orders_total else None,
        "customers_with_orders": customers_total,
        "delivery": {
            "delivered_orders": int(nat["delivered_orders"]),
            "late_orders": int(nat["late_orders"]),
            "late_pct": float(nat["late_pct"]),
            "avg_days": float(nat["avg_days"]),
            "median_days": float(nat["median_days"]),
            "p90_days": float(nat["p90_days"]),
        },
        "csat": {
            "avg_review_score": csat_avg,
            "scored_orders": int(weights.sum()),
            "latest_month": str(pd.Timestamp(latest["month_start"]).date()),
            "latest_month_avg_score": float(latest["avg_score"]),
            "basis": "order-weighted mean of monthly view values (3 dp)",
        },
        "dataset_period": DATASET_PERIOD,
    }


# ------------------------------------------------------------------ sales


def sales(
    month_from: date | None = None,
    month_to: date | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """Monthly revenue/orders/AOV trend (one row per calendar month)."""
    df = _query(SALES_SQL)
    df = _apply_month_window(df, "month", month_from, month_to)
    df = df.sort_values("month")
    return _page(frame_records(df), limit, offset)


# --------------------------------------------------------------- products


def products(
    limit: int = 100,
    offset: int = 0,
    min_revenue_brl: float | None = None,
) -> dict[str, Any]:
    """Category performance Pareto (one row per category, revenue-rank order)."""
    df = _query(CATEGORIES_SQL)
    if min_revenue_brl is not None:
        df = df[df["revenue"] >= min_revenue_brl]
    df = df.sort_values("revenue_rank")
    return _page(frame_records(df), limit, offset)


# -------------------------------------------------------------- customers


def customers(
    cohort_month: date | None = None,
    max_months_since: int | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """Retention cohorts (one row per cohort × months_since)."""
    df = _query(COHORTS_SQL)
    if cohort_month is not None:
        df = df[pd.to_datetime(df["cohort_month"]) == pd.Timestamp(cohort_month)]
    if max_months_since is not None:
        df = df[df["months_since"] <= max_months_since]
    df = df.sort_values(["cohort_month", "months_since"])
    return _page(frame_records(df), limit, offset)


# ------------------------------------------------------------- operations


def operations(
    include_total: bool = True,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """Delivery KPIs by customer state (late-rate order; 'ALL' = ROLLUP row).

    State late_pct values must never be summed — the national figure comes
    from the ROLLUP row only."""
    df = _query(DELIVERY_SQL)
    if not include_total:
        df = df[df["customer_state"] != "ALL"]
    return _page(frame_records(df), limit, offset)


# --------------------------------------------------------------- segments


def segments() -> dict[str, Any]:
    """RFM customer segments from the committed Phase-4 evidence file.

    Read-only (strict load refuses NaN/Infinity); no database and no
    refitting — the artefact is the canonical record (ADR-026)."""
    if not RFM_SEGMENTS_PATH.exists():
        raise AnalyticsUnavailable(
            "rfm_segments.json missing — run `uv run python -m nexus.ml.rfm`"
        )
    try:
        payload: dict[str, Any] = _load(RFM_SEGMENTS_PATH)
    except (ValueError, OSError) as exc:
        logger.error("rfm segments unreadable: %s", exc)
        raise AnalyticsUnavailable("rfm_segments.json unreadable") from exc
    return {
        "chosen_k": payload["chosen_k"],
        "population": payload["population"],
        "segments": payload["segments"],
        "validation": payload["validation"],
        "limitations": payload["limitations"],
        "artefact_sha256": sha256_file(RFM_SEGMENTS_PATH),
        "dataset_period": DATASET_PERIOD,
    }
