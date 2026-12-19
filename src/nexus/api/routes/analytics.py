"""Analytics routers (Task 7.3).

Endpoints (all read-only, all behind the same optional bearer token as the
recommendation routes):
GET /api/v1/dashboard/overview     executive KPI summary (single-grain)
GET /api/v1/analytics/sales        monthly revenue/orders/AOV trend
GET /api/v1/analytics/products     category Pareto performance
GET /api/v1/analytics/customers    retention cohorts
GET /api/v1/analytics/operations   delivery KPIs by state
GET /api/v1/customers/segments     RFM segments (committed evidence file)

Inputs are validated by FastAPI/pydantic (typed dates, bounded pagination);
`AnalyticsUnavailable` (DB down / missing view) maps to 503 with a generic
body — no connection details leak.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query

from nexus.api.core.auth import require_auth
from nexus.api.schemas_analytics import (
    CustomersResponse,
    OperationsResponse,
    OverviewResponse,
    ProductsResponse,
    SalesResponse,
    SegmentsResponse,
)
from nexus.api.services import analytics

auth = [Depends(require_auth)]

router = APIRouter(prefix="/api/v1", dependencies=auth, tags=["analytics"])


def _run(callable_) -> Any:
    """Invoke a service function, mapping unavailability to HTTP 503."""
    try:
        return callable_()
    except analytics.AnalyticsUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/dashboard/overview", response_model=OverviewResponse)
def dashboard_overview() -> dict[str, Any]:
    """Executive KPI summary: revenue, orders, customers, delivery and CSAT.

    Each figure is reported at its declared grain (never summed across grains).
    """
    return _run(analytics.overview)


@router.get("/analytics/sales", response_model=SalesResponse)
def analytics_sales(
    month_from: Annotated[date | None, Query(description="inclusive, YYYY-MM-DD")] = None,
    month_to: Annotated[date | None, Query(description="inclusive, YYYY-MM-DD")] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Monthly revenue trend (order-item grain) with an inclusive date window and paging."""
    if month_from is not None and month_to is not None and month_from > month_to:
        raise HTTPException(status_code=422, detail="month_from must be <= month_to")
    return _run(lambda: analytics.sales(month_from, month_to, limit, offset))


@router.get("/analytics/products", response_model=ProductsResponse)
def analytics_products(
    min_revenue_brl: Annotated[float | None, Query(ge=0.0)] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Category Pareto: revenue and order counts per product category (order-item grain), paged."""
    return _run(lambda: analytics.products(limit, offset, min_revenue_brl))


@router.get("/analytics/customers", response_model=CustomersResponse)
def analytics_customers(
    cohort_month: Annotated[date | None, Query(description="first day of month")] = None,
    max_months_since: Annotated[int | None, Query(ge=0, le=60)] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Retention cohorts: monthly first-order cohorts with reorder counts and rates, paged."""
    return _run(
        lambda: analytics.customers(cohort_month, max_months_since, limit, offset)
    )


@router.get("/analytics/operations", response_model=OperationsResponse)
def analytics_operations(
    include_total: Annotated[bool, Query()] = True,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Delivery KPIs by state (order grain): on-time share, delays, transit days.

    `include_total=true` appends one overall row (also order grain).
    """
    return _run(lambda: analytics.operations(include_total, limit, offset))


@router.get("/customers/segments", response_model=SegmentsResponse)
def customers_segments() -> dict[str, Any]:
    """RFM segments read-only from the committed evidence: counts, revenue, centroids.

    Served as evidence, never recomputed at request time.
    """
    return _run(analytics.segments)
