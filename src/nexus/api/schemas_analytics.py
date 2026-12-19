"""Pydantic response contracts for the analytics endpoints (Task 7.3).

`extra="forbid"` on every model: a response gaining or losing a field fails
validation (500 with a generic body) instead of serializing wrong data —
the same posture as the Phase-6 recommendation contracts.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------- overview


class DeliveryNational(_Model):
    delivered_orders: int
    late_orders: int
    late_pct: float
    avg_days: float
    median_days: float
    p90_days: float


class CsatSummary(_Model):
    avg_review_score: float
    scored_orders: int
    latest_month: str
    latest_month_avg_score: float
    basis: str


class OverviewResponse(_Model):
    revenue_brl: float
    orders: int
    aov_brl: float | None
    customers_with_orders: int
    delivery: DeliveryNational
    csat: CsatSummary
    dataset_period: str


# ------------------------------------------------------------ page shells


class PageMeta(BaseModel):
    """Pagination block shared by the list endpoints."""

    model_config = ConfigDict(extra="forbid")

    total: int
    returned: int
    offset: int
    limit: int


class SalesRow(_Model):
    month: str
    n_orders: int
    revenue: float
    aov: float | None
    mom_growth_pct: float | None
    cumulative_revenue: float


class SalesResponse(PageMeta):
    items: list[SalesRow]


class ProductRow(_Model):
    category: str
    revenue: float
    n_items: int
    n_orders: int
    pct_of_total: float
    cumulative_pct: float
    revenue_rank: int


class ProductsResponse(PageMeta):
    items: list[ProductRow]


class CohortRow(_Model):
    cohort_month: str
    cohort_size: int
    months_since: int
    active_customers: int
    retention_pct: float


class CustomersResponse(PageMeta):
    items: list[CohortRow]


class OperationRow(_Model):
    customer_state: str
    delivered_orders: int
    late_orders: int
    late_pct: float
    avg_days: float
    median_days: float
    p90_days: float


class OperationsResponse(PageMeta):
    items: list[OperationRow]


# -------------------------------------------------------------- segments


class SegmentRow(_Model):
    segment: int
    name: str
    n: int
    share: float
    median_recency_days: float
    median_frequency: float
    median_monetary_brl: float
    total_revenue_brl: float
    revenue_share: float
    repeat_share: float


class SegmentsResponse(_Model):
    chosen_k: int
    population: dict[str, object]
    segments: list[SegmentRow]
    validation: dict[str, object]
    limitations: list[str]
    artefact_sha256: str
    dataset_period: str
