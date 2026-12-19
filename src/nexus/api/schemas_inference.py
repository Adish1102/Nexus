"""Pydantic contracts for the model inventory and scoring endpoints
(Task 7.4). `extra="forbid"` on every model — same posture as the analytics
contracts: a response gaining or losing a field fails validation (500 with
a generic body) instead of serializing wrong data.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------- inventory


class ModelSummary(_Model):
    model_id: str
    bundle: str
    bundle_sha256: str
    metrics: str | None
    snapshot: str | None
    headline: dict[str, object]


class ModelsResponse(_Model):
    models: list[ModelSummary]


class ModelDetailResponse(_Model):
    model_id: str
    bundle: str
    bundle_sha256: str
    metrics: str | None
    snapshot: str | None
    headline: dict[str, object]
    bundle_keys: list[str]
    feature_names: list[str]
    threshold: float | None
    config: dict[str, object] | None
    metrics_payload: dict[str, object]


# ------------------------------------------------------------- predictions


class PredictionRequest(_Model):
    customer_ids: list[str] = Field(min_length=1, max_length=500)


class ChurnPrediction(_Model):
    p_reorder_raw: float
    p_reorder_calibrated: float
    churn_risk: float
    threshold: float
    predicted_reorder: bool


class ValuePrediction(_Model):
    value_pred_60d_brl: float
    expected_revenue_60d_brl: float
    decile: int


class SegmentPrediction(_Model):
    segment_id: int
    segment_name: str


class CustomerProfile(_Model):
    recency_days: int
    frequency_orders: int
    monetary_total_brl: float


class CustomerPrediction(_Model):
    customer_id: str
    churn: ChurnPrediction
    value: ValuePrediction
    segment: SegmentPrediction
    profile: CustomerProfile


class PredictionsResponse(_Model):
    snapshot: str
    bundle_shas: dict[str, str]
    requested: int
    scored: int
    not_found: list[str]
    predictions: list[CustomerPrediction]
