"""Pydantic response contracts for the Task-6.7 decision-engine API.

The record model mirrors the P4 schema defined in Task 6.6 (ADR-031/035) with
`extra="forbid"`: a response record missing or gaining a field fails response
validation instead of silently serializing wrong data.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

SourceEngine = Literal["retention", "inventory", "campaign"]
EntityType = Literal["customer", "product_category", "campaign_objective"]


class TargetEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_type: str
    entity_id: str


class Priority(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_rank: int
    source_basis: str
    priority_percentile: float | None
    percentile_note: str


class RecommendationRecord(BaseModel):
    """One P4 recommendation record (Task 6.6 schema, verbatim from the artefact)."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str
    source_engine: SourceEngine
    recommendation_type: str
    target_entity: TargetEntity
    priority: Priority
    supporting_metrics: dict[str, Any]
    reasoning: str
    assumptions: list[str]
    uncertainty: str
    limitations: list[str]
    global_rank: int


class RecommendationListResponse(BaseModel):
    total: int
    returned: int
    offset: int
    limit: int
    items: list[RecommendationRecord]


class SummaryResponse(BaseModel):
    """Provenance + integrity + rules of the unified stream (everything except
    the record bodies), plus the artefact's own sha256 computed at load."""

    task: str
    business_problem: str
    inputs: dict[str, Any]
    rules: dict[str, Any]
    declared_assumptions: list[str]
    uncertainty_statement: str
    limitations: list[str]
    integrity: dict[str, Any]
    summary: dict[str, Any]
    artefact_sha256: str


class HealthResponse(BaseModel):
    status: str
    artefact_present: bool
