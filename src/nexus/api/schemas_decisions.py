"""Pydantic contracts for the decision-artefact endpoints (Task 7.5).
`extra="forbid"` — same posture as the other Phase-7 response contracts.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DecisionCatalogueEntry(_Model):
    engine: str
    task: str
    artefact: str
    sha256: str
    bytes: int
    counts: dict[str, int]
    summary: dict[str, object] | None


class DecisionsResponse(_Model):
    decisions: list[DecisionCatalogueEntry]


class DecisionDetailResponse(_Model):
    engine: str
    task: str
    artefact: str
    sha256: str
    bytes: int
    counts: dict[str, int]
    summary: dict[str, object] | None
    payload: dict[str, object]
