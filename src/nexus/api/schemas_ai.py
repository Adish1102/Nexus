"""Pydantic contracts for the Phase-8 AI endpoints (Task 8.6, ADR-044).

`extra="forbid"` — same posture as the other Phase-7/8 response contracts.
`AskResponse` mirrors `nexus.ai.orchestration.AskState` key-for-key: the
graph state IS the payload (ADR-043), so validation cannot silently drop
or invent a field. Row cells stay `Any` — the warehouse can return dates
and numerics, which FastAPI's encoder renders as ISO strings / floats on
the way out (JSON has no date or decimal type; the committed artefacts
remain the precise source for money).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AskRequest(_Model):
    """`question` is required; an empty string is a valid request the graph
    refuses (200 + REFUSAL), a missing key is a 422. `max_length` bounds
    what reaches sqlparse and the provider prompt."""

    question: str = Field(max_length=4000)
    sql: str | None = Field(default=None, max_length=10_000)


class AskHit(_Model):
    chunk_id: int
    source: str
    heading: str
    text: str
    score: float


class AskSqlResult(_Model):
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int


class AskResponse(_Model):
    question: str
    route: str
    sql: str | None = None
    hits: list[AskHit] | None = None
    result: AskSqlResult | None = None
    error: str | None = None
    answer: str | None = None
    provider: str | None = None
    model: str | None = None


class SchemaResponse(_Model):
    rendered: str
    tables: int
    schemas: list[str]
