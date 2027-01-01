"""Pydantic contracts for the Phase-9 graph endpoints (Task 9.5, ADR-049).

`extra="forbid"` — same posture as the other Phase-7/8/9 response
contracts: validation cannot silently drop or invent a field, so a
service that returns an unexpected key fails loud as 500 instead of
shipping a drifted payload.

`id` is `str | int` because node ids keep their warehouse type: every
label uses the natural string key except `Zip`, whose id is the integer
`zip_code_prefix` (the service coerces the HTTP string for that label).
Properties stay `Any` — the graph stores strings, numbers and dates,
which `_jsonable` (ADR-048) has already rendered as ISO strings / floats
before anything reaches this boundary.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GraphStatsResponse(_Model):
    """Per-label node counts and per-type relationship counts."""

    nodes: dict[str, int]
    relationships: dict[str, int]


class GraphNode(_Model):
    """One node exactly as the query layer renders it."""

    id: str | int
    labels: list[str]
    properties: dict[str, Any]


class NodeListResponse(_Model):
    """A label browse page: nodes ordered by id, plus the page size."""

    nodes: list[GraphNode]
    row_count: int


class NeighbourRow(_Model):
    """One adjacent node, tagged with the relationship that reaches it."""

    relationship: str
    id: str | int
    labels: list[str]
    properties: dict[str, Any]


class NeighbourResponse(_Model):
    """The centre node plus its adjacency (one request = one explorer hop)."""

    node: GraphNode
    neighbours: list[NeighbourRow]
    row_count: int


class PathNode(_Model):
    """A path endpoint/waypoint: ids and labels only (no properties)."""

    id: str | int
    labels: list[str]


class PathResponse(_Model):
    """Undirected shortest path: node chain, relationship types, hop count."""

    nodes: list[PathNode]
    relationships: list[str]
    length: int
