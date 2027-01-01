"""Phase-9 graph routers (Task 9.5, ADR-049).

GET /api/v1/graph/stats                         per-label / per-type counts
GET /api/v1/graph/nodes                        browse one label, ordered by id
GET /api/v1/graph/nodes/{node_id}              one node by natural id
GET /api/v1/graph/nodes/{node_id}/neighbours   centre node + its adjacency
GET /api/v1/graph/path                         shortest path between two ids

Every read goes through the guarded query layer (ADR-048): statements
are fixed here — no caller-supplied Cypher reaches this surface — labels
and relationship types are validated against the pinned tuples, sessions
open `READ_ACCESS`, and rows/time are bounded. The router is **viewer+**
(ADR-038: reads are viewer+): `require_auth` only, no `require_role`,
so these endpoints document 401 but never 403.

Failure codes: 400 = unknown label/type or an id that does not fit the
label (the guard lists the allowed values), 404 = missing node / no
path, 422 = out-of-range numeric bounds (FastAPI), 503 = Neo4j
unreachable or the statement failed (generic bodies — the connection
error quotes the bolt URI and never leaves the server). Node ids that
contain `#` (the `Item`/`Payment` natural-key composites) must be
percent-encoded as `%23` in the path.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from nexus.api.core.auth import require_auth
from nexus.api.schemas_graph import (
    GraphNode,
    GraphStatsResponse,
    NeighbourResponse,
    NodeListResponse,
    PathResponse,
)
from nexus.api.services import graph as graph_service
from nexus.graph.queries import DEFAULT_LIMIT, MAX_DEPTH, MAX_ROWS

auth = [Depends(require_auth)]

router = APIRouter(prefix="/api/v1", dependencies=auth, tags=["graph"])

LabelParam = Annotated[str, Query(description="one of the nine node labels")]
LabelOptParam = Annotated[str | None, Query(description="one of the nine node labels")]
RelParam = Annotated[str | None, Query(description="one of the nine relationship types")]
LimitParam = Annotated[int, Query(ge=1, le=MAX_ROWS, description="maximum rows")]
DirectionParam = Annotated[str, Query(description="'out', 'in' or 'both' (default both)")]


@router.get("/graph/stats", response_model=GraphStatsResponse)
def stats() -> Any:
    """Per-label node and per-type relationship counts.

    Two single scans over the built graph (ADR-048); 503 when Neo4j is
    unreachable or a scan fails.
    """
    return graph_service.stats()


@router.get("/graph/nodes", response_model=NodeListResponse)
def nodes(label: LabelParam, limit: LimitParam = DEFAULT_LIMIT) -> Any:
    """Browse one node label, ordered by natural id.

    The label is required by design (a cross-label listing would sort the
    whole graph); unknown labels answer 400 with the allowed list.
    """
    return graph_service.browse(label, limit)


@router.get("/graph/nodes/{node_id}", response_model=GraphNode)
def node(node_id: str, label: LabelOptParam = None) -> Any:
    """One node by its natural warehouse id (optional `?label=` narrows it).

    Ids containing `#` (Item, Payment composites) must be percent-encoded
    as `%23`; an unknown id answers 404, not an empty body.
    """
    return graph_service.node(node_id, label)


@router.get("/graph/nodes/{node_id}/neighbours", response_model=NeighbourResponse)
def neighbours(
    node_id: str,
    label: LabelOptParam = None,
    rel_type: RelParam = None,
    direction: DirectionParam = "both",
    limit: LimitParam = DEFAULT_LIMIT,
) -> Any:
    """The centre node plus its adjacent nodes (one explorer hop).

    `label` narrows the centre lookup, `rel_type` one of the nine
    relationship types, `direction` `out`/`in`/`both`; unknown centre
    ids answer 404.
    """
    return graph_service.adjacency(
        node_id,
        label=label,
        rel_type=rel_type,
        direction=direction,
        limit=limit,
    )


@router.get("/graph/path", response_model=PathResponse)
def path(
    start: Annotated[str, Query(description="natural id of the start node")],
    end: Annotated[str, Query(description="natural id of the end node")],
    start_label: LabelOptParam = None,
    end_label: LabelOptParam = None,
    rel_type: RelParam = None,
    max_depth: Annotated[int, Query(ge=1, le=MAX_DEPTH)] = MAX_DEPTH,
) -> Any:
    """Undirected shortest path between two nodes as node/relationship chains.

    Bounded by `max_depth` hops (default 6, never unbounded); a missing
    endpoint, a same-node request or no path within the bound all answer
    404 with an actionable detail.
    """
    return graph_service.path(
        start,
        end,
        start_label=start_label,
        end_label=end_label,
        rel_type=rel_type,
        max_depth=max_depth,
    )
