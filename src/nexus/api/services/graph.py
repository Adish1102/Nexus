"""Service layer for the Phase-9 graph endpoints (Task 9.5, ADR-049).

Thin, deliberate translation of the guarded query layer (ADR-048) into
HTTP semantics, following the `decisions` service precedent (services
raise `HTTPException` directly):

- **400** — `GraphGuardError`: an unknown node label / relationship
  type, a bad direction or an id that does not fit the requested label
  (client-fixable; the guard's message lists the allowed values);
- **403/404** — raised by this layer: a missing node or an absent path
  are honest 404s, never an empty 200;
- **503** — `GraphConnectionError` / `GraphExecutionError`: Neo4j
  unreachable or the statement failed server-side (operator-fixable).
  Both details are **generic on purpose**: the connection error quotes
  the bolt URI and the exception class (ADR-046) and that never leaves
  the server — the real message goes to the log;
- anything else is not caught: a bug fails loud as 500 (the `run_ask`
  posture), never dressed up as a domain error.

`_coerce_id` exists because HTTP query/path parameters are strings while
`Zip` nodes store the integer `zip_code_prefix` — coercion happens only
when the caller explicitly asked for that label, never by guessing from
the digits.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import HTTPException

from nexus.graph.connection import GraphConnectionError
from nexus.graph.queries import (
    GraphExecutionError,
    GraphGuardError,
    get_node,
    graph_stats,
    list_nodes,
    neighbours,
    shortest_path,
)

logger = logging.getLogger(__name__)


def _call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run one query-layer helper, mapping its failures to HTTP."""
    try:
        return fn(*args, **kwargs)
    except GraphGuardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GraphConnectionError as exc:
        logger.error("graph unreachable: %s", exc)
        raise HTTPException(status_code=503, detail="graph database unavailable") from exc
    except GraphExecutionError as exc:
        logger.error("graph query failed: %s", exc)
        raise HTTPException(status_code=503, detail="graph query failed") from exc


def _coerce_id(node_id: str, label: str | None) -> str | int:
    """HTTP ids arrive as strings; ``Zip`` stores an integer id."""
    if label != "Zip":
        return node_id
    try:
        return int(node_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Zip ids are integer zip_code_prefix values (e.g. 12345)",
        ) from exc


def _missing(node_id: str | int, label: str | None) -> HTTPException:
    scope = f"node {label!r}" if label else "node"
    return HTTPException(status_code=404, detail=f"no {scope} with id {node_id!r}")


def stats() -> dict[str, Any]:
    """Per-label / per-type counts: two single scans (ADR-048)."""
    return _call(graph_stats)


def browse(label: str, limit: int) -> dict[str, Any]:
    """One label's nodes ordered by id (the label is required, by design)."""
    rows = _call(list_nodes, label, limit=limit)
    return {"nodes": rows, "row_count": len(rows)}


def node(node_id: str, label: str | None) -> dict[str, Any]:
    """One node by natural id, or 404."""
    found = _call(get_node, _coerce_id(node_id, label), label=label)
    if found is None:
        raise _missing(node_id, label)
    return found


def adjacency(
    node_id: str,
    *,
    label: str | None,
    rel_type: str | None,
    direction: str,
    limit: int,
) -> dict[str, Any]:
    """Centre node + its neighbours, or 404 when the centre does not exist.

    The centre lookup runs first so an unknown id is an honest 404 rather
    than an empty adjacency list (and it validates the id's type once,
    reusing the coerced value for the second query).
    """
    centre_id = _coerce_id(node_id, label)
    centre = _call(get_node, centre_id, label=label)
    if centre is None:
        raise _missing(node_id, label)
    rows = _call(
        neighbours,
        centre_id,
        label=label,
        rel_type=rel_type,
        direction=direction,
        limit=limit,
    )
    return {"node": centre, "neighbours": rows, "row_count": len(rows)}


def path(
    start: str,
    end: str,
    *,
    start_label: str | None,
    end_label: str | None,
    rel_type: str | None,
    max_depth: int,
) -> dict[str, Any]:
    """Shortest path between two natural ids, or 404 when none exists.

    ``None`` from the query layer covers three cases (missing endpoint,
    same node, no path within ``max_depth``) — all are 404s for an API
    caller: the request cannot be satisfied as asked.
    """
    found = _call(
        shortest_path,
        _coerce_id(start, start_label),
        _coerce_id(end, end_label),
        start_label=start_label,
        end_label=end_label,
        rel_type=rel_type,
        max_depth=max_depth,
    )
    if found is None:
        raise HTTPException(
            status_code=404,
            detail="no path between those ids within max_depth hops",
        )
    return found
