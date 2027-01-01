"""Read-only Cypher query layer for the NEXUS graph (Task 9.4, ADR-048).

The guarded counterpart of ``build.py``: everything the API (Task 9.5)
and the ``/graph`` explorer (Task 9.6) will ask the graph goes through
here. Four independent guardrails keep a statement from writing or
running away:

1. **Shape** — non-empty, single statement (no ``;``), starting with
   ``MATCH`` / ``OPTIONAL MATCH``.
2. **Deny-list** — write/admin keywords (``CREATE``/``MERGE``/``DELETE``/
   ``SET``/``CALL``/...) are rejected as bare word tokens after string
   literals, backtick identifiers and comments are stripped, so a
   ``'deleted'`` value or a trailing comment never trips the guard —
   and anything ambiguous (an unclosed literal) fails closed.
3. **Validated interpolation** — labels, relationship types, directions,
   depths and limits are checked against the pinned tuples in
   ``model.py`` and the module bounds *before* anything reaches a Cypher
   string; ids and limits travel exclusively as ``$parameters``.
4. **Server-side** — sessions open with ``READ_ACCESS`` (observed: a
   ``CREATE`` attempt is rejected by the server with ``ClientError``
   even when the static guard is bypassed) inside a transaction with an
   explicit timeout; results are capped at ``limit`` rows and the rest
   of the stream is discarded (``consume()``), never fetched.

Statements are never rewritten (no appended ``LIMIT``): splicing a cap
into an aggregate such as ``RETURN label, count(*)`` would silently
corrupt the answer, so the client-side row cap is the hard bound and
the timeout is the runaway bound.

Every value crossing into Python becomes a JSON-safe primitive
(``_jsonable``): nodes render ``{id, labels, properties}``,
relationships ``{type, start_id, end_id, properties}``, decimals floats
and datetimes ISO strings — a result can be serialised as-is.

CLI: ``uv run python -m nexus.graph query "MATCH (n:Category) RETURN n"``
(dispatched by the package entry point; this module also runs directly
as ``python -m nexus.graph.queries``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from neo4j import READ_ACCESS
from neo4j.graph import Node, Path, Relationship

from nexus.graph.connection import get_driver
from nexus.graph.model import NODE_LABELS, REL_TYPES

#: Hard ceiling on rows any query may return (mirrors ``text_to_sql.MAX_ROWS``).
MAX_ROWS = 1000
#: Default row cap for the domain helpers (explorer pages stay small).
DEFAULT_LIMIT = 100
#: Per-statement timeout bounds (same numbers as the SQL layer).
DEFAULT_TIMEOUT_MS = 5_000
MAX_TIMEOUT_MS = 30_000
#: Hop ceiling for ``shortest_path`` — a bounded variable-length match.
MAX_DEPTH = 6

#: Write / administrative keywords that may never appear as a bare word
#: token (string literals, backtick identifiers and comments are stripped
#: before this scan — see ``_strip_literals``).
FORBIDDEN_CYPHER_KEYWORDS = frozenset(
    {
        "ALTER",
        "BEGIN",
        "CALL",
        "COMMIT",
        "CONSTRAINT",
        "CREATE",
        "CSV",
        "DELETE",
        "DETACH",
        "DROP",
        "EXPLAIN",
        "FOREACH",
        "GRANT",
        "INDEX",
        "LOAD",
        "MERGE",
        "PROFILE",
        "REMOVE",
        "REVOKE",
        "ROLLBACK",
        "SET",
        "SHOW",
        "TERMINATE",
        "USE",
    }
)

#: Statement heads that are read-only by construction.
_ALLOWED_HEADS = (("MATCH",), ("OPTIONAL", "MATCH"))

_LITERAL_OR_COMMENT = re.compile(
    r"'(?:[^'\\]|\\.)*'"
    r'|"(?:[^"\\]|\\.)*"'
    r"|`[^`]+`"
    r"|//[^\n]*"
    r"|/\*.*?\*/",
    re.DOTALL,
)
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class GraphQueryError(RuntimeError):
    """Base class for every graph query failure (Task 9.4)."""


class GraphGuardError(GraphQueryError):
    """A statement was rejected by the static guardrails, pre-execution."""


class GraphExecutionError(GraphQueryError):
    """The database rejected an accepted statement (exception class only)."""


# --------------------------------------------------------------------- guard


def _strip_literals(cypher: str) -> str:
    """Blank out string literals, backtick identifiers and comments."""
    return _LITERAL_OR_COMMENT.sub(" ", cypher)


def validate_cypher(cypher: str) -> str:
    """Apply the static guardrails; return the trimmed statement.

    Rejects anything that is not a single read-only ``MATCH`` shape.
    Ambiguous input fails closed: an unclosed literal still leaves its
    words exposed to the deny-list scan.
    """
    if not isinstance(cypher, str) or not cypher.strip():
        raise GraphGuardError("query must be a non-empty string")
    stripped = _strip_literals(cypher)
    if ";" in stripped:
        raise GraphGuardError("multiple statements are not allowed (';')")
    tokens = _IDENTIFIER.findall(stripped)
    if not tokens:
        raise GraphGuardError("query contains no Cypher")
    for token in tokens:
        upper = token.upper()
        if upper in FORBIDDEN_CYPHER_KEYWORDS:
            raise GraphGuardError(f"forbidden keyword in query: {upper}")
    head = tuple(token.upper() for token in tokens[:2])
    if head[:1] != _ALLOWED_HEADS[0] and head != _ALLOWED_HEADS[1]:
        raise GraphGuardError("query must start with MATCH or OPTIONAL MATCH")
    return cypher.strip()


def _check_limit(limit: Any) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_ROWS:
        raise GraphGuardError(f"limit must be an integer between 1 and {MAX_ROWS} (got {limit!r})")
    return limit


def _check_timeout_ms(timeout_ms: Any) -> int:
    if (
        isinstance(timeout_ms, bool)
        or not isinstance(timeout_ms, int)
        or not 0 < timeout_ms <= MAX_TIMEOUT_MS
    ):
        raise GraphGuardError(
            f"timeout_ms must be an integer between 1 and {MAX_TIMEOUT_MS} (got {timeout_ms!r})"
        )
    return timeout_ms


def _check_depth(max_depth: Any) -> int:
    if (
        isinstance(max_depth, bool)
        or not isinstance(max_depth, int)
        or not 1 <= max_depth <= MAX_DEPTH
    ):
        raise GraphGuardError(
            f"max_depth must be an integer between 1 and {MAX_DEPTH} (got {max_depth!r})"
        )
    return max_depth


def _check_label(label: Any) -> str:
    """Accept only a canonical ``NODE_LABELS`` member (case-sensitive)."""
    if label not in NODE_LABELS:
        raise GraphGuardError(f"unknown node label {label!r}; allowed: {', '.join(NODE_LABELS)}")
    return label


def _check_rel(rel_type: Any) -> str:
    """Accept only a canonical ``REL_TYPES`` member (case-sensitive)."""
    if rel_type not in REL_TYPES:
        raise GraphGuardError(
            f"unknown relationship type {rel_type!r}; allowed: {', '.join(REL_TYPES)}"
        )
    return rel_type


def _check_direction(direction: Any) -> str:
    if direction not in ("out", "in", "both"):
        raise GraphGuardError(f"direction must be 'out', 'in' or 'both' (got {direction!r})")
    return direction


# ------------------------------------------------------------------- results


@dataclass(frozen=True)
class GraphResult:
    """One guarded result set: columns + JSON-safe rows + the statement."""

    cypher: str
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly view (the API layer, Task 9.5, consumes this shape)."""
        return {
            "cypher": self.cypher,
            "columns": list(self.columns),
            "rows": [list(row) for row in self.rows],
            "row_count": self.row_count,
        }


def _jsonable(value: Any) -> Any:
    """Convert one driver value into a JSON-safe primitive (recursively)."""
    if isinstance(value, Node):
        properties = dict(value.items())
        return {
            "id": properties.get("id"),
            "labels": sorted(value.labels),
            "properties": _jsonable(properties),
        }
    if isinstance(value, Relationship):
        start, end = value.start_node, value.end_node
        return {
            "type": value.type,
            "start_id": start.get("id") if start is not None else None,
            "end_id": end.get("id") if end is not None else None,
            "properties": _jsonable(dict(value.items())),
        }
    if isinstance(value, Path):
        return {
            "nodes": [_jsonable(node) for node in value.nodes],
            "relationships": [_jsonable(rel) for rel in value.relationships],
            "length": len(value),
        }
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def _dicts(result: GraphResult) -> list[dict[str, Any]]:
    """Rows as dicts (the shape the domain helpers return)."""
    return [dict(zip(result.columns, row, strict=True)) for row in result.rows]


# --------------------------------------------------------------------- run


def run_cypher(
    cypher: str,
    *,
    params: dict[str, Any] | None = None,
    driver: Any = None,
    limit: int = DEFAULT_LIMIT,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> GraphResult:
    """Validate *cypher* and run it read-only, bounded by rows and time.

    ``driver`` exists for tests; production callers use the cached
    driver from ``connection.py``. Never returns more than ``limit`` rows
    (itself capped at ``MAX_ROWS``); the remainder of the stream is
    discarded server-side rather than fetched.
    """
    statement = validate_cypher(cypher)
    _check_limit(limit)
    _check_timeout_ms(timeout_ms)
    if params is not None and not isinstance(params, dict):
        raise GraphGuardError("params must be a dict of $parameters")
    active = driver if driver is not None else get_driver()  # outside try: keeps its type
    try:
        with active.session(database="neo4j", default_access_mode=READ_ACCESS) as session:
            # explicit transaction = the timeout guard (auto-commit has none)
            with session.begin_transaction(timeout=timeout_ms / 1000) as tx:
                result = tx.run(statement, dict(params or {}))
                columns: tuple[str, ...] = ()
                rows: list[tuple[Any, ...]] = []
                for record in result:
                    if not columns:
                        columns = tuple(record.keys())
                    rows.append(tuple(_jsonable(record[key]) for key in columns))
                    if len(rows) >= limit:
                        break
                result.consume()  # discard the rest of the stream server-side
    except Exception as exc:  # noqa: BLE001 - translated, never swallowed
        raise GraphExecutionError(f"query failed ({type(exc).__name__})") from exc
    return GraphResult(cypher=statement, columns=columns, rows=tuple(rows))


# ------------------------------------------------------------ domain helpers


def get_node(
    node_id: Any,
    *,
    label: str | None = None,
    driver: Any = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, Any] | None:
    """One node by its natural warehouse id: ``{id, labels, properties}``.

    Ids keep their warehouse type (strings everywhere except ``Zip``,
    whose id is the integer ``zip_code_prefix``).
    """
    label_cypher = f":{_check_label(label)}" if label is not None else ""
    statement = (
        f"MATCH (n{label_cypher} {{id: $id}}) "
        "RETURN n.id AS id, labels(n) AS labels, properties(n) AS properties LIMIT 1"
    )
    rows = _dicts(
        run_cypher(
            statement,
            params={"id": node_id},
            driver=driver,
            limit=1,
            timeout_ms=timeout_ms,
        )
    )
    return rows[0] if rows else None


def list_nodes(
    label: str,
    *,
    driver: Any = None,
    limit: int = DEFAULT_LIMIT,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> list[dict[str, Any]]:
    """All nodes of one label as ``{id, labels, properties}``, ordered by id.

    ``label`` is required: a cross-label listing would sort the whole
    569k-node graph on every call, while each label carries a per-label
    ``n.id`` index (Task 9.3) so this ordering is index-ordered. The
    canonical tuple member — never the caller's spelling — reaches the
    statement, and ``limit`` travels as a ``$parameter``.
    """
    statement = (
        f"MATCH (n:{_check_label(label)}) "
        "RETURN n.id AS id, labels(n) AS labels, properties(n) AS properties "
        "ORDER BY n.id LIMIT $limit"
    )
    return _dicts(
        run_cypher(
            statement,
            params={"limit": limit},
            driver=driver,
            limit=limit,
            timeout_ms=timeout_ms,
        )
    )


def neighbours(
    node_id: Any,
    *,
    label: str | None = None,
    rel_type: str | None = None,
    direction: str = "both",
    limit: int = DEFAULT_LIMIT,
    driver: Any = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> list[dict[str, Any]]:
    """Adjacent nodes as ``{relationship, id, labels, properties}`` dicts.

    ``direction`` is ``out`` (arrows away from the node), ``in`` (towards
    it) or ``both`` (default, undirected); ``rel_type`` narrows to one
    of the nine relationship types.
    """
    label_cypher = f":{_check_label(label)}" if label is not None else ""
    rel_cypher = f":{_check_rel(rel_type)}" if rel_type is not None else ""
    direction = _check_direction(direction)
    if direction == "out":
        arrow = f")-[r{rel_cypher}]->(b)"
    elif direction == "in":
        arrow = f")<-[r{rel_cypher}]-(b)"
    else:
        arrow = f")-[r{rel_cypher}]-(b)"
    statement = (
        f"MATCH (a{label_cypher} {{id: $id}}{arrow} "
        "RETURN type(r) AS relationship, b.id AS id, labels(b) AS labels, "
        "properties(b) AS properties ORDER BY relationship, id LIMIT $limit"
    )
    return _dicts(
        run_cypher(
            statement,
            params={"id": node_id, "limit": limit},
            driver=driver,
            limit=limit,
            timeout_ms=timeout_ms,
        )
    )


def shortest_path(
    start_id: Any,
    end_id: Any,
    *,
    start_label: str | None = None,
    end_label: str | None = None,
    rel_type: str | None = None,
    max_depth: int = MAX_DEPTH,
    driver: Any = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, Any] | None:
    """Undirected shortest path as ``{nodes, relationships, length}``.

    Returns ``None`` when either endpoint is missing, when both endpoints
    are the same node (the server refuses ``shortestPath`` over a common
    node — observed live as ``DatabaseError …
    forbid_shortestpath_common_nodes`` — and a >=1-hop path to itself
    does not exist anyway), or when no path exists within ``max_depth``
    hops (the variable-length match is bounded by construction — an
    unbounded search is never issued).
    """
    start_cypher = f":{_check_label(start_label)}" if start_label is not None else ""
    end_cypher = f":{_check_label(end_label)}" if end_label is not None else ""
    rel_cypher = f":{_check_rel(rel_type)}" if rel_type is not None else ""
    depth = _check_depth(max_depth)
    labels_differ = (
        start_label is not None and end_label is not None and start_label != end_label
    )
    if start_id == end_id and not labels_differ:
        return None  # one node would match both endpoints: same-node search
    statement = (
        f"MATCH (a{start_cypher} {{id: $start}}), (b{end_cypher} {{id: $end}}) "
        f"MATCH p = shortestPath((a)-[{rel_cypher}*1..{depth}]-(b)) "
        "RETURN [n IN nodes(p) | {id: n.id, labels: labels(n)}] AS nodes, "
        "[x IN relationships(p) | type(x)] AS relationships, length(p) AS length "
        "LIMIT 1"
    )
    rows = _dicts(
        run_cypher(
            statement,
            params={"start": start_id, "end": end_id},
            driver=driver,
            limit=1,
            timeout_ms=timeout_ms,
        )
    )
    return rows[0] if rows else None


def graph_stats(
    driver: Any = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, Any]:
    """Node and relationship counts per label/type: two single scans."""
    node_rows = _dicts(
        run_cypher(
            "MATCH (n) UNWIND labels(n) AS label "
            "RETURN label, count(*) AS total ORDER BY label",
            driver=driver,
            limit=MAX_ROWS,
            timeout_ms=timeout_ms,
        )
    )
    rel_rows = _dicts(
        run_cypher(
            "MATCH ()-[r]->() RETURN type(r) AS relationship, "
            "count(*) AS total ORDER BY relationship",
            driver=driver,
            limit=MAX_ROWS,
            timeout_ms=timeout_ms,
        )
    )
    return {
        "nodes": {row["label"]: row["total"] for row in node_rows},
        "relationships": {row["relationship"]: row["total"] for row in rel_rows},
    }


# ----------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    """CLI: ``uv run python -m nexus.graph query "<cypher>"``."""
    parser = argparse.ArgumentParser(
        prog="python -m nexus.graph query",
        description="Run one read-only Cypher statement against the NEXUS graph.",
    )
    parser.add_argument("cypher", help="a MATCH / OPTIONAL MATCH statement")
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"maximum rows (1..{MAX_ROWS}; default {DEFAULT_LIMIT})",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=DEFAULT_TIMEOUT_MS,
        help=f"statement timeout in ms (1..{MAX_TIMEOUT_MS}; default {DEFAULT_TIMEOUT_MS})",
    )
    args = parser.parse_args(argv)
    try:
        result = run_cypher(args.cypher, limit=args.limit, timeout_ms=args.timeout_ms)
    except GraphQueryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
