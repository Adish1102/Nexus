"""NEXUS graph layer (Phase 9): runtime, model, build, queries (ADR-046…048).

Task 9.2 contributed the runtime — settings and a connectivity-verified
driver; Task 9.3 the schema constants (``NODE_LABELS``/``REL_TYPES``) and
the wipe-and-rebuild builder ``build_graph`` over the warehouse's
``staging.*`` layer (ADR-047); Task 9.4 the read-only query layer —
``run_cypher`` plus the ``get_node``/``list_nodes``/``neighbours``/
``shortest_path``/``graph_stats`` helpers behind four guardrails
(ADR-048), consumed end-to-end by the API surface (Task 9.5, ADR-049).
"""

from nexus.graph.build import build_graph
from nexus.graph.config import Neo4jSettings, get_settings
from nexus.graph.connection import (
    CONNECT_TIMEOUT_SECONDS,
    GraphConnectionError,
    close_driver,
    get_driver,
    ping,
)
from nexus.graph.model import NODE_LABELS, REL_TYPES
from nexus.graph.queries import (
    DEFAULT_LIMIT,
    MAX_ROWS,
    GraphExecutionError,
    GraphGuardError,
    GraphQueryError,
    GraphResult,
    get_node,
    graph_stats,
    list_nodes,
    neighbours,
    run_cypher,
    shortest_path,
)

__all__ = [
    "CONNECT_TIMEOUT_SECONDS",
    "DEFAULT_LIMIT",
    "GraphConnectionError",
    "GraphExecutionError",
    "GraphGuardError",
    "GraphQueryError",
    "GraphResult",
    "MAX_ROWS",
    "NODE_LABELS",
    "Neo4jSettings",
    "REL_TYPES",
    "build_graph",
    "close_driver",
    "get_driver",
    "get_node",
    "get_settings",
    "graph_stats",
    "list_nodes",
    "neighbours",
    "ping",
    "run_cypher",
    "shortest_path",
]
