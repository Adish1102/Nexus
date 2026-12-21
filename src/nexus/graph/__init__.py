"""NEXUS graph layer (Phase 9): Neo4j runtime, model, queries (ADR-046).

Task 9.2 contributed the runtime — settings and a connectivity-verified
driver; Task 9.3 added the schema constants (``NODE_LABELS``/``REL_TYPES``)
and the wipe-and-rebuild builder ``build_graph`` over the warehouse's
``staging.*`` layer (ADR-047). The query layer (9.4) and API surface (9.5)
join this facade as they land.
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

__all__ = [
    "CONNECT_TIMEOUT_SECONDS",
    "GraphConnectionError",
    "NODE_LABELS",
    "Neo4jSettings",
    "REL_TYPES",
    "build_graph",
    "close_driver",
    "get_driver",
    "get_settings",
    "ping",
]
