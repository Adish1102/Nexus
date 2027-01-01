"""Live query layer (Task 9.4, ADR-048): guarded reads against the built graph.

Skips cleanly when Neo4j is unreachable or the graph has not been built
(``uv run python -m nexus.graph``), per the 9.1-confirmed test posture;
warehouse cross-checks skip when PostgreSQL is down. Every expected value
comes from the warehouse or an independent query in this session — never
from a hard-coded previous run.
"""

from __future__ import annotations

import json

import pytest
from neo4j import READ_ACCESS
from neo4j.exceptions import ClientError
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus import graph
from nexus.graph.model import NODE_LABELS, REL_TYPES
from nexus.graph.queries import (
    MAX_ROWS,
    GraphGuardError,
    get_node,
    graph_stats,
    neighbours,
    run_cypher,
    shortest_path,
)

pytestmark = [pytest.mark.neo4j, pytest.mark.integration]


def _skip_reason() -> str | None:
    try:
        graph.ping()
    except graph.GraphConnectionError as exc:
        return f"Neo4j not reachable — `docker compose up -d neo4j` ({exc})"
    if run_cypher("MATCH (n) RETURN count(n) AS total", limit=1).rows[0][0] == 0:
        return "graph is empty — run `uv run python -m nexus.graph`"
    return None


@pytest.fixture(autouse=True)
def _requires_graph() -> None:
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)


def _pg_engine() -> Engine:
    """Read-only warehouse for cross-checks; skips when it is down."""
    from nexus.db.connection import get_readonly_engine  # deferred: skip path first

    engine = get_readonly_engine()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - skip on any connection failure
        pytest.skip(f"PostgreSQL not reachable ({type(exc).__name__})")
    return engine


def test_stats_match_the_graph_and_the_warehouse() -> None:
    stats = graph_stats()
    assert set(stats["nodes"]) == set(NODE_LABELS)
    assert set(stats["relationships"]) == set(REL_TYPES)

    node_total = run_cypher("MATCH (n) RETURN count(n) AS total", limit=1).rows[0][0]
    rel_total = run_cypher("MATCH ()-[r]->() RETURN count(r) AS total", limit=1).rows[0][0]
    assert sum(stats["nodes"].values()) == node_total
    assert sum(stats["relationships"].values()) == rel_total

    engine = _pg_engine()
    with engine.connect() as conn:
        customers = conn.execute(text("SELECT count(*) FROM staging.customers")).scalar()
        orders = conn.execute(text("SELECT count(*) FROM staging.orders")).scalar()
        items = conn.execute(text("SELECT count(*) FROM staging.order_items")).scalar()
    assert stats["nodes"]["Customer"] == customers
    assert stats["nodes"]["Order"] == orders
    assert stats["relationships"]["CONTAINS"] == items


def test_get_node_matches_the_warehouse_row() -> None:
    engine = _pg_engine()
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT customer_id, customer_city, customer_state "
                "FROM staging.customers ORDER BY customer_id LIMIT 1"
            )
        ).mappings().one()
    node = get_node(row["customer_id"], label="Customer")
    assert node is not None
    assert node["id"] == row["customer_id"]
    assert node["labels"] == ["Customer"]
    assert node["properties"]["city"] == row["customer_city"]
    assert node["properties"]["state"] == row["customer_state"]


def test_neighbours_match_the_warehouse_join() -> None:
    engine = _pg_engine()
    with engine.connect() as conn:
        order = conn.execute(
            text(
                "SELECT order_id, count(*) AS n FROM staging.order_items "
                "GROUP BY order_id HAVING count(*) >= 2 ORDER BY order_id LIMIT 1"
            )
        ).mappings().one()
        expected = {
            item_id
            for (item_id,) in conn.execute(
                text(
                    "SELECT order_id || '#' || order_item_id FROM staging.order_items "
                    "WHERE order_id = :oid"
                ),
                {"oid": order["order_id"]},
            )
        }
    rows = neighbours(
        order["order_id"], label="Order", rel_type="CONTAINS", direction="out", limit=MAX_ROWS
    )
    assert len(rows) == order["n"]
    assert {row["id"] for row in rows} == expected
    assert all(row["relationship"] == "CONTAINS" for row in rows)
    assert all(row["labels"] == ["Item"] for row in rows)


def test_shortest_path_customer_to_product_is_the_domain_chain() -> None:
    engine = _pg_engine()
    with engine.connect() as conn:
        pair = conn.execute(
            text(
                "SELECT o.customer_id, i.product_id FROM staging.orders o "
                "JOIN staging.order_items i ON i.order_id = o.order_id "
                "ORDER BY o.customer_id, i.product_id LIMIT 1"
            )
        ).mappings().one()
    path = shortest_path(
        pair["customer_id"], pair["product_id"], start_label="Customer", end_label="Product"
    )
    assert path is not None
    assert path["length"] == 3  # Customer -PLACED-> Order -CONTAINS-> Item -FOR_PRODUCT-> Product
    assert path["relationships"] == ["PLACED", "CONTAINS", "FOR_PRODUCT"]
    assert [node["labels"][0] for node in path["nodes"]] == ["Customer", "Order", "Item", "Product"]
    assert path["nodes"][0]["id"] == pair["customer_id"]
    assert path["nodes"][-1]["id"] == pair["product_id"]

    assert shortest_path("no_such_id", "also_missing") is None
    assert shortest_path(pair["customer_id"], pair["customer_id"]) is None  # needs >= 1 hop


def test_guard_rejects_writes_before_touching_the_server() -> None:
    with pytest.raises(GraphGuardError):
        run_cypher("CREATE (n:Evil)")
    assert run_cypher("MATCH (n:Evil) RETURN count(n) AS total", limit=1).rows[0][0] == 0


def test_server_side_read_access_blocks_writes_independently() -> None:
    """The session mode rejects a write even if the static guard were bypassed."""
    with graph.get_driver().session(database="neo4j", default_access_mode=READ_ACCESS) as session:
        with pytest.raises(ClientError):
            session.run("CREATE (n:EvilProbe)")
    assert run_cypher("MATCH (n:EvilProbe) RETURN count(n) AS total", limit=1).rows[0][0] == 0


def test_results_are_bounded_and_json_safe() -> None:
    # no LIMIT in the statement: the client-side row cap does the bounding
    capped = run_cypher("MATCH (n:Item) RETURN n.id AS id", limit=5)
    assert capped.row_count == 5
    json.dumps(capped.as_dict())  # the API contract: serialisable as-is

    node = run_cypher("MATCH (n:Customer) RETURN n LIMIT 1").rows[0][0]
    assert node["labels"] == ["Customer"] and node["id"]
    assert isinstance(node["properties"], dict)

    rel_row = run_cypher("MATCH ()-[r:PLACED]->() RETURN r LIMIT 1").rows[0][0]
    assert set(rel_row) == {"type", "start_id", "end_id", "properties"}
    assert rel_row["type"] == "PLACED" and isinstance(rel_row["properties"], dict)


def test_helper_limit_bounds_the_adjacency_list() -> None:
    engine = _pg_engine()
    with engine.connect() as conn:
        order = conn.execute(
            text(
                "SELECT order_id, count(*) AS n FROM staging.order_items "
                "GROUP BY order_id HAVING count(*) >= 3 ORDER BY order_id LIMIT 1"
            )
        ).mappings().one()
    rows = neighbours(order["order_id"], label="Order", rel_type="CONTAINS", limit=2)
    assert len(rows) == 2
    assert order["n"] >= 3  # the warehouse row really was bigger than the cap
