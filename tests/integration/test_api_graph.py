"""Integration guards for Task 9.5 — the Phase-9 graph endpoints (ADR-049).

Skips cleanly when Neo4j is unreachable or the graph has not been built
(``uv run python -m nexus.graph``); warehouse cross-checks skip when
PostgreSQL is down. Every expected value comes from the warehouse or an
independent query in this session — never from a hard-coded previous
run.

Pinned here: stats == graph == warehouse, label browsing, node lookup
(including the percent-encoded ``#`` composite ids), adjacency == the
INNER JOIN, the bounded customer→product path, honest 404s, the real
guard → 400, bounds → 422, Zip integer-id round-trip, and viewer+ RBAC.
"""

from __future__ import annotations

from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus import graph
from nexus.api import create_app
from nexus.api.core.auth import JWT_SECRET_ENV_VAR, create_access_token
from nexus.api.core.security import TOKEN_ENV_VAR
from nexus.api.schemas_graph import (
    GraphNode,
    GraphStatsResponse,
    NeighbourResponse,
    NodeListResponse,
    PathResponse,
)
from nexus.db.connection import get_readonly_engine
from nexus.graph.model import NODE_LABELS, REL_TYPES
from nexus.graph.queries import run_cypher

SECRET = "task-95-jwt-secret-" + "k" * 40  # >= 32 chars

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


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


def _pg_engine() -> Engine:
    """Read-only warehouse for cross-checks; skips when it is down."""
    engine = get_readonly_engine()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - skip on any connection failure
        pytest.skip(f"PostgreSQL not reachable ({type(exc).__name__})")
    return engine


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ------------------------------------------------------------------ stats


def test_stats_match_the_graph_and_the_warehouse(client):
    r = client.get("/api/v1/graph/stats")
    assert r.status_code == 200
    body = GraphStatsResponse.model_validate(r.json())  # extra="forbid" contract
    assert set(body.nodes) == set(NODE_LABELS)
    assert set(body.relationships) == set(REL_TYPES)

    node_total = run_cypher("MATCH (n) RETURN count(n) AS total", limit=1).rows[0][0]
    rel_total = run_cypher("MATCH ()-[r]->() RETURN count(r) AS total", limit=1).rows[0][0]
    assert sum(body.nodes.values()) == node_total
    assert sum(body.relationships.values()) == rel_total

    engine = _pg_engine()
    with engine.connect() as conn:
        customers = conn.execute(text("SELECT count(*) FROM staging.customers")).scalar()
        orders = conn.execute(text("SELECT count(*) FROM staging.orders")).scalar()
        items = conn.execute(text("SELECT count(*) FROM staging.order_items")).scalar()
    assert body.nodes["Customer"] == customers
    assert body.nodes["Order"] == orders
    assert body.relationships["CONTAINS"] == items


# ---------------------------------------------------------------- browse


def test_browse_returns_label_nodes_ordered_by_id(client):
    engine = _pg_engine()
    with engine.connect() as conn:
        all_ids = [
            cid
            for (cid,) in conn.execute(
                text("SELECT product_category_name FROM staging.category_translation")
            )
        ]
    r = client.get("/api/v1/graph/nodes", params={"label": "Category", "limit": 5})
    assert r.status_code == 200
    body = NodeListResponse.model_validate(r.json())
    assert body.row_count == 5
    ids = [node.id for node in body.nodes]
    assert ids == sorted(ids)  # ORDER BY n.id
    assert set(ids) <= set(all_ids)  # every page row exists in the warehouse

    r2 = client.get("/api/v1/graph/nodes", params={"label": "Category", "limit": 2})
    assert NodeListResponse.model_validate(r2.json()).row_count == 2


# ------------------------------------------------------------ node lookup


def test_node_lookup_matches_the_warehouse_row(client):
    engine = _pg_engine()
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT customer_id, customer_city, customer_state "
                "FROM staging.customers ORDER BY customer_id LIMIT 1"
            )
        ).mappings().one()
    r = client.get(
        f"/api/v1/graph/nodes/{row['customer_id']}", params={"label": "Customer"}
    )
    assert r.status_code == 200
    body = GraphNode.model_validate(r.json())
    assert body.id == row["customer_id"]
    assert body.labels == ["Customer"]
    assert body.properties["city"] == row["customer_city"]
    assert body.properties["state"] == row["customer_state"]


def test_composite_ids_survive_percent_encoding(client):
    """`#` lives in Item/Payment ids: `%23` in the path, `#` in the body."""
    engine = _pg_engine()
    with engine.connect() as conn:
        item_id = conn.execute(
            text(
                "SELECT order_id || '#' || order_item_id FROM staging.order_items "
                "ORDER BY order_id, order_item_id LIMIT 1"
            )
        ).scalar()
    r = client.get(f"/api/v1/graph/nodes/{quote(item_id, safe='')}")
    assert r.status_code == 200
    body = GraphNode.model_validate(r.json())
    assert body.id == item_id and "#" in body.id
    assert body.labels == ["Item"]


def test_unknown_node_is_404_not_an_empty_body(client):
    r = client.get("/api/v1/graph/nodes/no_such_id_ever", params={"label": "Customer"})
    assert r.status_code == 404
    assert "no_such_id_ever" in r.json()["detail"]


def test_zip_ids_round_trip_as_integers(client):
    r = client.get("/api/v1/graph/nodes", params={"label": "Zip", "limit": 3})
    body = NodeListResponse.model_validate(r.json())
    assert body.row_count == 3
    assert all(isinstance(node.id, int) for node in body.nodes)  # zip_code_prefix
    first = body.nodes[0].id
    r2 = client.get(f"/api/v1/graph/nodes/{first}", params={"label": "Zip"})
    assert r2.status_code == 200
    assert GraphNode.model_validate(r2.json()).id == first  # string HTTP id → int


# ------------------------------------------------------------- neighbours


def test_neighbours_match_the_warehouse_join(client):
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
    r = client.get(
        f"/api/v1/graph/nodes/{order['order_id']}/neighbours",
        params={"label": "Order", "rel_type": "CONTAINS", "direction": "out"},
    )
    assert r.status_code == 200
    body = NeighbourResponse.model_validate(r.json())
    assert body.node.id == order["order_id"]  # centre travels with the adjacency
    assert body.row_count == order["n"]
    assert {row.id for row in body.neighbours} == expected
    assert all(row.relationship == "CONTAINS" for row in body.neighbours)
    assert all(row.labels == ["Item"] for row in body.neighbours)


def test_neighbours_of_an_unknown_centre_is_404(client):
    r = client.get("/api/v1/graph/nodes/nope/neighbours", params={"label": "Order"})
    assert r.status_code == 404
    assert "nope" in r.json()["detail"]


# ------------------------------------------------------------------ path


def test_path_connects_a_customer_to_a_product(client):
    engine = _pg_engine()
    with engine.connect() as conn:
        pair = conn.execute(
            text(
                "SELECT o.customer_id, i.product_id FROM staging.orders o "
                "JOIN staging.order_items i ON i.order_id = o.order_id "
                "ORDER BY o.customer_id, i.product_id LIMIT 1"
            )
        ).mappings().one()
    r = client.get(
        "/api/v1/graph/path",
        params={
            "start": pair["customer_id"],
            "end": pair["product_id"],
            "start_label": "Customer",
            "end_label": "Product",
        },
    )
    assert r.status_code == 200
    body = PathResponse.model_validate(r.json())
    assert body.length == 3  # Customer -PLACED-> Order -CONTAINS-> Item -FOR_PRODUCT-> Product
    assert body.relationships == ["PLACED", "CONTAINS", "FOR_PRODUCT"]
    assert [node.labels[0] for node in body.nodes] == [
        "Customer",
        "Order",
        "Item",
        "Product",
    ]
    assert body.nodes[0].id == pair["customer_id"]
    assert body.nodes[-1].id == pair["product_id"]


def test_absent_or_self_paths_are_404(client):
    r = client.get("/api/v1/graph/path", params={"start": "a", "end": "b"})
    assert r.status_code == 404
    assert "no path" in r.json()["detail"]

    r2 = client.get("/api/v1/graph/path", params={"start": "same", "end": "same"})
    assert r2.status_code == 404  # same node short-circuit (ADR-048)


# ------------------------------------------------------- guards and bounds


def test_unknown_label_and_relationship_type_are_400(client):
    r = client.get("/api/v1/graph/nodes", params={"label": "Evil"})
    assert r.status_code == 400
    assert "unknown node label 'Evil'" in r.json()["detail"]
    assert "Customer" in r.json()["detail"]

    # the real path guard fires before any driver round-trip
    r2 = client.get(
        "/api/v1/graph/path", params={"start": "a", "end": "b", "rel_type": "OWNS"}
    )
    assert r2.status_code == 400
    assert "unknown relationship type 'OWNS'" in r2.json()["detail"]


def test_out_of_range_bounds_are_422(client):
    assert (
        client.get("/api/v1/graph/nodes", params={"label": "Customer", "limit": 1001})
        .status_code
        == 422
    )
    assert (
        client.get(
            "/api/v1/graph/path",
            params={"start": "a", "end": "b", "max_depth": 7},
        ).status_code
        == 422
    )


# ------------------------------------------------------------------ RBAC


def test_graph_reads_are_viewer_plus_and_fail_closed(client, monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, SECRET)
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)

    assert client.get("/api/v1/graph/stats").status_code == 401  # fail-closed

    for role in ("viewer", "analyst", "admin"):
        token = create_access_token(f"t95_{role}", role)
        r = client.get("/api/v1/graph/stats", headers=_bearer(token))
        assert r.status_code == 200, role  # reads are viewer+ — never 403
        assert GraphStatsResponse.model_validate(r.json()).nodes
