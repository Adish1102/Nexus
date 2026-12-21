"""Live graph build (Task 9.3, ADR-047): staging → Neo4j, counts must match.

Skips cleanly when PostgreSQL or the Neo4j container is unreachable
(``docker compose up -d neo4j``), per the 9.1-confirmed test posture.
Every expected count is computed from the warehouse with a JOIN, so the
graph is compared against the same truth the rest of the platform uses —
never against its own build summary alone.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus import graph
from nexus.graph.build import NODE_SQL, REL_ENDS, REL_SQL, build_graph
from nexus.graph.model import NODE_LABELS, REL_TYPES

pytestmark = [pytest.mark.neo4j, pytest.mark.integration]

#: Label -> warehouse count (plain staging counts: node ids are the PKs).
NODE_COUNT_SQL = {
    "Customer": "SELECT count(*) FROM staging.customers",
    "Order": "SELECT count(*) FROM staging.orders",
    "Item": "SELECT count(*) FROM staging.order_items",
    "Payment": "SELECT count(*) FROM staging.order_payments",
    "Review": "SELECT count(*) FROM staging.order_reviews",
    "Product": "SELECT count(*) FROM staging.products",
    "Seller": "SELECT count(*) FROM staging.sellers",
    "Category": "SELECT count(*) FROM staging.category_translation",
    "Zip": "SELECT count(*) FROM staging.geolocation_zip",
}

#: Rel type -> warehouse count as an INNER JOIN (targets must exist there
#: too — exactly the condition the build's MATCH enforces).
REL_COUNT_SQL = {
    "PLACED": "SELECT count(*) FROM staging.orders o "
    "JOIN staging.customers c ON c.customer_id = o.customer_id",
    "CONTAINS": "SELECT count(*) FROM staging.order_items i "
    "JOIN staging.orders o ON o.order_id = i.order_id",
    "PAID": "SELECT count(*) FROM staging.order_payments p "
    "JOIN staging.orders o ON o.order_id = p.order_id",
    "REVIEWED": "SELECT count(*) FROM staging.order_reviews r "
    "JOIN staging.orders o ON o.order_id = r.order_id",
    "FOR_PRODUCT": "SELECT count(*) FROM staging.order_items i "
    "JOIN staging.products p ON p.product_id = i.product_id",
    "SOLD_BY": "SELECT count(*) FROM staging.order_items i "
    "JOIN staging.sellers s ON s.seller_id = i.seller_id",
    "IN_CATEGORY": "SELECT count(*) FROM staging.products p "
    "JOIN staging.category_translation t "
    "ON t.product_category_name = p.product_category_name",
    "LIVES_IN": "SELECT count(*) FROM staging.customers c "
    "JOIN staging.geolocation_zip g "
    "ON g.zip_code_prefix = c.customer_zip_code_prefix",
    "LOCATED_IN": "SELECT count(*) FROM staging.sellers s "
    "JOIN staging.geolocation_zip g "
    "ON g.zip_code_prefix = s.seller_zip_code_prefix",
}


def _pg_reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - skip on any connection failure
        return False


def test_build_graph_matches_the_warehouse() -> None:
    """Full build, then every node/relationship count == the warehouse's."""
    from nexus.db.connection import get_readonly_engine  # deferred: skip path first

    engine = get_readonly_engine()
    if not _pg_reachable(engine):
        pytest.skip("PostgreSQL not reachable")
    try:
        graph.ping()
    except graph.GraphConnectionError as exc:
        pytest.skip(f"Neo4j not reachable — `docker compose up -d neo4j` ({exc})")

    summary = build_graph(engine=engine)

    with engine.connect() as conn, graph.get_driver().session(database="neo4j") as session:
        for label in NODE_LABELS:
            expected = conn.execute(text(NODE_COUNT_SQL[label])).scalar()
            actual = session.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()["c"]
            assert actual == expected, f"{label}: graph {actual} != warehouse {expected}"
            assert summary["nodes"][label] == expected, f"{label} summary mismatch"
            assert NODE_SQL[label].lstrip().upper().startswith("SELECT")

        for rel in REL_TYPES:
            expected = conn.execute(text(REL_COUNT_SQL[rel])).scalar()
            actual = session.run(f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c").single()["c"]
            assert actual == expected, f"{rel}: graph {actual} != warehouse {expected}"
            assert summary["relationships"][rel] == expected, f"{rel} summary mismatch"

        # skips are real: LIVES_IN + skipped == every customer zip in staging
        customers_with_zip = conn.execute(
            text(
                "SELECT count(*) FROM staging.customers "
                "WHERE customer_zip_code_prefix IS NOT NULL"
            )
        ).scalar()
        assert (
            summary["relationships"]["LIVES_IN"] + summary["skipped"]["LIVES_IN"]
            == customers_with_zip
        )
        source, target = REL_ENDS["LIVES_IN"]
        assert source in NODE_LABELS and target in NODE_LABELS
        assert REL_SQL["LIVES_IN"].lstrip().upper().startswith("SELECT")
