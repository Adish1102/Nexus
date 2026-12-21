"""Build the NEXUS knowledge graph from ``staging.*`` (Task 9.3, ADR-047).

Reads the warehouse through the **read-only** engine (the Phase-8
least-privilege discipline: graph code never writes to PostgreSQL) and
writes to Neo4j through the Task-9.2 driver. The build is
**wipe-and-rebuild**: clear every NEXUS label, then load nodes label by
label and relationships type by type in ``UNWIND`` batches — same
warehouse in, same graph out (idempotent by construction).

Relationships whose target node does not exist in the warehouse (a
customer zip with no centroid, a product category absent from the
translation table) are **skipped and counted**, never invented — the
summary reports them so a reader knows exactly what the graph does and
does not contain.

CLI: ``uv run python -m nexus.graph.build``
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Mapping
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.graph.connection import get_driver
from nexus.graph.model import (
    BATCH_SIZE,
    CLEAR_BATCH_SIZE,
    CLEAR_CYPHER,
    NODE_LABELS,
    REL_TYPES,
    index_statements,
)

logger = logging.getLogger(__name__)

#: Label -> read-only SELECT producing one row of node properties per
#: staging row. Column aliases are the final property names; composite
#: ids are built in SQL from the warehouse's own key columns.
NODE_SQL: dict[str, str] = {
    "Customer": (
        "SELECT customer_id AS id, customer_unique_id AS unique_id, "
        "customer_city AS city, customer_state AS state, "
        "customer_zip_code_prefix AS zip FROM staging.customers"
    ),
    "Order": (
        "SELECT order_id AS id, order_status AS status, "
        "order_purchase_timestamp AS purchase_ts, is_delivered, delivery_days, "
        "late_flag, dq_missing_approval, dq_missing_delivery_date "
        "FROM staging.orders"
    ),
    "Item": (
        "SELECT order_id || '#' || order_item_id AS id, order_id, product_id, "
        "seller_id, price, freight_value FROM staging.order_items"
    ),
    "Payment": (
        "SELECT order_id || '#' || payment_sequential AS id, payment_type AS type, "
        "payment_installments AS installments, payment_value AS value "
        "FROM staging.order_payments"
    ),
    "Review": (
        "SELECT order_id AS id, review_score AS score, review_comment_title AS title, "
        "review_creation_date AS creation_date FROM staging.order_reviews"
    ),
    "Product": (
        "SELECT product_id AS id, product_category_name AS category, "
        "product_weight_g AS weight_g, product_photos_qty AS photos_qty "
        "FROM staging.products"
    ),
    "Seller": (
        "SELECT seller_id AS id, seller_city AS city, seller_state AS state "
        "FROM staging.sellers"
    ),
    "Category": (
        "SELECT product_category_name AS id, product_category_name_english AS name_english "
        "FROM staging.category_translation"
    ),
    "Zip": (
        "SELECT zip_code_prefix AS id, centroid_lat AS lat, centroid_lng AS lng, "
        "city, state FROM staging.geolocation_zip"
    ),
}

#: Relationship type -> (source label, target label).
REL_ENDS: dict[str, tuple[str, str]] = {
    "PLACED": ("Customer", "Order"),
    "CONTAINS": ("Order", "Item"),
    "PAID": ("Order", "Payment"),
    "REVIEWED": ("Order", "Review"),
    "FOR_PRODUCT": ("Item", "Product"),
    "SOLD_BY": ("Item", "Seller"),
    "IN_CATEGORY": ("Product", "Category"),
    "LIVES_IN": ("Customer", "Zip"),
    "LOCATED_IN": ("Seller", "Zip"),
}

#: Relationship type -> SELECT producing ``a`` (source id) and ``b``
#: (target id) pairs from staging.
REL_SQL: dict[str, str] = {
    "PLACED": "SELECT customer_id AS a, order_id AS b FROM staging.orders",
    "CONTAINS": (
        "SELECT order_id AS a, order_id || '#' || order_item_id AS b "
        "FROM staging.order_items"
    ),
    "PAID": (
        "SELECT order_id AS a, order_id || '#' || payment_sequential AS b "
        "FROM staging.order_payments"
    ),
    "REVIEWED": "SELECT order_id AS a, order_id AS b FROM staging.order_reviews",
    "FOR_PRODUCT": (
        "SELECT order_id || '#' || order_item_id AS a, product_id AS b "
        "FROM staging.order_items"
    ),
    "SOLD_BY": (
        "SELECT order_id || '#' || order_item_id AS a, seller_id AS b "
        "FROM staging.order_items"
    ),
    "IN_CATEGORY": (
        "SELECT product_id AS a, product_category_name AS b FROM staging.products "
        "WHERE product_category_name IS NOT NULL"
    ),
    "LIVES_IN": (
        "SELECT customer_id AS a, customer_zip_code_prefix AS b "
        "FROM staging.customers WHERE customer_zip_code_prefix IS NOT NULL"
    ),
    "LOCATED_IN": (
        "SELECT seller_id AS a, seller_zip_code_prefix AS b "
        "FROM staging.sellers WHERE seller_zip_code_prefix IS NOT NULL"
    ),
}

#: Relationships whose target is a small dimension: the target id set is
#: loaded into memory first so missing targets are skipped *and counted*
#: instead of silently no-op'd by ``MATCH``.
DIM_TARGET_RELS = frozenset({"FOR_PRODUCT", "SOLD_BY", "IN_CATEGORY", "LIVES_IN", "LOCATED_IN"})

#: Dimension label -> SELECT of every existing target id (all small:
#: products 32,951 · sellers 3,095 · categories 71 · zips 19,015).
DIM_ID_SQL: dict[str, str] = {
    "Product": "SELECT product_id AS id FROM staging.products",
    "Seller": "SELECT seller_id AS id FROM staging.sellers",
    "Category": "SELECT product_category_name AS id FROM staging.category_translation",
    "Zip": "SELECT zip_code_prefix AS id FROM staging.geolocation_zip",
}


def node_cypher(label: str) -> str:
    """``UNWIND`` batch insert keyed on the natural id (label = pinned constant)."""
    return f"UNWIND $rows AS row MERGE (n:{label} {{id: row.id}}) SET n = row"


def rel_cypher(rel: str) -> str:
    """``UNWIND`` batch relationship; both ends matched on their labelled id."""
    source, target = REL_ENDS[rel]
    return (
        f"UNWIND $rows AS row MATCH (a:{source} {{id: row.a}}) "
        f"MATCH (b:{target} {{id: row.b}}) MERGE (a)-[:{rel}]->(b)"
    )


def _normalize(row: Mapping[str, Any]) -> dict[str, Any]:
    """Make a warehouse row driver-safe: Decimal -> float, datetimes -> ISO strings.

    The Neo4j driver rejects ``Decimal`` outright, and ISO strings keep
    every later layer (query API, frontend) on one deterministic format.
    """
    props: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, Decimal):
            props[key] = float(value)
        elif isinstance(value, (datetime, date)):
            props[key] = value.isoformat()
        else:
            props[key] = value
    return props


def _stream(engine: Engine, sql: str) -> Iterator[dict[str, Any]]:
    """Stream one SELECT as dicts (server-side cursor, bounded memory)."""
    with engine.connect() as conn:
        result = conn.execution_options(stream_results=True).execute(text(sql))
        while True:
            rows = result.mappings().fetchmany(BATCH_SIZE)
            if not rows:
                break
            yield from rows


def clear_graph(session: Any) -> int:
    """Delete NEXUS-owned nodes in bounded batches; return the count removed.

    Batched because one transaction over the whole graph was observed to
    OOM the container heap (see ``CLEAR_BATCH_SIZE``). The loop ends on the
    first batch that deletes nothing, so an empty graph costs one call.
    """
    total = 0
    while True:
        result = session.run(CLEAR_CYPHER, labels=list(NODE_LABELS), limit=CLEAR_BATCH_SIZE)
        # the driver's Result is lazy: consume() forces the round-trip and
        # returns the summary carrying the delete counters
        deleted = int(result.consume().counters.nodes_deleted)
        total += deleted
        if deleted == 0:
            return total
        logger.info("cleared %s nodes (running total %s)", deleted, total)


def build_graph(engine: Engine | None = None, driver: Any = None) -> dict[str, Any]:
    """Rebuild the graph from ``staging.*``; return the observed summary.

    ``engine``/``driver`` default to the read-only warehouse engine and the
    cached Neo4j driver (deferred imports so unit tests need neither).
    """
    if engine is None:
        from nexus.db.connection import get_readonly_engine  # deferred: unit tests

        engine = get_readonly_engine()
    if driver is None:
        driver = get_driver()

    summary: dict[str, Any] = {
        "nodes": dict.fromkeys(NODE_LABELS, 0),
        "relationships": dict.fromkeys(REL_TYPES, 0),
        "skipped": dict.fromkeys(REL_TYPES, 0),
        "cleared": 0,
    }

    with driver.session(database="neo4j") as session:
        for statement in index_statements():
            session.run(statement)
        summary["cleared"] = clear_graph(session)

        for label in NODE_LABELS:
            batch: list[dict[str, Any]] = []
            for row in _stream(engine, NODE_SQL[label]):
                batch.append(_normalize(row))
                if len(batch) >= BATCH_SIZE:
                    session.run(node_cypher(label), rows=batch)
                    summary["nodes"][label] += len(batch)
                    batch = []
            if batch:
                session.run(node_cypher(label), rows=batch)
                summary["nodes"][label] += len(batch)
            logger.info("nodes: %s = %s", label, summary["nodes"][label])

        dim_ids = {
            label: {row["id"] for row in _stream(engine, sql)}
            for label, sql in DIM_ID_SQL.items()
        }

        for rel in REL_TYPES:
            target_ids = dim_ids.get(REL_ENDS[rel][1]) if rel in DIM_TARGET_RELS else None
            batch = []
            for row in _stream(engine, REL_SQL[rel]):
                if target_ids is not None and row["b"] not in target_ids:
                    summary["skipped"][rel] += 1
                    continue
                batch.append({"a": row["a"], "b": row["b"]})
                if len(batch) >= BATCH_SIZE:
                    session.run(rel_cypher(rel), rows=batch)
                    summary["relationships"][rel] += len(batch)
                    batch = []
            if batch:
                session.run(rel_cypher(rel), rows=batch)
                summary["relationships"][rel] += len(batch)
            logger.info(
                "relationships: %s = %s (skipped %s)",
                rel,
                summary["relationships"][rel],
                summary["skipped"][rel],
            )

    return summary


def main() -> None:
    """CLI entry point: ``uv run python -m nexus.graph.build``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    started = time.perf_counter()
    summary = build_graph()
    elapsed = time.perf_counter() - started
    print()
    print("nodes: " + " · ".join(f"{k} {v:,}" for k, v in summary["nodes"].items()))
    print(
        "relationships: "
        + " · ".join(f"{k} {v:,}" for k, v in summary["relationships"].items())
    )
    skipped = {k: v for k, v in summary["skipped"].items() if v}
    if skipped:
        print(f"skipped (target missing in warehouse): {skipped}")
    print(
        f"cleared {summary['cleared']:,} existing nodes · "
        f"total nodes {sum(summary['nodes'].values()):,} · "
        f"total relationships {sum(summary['relationships'].values()):,} · "
        f"{elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
