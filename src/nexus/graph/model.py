"""Graph schema for the NEXUS knowledge graph (Task 9.3, ADR-047).

Nine node labels and nine relationship types projecting the warehouse's
``staging.*`` layer (approved scope 9.1 Q3: staging, full Olist domain —
``analytics.*`` has no reviews, ``raw.*`` bypasses Phase-2 cleaning).
Every id is the natural warehouse key — composite keys are joined with
``#`` — so rebuilding from an unchanged warehouse reproduces the same
structure; the build is wipe-and-rebuild, which is what makes it
idempotent.

No value from outside this module ever reaches a Cypher string: labels and
relationship types are pinned uppercase constants, rows travel only as
``$rows`` parameters (Rule 6 / secure coding).
"""

from __future__ import annotations

#: Node labels, one per staging source (tuple order = build order).
NODE_LABELS = (
    "Customer",
    "Order",
    "Item",
    "Payment",
    "Review",
    "Product",
    "Seller",
    "Category",
    "Zip",
)

#: Relationship types (tuple order = build order).
REL_TYPES = (
    "PLACED",
    "CONTAINS",
    "PAID",
    "REVIEWED",
    "FOR_PRODUCT",
    "SOLD_BY",
    "IN_CATEGORY",
    "LIVES_IN",
    "LOCATED_IN",
)

#: Write batch size (rows per ``UNWIND``) — also the read fetch size.
BATCH_SIZE = 2000

#: Delete batch: nodes removed per wipe transaction. A single giant
#: ``DETACH DELETE`` over the whole graph was observed to **OOM the 1G
#: container heap** (Task 9.3: `java.lang.OutOfMemoryError` in the Bolt
#: threads, then a defunct connection) — bounded batches keep every
#: transaction's deleted-record footprint small.
CLEAR_BATCH_SIZE = 50_000

#: Remove every node this module owns, in ``CLEAR_BATCH_SIZE`` batches.
#: Labels only: a node carrying any NEXUS label is ours; foreign data
#: (none today, but the rule stands) is never touched.
CLEAR_CYPHER = (
    "MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) "
    "WITH n LIMIT $limit DETACH DELETE n"
)


def index_statements() -> tuple[str, ...]:
    """One idempotent ``n.id`` index per label — ``MERGE``/``MATCH`` key on it."""
    return tuple(
        f"CREATE INDEX IF NOT EXISTS FOR (n:{label}) ON (n.id)" for label in NODE_LABELS
    )
