"""Phase-9 graph-build guards (Task 9.3, ADR-047): schema, batching, safety.

Unit layer only — the warehouse and the Neo4j container are never touched:
the builder runs against a fake engine (SELECTs only, canned rows) and a
fake driver (records every Cypher run). The live build and its count
comparison live in ``tests/integration/test_graph_build.py``.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

import nexus.graph
from nexus.graph import build as build_mod
from nexus.graph.build import (
    DIM_ID_SQL,
    DIM_TARGET_RELS,
    NODE_SQL,
    REL_ENDS,
    REL_SQL,
    _normalize,
    build_graph,
    node_cypher,
    rel_cypher,
)
from nexus.graph.model import (
    BATCH_SIZE,
    CLEAR_BATCH_SIZE,
    CLEAR_CYPHER,
    NODE_LABELS,
    REL_TYPES,
    index_statements,
)


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows
        self._pos = 0

    def mappings(self) -> _FakeResult:
        return self

    def fetchmany(self, n: int) -> list[dict[str, Any]]:
        chunk = self._rows[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk


class _FakeConn:
    def __init__(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self._data = data
        self.queries: list[str] = []

    def __enter__(self) -> _FakeConn:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def execution_options(self, **kwargs: Any) -> _FakeConn:
        return self

    def execute(self, stmt: Any) -> _FakeResult:
        sql = str(stmt)
        self.queries.append(sql)
        if sql not in self._data:
            raise AssertionError(f"unexpected query: {sql}")
        return _FakeResult(self._data[sql])


class _FakeEngine:
    def __init__(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self.conn = _FakeConn(data)

    def connect(self) -> _FakeConn:
        return self.conn


class _FakeCounters:
    def __init__(self, deleted: int) -> None:
        self.nodes_deleted = deleted


class _FakeSummary:
    def __init__(self, deleted: int) -> None:
        self.counters = _FakeCounters(deleted)


class _FakeRunResult:
    def __init__(self, deleted: int = 0) -> None:
        self.summary = _FakeSummary(deleted)

    def consume(self) -> _FakeSummary:
        return self.summary


class _FakeSession:
    def __init__(self, deletions: list[int] | None = None) -> None:
        self.runs: list[tuple[str, dict[str, Any]]] = []
        self._deletions = list(deletions or [])

    def __enter__(self) -> _FakeSession:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def run(self, query: str, **params: Any) -> _FakeRunResult:
        self.runs.append((query, params))
        if query == CLEAR_CYPHER:
            # canned per-batch delete counts; default 0 = graph already empty
            return _FakeRunResult(self._deletions.pop(0) if self._deletions else 0)
        return _FakeRunResult()


class _FakeDriver:
    def __init__(self, deletions: list[int] | None = None) -> None:
        self.session_obj = _FakeSession(deletions=deletions)

    def session(self, database: str | None = None) -> _FakeSession:
        return self.session_obj


def _data() -> dict[str, list[dict[str, Any]]]:
    """A tiny but complete warehouse: every SELECT the build issues has rows."""
    return {
        NODE_SQL["Customer"]: [
            {"id": "c1", "unique_id": "u1", "city": "x", "state": "SP", "zip": 1000},
            {"id": "c2", "unique_id": "u2", "city": "y", "state": "RJ", "zip": 99999},
        ],
        NODE_SQL["Order"]: [
            {"id": "o1", "status": "delivered", "is_delivered": True, "delivery_days": 5.0},
            {"id": "o2", "status": "canceled", "is_delivered": False, "delivery_days": None},
        ],
        NODE_SQL["Item"]: [
            {"id": "o1#1", "order_id": "o1", "product_id": "p1", "seller_id": "s1"},
            {"id": "o1#2", "order_id": "o1", "product_id": "p2", "seller_id": "s2"},
        ],
        NODE_SQL["Payment"]: [{"id": "o1#1", "type": "credit_card", "value": 10.5}],
        NODE_SQL["Review"]: [{"id": "o1", "score": 5, "title": "great"}],
        NODE_SQL["Product"]: [{"id": "p1", "category": "toys"}, {"id": "p2", "category": None}],
        NODE_SQL["Seller"]: [{"id": "s1", "city": "a", "state": "SP"}],
        NODE_SQL["Category"]: [{"id": "toys", "name_english": "toys"}],
        NODE_SQL["Zip"]: [{"id": 1000, "lat": -1.0, "lng": -2.0}],
        DIM_ID_SQL["Product"]: [{"id": "p1"}, {"id": "p2"}],
        DIM_ID_SQL["Seller"]: [{"id": "s1"}],
        DIM_ID_SQL["Category"]: [{"id": "toys"}],
        DIM_ID_SQL["Zip"]: [{"id": 1000}],
        REL_SQL["PLACED"]: [{"a": "c1", "b": "o1"}, {"a": "c2", "b": "o2"}],
        REL_SQL["CONTAINS"]: [{"a": "o1", "b": "o1#1"}, {"a": "o1", "b": "o1#2"}],
        REL_SQL["PAID"]: [{"a": "o1", "b": "o1#1"}],
        REL_SQL["REVIEWED"]: [{"a": "o1", "b": "o1"}],
        # c2's zip 99999 has no centroid -> must be skipped and counted
        REL_SQL["LIVES_IN"]: [{"a": "c1", "b": 1000}, {"a": "c2", "b": 99999}],
        REL_SQL["LOCATED_IN"]: [{"a": "s1", "b": 1000}],
        # item o1#2 targets product p2 (exists); seller s2 does NOT exist -> skipped
        REL_SQL["FOR_PRODUCT"]: [{"a": "o1#1", "b": "p1"}, {"a": "o1#2", "b": "p2"}],
        REL_SQL["SOLD_BY"]: [{"a": "o1#1", "b": "s1"}, {"a": "o1#2", "b": "s2"}],
        REL_SQL["IN_CATEGORY"]: [{"a": "p1", "b": "toys"}, {"a": "p2", "b": "missing_cat"}],
    }


def test_model_surface_is_the_approved_nine_by_nine() -> None:
    assert len(NODE_LABELS) == 9 and len(REL_TYPES) == 9
    assert all(label.isupper() or label.istitle() for label in NODE_LABELS)
    assert all(rel.isupper() for rel in REL_TYPES)
    assert set(REL_ENDS) == set(REL_TYPES)
    for source, target in REL_ENDS.values():
        assert source in NODE_LABELS and target in NODE_LABELS


def test_every_label_is_sourced_and_indexed() -> None:
    assert set(NODE_SQL) == set(NODE_LABELS)
    assert set(DIM_ID_SQL) <= set(NODE_LABELS)
    statements = index_statements()
    assert len(statements) == len(NODE_LABELS)
    for label, statement in zip(NODE_LABELS, statements, strict=True):
        assert f"(n:{label}) ON (n.id)" in statement
        assert statement.startswith("CREATE INDEX IF NOT EXISTS")


def test_cypher_is_parameterized_and_constant_only() -> None:
    """Rows travel only as $rows; labels/types come from the pinned tuples."""
    for label in NODE_LABELS:
        cypher = node_cypher(label)
        assert cypher.startswith("UNWIND $rows AS row MERGE")
        assert "{id: row.id}" in cypher
        assert "$rows" in cypher
    for rel in REL_TYPES:
        cypher = rel_cypher(rel)
        assert cypher.startswith("UNWIND $rows AS row MATCH")
        assert f"[:{rel}]" in cypher
        assert "$rows" in cypher
    # exact expected forms for two representatives (guards accidental rewording)
    assert node_cypher("Zip") == (
        "UNWIND $rows AS row MERGE (n:Zip {id: row.id}) SET n = row"
    )
    assert rel_cypher("PLACED") == (
        "UNWIND $rows AS row MATCH (a:Customer {id: row.a}) "
        "MATCH (b:Order {id: row.b}) MERGE (a)-[:PLACED]->(b)"
    )
    assert CLEAR_CYPHER.count("$labels") == 1


def test_normalize_converts_warehouse_types() -> None:
    row = {
        "id": "x",
        "price": Decimal("10.99"),
        "ts": datetime(2026, 12, 21, 8, 30, 0),
        "flag": True,
        "missing": None,
        "n": 3,
    }
    out = _normalize(row)
    assert out["price"] == 10.99 and isinstance(out["price"], float)
    assert out["ts"] == "2026-12-21T08:30:00"
    assert out["flag"] is True and out["missing"] is None and out["n"] == 3


def test_build_wipes_then_loads_nodes_before_relationships() -> None:
    driver = _FakeDriver()
    summary = build_graph(engine=_FakeEngine(_data()), driver=driver)
    runs = [query for query, _ in driver.session_obj.runs]

    # 1. indexes first, 2. the wipe, 3. node loads, 4. relationship loads
    assert all(q.startswith("CREATE INDEX IF NOT EXISTS") for q in runs[: len(NODE_LABELS)])
    assert runs[len(NODE_LABELS)] == CLEAR_CYPHER
    first_rel = min(
        i for i, q in enumerate(runs) if q.startswith("UNWIND $rows AS row MATCH")
    )
    last_node = max(
        i for i, q in enumerate(runs) if q.startswith("UNWIND $rows AS row MERGE")
    )
    assert last_node < first_rel
    # wipe carried labels + batch limit as parameters, not spliced into the string
    wipe_params = driver.session_obj.runs[len(NODE_LABELS)][1]
    assert set(wipe_params["labels"]) == set(NODE_LABELS)
    assert wipe_params["limit"] == CLEAR_BATCH_SIZE
    assert summary["cleared"] == 0  # fake graph starts empty: one wipe call, then stop

    assert summary["nodes"] == {
        "Customer": 2,
        "Order": 2,
        "Item": 2,
        "Payment": 1,
        "Review": 1,
        "Product": 2,
        "Seller": 1,
        "Category": 1,
        "Zip": 1,
    }
    assert summary["relationships"]["PLACED"] == 2
    assert summary["relationships"]["IN_CATEGORY"] == 1
    # missing targets are skipped AND counted, never invented
    assert summary["skipped"]["LIVES_IN"] == 1
    assert summary["skipped"]["SOLD_BY"] == 1
    assert summary["skipped"]["IN_CATEGORY"] == 1
    assert summary["skipped"]["PLACED"] == 0


def test_build_batches_rows_at_the_model_batch_size() -> None:
    rows = [{"id": f"z{i}", "city": None, "state": None} for i in range(BATCH_SIZE + 3)]
    data = _data()
    data[NODE_SQL["Zip"]] = rows
    driver = _FakeDriver()
    summary = build_graph(engine=_FakeEngine(data), driver=driver)
    zip_runs = [
        params["rows"]
        for query, params in driver.session_obj.runs
        if query == node_cypher("Zip")
    ]
    assert [len(batch) for batch in zip_runs] == [BATCH_SIZE, 3]
    assert summary["nodes"]["Zip"] == BATCH_SIZE + 3


def test_wipe_is_batched_until_the_graph_is_empty() -> None:
    """A single giant DETACH DELETE OOMed the container — batches must loop."""
    assert "LIMIT $limit" in CLEAR_CYPHER
    assert CLEAR_BATCH_SIZE == 50_000
    driver = _FakeDriver(deletions=[CLEAR_BATCH_SIZE, CLEAR_BATCH_SIZE, 7])
    summary = build_graph(engine=_FakeEngine(_data()), driver=driver)
    wipes = [
        params for query, params in driver.session_obj.runs if query == CLEAR_CYPHER
    ]
    assert len(wipes) == 4  # 50,000 + 50,000 + 7 + the final 0 that stops the loop
    assert all(params["limit"] == CLEAR_BATCH_SIZE for params in wipes)
    assert summary["cleared"] == 100_007


def test_build_reads_the_warehouse_select_only() -> None:
    """Rule: graph code never writes to PostgreSQL — SELECTs are all it may issue."""
    engine = _FakeEngine(_data())
    build_graph(engine=engine, driver=_FakeDriver())
    assert engine.conn.queries, "no warehouse queries issued"
    for sql in engine.conn.queries:
        assert sql.lstrip().upper().startswith("SELECT"), f"non-SELECT issued: {sql}"
    # every relationship SELECT is present and dimension ids were preloaded
    for rel in REL_TYPES:
        assert REL_SQL[rel] in engine.conn.queries
    for sql in DIM_ID_SQL.values():
        assert sql in engine.conn.queries


def test_relationship_targets_are_dimension_checked() -> None:
    assert DIM_TARGET_RELS == {
        "FOR_PRODUCT",
        "SOLD_BY",
        "IN_CATEGORY",
        "LIVES_IN",
        "LOCATED_IN",
    }
    for rel in DIM_TARGET_RELS:
        source, target = REL_ENDS[rel]
        assert target in DIM_ID_SQL, f"{rel} targets {target}, which has no id set"
        assert source in NODE_LABELS


def test_facade_exports_the_build_surface() -> None:
    assert {"build_graph", "NODE_LABELS", "REL_TYPES"} <= set(nexus.graph.__all__)
    assert nexus.graph.build_graph is build_graph
    doc = build_mod.__doc__ or ""
    assert "staging" in doc and "read-only" in doc
