"""Phase-9 query-layer guards (Task 9.4, ADR-048): read-only, bounded, JSON-safe.

Unit layer only — no daemon: every test drives the layer through a fake
driver that records session config, transaction timeout, statements and
parameters. The live checks (warehouse cross-checks, real paths,
server-side read access) live in ``tests/integration/test_graph_queries.py``.
"""

from __future__ import annotations

import importlib
import json
from datetime import datetime
from decimal import Decimal
from typing import Any

import pytest
from neo4j import READ_ACCESS
from neo4j.graph import Graph, Node, Path, Relationship

import nexus.graph
from nexus.graph import queries
from nexus.graph.queries import (
    DEFAULT_LIMIT,
    DEFAULT_TIMEOUT_MS,
    FORBIDDEN_CYPHER_KEYWORDS,
    MAX_DEPTH,
    MAX_ROWS,
    MAX_TIMEOUT_MS,
    GraphExecutionError,
    GraphGuardError,
    GraphQueryError,
    GraphResult,
    _jsonable,
    get_node,
    graph_stats,
    neighbours,
    run_cypher,
    shortest_path,
    validate_cypher,
)

# --------------------------------------------------------------------- fakes


class _FakeResult:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = records
        self.consumed = False

    def __iter__(self) -> Any:
        return iter(self._records)

    def consume(self) -> None:
        self.consumed = True


class _FakeTx:
    """Mirrors the driver: commits on a clean ``with`` exit, never on error."""

    def __init__(self, record_sets: list[list[dict[str, Any]]] | None = None,
                 run_error: Exception | None = None) -> None:
        self.record_sets = list(record_sets or [])
        self.run_error = run_error
        self.queries: list[str] = []
        self.params: list[dict[str, Any]] = []
        self.results: list[_FakeResult] = []

    def __enter__(self) -> _FakeTx:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def run(self, query: str, parameters: dict[str, Any] | None = None) -> _FakeResult:
        if self.run_error is not None:
            raise self.run_error
        self.queries.append(query)
        self.params.append(parameters or {})
        records = self.record_sets.pop(0) if self.record_sets else []
        result = _FakeResult(records)
        self.results.append(result)
        return result


class _FakeSession:
    def __init__(self, tx: _FakeTx) -> None:
        self.tx = tx
        self.timeout: float | None = None

    def __enter__(self) -> _FakeSession:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def begin_transaction(self, metadata: Any = None, timeout: float | None = None) -> _FakeTx:
        self.timeout = timeout
        return self.tx


class _FakeDriver:
    def __init__(
        self,
        record_sets: list[list[dict[str, Any]]] | None = None,
        run_error: Exception | None = None,
    ) -> None:
        self.tx = _FakeTx(record_sets, run_error)
        self.session_obj = _FakeSession(self.tx)
        self.session_config: dict[str, Any] | None = None

    def session(self, **config: Any) -> _FakeSession:
        self.session_config = config
        return self.session_obj


def _single(record: dict[str, Any]) -> _FakeDriver:
    return _FakeDriver([[record]])


# --------------------------------------------------------------------- guard


@pytest.mark.parametrize(
    "statement",
    [
        "MATCH (n:Customer) RETURN n",
        "  OPTIONAL MATCH (n) WHERE n.id = $id RETURN n  ",
        "MATCH (n) WHERE n.note = 'SET x' RETURN n",  # literal, not a token
        "MATCH (n) RETURN n // CREATE (m:X)",  # comment, not a token
        "MATCH (`Set`) RETURN n",  # backtick identifier, not a token
        "match (n) return n",  # case-insensitive head
    ],
)
def test_validate_accepts_read_only_shapes(statement: str) -> None:
    assert validate_cypher(statement) == statement.strip()


@pytest.mark.parametrize(
    "statement",
    [
        "",
        "   ",
        "// just a comment",
        "CREATE (n:Evil)",
        "MERGE (n:Evil {id: 1})",
        "MATCH (n) SET n.x = 1",
        "MATCH (n) DELETE n",
        "MATCH (n) DETACH DELETE n",
        "MATCH (n) REMOVE n.x",
        "MATCH (n) RETURN n; MATCH (m) RETURN m",
        "WITH n MATCH (m) RETURN m",
        "UNWIND [1] AS x RETURN x",
        "CALL dbms.components()",
        "EXPLAIN MATCH (n) RETURN n",
        "MATCH (n) RETURN n\nLOAD CSV FROM 'file' AS row",
        "MATCH (n) FOREACH (x IN [1] | SET n.k = x)",
        "MATCH (n) RETURN n\nSHOW INDEXES",
    ],
)
def test_validate_rejects_non_read_shapes(statement: str) -> None:
    with pytest.raises(GraphGuardError):
        validate_cypher(statement)


def test_validate_fails_closed_on_ambiguous_input() -> None:
    """An unclosed literal still exposes its words to the deny-list scan."""
    with pytest.raises(GraphGuardError, match="forbidden keyword"):
        validate_cypher("MATCH (n) WHERE n.x = 'CREATE")


def test_error_hierarchy_is_stable() -> None:
    assert issubclass(GraphGuardError, GraphQueryError)
    assert issubclass(GraphExecutionError, GraphQueryError)
    assert issubclass(GraphQueryError, RuntimeError)


def test_guard_constants_are_pinned() -> None:
    assert MAX_ROWS == 1000
    assert DEFAULT_LIMIT == 100
    assert DEFAULT_TIMEOUT_MS == 5_000
    assert MAX_TIMEOUT_MS == 30_000
    assert MAX_DEPTH == 6
    assert FORBIDDEN_CYPHER_KEYWORDS == {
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


def test_schema_filters_are_validated_against_the_pinned_tuples() -> None:
    with pytest.raises(GraphGuardError, match="Customer"):  # canonical list quoted
        get_node("x", label="customer", driver=_FakeDriver())
    with pytest.raises(GraphGuardError, match="Nope"):
        get_node("x", label="Nope", driver=_FakeDriver())
    with pytest.raises(GraphGuardError, match="PLACED"):  # allowed rels quoted
        neighbours("x", rel_type="OWNS", driver=_FakeDriver())
    with pytest.raises(GraphGuardError, match="direction"):
        neighbours("x", direction="sideways", driver=_FakeDriver())


@pytest.mark.parametrize("depth", [0, MAX_DEPTH + 1, "3", True, None])
def test_path_depth_is_validated_before_any_connection(depth: Any) -> None:
    driver = _FakeDriver()
    with pytest.raises(GraphGuardError, match="max_depth"):
        shortest_path("a", "b", max_depth=depth, driver=driver)
    assert driver.session_config is None  # never reached the server


@pytest.mark.parametrize(
    ("key", "value"),
    [("limit", 0), ("limit", MAX_ROWS + 1), ("limit", True), ("limit", "5"),
     ("timeout_ms", 0), ("timeout_ms", MAX_TIMEOUT_MS + 1), ("timeout_ms", None)],
)
def test_bounds_are_validated_before_any_connection(key: str, value: Any) -> None:
    driver = _FakeDriver()
    kwargs = {key: value}
    with pytest.raises(GraphGuardError):
        run_cypher("MATCH (n) RETURN n", driver=driver, **kwargs)
    assert driver.session_config is None


def test_params_must_be_a_dict() -> None:
    driver = _FakeDriver()
    with pytest.raises(GraphGuardError, match="params"):
        run_cypher("MATCH (n) RETURN n", params=["not", "a", "dict"], driver=driver)
    assert driver.session_config is None


# ------------------------------------------------------------------ execution


def test_run_cypher_opens_a_read_access_session_with_a_timeout() -> None:
    driver = _single({"id": "c1", "labels": ["Customer"], "properties": {}})
    result = run_cypher(
        "MATCH (n:Customer {id: $id}) RETURN n LIMIT 1",
        params={"id": "c1"},
        driver=driver,
    )
    assert driver.session_config == {"database": "neo4j", "default_access_mode": READ_ACCESS}
    assert driver.session_obj.timeout == DEFAULT_TIMEOUT_MS / 1000
    assert driver.tx.params == [{"id": "c1"}]
    assert result.cypher.startswith("MATCH")


def test_run_cypher_caps_rows_and_consumes_the_remainder() -> None:
    driver = _FakeDriver([[{"id": f"i{k}"} for k in range(5)]])
    result = run_cypher("MATCH (n:Item) RETURN n.id AS id", driver=driver, limit=2)
    assert result.row_count == 2
    assert result.columns == ("id",)
    assert driver.tx.results[0].consumed is True  # the rest discarded, not fetched


def test_run_cypher_translates_driver_errors() -> None:
    boom = RuntimeError("server said no")
    driver = _FakeDriver(run_error=boom)
    with pytest.raises(GraphExecutionError) as excinfo:
        run_cypher("MATCH (n) RETURN n", driver=driver)
    assert "RuntimeError" in str(excinfo.value)  # class only, no query echo
    assert excinfo.value.__cause__ is boom


def test_jsonable_converts_graph_objects_and_warehouse_values() -> None:
    graph = Graph()
    customer = Node(graph, "e1", 1, ["Order", "Customer"], {"id": "c1"})
    converted = _jsonable(customer)
    assert converted["id"] == "c1"
    assert converted["labels"] == ["Customer", "Order"]  # sorted, deterministic
    assert converted["properties"] == {"id": "c1"}

    order = Node(graph, "e2", 2, ["Order"], {"id": "o1"})
    rel_cls = type("PLACED", (Relationship,), {})  # how the driver hydrates types
    rel = rel_cls(graph, "e3", 3, {"weight": 1.5})
    rel._start_node = customer  # test-only wiring: Path checks connectivity
    rel._end_node = order
    converted_rel = _jsonable(rel)
    assert converted_rel == {
        "type": "PLACED",
        "start_id": "c1",
        "end_id": "o1",
        "properties": {"weight": 1.5},
    }
    unwired = _jsonable(Relationship(graph, "e4", 4, {}))
    assert unwired["start_id"] is None and unwired["end_id"] is None

    path = _jsonable(Path(customer, rel))
    assert path["length"] == 1
    assert [node["id"] for node in path["nodes"]] == ["c1", "o1"]
    assert path["relationships"][0]["type"] == "PLACED"

    assert _jsonable(Decimal("10.99")) == 10.99
    assert _jsonable(datetime(2026, 12, 21, 8, 30)) == "2026-12-21T08:30:00"
    assert _jsonable([Decimal("2.5"), None, 3]) == [2.5, None, 3]
    assert _jsonable({"a": {"b": Decimal("1.5")}}) == {"a": {"b": 1.5}}
    assert _jsonable("plain") == "plain"


# ------------------------------------------------------------ domain helpers


def test_get_node_statement_and_result() -> None:
    driver = _single({"id": "c1", "labels": ["Customer"], "properties": {"city": "x"}})
    node = get_node("c1", label="Customer", driver=driver)
    assert node == {"id": "c1", "labels": ["Customer"], "properties": {"city": "x"}}
    assert driver.tx.queries == [
        "MATCH (n:Customer {id: $id}) RETURN n.id AS id, labels(n) AS labels, "
        "properties(n) AS properties LIMIT 1"
    ]
    assert driver.tx.params == [{"id": "c1"}]

    unlabelled = _FakeDriver()
    assert get_node("zip-1", driver=unlabelled) is None  # empty result
    assert unlabelled.tx.queries[0].startswith("MATCH (n {id: $id})")


@pytest.mark.parametrize(
    ("direction", "rel_type", "fragment"),
    [
        ("both", None, "MATCH (a {id: $id})-[r]-(b)"),
        ("out", "CONTAINS", "MATCH (a:Order {id: $id})-[r:CONTAINS]->(b)"),
        ("in", None, "MATCH (a {id: $id})<-[r]-(b)"),
    ],
)
def test_neighbours_statements_cover_direction_and_rel_filter(
    direction: str, rel_type: str | None, fragment: str
) -> None:
    driver = _single({"relationship": "PLACED", "id": "o1", "labels": ["Order"], "properties": {}})
    rows = neighbours(
        "c1", label="Order" if ":Order" in fragment else None,
        rel_type=rel_type, direction=direction, limit=7, driver=driver,
    )
    statement = driver.tx.queries[0]
    assert statement.startswith(fragment)
    assert statement.endswith("ORDER BY relationship, id LIMIT $limit")
    assert driver.tx.params == [{"id": "c1", "limit": 7}]
    assert rows == [{"relationship": "PLACED", "id": "o1", "labels": ["Order"], "properties": {}}]


def test_shortest_path_statement_is_bounded_and_typed() -> None:
    driver = _single({"nodes": [], "relationships": [], "length": 0})
    result = shortest_path(
        "c1", "p1", start_label="Customer", end_label="Product",
        rel_type="PLACED", max_depth=4, driver=driver,
    )
    assert driver.tx.queries == [
        "MATCH (a:Customer {id: $start}), (b:Product {id: $end}) "
        "MATCH p = shortestPath((a)-[:PLACED*1..4]-(b)) "
        "RETURN [n IN nodes(p) | {id: n.id, labels: labels(n)}] AS nodes, "
        "[x IN relationships(p) | type(x)] AS relationships, length(p) AS length "
        "LIMIT 1"
    ]
    assert driver.tx.params == [{"start": "c1", "end": "p1"}]
    assert result == {"nodes": [], "relationships": [], "length": 0}

    no_path = _FakeDriver()
    assert shortest_path("a", "b", driver=no_path) is None
    assert "[*1..6]" in no_path.tx.queries[0]  # untyped, default depth cap


def test_shortest_path_to_the_same_node_short_circuits() -> None:
    """The server rejects shortestPath over a common node — we never send it."""
    driver = _FakeDriver()
    assert shortest_path("c1", "c1", driver=driver) is None
    assert driver.session_config is None  # no query issued
    # differently-labelled endpoints resolve to different nodes: still queried
    labelled = _FakeDriver()  # no rows — the point is only that the query ran
    assert (
        shortest_path("c1", "c1", start_label="Customer", end_label="Order", driver=labelled)
        is None
    )
    assert labelled.session_config is not None


def test_graph_stats_returns_both_count_maps() -> None:
    driver = _FakeDriver(
        [
            [{"label": "Customer", "total": 99441}],
            [{"relationship": "PLACED", "total": 99441}],
        ]
    )
    stats = graph_stats(driver=driver)
    assert stats == {
        "nodes": {"Customer": 99441},
        "relationships": {"PLACED": 99441},
    }
    assert driver.tx.queries == [
        "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS total ORDER BY label",
        "MATCH ()-[r]->() RETURN type(r) AS relationship, count(*) AS total ORDER BY relationship",
    ]
    assert driver.session_obj.timeout == DEFAULT_TIMEOUT_MS / 1000


def test_helper_statements_pass_the_guard() -> None:
    """Defence in depth: our own statements must clear our own guard."""
    driver = _FakeDriver(
        [
            [{"id": "c1", "labels": ["Customer"], "properties": {}}],
            [{"relationship": "PLACED", "id": "o1", "labels": ["Order"], "properties": {}}],
            [{"nodes": [], "relationships": [], "length": 0}],
            [{"label": "Customer", "total": 1}],
            [{"relationship": "PLACED", "total": 1}],
        ]
    )
    get_node("c1", label="Customer", driver=driver)
    neighbours("c1", driver=driver)
    shortest_path("c1", "p1", driver=driver)
    graph_stats(driver=driver)
    assert len(driver.tx.queries) == 5
    for statement in driver.tx.queries:
        validate_cypher(statement)  # never raises


# ----------------------------------------------------------------------- CLI


def test_cli_prints_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    canned = GraphResult(cypher="MATCH (n) RETURN n", columns=("n",), rows=(("x",),))
    seen: dict[str, Any] = {}

    def fake_run(cypher: str, *, limit: int, timeout_ms: int) -> GraphResult:
        seen.update(cypher=cypher, limit=limit, timeout_ms=timeout_ms)
        return canned

    monkeypatch.setattr(queries, "run_cypher", fake_run)
    queries.main(["MATCH (n) RETURN n", "--limit", "7", "--timeout-ms", "9000"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["columns"] == ["n"]
    assert payload["rows"] == [["x"]]
    assert payload["row_count"] == 1
    assert seen == {"cypher": "MATCH (n) RETURN n", "limit": 7, "timeout_ms": 9000}


def test_cli_fails_loud_on_a_guard_error(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as excinfo:
        queries.main(["CREATE (n:Evil)"])  # rejected before any connection
    assert excinfo.value.code == 1
    assert "forbidden keyword" in capsys.readouterr().err


def test_package_entry_dispatches_build_and_query(monkeypatch: pytest.MonkeyPatch) -> None:
    entry = importlib.import_module("nexus.graph.__main__")
    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(entry, "build_main", lambda: calls.append(("build", None)))
    monkeypatch.setattr(entry, "query_main", lambda argv: calls.append(("query", argv)))
    entry.main([])  # no arguments = the Task-9.3 build (backward compatible)
    entry.main(["query", "MATCH (n) RETURN n", "--limit", "5"])
    assert calls == [("build", None), ("query", ["MATCH (n) RETURN n", "--limit", "5"])]
    with pytest.raises(SystemExit) as excinfo:
        entry.main(["bogus"])
    assert excinfo.value.code == 2


def test_facade_exports_the_query_surface() -> None:
    assert {
        "run_cypher",
        "get_node",
        "neighbours",
        "shortest_path",
        "graph_stats",
        "GraphResult",
        "GraphGuardError",
        "GraphExecutionError",
        "MAX_ROWS",
        "DEFAULT_LIMIT",
    } <= set(nexus.graph.__all__)
    doc = queries.__doc__ or ""
    assert "READ_ACCESS" in doc and "MATCH" in doc and "never rewritten" in doc
