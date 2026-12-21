"""Guards for the static Text-to-SQL layer (Task 8.4, ADR-042).

Everything in this file is **pure** (no database): the guardrails must
reject mutating, locking, stalling or escaping statements *before any
connection is opened*, and must accept the legitimate shapes of a
generated analytics query — CTE, comments, trailing semicolons, string
literals that contain SQL words, and a bounded top-level LIMIT.

Live-database behaviour (catalog privileges, timeout, read-only
transaction, pool reset) is pinned in
``tests/integration/test_text_to_sql.py``.
"""

from __future__ import annotations

import json

import pytest

from nexus.ai.text_to_sql import (
    DANGEROUS_FUNCTIONS,
    DEFAULT_TIMEOUT_MS,
    FORBIDDEN_KEYWORDS,
    MAX_ROWS,
    MAX_TIMEOUT_MS,
    SqlExecutionError,
    SqlGuardError,
    SqlResult,
    SqlTimeoutError,
    TextToSQLError,
    begin_readonly,
    run_query,
    validate_sql,
)

# Shapes a legitimate generated query may take — every one must pass.
ACCEPTED = [
    "SELECT 1 LIMIT 1",
    "select count(*) from analytics.dim_date limit 10",
    "WITH x AS (SELECT 1) SELECT * FROM x LIMIT 5",
    "SELECT 1 LIMIT 5;",
    "SELECT 1 LIMIT 5; -- trailing comment",
    "SELECT 'DELETE FROM t' AS s LIMIT 1",
    "SELECT 1 -- DELETE\n LIMIT 1",
    "SELECT * FROM t LIMIT 5 OFFSET 3",
    "SELECT a, b FROM t ORDER BY a LIMIT 1000",
    "SELECT pg_sleep(1) LIMIT 1",  # bounded by statement_timeout, not denylisted
    "SELECT '{\"a\": 1}'::jsonb ->> 'a' AS v LIMIT 1",
    "SELECT '100%' AS pct LIMIT 1",
]

# (statement, expected message fragment) — each must raise SqlGuardError.
REJECTED = [
    ("", "empty"),
    ("   \n  ", "empty"),
    ("-- just a comment", "exactly one"),
    (";", "only SELECT"),
    ("SELECT 1; SELECT 2", "exactly one"),
    ("INSERT INTO t VALUES (1)", "only SELECT"),
    ("UPDATE t SET a = 1", "only SELECT"),
    ("DELETE FROM t", "only SELECT"),
    ("DROP TABLE t", "only SELECT"),
    ("CREATE TABLE t (a int)", "only SELECT"),
    ("EXPLAIN SELECT 1", "only SELECT"),
    ("SET statement_timeout = 0", "only SELECT"),
    ("BEGIN", "only SELECT"),
    ("WITH x AS (SELECT 1) INSERT INTO t SELECT * FROM x", "only SELECT"),
    ("SELECT 1 INTO new_table", "forbidden keyword"),
    ("SELECT * FROM t FOR UPDATE", "forbidden keyword"),
    ("SELECT * FROM t FOR SHARE", "row-lock"),
    ("SELECT pg_read_file('/etc/passwd') LIMIT 1", "forbidden function"),
    ("SELECT count(*) FROM big", "LIMIT"),
    ("SELECT * FROM (SELECT * FROM t LIMIT 3) s", "LIMIT"),
    ("SELECT 1 LIMIT 0", "between 1 and"),
    ("SELECT 1 LIMIT 1001", "between 1 and"),
    ("SELECT 1 LIMIT -1", "between 1 and"),
    ("SELECT 1 LIMIT ALL", "integer"),
    ("SELECT 1 LIMIT '5'", "integer"),
    ("SELECT 1 LIMIT $1", "integer"),
    ("SELECT 1 LIMIT 5, 10", "single row count"),
    ("SELECT 1 LIMIT", "positive integer"),
]


def test_accepted_shapes_validate_and_roundtrip() -> None:
    for sql in ACCEPTED:
        validated = validate_sql(sql)
        assert validated, sql
        assert validated.strip() == sql.strip(), sql


@pytest.mark.parametrize(("sql", "fragment"), REJECTED)
def test_rejected_statements_never_validate(sql: str, fragment: str) -> None:
    with pytest.raises(SqlGuardError, match=fragment):
        validate_sql(sql)


def test_every_dangerous_function_is_denied() -> None:
    """The whole denylist, not just the two named in the ADR."""
    for name in DANGEROUS_FUNCTIONS:
        with pytest.raises(SqlGuardError, match="forbidden function"):
            validate_sql(f"SELECT {name}('x') LIMIT 1")


def test_forbidden_keyword_surface_is_pinned() -> None:
    # 37 statement-mutating/transaction keywords (accidental growth or
    # shrink would silently change the guardrail surface).
    assert len(FORBIDDEN_KEYWORDS) == 37
    assert {"INSERT", "UPDATE", "DELETE", "DROP", "INTO", "SET"} <= FORBIDDEN_KEYWORDS


def test_error_hierarchy_is_stable() -> None:
    assert issubclass(SqlGuardError, TextToSQLError)
    assert issubclass(SqlExecutionError, TextToSQLError)
    assert issubclass(SqlTimeoutError, SqlExecutionError)
    assert issubclass(TextToSQLError, RuntimeError)


def test_limits_are_pinned() -> None:
    assert MAX_ROWS == 1000
    assert DEFAULT_TIMEOUT_MS == 5000
    assert MAX_TIMEOUT_MS == 30_000


def test_sql_result_as_dict_is_json_ready() -> None:
    result = SqlResult(sql="SELECT 1 LIMIT 1", columns=("a",), rows=((1,), (2,)))
    assert result.row_count == 2
    payload = result.as_dict()
    assert payload == {
        "sql": "SELECT 1 LIMIT 1",
        "columns": ["a"],
        "rows": [[1], [2]],
        "row_count": 2,
    }
    json.dumps(payload)


class _RecordingConnection:
    """Duck-typed Connection that records the statements it is asked to run."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    def execute(self, statement):  # noqa: ANN001 - duck-typed like SQLAlchemy
        self.statements.append(str(statement))
        return None


def test_begin_readonly_sets_transaction_then_timeout_in_order() -> None:
    conn = _RecordingConnection()
    begin_readonly(conn)
    assert conn.statements == [
        "SET TRANSACTION READ ONLY",
        f"SET LOCAL statement_timeout = {DEFAULT_TIMEOUT_MS}",
    ]


def test_begin_readonly_rejects_bad_timeouts_before_touching_the_connection() -> None:
    for bad in (0, -1, MAX_TIMEOUT_MS + 1):
        conn = _RecordingConnection()
        with pytest.raises(SqlGuardError, match="timeout_ms"):
            begin_readonly(conn, timeout_ms=bad)
        assert conn.statements == [], bad
    boundary = _RecordingConnection()
    begin_readonly(boundary, timeout_ms=MAX_TIMEOUT_MS)
    assert len(boundary.statements) == 2


def test_run_query_validates_before_opening_a_connection() -> None:
    """Guard order: no engine is even constructed for a rejected query."""
    with pytest.raises(SqlGuardError, match="only SELECT"):
        run_query("DELETE FROM analytics.dim_date")
    with pytest.raises(SqlGuardError, match="exactly one"):
        run_query("SELECT 1 LIMIT 1; DELETE FROM analytics.dim_date")
    with pytest.raises(SqlGuardError, match="timeout_ms"):
        run_query("SELECT 1 LIMIT 1", timeout_ms=0)
    with pytest.raises(SqlGuardError, match="timeout_ms"):
        run_query("SELECT 1 LIMIT 1", timeout_ms=MAX_TIMEOUT_MS + 1)
