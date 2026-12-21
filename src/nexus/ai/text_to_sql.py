"""Text-to-SQL execution with read-only guardrails (Task 8.4, ADR-042).

Four independent layers, each verified against the live warehouse:

1. **Static guardrails** (``validate_sql``) — exactly one ``SELECT``-typed
   statement (sqlparse: CTEs count as SELECT; ``EXPLAIN``/DML/DDL do not),
   no DML/DDL/transaction keywords outside strings and comments, no
   dangerous function calls, no row-locking clauses, and a **top-level
   integer ``LIMIT``** between 1 and ``MAX_ROWS``.
2. **Read-only transaction** — every run starts with
   ``SET TRANSACTION READ ONLY`` (observed: ``ReadOnlySqlTransaction``
   blocks a write even if layer 1 were bypassed).
3. **Statement timeout** — ``SET LOCAL statement_timeout`` (observed:
   ``QueryCanceled`` on both SQLAlchemy and driver-cursor statements;
   resets when the pooled connection rolls back, so nothing leaks to the
   next borrower of the connection).
4. **Least privilege** — everything runs on ``get_readonly_engine()``
   (``nexus_readonly``), whose grants the database itself enforces.

Arbitrary user SQL is executed on the **driver cursor with no parameter
tuple** (observed: psycopg3 then performs no ``%`` placeholder
processing, and SQLAlchemy's ``text()`` bind-parameter parsing never sees
the statement — ``SELECT '%s' / '100%' / ':name' / 1::int / $1`` all
round-trip verbatim), while the trusted ``SET`` statements above go
through SQLAlchemy ``text()``.

The schema catalog is **privilege-derived and oid-based**:
``has_table_privilege(current_user, c.oid, 'SELECT')`` returns ``False``
for relations the role cannot see, whereas the *name-based* form raises
``permission denied for schema reporting`` (observed — the six
``reporting.v_*`` views and ``auth.users`` are simply absent from the
catalog, and no name-based privilege call is ever made).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import sqlparse
import sqlparse.tokens as T
from sqlalchemy import Engine, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DBAPIError

from nexus.db.connection import get_readonly_engine

#: Hard ceiling enforced by ``validate_sql`` on any result set.
MAX_ROWS = 1000
#: Default per-statement timeout; every run sets one explicitly.
DEFAULT_TIMEOUT_MS = 5_000
#: Upper bound accepted for ``timeout_ms`` (defends against a runaway value).
MAX_TIMEOUT_MS = 30_000

#: Statement-mutating / transaction-control keywords that may never appear
#: as keyword tokens (string literals and comments are not scanned).
FORBIDDEN_KEYWORDS = frozenset(
    {
        "ALTER",
        "ANALYZE",
        "BEGIN",
        "CALL",
        "CLUSTER",
        "COMMENT",
        "COMMIT",
        "COPY",
        "CREATE",
        "DEALLOCATE",
        "DELETE",
        "DISCARD",
        "DO",
        "DROP",
        "EXECUTE",
        "EXPLAIN",
        "GRANT",
        "IMPORT",
        "INSERT",
        "INTO",
        "LISTEN",
        "LOCK",
        "MERGE",
        "NOTIFY",
        "PREPARE",
        "REINDEX",
        "RELEASE",
        "REPLACE",
        "RESET",
        "REVOKE",
        "ROLLBACK",
        "SAVEPOINT",
        "SET",
        "SHOW",
        "TRUNCATE",
        "UPDATE",
        "VACUUM",
    }
)

#: Function calls that could escape the sandbox even inside a SELECT
#: (file reads, backend termination, GUC changes such as ``set_config``
#: which could cancel our own ``statement_timeout``).
DANGEROUS_FUNCTIONS = (
    "dblink",
    "dblink_exec",
    "lo_creat",
    "lo_create",
    "lo_export",
    "lo_import",
    "lo_unlink",
    "pg_cancel_backend",
    "pg_read_binary_file",
    "pg_read_file",
    "pg_reload_conf",
    "pg_stat_file",
    "pg_terminate_backend",
    "pg_write_file",
    "set_config",
)

_ROW_LOCK_CLAUSE = re.compile(
    r"\bFOR\s+(?:(?:NO\s+KEY|KEY)\s+)?(?:UPDATE|SHARE)\b", re.IGNORECASE
)


class TextToSQLError(RuntimeError):
    """Base class for every Text-to-SQL failure (Task 8.4)."""


class SqlGuardError(TextToSQLError):
    """A statement was rejected by the static guardrails, pre-execution."""


class SqlExecutionError(TextToSQLError):
    """The database rejected an accepted statement (message quoted)."""


class SqlTimeoutError(SqlExecutionError):
    """The statement exceeded ``statement_timeout``."""


# --------------------------------------------------------------------- guard


def _has_code(statement: str) -> bool:
    """True when *statement* contains anything besides whitespace/comments."""
    parsed = sqlparse.parse(statement)
    if not parsed:
        return False
    return any(
        not (tok.ttype in T.Whitespace or tok.ttype in T.Comment)
        for tok in parsed[0].flatten()
    )


def _keyword_tokens(parsed: Any) -> list[Any]:
    """Keyword tokens (string literals and comments are single tokens of a
    different branch of the hierarchy, so they can never appear here)."""
    return [tok for tok in parsed.flatten() if tok.ttype in T.Keyword]


def _code_text(parsed: Any) -> str:
    """Statement text with comments and string literals removed.

    Whitespace is kept so ``pg_sleep (1)`` and word boundaries survive;
    strings/comments are dropped so ``SELECT 'DELETE ...'`` never trips a
    pattern check.
    """
    return "".join(
        tok.value
        for tok in parsed.flatten()
        if not (tok.ttype in T.Comment or tok.ttype in T.Literal.String)
    )


def _scan_tokens(parsed: Any) -> list[Any]:
    """Tokens for the LIMIT scan: whitespace/comments dropped, strings kept."""
    return [
        tok
        for tok in parsed.flatten()
        if not (tok.ttype in T.Whitespace or tok.ttype in T.Comment)
    ]


def _require_bounded_limit(parsed: Any) -> None:
    """Require a **top-level** ``LIMIT <int>`` with ``1 <= int <= MAX_ROWS``.

    Sub-query limits are deliberately invisible (depth tracking): the cap
    must bound what *this* statement returns.
    """
    depth = 0
    state = "scan"  # scan -> value -> after
    for tok in _scan_tokens(parsed):
        if state == "value":
            if tok.ttype in T.Literal.Number.Integer:
                rows = int(tok.value)
                if not 1 <= rows <= MAX_ROWS:
                    raise SqlGuardError(
                        f"LIMIT must be between 1 and {MAX_ROWS} rows (got {rows})"
                    )
                state = "after"
                continue
            raise SqlGuardError(
                f"LIMIT must be followed by an integer row count (got {tok.value!r})"
            )
        if state == "after":
            if tok.ttype in T.Punctuation and tok.value == ",":
                raise SqlGuardError("LIMIT must be a single row count (not 'LIMIT a, b')")
            break  # OFFSET / FETCH / FOR / end-of-statement are fine
        # state == "scan"
        if tok.ttype in T.Punctuation:
            if tok.value == "(":
                depth += 1
            elif tok.value == ")":
                depth -= 1
            continue
        if depth == 0 and tok.ttype in T.Keyword and tok.value.upper() == "LIMIT":
            state = "value"
    if state == "scan":
        raise SqlGuardError("statement requires a top-level LIMIT clause (e.g. LIMIT 100)")
    if state == "value":
        raise SqlGuardError("LIMIT must be followed by a positive integer row count")


def validate_sql(sql: str) -> str:
    """Return the single validated statement or raise :class:`SqlGuardError`.

    Pure (no database): every rejection happens before any connection is
    opened, so a rejected query can never reach the warehouse.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise SqlGuardError("empty SQL statement")
    statements = [s for s in sqlparse.split(sql) if _has_code(s)]
    if len(statements) != 1:
        raise SqlGuardError(f"expected exactly one SQL statement, got {len(statements)}")
    statement = statements[0].strip()
    parsed = sqlparse.parse(statement)[0]
    if parsed.get_type() != "SELECT":
        raise SqlGuardError(
            f"only SELECT statements are allowed (got {parsed.get_type()})"
        )
    for tok in _keyword_tokens(parsed):
        if tok.value.upper() in FORBIDDEN_KEYWORDS:
            raise SqlGuardError(f"forbidden keyword in statement: {tok.value.upper()}")
    code = _code_text(parsed)
    if _ROW_LOCK_CLAUSE.search(code):
        raise SqlGuardError("row-locking clause (FOR UPDATE / FOR SHARE) is not allowed")
    for name in DANGEROUS_FUNCTIONS:
        if re.search(rf"\b{re.escape(name)}\s*\(", code, flags=re.IGNORECASE):
            raise SqlGuardError(f"forbidden function call: {name}")
    _require_bounded_limit(parsed)
    return statement


# ---------------------------------------------------------------- execution


def begin_readonly(conn: Connection, *, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> None:
    """First statements of every run: read-only transaction + timeout.

    Must precede the user statement (``SET TRANSACTION`` is only valid
    before any query in the transaction). Both settings are transaction-
    scoped: SQLAlchemy's pool rolls the connection back on return, which
    restores ``transaction_read_only = off`` and ``statement_timeout = 0``
    for the next borrower (observed).
    """
    if not 0 < timeout_ms <= MAX_TIMEOUT_MS:
        raise SqlGuardError(
            f"timeout_ms must be between 1 and {MAX_TIMEOUT_MS} (got {timeout_ms})"
        )
    conn.execute(text("SET TRANSACTION READ ONLY"))
    conn.execute(text(f"SET LOCAL statement_timeout = {int(timeout_ms)}"))


def _translate_error(exc: Exception, timeout_ms: int) -> TextToSQLError:
    """Map a driver failure to the NEXUS error type, quoting only the message."""
    target = getattr(exc, "orig", None) or exc
    name = type(target).__name__
    message = " ".join(str(target).split())
    if name == "QueryCanceled" or "statement timeout" in message:
        return SqlTimeoutError(f"query exceeded the {timeout_ms} ms statement timeout")
    return SqlExecutionError(f"{name}: {message[:300]}")


@dataclass(frozen=True)
class SqlResult:
    """One guarded result set: columns + rows + the statement that ran."""

    sql: str
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly view (API layer, Task 8.6, consumes this shape)."""
        return {
            "sql": self.sql,
            "columns": list(self.columns),
            "rows": [list(row) for row in self.rows],
            "row_count": self.row_count,
        }


def run_query(
    sql: str,
    *,
    engine: Engine | None = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> SqlResult:
    """Validate *sql* and execute it under all four guardrail layers.

    ``engine`` exists for tests; production callers use the readonly
    engine implicitly. Never returns more than ``MAX_ROWS`` rows.
    """
    statement = validate_sql(sql)
    if not 0 < timeout_ms <= MAX_TIMEOUT_MS:
        raise SqlGuardError(
            f"timeout_ms must be between 1 and {MAX_TIMEOUT_MS} (got {timeout_ms})"
        )
    active_engine = engine if engine is not None else get_readonly_engine()
    with active_engine.connect() as conn:
        try:
            begin_readonly(conn, timeout_ms=timeout_ms)
        except DBAPIError as exc:
            raise _translate_error(exc, timeout_ms) from exc
        try:
            # Driver cursor, no parameter tuple: psycopg3 then performs no
            # "%"-placeholder processing and SQLAlchemy's text() bind
            # parsing never sees the statement (observed for '%s', '100%',
            # ':name', '1::int', '$1').
            cursor_owner = conn.connection.driver_connection
            with cursor_owner.cursor() as cursor:
                cursor.execute(statement)
                columns = tuple(col.name for col in cursor.description or ())
                rows = cursor.fetchall()
        except Exception as exc:  # noqa: BLE001 - translated, never swallowed
            raise _translate_error(exc, timeout_ms) from exc
    return SqlResult(
        sql=statement,
        columns=columns,
        rows=tuple(tuple(row) for row in rows[:MAX_ROWS]),
    )


# ------------------------------------------------------------------- catalog


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    type: str
    nullable: bool


@dataclass(frozen=True)
class ForeignKey:
    column: str
    ref_schema: str
    ref_table: str
    ref_column: str


@dataclass(frozen=True)
class TableInfo:
    schema: str
    name: str
    kind: str  # "table" | "view" | "materialized view"
    estimated_rows: int  # 0 = never ANALYZEd
    columns: tuple[ColumnInfo, ...]
    primary_key: tuple[str, ...]
    foreign_keys: tuple[ForeignKey, ...]

    @property
    def qualified_name(self) -> str:
        return f"{self.schema}.{self.name}"


@dataclass(frozen=True)
class SchemaCatalog:
    """Everything the readonly role can actually query, in stable order."""

    tables: tuple[TableInfo, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"tables": [asdict(table) for table in self.tables]}

    def render(self) -> str:
        """Compact prompt-ready description (Task 8.5 builds its prompt on this)."""
        lines: list[str] = []
        for table in self.tables:
            lines.append(f"{table.qualified_name} ({table.kind}, rows~{table.estimated_rows})")
            if table.primary_key:
                lines.append(f"  pk: {', '.join(table.primary_key)}")
            for fk in table.foreign_keys:
                lines.append(
                    f"  fk: {fk.column} -> {fk.ref_schema}.{fk.ref_table}.{fk.ref_column}"
                )
            columns = ", ".join(
                f"{col.name} {col.type}{'' if col.nullable else ' NOT NULL'}"
                for col in table.columns
            )
            lines.append(f"  columns: {columns}")
        return "\n".join(lines)


# oid-based privilege checks throughout: the name-based
# has_table_privilege(..., 'reporting.x', ...) *raises* "permission denied
# for schema reporting" for relations outside the role's schemas (observed),
# while the oid form simply returns False.
_RELATIONS_SQL = """
SELECT n.nspname, c.relname, c.relkind, GREATEST(c.reltuples::bigint, 0)
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE c.relkind IN ('r', 'v', 'm')
  AND n.nspname NOT IN ('pg_catalog', 'information_schema')
  AND n.nspname NOT LIKE 'pg\\_%'
  AND has_schema_privilege(current_user, n.oid, 'USAGE')
  AND has_table_privilege(current_user, c.oid, 'SELECT')
ORDER BY 1, 2
"""

_COLUMNS_SQL = """
SELECT table_schema, table_name, column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_schema IN ({placeholders})
ORDER BY table_schema, table_name, ordinal_position
"""

_PRIMARY_KEY_SQL = """
SELECT n.nspname, c.relname, a.attname
FROM pg_constraint con
JOIN pg_class c ON c.oid = con.conrelid
JOIN pg_namespace n ON n.oid = c.relnamespace
CROSS JOIN LATERAL unnest(con.conkey) WITH ORDINALITY AS k(attnum, ord)
JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.attnum
WHERE con.contype = 'p'
  AND has_schema_privilege(current_user, n.oid, 'USAGE')
  AND has_table_privilege(current_user, c.oid, 'SELECT')
ORDER BY 1, 2, k.ord
"""

_FOREIGN_KEY_SQL = """
SELECT n.nspname, rel.relname, a.attname,
       fn.nspname, frel.relname, fa.attname
FROM pg_constraint con
JOIN pg_class rel ON rel.oid = con.conrelid
JOIN pg_namespace n ON n.oid = rel.relnamespace
JOIN pg_class frel ON frel.oid = con.confrelid
JOIN pg_namespace fn ON fn.oid = frel.relnamespace
CROSS JOIN LATERAL unnest(con.conkey, con.confkey)
  WITH ORDINALITY AS k(k_attnum, f_attnum, ord)
JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.k_attnum
JOIN pg_attribute fa ON fa.attrelid = con.confrelid AND fa.attnum = k.f_attnum
WHERE con.contype = 'f'
  AND has_schema_privilege(current_user, n.oid, 'USAGE')
  AND has_table_privilege(current_user, rel.oid, 'SELECT')
ORDER BY 1, 2, k.ord
"""

_RELKIND_NAMES = {"r": "table", "v": "view", "m": "materialized view"}


@lru_cache(maxsize=1)
def _build_catalog() -> SchemaCatalog:
    """Query the warehouse for relations the readonly role can SELECT."""
    with get_readonly_engine().connect() as conn:
        relations = conn.execute(text(_RELATIONS_SQL)).fetchall()

        columns_by_table: dict[tuple[str, str], list[ColumnInfo]] = {}
        schemas = sorted({row[0] for row in relations})
        if schemas:
            placeholders = ", ".join(f":s{i}" for i in range(len(schemas)))
            params = {f"s{i}": name for i, name in enumerate(schemas)}
            for schema, table, name, dtype, nullable in conn.execute(
                text(_COLUMNS_SQL.format(placeholders=placeholders)), params
            ).fetchall():
                columns_by_table.setdefault((schema, table), []).append(
                    ColumnInfo(name=name, type=dtype, nullable=nullable == "YES")
                )

        primary_keys: dict[tuple[str, str], list[str]] = {}
        for schema, table, column in conn.execute(text(_PRIMARY_KEY_SQL)).fetchall():
            primary_keys.setdefault((schema, table), []).append(column)

        foreign_keys: dict[tuple[str, str], list[ForeignKey]] = {}
        for schema, table, column, ref_schema, ref_table, ref_column in conn.execute(
            text(_FOREIGN_KEY_SQL)
        ).fetchall():
            foreign_keys.setdefault((schema, table), []).append(
                ForeignKey(
                    column=column,
                    ref_schema=ref_schema,
                    ref_table=ref_table,
                    ref_column=ref_column,
                )
            )

    tables = tuple(
        TableInfo(
            schema=schema,
            name=name,
            kind=_RELKIND_NAMES.get(relkind, relkind),
            estimated_rows=int(estimated),
            columns=tuple(columns_by_table.get((schema, name), ())),
            primary_key=tuple(primary_keys.get((schema, name), ())),
            foreign_keys=tuple(foreign_keys.get((schema, name), ())),
        )
        for schema, name, relkind, estimated in relations
    )
    return SchemaCatalog(tables=tables)


def schema_catalog(*, refresh: bool = False) -> SchemaCatalog:
    """Cached catalog of every relation ``nexus_readonly`` can query.

    ``refresh=True`` drops the cache (the ETL can recreate tables between
    calls in long-running processes).
    """
    if refresh:
        _build_catalog.cache_clear()
    return _build_catalog()
