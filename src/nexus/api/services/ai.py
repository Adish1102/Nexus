"""Service layer for the Phase-8 AI endpoints (Task 8.6, ADR-044).

`run_ask` executes the orchestration graph and maps its *captured* error
(ADR-043: failures live in state, never as an answer) onto an HTTP
status, keeping the whole state as the body so the caller always sees
`route`, the evidence and the `error` together:

- 200 — clean run: an answer, or the deterministic refusal;
- 400 — `sql failed:` — the guardrails or the database rejected the
  caller's statement (client-fixable);
- 503 — `retrieval failed:` / `synthesis failed:` — knowledge base or
  provider unavailable (operator-fixable, e.g. rebuild the index).

`schema_info` serves the oid-derived catalog from Task 8.4; any database
failure becomes `AiUnavailable` → HTTP 503 with a generic body (the
analytics-service pattern), never a leaked connection detail.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from nexus.ai import orchestration
from nexus.ai.text_to_sql import schema_catalog

logger = logging.getLogger(__name__)


class AiUnavailable(RuntimeError):
    """Warehouse schema unavailable — routes map this to HTTP 503."""


def run_ask(question: str, sql: str | None = None) -> tuple[int, dict[str, Any]]:
    """Run the ask graph; return ``(status_code, ask_state)``.

    Unexpected exceptions are deliberately NOT caught: a bug must fail
    loud as 500 (generic body), not be dressed up as a domain error.
    """
    state = orchestration.ask(question, sql=sql)
    error = state.get("error")
    if not error:
        return 200, state
    if error.startswith("sql failed:"):
        return 400, state
    return 503, state


def schema_info() -> dict[str, Any]:
    """Readable warehouse schema: rendered catalog + counts.

    The catalog is privilege-derived (oid-based, Task 8.4): ``auth`` and
    ``reporting`` never appear because ``nexus_readonly`` cannot read
    them — the response's ``schemas`` list makes that visible.
    """
    try:
        catalog = schema_catalog()
    except SQLAlchemyError as exc:
        logger.error("schema catalog query failed: %s", exc)
        raise AiUnavailable("warehouse schema unavailable") from exc
    return {
        "rendered": catalog.render(),
        "tables": len(catalog.tables),
        "schemas": sorted({table.schema for table in catalog.tables}),
    }
