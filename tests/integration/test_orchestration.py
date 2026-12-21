"""Integration tests: the ask graph against the live warehouse (Task 8.5).

Skipped automatically when PostgreSQL or the ``nexus_readonly`` role is
unreachable. These pin what cannot be tested offline:

* a SELECT-typed question executes through **all four** Task-8.4 guard
  layers and lands in the state as a JSON-ready result;
* a deliberate write statement is rejected by the guard (captured as
  ``error``, never as an ``answer``) — the ``sql`` parameter is the
  escape hatch that gives the guard the last word;
* the retrieval route serves the **committed** index (freshness is the
  doc-guard's job, this proves the graph reads the artefact);
* the offline provider identity travels with every answer, so nothing
  deterministic can be presented as a model answer (Rule 4).

The provider is forced offline here even when ``NEXUS_LLM_API_KEY`` is
set: integration tests must never make a network call.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.ai import orchestration
from nexus.ai.orchestration import REFUSAL, ask
from nexus.ai.providers import OFFLINE_NOTICE, OfflineLLMProvider
from nexus.db.connection import get_readonly_engine


def _reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - skip on any connection failure
        return False


@pytest.fixture(scope="module")
def warehouse() -> Engine:
    eng = get_readonly_engine()
    if not _reachable(eng):
        pytest.skip("readonly role not reachable — set NEXUS_DB_RO_* and apply sql/ddl.sql")
    return eng


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> OfflineLLMProvider:
    """Force the offline provider: no network, no key, ever."""
    provider = OfflineLLMProvider()
    monkeypatch.setattr(orchestration, "get_llm_provider", lambda: provider)
    return provider


# ------------------------------------------------------------- SQL route


def test_select_question_executes_on_the_readonly_warehouse(warehouse: Engine) -> None:
    final = ask("SELECT * FROM analytics.dim_date LIMIT 5")
    assert final["route"] == "sql"
    assert "error" not in final, final.get("error")
    assert final["result"]["row_count"] == 5
    assert final["result"]["columns"], "no columns returned"
    assert final["result"]["sql"] == "SELECT * FROM analytics.dim_date LIMIT 5"
    # synthesis ran on the offline provider with its identity attached
    assert final["answer"] == OFFLINE_NOTICE
    assert final["provider"] == "offline" and final["model"] == "none"


def test_cte_question_is_typed_select_and_executes(warehouse: Engine) -> None:
    final = ask("WITH d AS (SELECT 1 AS n) SELECT n FROM d LIMIT 1")
    assert final["route"] == "sql"
    assert final["result"]["rows"] == [[1]]


def test_write_statement_through_the_sql_parameter_is_rejected(
    warehouse: Engine,
) -> None:
    final = ask("please run this", sql="DELETE FROM analytics.dim_date")
    assert final["route"] == "sql"
    assert final["error"].startswith("sql failed:"), final.get("error")
    assert "answer" not in final and "result" not in final


# -------------------------------------------------------- retrieval route


def test_retrieval_route_serves_the_committed_index() -> None:
    final = ask("safety stock reorder point lead time")
    assert final["route"] == "retrieval"
    assert "error" not in final, final.get("error")
    assert final["hits"], "known corpus vocabulary returned nothing"
    assert all(hit["score"] > 0 for hit in final["hits"])
    assert all(hit["source"].startswith("docs/") for hit in final["hits"])
    assert final["answer"] == OFFLINE_NOTICE


def test_blank_question_refuses_without_a_provider_call(
    offline: OfflineLLMProvider,
) -> None:
    final = ask("")
    assert final["route"] == "refuse"
    assert final["answer"] == REFUSAL
    assert "provider" not in final
