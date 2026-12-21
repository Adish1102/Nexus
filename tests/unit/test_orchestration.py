"""Unit tests: LangGraph orchestration (Task 8.5, ADR-043).

Everything here is hermetic — the three collaborators (retrieval index,
run_query, provider) are replaced with recording fakes, so routing,
error capture and prompt construction are pinned without a warehouse,
a network or an API key.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver

from nexus.ai import orchestration
from nexus.ai.orchestration import (
    GRAPH,
    PROMPT_MAX_ROWS,
    REFUSAL,
    SYSTEM_PROMPT,
    ask,
    build_graph,
)
from nexus.ai.providers import (
    OFFLINE_NOTICE,
    LLMError,
    LLMResponse,
    OfflineLLMProvider,
)
from nexus.ai.retrieval import Hit, IndexStaleError, RetrievalError
from nexus.ai.text_to_sql import SqlGuardError, SqlResult

# ------------------------------------------------------------------ fakes


def _hit(chunk_id: int = 1) -> Hit:
    return Hit(
        chunk_id=chunk_id,
        source="docs/inventory.md",
        heading="Safety stock",
        text="Safety stock covers demand during lead time.",
        score=0.42,
    )


class _FakeIndex:
    """Stands in for ``RetrievalIndex``; records every query."""

    def __init__(self, hits: list[Hit]) -> None:
        self._hits = hits
        self.queries: list[tuple[str, int]] = []

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        self.queries.append((query, k))
        return self._hits[:k]


class _SqlRecorder:
    """Stands in for ``run_query``; returns *result* or raises *error*."""

    def __init__(self, result: SqlResult | None = None, error: Exception | None = None):
        self._result = result
        self._error = error
        self.statements: list[str] = []

    def __call__(self, sql: str) -> SqlResult:
        self.statements.append(sql)
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


class _Provider:
    """Recording LLMProvider: captures prompts, optionally fails."""

    name = "fake"
    model = "fake-1"

    def __init__(self, *, text: str | None = None, error: Exception | None = None):
        self._text = text
        self._error = error
        self.calls: list[dict[str, str]] = []

    def complete(self, *, system: str, user: str) -> LLMResponse:
        self.calls.append({"system": system, "user": user})
        if self._error is not None:
            raise self._error
        return LLMResponse(
            text=self._text or "synthesized answer",
            provider=self.name,
            model=self.model,
        )


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> _Provider:
    fake = _Provider(text="synthesized answer")
    monkeypatch.setattr(orchestration, "get_llm_provider", lambda: fake)
    return fake


@pytest.fixture
def fake_index(monkeypatch: pytest.MonkeyPatch) -> _FakeIndex:
    index = _FakeIndex([_hit()])
    monkeypatch.setattr(orchestration, "load_index", lambda: index)
    return index


@pytest.fixture
def sql_ok(monkeypatch: pytest.MonkeyPatch) -> _SqlRecorder:
    recorder = _SqlRecorder(result=SqlResult(sql="SELECT 1", columns=("n",), rows=((1,),)))
    monkeypatch.setattr(orchestration, "run_query", recorder)
    return recorder


# ---------------------------------------------------------------- routing


def test_blank_question_refuses_without_touching_any_collaborator(
    provider: _Provider,
) -> None:
    final = ask("   \n\t ")
    assert final == {"question": "   \n\t ", "route": "refuse", "answer": REFUSAL}
    # a refusal is code, not a model answer: no identity, no evidence
    assert provider.calls == []
    assert "provider" not in final and "model" not in final
    assert "hits" not in final and "result" not in final and "error" not in final


@pytest.mark.parametrize(
    ("question", "sql", "expected"),
    [
        # SELECT-typed input goes to the SQL path…
        ("SELECT * FROM t LIMIT 5", None, "sql"),
        ("-- pasted\nSELECT 1", None, "sql"),  # leading comment is skipped
        ("with x as (select 1) select * from x", None, "sql"),  # CTE, lowercase
        ("\n\n   SELECT 1", None, "sql"),  # leading whitespace
        ("SELECT 1; SELECT 2", None, "sql"),  # guard reports "one statement"
        ("SELECT 1; DELETE FROM t", None, "sql"),  # …and the guard gets the last word
        # everything else is prose -> retrieval (the `sql` parameter is the
        # deliberate escape hatch for non-SELECT statements)
        ("What is safety stock?", None, "retrieval"),
        ("Delete the old files", None, "retrieval"),  # typed DELETE by sqlparse
        ("Create a plan for retention", None, "retrieval"),  # typed CREATE
        ("(SELECT 1)", None, "retrieval"),  # parenthesised: typed UNKNOWN
        ("anything at all", "SELECT 1", "sql"),  # explicit sql wins
        ("", None, "refuse"),
        ("   ", None, "refuse"),
    ],
)
def test_route_matrix(question: str, sql: str | None, expected: str) -> None:
    state: dict[str, Any] = {"question": question}
    if sql is not None:
        state["sql"] = sql
    assert orchestration._route(state) == {"route": expected}


def test_select_question_routes_to_sql_and_runs_the_question_itself(
    provider: _Provider,
    sql_ok: _SqlRecorder,
) -> None:
    final = ask("SELECT * FROM t LIMIT 5")
    assert final["route"] == "sql"
    assert sql_ok.statements == ["SELECT * FROM t LIMIT 5"]
    assert final["result"] == {"sql": "SELECT 1", "columns": ["n"], "rows": [[1]], "row_count": 1}
    assert final["answer"] == "synthesized answer"
    assert final["provider"] == "fake"


def test_sql_parameter_wins_over_a_prose_question(
    provider: _Provider,
    sql_ok: _SqlRecorder,
) -> None:
    final = ask("please run this", sql="SELECT 1")
    assert final["route"] == "sql"
    assert sql_ok.statements == ["SELECT 1"]


# ------------------------------------------------------------- retrieval


def test_retrieval_route_returns_citations_and_a_json_ready_state(
    provider: _Provider,
    fake_index: _FakeIndex,
) -> None:
    question = "safety stock reorder point"
    final = ask(question)
    assert final["question"] == question
    assert final["route"] == "retrieval"
    assert fake_index.queries == [(question, 5)]
    assert final["hits"] == [hit.as_dict() for hit in [_hit()]]
    assert final["answer"] == "synthesized answer"
    assert final["provider"] == "fake" and final["model"] == "fake-1"
    # the prompt is evidence-only and cites the source
    prompt = provider.calls[0]["user"]
    assert provider.calls[0]["system"] == SYSTEM_PROMPT
    assert prompt.startswith(f"Question: {question}")
    assert "[docs/inventory.md Safety stock] (score 0.420)" in prompt
    json.dumps(final)  # Task 8.6 can serialise the state directly


def test_empty_hits_still_synthesizes_with_an_explicit_no_match_note(
    provider: _Provider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(orchestration, "load_index", lambda: _FakeIndex([]))
    final = ask("zzqqxxvvtgfdse qwertyuiop-asdfgh")
    assert final["route"] == "retrieval"
    assert final["hits"] == []
    assert final["answer"] == "synthesized answer"
    assert "no matching chunk found" in provider.calls[0]["user"]


# ------------------------------------------------------------ SQL errors


def test_guard_error_ends_the_graph_with_error_and_no_answer(
    provider: _Provider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _SqlRecorder(
        error=SqlGuardError("LIMIT must be between 1 and 1000 rows (got -1)")
    )
    monkeypatch.setattr(orchestration, "run_query", recorder)
    final = ask("SELECT * FROM t LIMIT -1")
    assert final["route"] == "sql"
    assert final["error"] == (
        "sql failed: LIMIT must be between 1 and 1000 rows (got -1)"
    )
    assert "answer" not in final and "result" not in final
    assert provider.calls == [], "a failed query must never reach synthesis"


def test_retrieval_error_ends_the_graph_with_error_and_no_answer(
    provider: _Provider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        orchestration,
        "load_index",
        lambda: (_ for _ in ()).throw(RetrievalError("retrieval index missing")),
    )
    final = ask("anything at all")
    assert final["route"] == "retrieval"
    assert final["error"] == "retrieval failed: retrieval index missing"
    assert "answer" not in final and "hits" not in final
    assert provider.calls == []


def test_stale_index_error_is_captured_too(
    provider: _Provider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # IndexStaleError is a *sibling* of RetrievalError (both RuntimeError):
    # forgetting it would let a stale corpus crash the graph.
    monkeypatch.setattr(
        orchestration,
        "load_index",
        lambda: (_ for _ in ()).throw(IndexStaleError("corpus changed")),
    )
    final = ask("anything at all")
    assert final["error"] == "retrieval failed: corpus changed"
    assert "answer" not in final


def test_provider_error_keeps_the_evidence_but_records_no_answer(
    fake_index: _FakeIndex,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failing = _Provider(error=LLMError("401 unauthorized"))
    monkeypatch.setattr(orchestration, "get_llm_provider", lambda: failing)
    final = ask("safety stock reorder point")
    assert final["route"] == "retrieval"
    assert final["error"] == "synthesis failed: 401 unauthorized"
    assert "answer" not in final
    assert final["hits"], "evidence must survive a provider failure"
    assert len(failing.calls) == 1


# ------------------------------------------------------- offline contract


def test_offline_provider_answer_is_disclosed_as_offline(
    monkeypatch: pytest.MonkeyPatch,
    fake_index: _FakeIndex,
) -> None:
    monkeypatch.setattr(
        orchestration, "get_llm_provider", lambda: OfflineLLMProvider()
    )
    final = ask("safety stock reorder point")
    assert final["answer"] == OFFLINE_NOTICE
    assert final["provider"] == "offline" and final["model"] == "none"
    # Rule 4: the deterministic notice travels with its identity, so no
    # caller can present it as a generated answer.
    assert "did not generate an answer" in final["answer"]


def test_prompt_rows_are_bounded_while_the_full_result_stays_in_state(
    provider: _Provider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = tuple((i, f"v{i:03d}") for i in range(100))
    big = SqlResult(sql="SELECT id, name FROM big", columns=("id", "name"), rows=rows)
    monkeypatch.setattr(orchestration, "run_query", _SqlRecorder(result=big))
    final = ask("SELECT * FROM big")
    prompt = provider.calls[0]["user"]
    assert "SQL executed: SELECT id, name FROM big" in prompt
    assert "Columns: id, name" in prompt
    assert "v019" in prompt and "v020" not in prompt
    assert f"... {100 - PROMPT_MAX_ROWS} more rows not shown" in prompt
    # the API keeps the complete result even though the prompt is bounded
    assert final["result"]["row_count"] == 100


# ------------------------------------------------------------- structure


def test_module_graph_is_compiled_and_usable_directly(
    provider: _Provider,
) -> None:
    assert GRAPH is orchestration.GRAPH
    # direct invoke, no ask() wrapper: the refusal path runs end to end
    final = GRAPH.invoke({"question": ""})
    assert final["answer"] == REFUSAL


def test_build_graph_accepts_a_checkpointer_for_multiturn_sessions() -> None:
    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "task-8.5"}}
    first = graph.invoke({"question": ""}, config=config)
    assert first["answer"] == REFUSAL
    # a second turn on the same thread runs independently (stateless nodes)
    second = graph.invoke({"question": ""}, config=config)
    assert second["answer"] == REFUSAL
