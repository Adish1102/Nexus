"""LangGraph orchestration for the NEXUS ask pipeline (Task 8.5, ADR-043).

One graph composes the three Phase-8 layers behind a deterministic router:

* ``route`` — picks ``refuse`` / ``sql`` / ``retrieval`` from the question
  alone. No model and no database is consulted: sqlparse's ``get_type()``
  decides (probed: comment-prefixed and CTE SELECTs are ``SELECT``, prose is
  ``UNKNOWN``, ``EXPLAIN``/``SET`` are not). Only **SELECT-typed** input goes
  to the SQL path — sentences that merely start with a SQL verb ("Create a
  plan…") are typed ``CREATE`` etc. and would otherwise error on real
  questions; deliberate non-SELECT statements go through the explicit
  ``sql`` parameter, where the guard reports precisely what it rejected.
* ``execute_sql`` — ``run_query`` (Task 8.4: all four guardrail layers).
* ``retrieve`` — ``load_index().retrieve`` (Task 8.3: committed TF-IDF
  artefact).
* ``synthesize`` — evidence-only prompt through ``get_llm_provider()``
  (Task 8.2). The offline default returns ``OFFLINE_NOTICE`` tagged
  ``provider="offline"``, so deterministic text can never be mistaken for a
  model answer (ADR-040, Rule 4).

Expected domain failures (guard/execution, stale index, provider) are
captured in ``error`` and end the graph with **no** ``answer`` — a failure
is reported, never rendered as an answer. Anything else propagates.

State is a plain ``TypedDict`` and the final state is JSON-ready for the
Task 8.6 API. The default graph is stateless (no checkpointer);
``build_graph(checkpointer=...)`` is the hook for multi-turn sessions.
"""

from __future__ import annotations

from typing import Any, NotRequired, TypedDict

import sqlparse
from langgraph.graph import END, START, StateGraph

from nexus.ai.providers import LLMError, get_llm_provider
from nexus.ai.retrieval import IndexStaleError, RetrievalError, load_index
from nexus.ai.text_to_sql import TextToSQLError, run_query

#: Deterministic refusal for an empty question (produced by code, not a
#: provider — ``provider``/``model`` are therefore absent from that state).
REFUSAL = "Please provide a non-empty question."

#: Chunks retrieved per question (matches the retrieval tests' default).
HITS_PER_QUESTION = 5

#: Rows of a SQL result placed into the synthesis prompt. The *full* result
#: stays in ``state["result"]`` for the API — only the prompt is bounded.
PROMPT_MAX_ROWS = 20

#: Instructions for a *live* provider; the offline provider ignores them
#: by design (ADR-040: prompt-independent output, never invented text).
SYSTEM_PROMPT = (
    "You are the NEXUS analyst assistant. Answer only from the evidence "
    "in the user message; never invent numbers, ids, dates or business "
    "outcomes. Cite documentation evidence as [file#heading]. When the "
    "evidence does not cover the question, say so plainly."
)


class AskState(TypedDict):
    """Final graph state — JSON-ready for the Task 8.6 API payload."""

    question: str
    sql: NotRequired[str]
    route: NotRequired[str]
    hits: NotRequired[list[dict[str, Any]]]
    result: NotRequired[dict[str, Any]]
    error: NotRequired[str]
    answer: NotRequired[str]
    provider: NotRequired[str]
    model: NotRequired[str]


# ------------------------------------------------------------------- nodes


def _route(state: AskState) -> dict[str, str]:
    """Deterministic routing: no model, no network, no warehouse."""
    question = (state.get("question") or "").strip()
    if not question:
        return {"route": "refuse"}
    if (state.get("sql") or "").strip():
        return {"route": "sql"}
    statements = sqlparse.parse(question)
    if any(statement.get_type() == "SELECT" for statement in statements):
        return {"route": "sql"}
    return {"route": "retrieval"}


def _route_key(state: AskState) -> str:
    return state["route"]


def _refuse(state: AskState) -> dict[str, str]:
    return {"answer": REFUSAL}


def _retrieve(state: AskState) -> dict[str, Any]:
    try:
        hits = load_index().retrieve(state["question"], k=HITS_PER_QUESTION)
    except (RetrievalError, IndexStaleError) as exc:  # siblings, both RuntimeError
        return {"error": f"retrieval failed: {exc}"}
    return {"hits": [hit.as_dict() for hit in hits]}


def _execute_sql(state: AskState) -> dict[str, Any]:
    statement = (state.get("sql") or "").strip() or state["question"]
    try:
        result = run_query(statement)
    except TextToSQLError as exc:
        return {"error": f"sql failed: {exc}"}
    return {"result": result.as_dict()}


def _evidence(state: AskState) -> str:
    """Bounded evidence block: the provider may only reason over this."""
    parts = [f"Question: {(state.get('question') or '').strip()}"]
    result = state.get("result")
    if result:
        parts.append(f"SQL executed: {result['sql']}")
        parts.append("Columns: " + ", ".join(result["columns"]))
        rows = result["rows"][:PROMPT_MAX_ROWS]
        parts.extend(" | ".join(str(value) for value in row) for row in rows)
        remaining = result["row_count"] - len(rows)
        if remaining > 0:
            parts.append(f"... {remaining} more rows not shown")
        if not rows:
            parts.append("(0 rows returned)")
    hits = state.get("hits")
    if hits:
        parts.append("Documentation evidence:")
        parts.extend(
            f"[{hit['source']} {hit['heading']}] (score {hit['score']:.3f}) {hit['text']}"
            for hit in hits
        )
    elif hits is not None:  # retrieval route ran and matched nothing
        parts.append("Documentation evidence: no matching chunk found.")
    return "\n\n".join(parts)


def _synthesize(state: AskState) -> dict[str, Any]:
    try:
        response = get_llm_provider().complete(system=SYSTEM_PROMPT, user=_evidence(state))
    except LLMError as exc:
        return {"error": f"synthesis failed: {exc}"}
    return {
        "answer": response.text,
        "provider": response.provider,
        "model": response.model,
    }


def _after_evidence(state: AskState) -> str:
    """Errors end the graph; only clean evidence reaches synthesis."""
    return "error" if state.get("error") else "ok"


# -------------------------------------------------------------------- graph


def build_graph(*, checkpointer: Any | None = None) -> Any:
    """Compile the ask graph; ``checkpointer`` is the Task 8.6 hook."""
    graph = StateGraph(AskState)
    graph.add_node("route", _route)
    graph.add_node("refuse", _refuse)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("execute_sql", _execute_sql)
    graph.add_node("synthesize", _synthesize)
    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        _route_key,
        {"refuse": "refuse", "sql": "execute_sql", "retrieval": "retrieve"},
    )
    graph.add_conditional_edges(
        "retrieve", _after_evidence, {"error": END, "ok": "synthesize"}
    )
    graph.add_conditional_edges(
        "execute_sql", _after_evidence, {"error": END, "ok": "synthesize"}
    )
    graph.add_edge("refuse", END)
    graph.add_edge("synthesize", END)
    return graph.compile(checkpointer=checkpointer)


#: Compiled default graph (stateless: every ``invoke`` is independent).
GRAPH = build_graph()


def ask(question: str, *, sql: str | None = None) -> dict[str, Any]:
    """Run the full graph for *question* and return the final state.

    ``sql`` is an optional caller-supplied statement; when present it wins
    over the question for routing (the guard still decides whether it may
    run). Expected domain failures are captured under ``error`` with no
    ``answer``; anything else propagates (fail loud).
    """
    state: AskState = {"question": question}
    if sql is not None:
        state["sql"] = sql
    return dict(GRAPH.invoke(state))
