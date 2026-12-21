"""Phase-8 facade contract (Task 8.8) — `nexus.ai` is the single public
surface of the ADR-040…045 AI layer, re-exporting the provider, corpus,
retrieval, Text-to-SQL and orchestration names the API (ADR-044), the
tests and the `/ask` page depend on.

These guards pin the contract **exactly**: a name added, removed or
silently re-pointed fails here first, so downstream callers (and the
task-by-task reports that cite the facade) can never drift from the
package without a deliberate edit in this file.
"""

from __future__ import annotations

import nexus.ai

# The complete Phase-8 public surface — exact, not a subset (the
# per-module tests already pin behaviour; this pins *what exists*).
EXPECTED_EXPORTS = {
    # config / settings (ADR-040)
    "LLMSettings",
    "get_settings",
    # providers (ADR-040)
    "LLMProvider",
    "LLMResponse",
    "LLMError",
    "LLMConfigurationError",
    "OfflineLLMProvider",
    "OpenAIProvider",
    "OFFLINE_NOTICE",
    "get_llm_provider",
    # corpus (ADR-041)
    "Chunk",
    "build_chunks",
    "corpus_files",
    "load_corpus",
    # retrieval (ADR-041)
    "Hit",
    "RetrievalIndex",
    "RetrievalError",
    "IndexStaleError",
    "INDEX_PATH",
    "build_index",
    "load_index",
    "verify_freshness",
    # text-to-sql (ADR-042)
    "TextToSQLError",
    "SqlGuardError",
    "SqlExecutionError",
    "SqlTimeoutError",
    "SqlResult",
    "SchemaCatalog",
    "validate_sql",
    "schema_catalog",
    "begin_readonly",
    "run_query",
    "MAX_ROWS",
    "DEFAULT_TIMEOUT_MS",
    # orchestration (ADR-043)
    "ask",
    "build_graph",
    "GRAPH",
    "AskState",
    "REFUSAL",
    "SYSTEM_PROMPT",
    "PROMPT_MAX_ROWS",
    "HITS_PER_QUESTION",
}


def test_facade_exports_the_exact_phase8_contract():
    assert set(nexus.ai.__all__) == EXPECTED_EXPORTS
    assert len(EXPECTED_EXPORTS) == 42  # count drift is a deliberate edit here


def test_every_export_resolves_and_comes_from_a_nexus_ai_module():
    # GRAPH is the one deliberate external re-export: langgraph's
    # CompiledStateGraph instance, pinned here so no other name can
    # smuggle in from outside nexus.ai unnoticed.
    for name in sorted(EXPECTED_EXPORTS):
        assert hasattr(nexus.ai, name), f"{name} missing from nexus.ai"
        value = getattr(nexus.ai, name)
        if not (isinstance(value, type) or callable(value)):
            continue  # data (MAX_ROWS, REFUSAL, INDEX_PATH, …): the exact set pins it
        module = getattr(value, "__module__", None)
        if module is None:
            continue
        if name == "GRAPH":
            assert module.startswith("langgraph."), f"GRAPH moved to {module}"
        else:
            assert module.startswith("nexus.ai."), f"{name} is defined in {module}"


def test_facade_docstring_names_the_phase_and_every_adr():
    doc = nexus.ai.__doc__ or ""
    assert "Phase 8" in doc
    # the facade chains into the API (044) and the /ask page (045) — the
    # docstring is where a reader lands first, so all six ADRs are named
    for adr in ("ADR-040", "041", "042", "043", "044", "045"):
        assert adr in doc, f"{adr} not named in the nexus.ai docstring"
