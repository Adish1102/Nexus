"""Integration guards for Task 8.6 — the Phase-8 AI endpoints (ADR-044).

Posture: the retrieval/offline paths need no database (the committed
index + the offline provider are the defaults); the live-warehouse tests
skip when PostgreSQL or ``nexus_readonly`` is unreachable. RBAC is
exercised with self-signed JWTs — ``decode_token`` validates signature
and claims only, so no ``auth.users`` rows are needed.

Pinned here: route/answer contracts, the error→status mapping with the
*state* as body, role enforcement (viewer 403 / analyst / admin), request
bounds (422), the privilege-derived schema response, and JSON-safety of
live warehouse rows (dates become ISO strings on the wire).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from nexus.ai import orchestration
from nexus.ai.providers import OFFLINE_NOTICE, LLMError
from nexus.ai.retrieval import RetrievalError
from nexus.api import create_app
from nexus.api.core.auth import JWT_SECRET_ENV_VAR, create_access_token
from nexus.api.core.security import TOKEN_ENV_VAR
from nexus.api.schemas_ai import AskResponse, SchemaResponse
from nexus.db.connection import get_readonly_engine

SECRET = "task-86-jwt-secret-" + "k" * 40  # >= 32 chars
HIT_QUERY = "safety stock reorder point lead time"


def _reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - skip on any connection failure
        return False


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


@pytest.fixture(scope="module")
def warehouse() -> Engine:
    eng = get_readonly_engine()
    if not _reachable(eng):
        pytest.skip("readonly role not reachable — set NEXUS_DB_RO_* and apply sql/ddl.sql")
    return eng


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------- happy paths (no DB)


def test_ask_routes_a_question_to_retrieval_with_offline_disclosure(client):
    r = client.post("/api/v1/ai/ask", json={"question": HIT_QUERY})
    assert r.status_code == 200
    body = AskResponse.model_validate(r.json())  # extra="forbid" contract
    assert body.route == "retrieval"
    assert body.hits, "known corpus vocabulary returned nothing"
    assert body.answer == OFFLINE_NOTICE
    assert body.provider == "offline" and body.model == "none"
    assert body.error is None
    assert all(hit.score > 0 for hit in body.hits)


def test_ask_refuses_a_blank_question_without_a_provider(client):
    r = client.post("/api/v1/ai/ask", json={"question": ""})
    assert r.status_code == 200
    body = AskResponse.model_validate(r.json())
    assert body.route == "refuse"
    assert body.answer == "Please provide a non-empty question."
    assert body.provider is None and body.model is None  # code, not a model


def test_ask_missing_or_oversized_question_is_422(client):
    assert client.post("/api/v1/ai/ask", json={}).status_code == 422
    long = {"question": "x" * 4001}
    assert client.post("/api/v1/ai/ask", json=long).status_code == 422


# ------------------------------------------------- error mapping (no DB)


def test_ask_rejects_a_write_statement_with_400_and_keeps_the_state(client):
    # The static guard fires before any connection (Task 8.4), so this
    # needs no warehouse: DELETE never reaches a database.
    r = client.post(
        "/api/v1/ai/ask", json={"question": "please run this", "sql": "DELETE FROM t"}
    )
    assert r.status_code == 400
    body = AskResponse.model_validate(r.json())
    assert body.route == "sql"
    assert body.error is not None and body.error.startswith("sql failed:")
    assert body.answer is None and body.result is None


def test_ask_maps_a_missing_index_to_503_with_the_state(client, monkeypatch):
    def _boom():
        raise RetrievalError("retrieval index missing")

    monkeypatch.setattr(orchestration, "load_index", _boom)
    r = client.post("/api/v1/ai/ask", json={"question": "anything at all"})
    assert r.status_code == 503
    body = AskResponse.model_validate(r.json())
    assert body.route == "retrieval"
    assert body.error == "retrieval failed: retrieval index missing"
    assert body.answer is None


def test_ask_maps_a_provider_failure_to_503_and_keeps_the_evidence(client, monkeypatch):
    class _Failing:
        name = "failing"
        model = "none"

        def complete(self, *, system: str, user: str) -> None:
            raise LLMError("401 unauthorized")

    monkeypatch.setattr(orchestration, "get_llm_provider", lambda: _Failing())
    r = client.post("/api/v1/ai/ask", json={"question": HIT_QUERY})
    assert r.status_code == 503
    body = AskResponse.model_validate(r.json())
    assert body.error == "synthesis failed: 401 unauthorized"
    assert body.answer is None
    assert body.hits, "evidence must survive a provider failure"


# ------------------------------------------------------------------ RBAC


def test_ask_requires_analyst_when_jwt_configured(client, monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, SECRET)
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)
    payload = {"question": ""}  # cheapest valid ask: the deterministic refusal

    # fail-closed: JWT is the only mechanism configured
    assert client.post("/api/v1/ai/ask", json=payload).status_code == 401

    viewer = create_access_token("t86_viewer", "viewer")
    r = client.post("/api/v1/ai/ask", json=payload, headers=_bearer(viewer))
    assert r.status_code == 403
    assert r.json() == {"detail": "requires role analyst or higher"}

    for role in ("analyst", "admin"):
        token = create_access_token(f"t86_{role}", role)
        r = client.post("/api/v1/ai/ask", json=payload, headers=_bearer(token))
        assert r.status_code == 200, role
        assert r.json()["route"] == "refuse"


def test_schema_endpoint_is_readable_by_any_authenticated_caller(
    client, warehouse, monkeypatch
):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, SECRET)
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)
    viewer = create_access_token("t86_viewer", "viewer")
    # no 403 for viewer: schema is a read (ADR-038: reads are viewer+)
    r = client.get("/api/v1/ai/schema", headers=_bearer(viewer))
    assert r.status_code == 200


# ------------------------------------------------------ live warehouse


def test_ask_executes_a_guarded_select_live(client, warehouse):
    r = client.post(
        "/api/v1/ai/ask", json={"question": "SELECT * FROM analytics.dim_date LIMIT 5"}
    )
    assert r.status_code == 200
    body = AskResponse.model_validate(r.json())
    assert body.route == "sql"
    assert body.error is None
    assert body.result is not None
    assert body.result.row_count == 5
    assert body.result.columns
    # JSON-safety pin: live rows carry dates — they leave as ISO strings
    for row in body.result.rows:
        for cell in row:
            assert cell is None or isinstance(cell, (str, int, float)), type(cell)


def test_schema_endpoint_exposes_the_readable_catalog(client, warehouse):
    r = client.get("/api/v1/ai/schema")
    assert r.status_code == 200
    body = SchemaResponse.model_validate(r.json())
    assert body.tables >= 25, f"catalog shrank to {body.tables}"
    assert "analytics." in body.rendered
    assert "auth." not in body.rendered and "reporting." not in body.rendered
    # set semantics (list <= is lexicographic — observed failing that way)
    assert set(body.schemas) <= {"analytics", "ops", "public", "raw", "staging"}
    assert "public" not in body.schemas  # 27 readable relations, none in public


def test_schema_endpoint_maps_a_warehouse_failure_to_503(client, monkeypatch):
    def _boom():
        raise SQLAlchemyError("connection refused")

    monkeypatch.setattr("nexus.api.services.ai.schema_catalog", _boom)
    r = client.get("/api/v1/ai/schema")
    assert r.status_code == 503
    assert r.json() == {"detail": "warehouse schema unavailable"}
