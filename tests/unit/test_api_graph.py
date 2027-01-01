"""Unit guards for Task 9.5 — the Phase-9 graph API (no Neo4j required).

Posture mirrors `test_api_analytics.py` / `test_api_ai.py`: the query
helpers are monkeypatched at the service boundary, while the *real*
query-layer guards (`_check_label` / `_check_rel` / `_check_direction`)
are exercised where they fire **before** any driver is touched — so the
400 mapping is tested against the genuine guard, not a stand-in.

Pinned here: response contracts (`extra="forbid"`), parameter plumbing,
the 404 semantics (missing node / absent path / missing centre), Zip
id coercion, the 400/503 mapping with **no connection detail leaking**,
fail-loud on unexpected errors, request bounds (422) and RBAC (viewer+
reads, 401 fail-closed).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from nexus.api import create_app
from nexus.api.core.auth import JWT_SECRET_ENV_VAR, create_access_token
from nexus.api.core.security import TOKEN_ENV_VAR
from nexus.api.schemas_graph import (
    GraphNode,
    GraphStatsResponse,
    NeighbourResponse,
    NodeListResponse,
    PathResponse,
)
from nexus.api.services import graph as graph_service
from nexus.graph.connection import GraphConnectionError
from nexus.graph.queries import GraphExecutionError

SECRET = "task-95-jwt-secret-" + "k" * 40  # >= 32 chars

CANNED_NODE = {"id": "c1", "labels": ["Customer"], "properties": {"city": "sao paulo"}}
CANNED_STATS = {"nodes": {"Customer": 99_441}, "relationships": {"PLACED": 99_441}}
CANNED_PATH = {
    "nodes": [
        {"id": "c1", "labels": ["Customer"]},
        {"id": "o1", "labels": ["Order"]},
    ],
    "relationships": ["PLACED"],
    "length": 1,
}


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


# ------------------------------------------------------------ happy paths


def test_stats_returns_the_counts_verbatim(client, monkeypatch):
    monkeypatch.setattr(graph_service, "graph_stats", lambda: CANNED_STATS)
    r = client.get("/api/v1/graph/stats")
    assert r.status_code == 200
    body = GraphStatsResponse.model_validate(r.json())  # extra="forbid" contract
    assert body.nodes == CANNED_STATS["nodes"]
    assert body.relationships == CANNED_STATS["relationships"]


def test_browse_passes_label_and_limit_through(client, monkeypatch):
    seen: dict = {}

    def _fake(label: str, *, limit: int, **_: object) -> list[dict]:
        seen.update(label=label, limit=limit)
        return [CANNED_NODE]

    monkeypatch.setattr(graph_service, "list_nodes", _fake)
    r = client.get("/api/v1/graph/nodes", params={"label": "Customer", "limit": 5})
    assert r.status_code == 200
    body = NodeListResponse.model_validate(r.json())
    assert seen == {"label": "Customer", "limit": 5}
    assert body.row_count == 1 and body.nodes[0].id == "c1"


def test_node_returns_one_node(client, monkeypatch):
    monkeypatch.setattr(graph_service, "get_node", lambda *_a, **_k: CANNED_NODE)
    r = client.get("/api/v1/graph/nodes/c1", params={"label": "Customer"})
    assert r.status_code == 200
    body = GraphNode.model_validate(r.json())
    assert body.id == "c1" and body.labels == ["Customer"]


def test_neighbours_returns_centre_and_adjacency(client, monkeypatch):
    row = {"relationship": "PLACED", "id": "o1", "labels": ["Order"], "properties": {}}
    monkeypatch.setattr(graph_service, "get_node", lambda *_a, **_k: CANNED_NODE)
    monkeypatch.setattr(graph_service, "neighbours", lambda *_a, **_k: [row])
    r = client.get(
        "/api/v1/graph/nodes/c1/neighbours",
        params={"label": "Customer", "rel_type": "PLACED", "direction": "out", "limit": 10},
    )
    assert r.status_code == 200
    body = NeighbourResponse.model_validate(r.json())
    assert body.node.id == "c1"
    assert body.row_count == 1
    assert body.neighbours[0].relationship == "PLACED"


def test_path_returns_the_chain(client, monkeypatch):
    monkeypatch.setattr(graph_service, "shortest_path", lambda *_a, **_k: CANNED_PATH)
    r = client.get("/api/v1/graph/path", params={"start": "c1", "end": "o1"})
    assert r.status_code == 200
    body = PathResponse.model_validate(r.json())
    assert body.length == 1 and body.relationships == ["PLACED"]


# ---------------------------------------------------------- real guards
# These helpers raise *before* touching a driver, so no monkeypatch: the
# genuine Task-9.4 guard is what produces the 400.


def test_unknown_label_is_400_with_the_allowed_list(client):
    r = client.get("/api/v1/graph/nodes", params={"label": "Evil"})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "unknown node label 'Evil'" in detail
    assert "Customer" in detail  # the guard lists the allowed values


def test_unknown_label_on_a_lookup_is_400(client):
    r = client.get("/api/v1/graph/nodes/x", params={"label": "Evil"})
    assert r.status_code == 400
    assert "unknown node label" in r.json()["detail"]


def test_unknown_relationship_type_is_400(client, monkeypatch):
    monkeypatch.setattr(graph_service, "get_node", lambda *_a, **_k: CANNED_NODE)
    r = client.get(
        "/api/v1/graph/nodes/c1/neighbours", params={"rel_type": "OWNS"}
    )
    assert r.status_code == 400
    assert "unknown relationship type 'OWNS'" in r.json()["detail"]


def test_bad_direction_is_400_from_the_helper_guard(client, monkeypatch):
    monkeypatch.setattr(graph_service, "get_node", lambda *_a, **_k: CANNED_NODE)
    r = client.get("/api/v1/graph/nodes/c1/neighbours", params={"direction": "sideways"})
    assert r.status_code == 400
    assert "direction must be 'out', 'in' or 'both'" in r.json()["detail"]


# ------------------------------------------------------------------ 404s


def test_missing_node_is_404_with_the_id(client, monkeypatch):
    monkeypatch.setattr(graph_service, "get_node", lambda *_a, **_k: None)
    r = client.get("/api/v1/graph/nodes/nope", params={"label": "Customer"})
    assert r.status_code == 404
    assert "nope" in r.json()["detail"]


def test_missing_centre_is_404_and_neighbours_are_never_queried(client, monkeypatch):
    monkeypatch.setattr(graph_service, "get_node", lambda *_a, **_k: None)
    called = False

    def _boom(*_a, **_k):
        nonlocal called
        called = True
        return []

    monkeypatch.setattr(graph_service, "neighbours", _boom)
    r = client.get("/api/v1/graph/nodes/nope/neighbours")
    assert r.status_code == 404
    assert called is False  # honest 404, not an empty 200


def test_absent_path_is_404(client, monkeypatch):
    monkeypatch.setattr(graph_service, "shortest_path", lambda *_a, **_k: None)
    r = client.get("/api/v1/graph/path", params={"start": "a", "end": "b"})
    assert r.status_code == 404
    assert "no path" in r.json()["detail"]


# ------------------------------------------------------- Zip id coercion


def test_zip_ids_are_coerced_to_int_for_the_lookup(client, monkeypatch):
    seen: dict = {}

    def _fake(node_id, *, label=None, **_k):
        seen.update(id=node_id, label=label)
        return CANNED_NODE

    monkeypatch.setattr(graph_service, "get_node", _fake)
    r = client.get("/api/v1/graph/nodes/12345", params={"label": "Zip"})
    assert r.status_code == 200
    assert seen == {"id": 12345, "label": "Zip"}  # integer, not the HTTP string


def test_non_integer_zip_id_is_400(client, monkeypatch):
    monkeypatch.setattr(graph_service, "get_node", lambda *_a, **_k: CANNED_NODE)
    r = client.get("/api/v1/graph/nodes/not-a-zip", params={"label": "Zip"})
    assert r.status_code == 400
    assert "integer zip_code_prefix" in r.json()["detail"]


def test_string_ids_are_never_coerced(client, monkeypatch):
    seen: dict = {}

    def _fake(node_id, *, label=None, **_k):
        seen.update(id=node_id, label=label)
        return CANNED_NODE

    monkeypatch.setattr(graph_service, "get_node", _fake)
    client.get("/api/v1/graph/nodes/00012a2c", params={"label": "Customer"})
    assert seen == {"id": "00012a2c", "label": "Customer"}


# ------------------------------------------------------ 503 + no leaking


def test_connection_failure_is_503_without_the_uri(client, monkeypatch):
    def _boom():
        raise GraphConnectionError(
            "cannot reach bolt://localhost:7687 (ServiceUnavailable)"
        )

    monkeypatch.setattr(graph_service, "graph_stats", _boom)
    r = client.get("/api/v1/graph/stats")
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail == "graph database unavailable"
    assert "bolt" not in detail and "7687" not in detail  # ADR-046: never leaks


def test_execution_failure_is_503_without_the_exception_class(client, monkeypatch):
    def _boom():
        raise GraphExecutionError("query failed (ClientError)")

    monkeypatch.setattr(graph_service, "graph_stats", _boom)
    r = client.get("/api/v1/graph/stats")
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail == "graph query failed"
    assert "ClientError" not in detail


def test_unexpected_errors_are_not_dressed_up_as_domain_errors(monkeypatch):
    """A bug must fail loud (raised → 500), never become 400/503."""

    def _boom():
        raise ValueError("boom")

    monkeypatch.setattr(graph_service, "graph_stats", _boom)
    with pytest.raises(ValueError, match="boom"):
        graph_service.stats()


# ------------------------------------------------------- bounds (422)


def test_out_of_range_bounds_are_422(client):
    assert client.get("/api/v1/graph/nodes").status_code == 422  # label required
    assert (
        client.get("/api/v1/graph/nodes", params={"label": "Customer", "limit": 0}).status_code
        == 422
    )
    assert (
        client.get(
            "/api/v1/graph/nodes", params={"label": "Customer", "limit": 1001}
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/v1/graph/path", params={"start": "a", "end": "b", "max_depth": 7}
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/v1/graph/path", params={"start": "a", "end": "b", "max_depth": 0}
        ).status_code
        == 422
    )


# --------------------------------------------------------------- RBAC


def test_graph_reads_are_viewer_plus_and_fail_closed(client, monkeypatch):
    monkeypatch.setattr(graph_service, "graph_stats", lambda: CANNED_STATS)
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, SECRET)
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)

    # fail-closed: JWT configured and no bearer -> 401 on every graph path
    for path in (
        "/api/v1/graph/stats",
        "/api/v1/graph/nodes?label=Customer",
        "/api/v1/graph/nodes/c1",
        "/api/v1/graph/nodes/c1/neighbours",
        "/api/v1/graph/path?start=a&end=b",
    ):
        assert client.get(path).status_code == 401, path

    # reads are viewer+ (ADR-038): viewer passes, no 403 exists here
    for role in ("viewer", "analyst", "admin"):
        token = create_access_token(f"t95_{role}", role)
        r = client.get(
            "/api/v1/graph/stats", headers={"Authorization": f"Bearer {token}"}
        )
        assert r.status_code == 200, role


def test_every_graph_operation_documents_no_403():
    """viewer+ means the role guard never denies: 403 stays undeclared."""
    spec = TestClient(create_app()).get("/openapi.json").json()
    graph_ops = [
        op
        for path, ops in spec["paths"].items()
        if "graph" in path
        for method, op in ops.items()
        if method in ("get", "post")
    ]
    assert len(graph_ops) == 5
    assert all("403" not in op["responses"] for op in graph_ops)
