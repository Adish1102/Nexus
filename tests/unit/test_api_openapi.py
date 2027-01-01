"""OpenAPI documentation contract (Task 7.7).

FastAPI generates the shapes; the layer added in Task 7.7 documents the
*contract*: bearer security scheme, per-operation security, the real error
codes each endpoint can return, summaries/descriptions and tags. Every
assertion here is exact on purpose — adding an endpoint or an error code
requires a deliberate edit in `nexus.api.app` and in this file.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nexus.api import create_app
from nexus.api.app import _ERROR_RESPONSES, _OPEN_PATHS

# The complete Task 6.7–9.5 surface (exact — not a subset guard: the
# foundation test already pins "old endpoints stay", this pins "no
# undocumented drift in either direction").
EXPECTED_PATHS = {
    "/health",
    "/health/ready",
    "/api/v1/auth/login",
    "/api/v1/auth/me",
    "/api/v1/summary",
    "/api/v1/recommendations",
    "/api/v1/recommendations/{recommendation_id}",
    "/api/v1/dashboard/overview",
    "/api/v1/analytics/sales",
    "/api/v1/analytics/products",
    "/api/v1/analytics/customers",
    "/api/v1/analytics/operations",
    "/api/v1/customers/segments",
    "/api/v1/models",
    "/api/v1/models/{model_id}",
    "/api/v1/predictions",
    "/api/v1/decisions",
    "/api/v1/decisions/{engine}",
    "/api/v1/ai/ask",
    "/api/v1/ai/schema",
    "/api/v1/graph/stats",
    "/api/v1/graph/nodes",
    "/api/v1/graph/nodes/{node_id}",
    "/api/v1/graph/nodes/{node_id}/neighbours",
    "/api/v1/graph/path",
}

EXPECTED_TAGS = {
    "ops",
    "auth",
    "recommendations",
    "analytics",
    "inference",
    "decisions",
    "ai",
    "graph",
}

# Endpoints that legitimately never return 401 (liveness) or 503 (no
# dependency beyond process state / the already-loaded principal).
NO_401 = {"/health", "/health/ready"}
NO_503 = {"/health", "/api/v1/auth/me"}
LOOKUP_PATHS = {
    "/api/v1/recommendations/{recommendation_id}",
    "/api/v1/models/{model_id}",
    "/api/v1/decisions/{engine}",
    "/api/v1/graph/nodes/{node_id}",
    "/api/v1/graph/nodes/{node_id}/neighbours",
    "/api/v1/graph/path",
}


@pytest.fixture(scope="module")
def spec() -> dict:
    return TestClient(create_app()).get("/openapi.json").json()


def _operations(spec: dict) -> Iterator[tuple[str, str, dict]]:
    for path, operations in spec["paths"].items():
        for method, operation in operations.items():
            if method in ("get", "post"):
                yield path, method, operation


# ------------------------------------------------------------ surface


def test_the_documented_surface_is_exactly_the_25_endpoints(spec):
    assert set(spec["paths"]) == EXPECTED_PATHS
    assert sum(1 for _ in _operations(spec)) == 25


def test_every_operation_has_a_summary_and_a_description(spec):
    for path, method, operation in _operations(spec):
        label = f"{method.upper()} {path}"
        assert operation.get("summary"), f"{label}: missing summary"
        assert operation.get("description"), f"{label}: missing description"


def test_tags_are_declared_and_every_operation_is_tagged(spec):
    declared = {tag["name"] for tag in spec["tags"]}
    assert declared == EXPECTED_TAGS
    for path, method, operation in _operations(spec):
        tags = operation.get("tags", [])
        assert len(tags) == 1, f"{method.upper()} {path}: expected exactly one tag"
        assert tags[0] in EXPECTED_TAGS


# -------------------------------------------------------------- auth


def test_bearer_security_scheme_is_declared(spec):
    scheme = spec["components"]["securitySchemes"]["BearerAuth"]
    assert scheme["type"] == "http"
    assert scheme["scheme"] == "bearer"
    assert scheme["bearerFormat"] == "JWT"
    assert "NEXUS_API_TOKEN" in scheme["description"]  # legacy path documented


def test_every_protected_operation_requires_the_bearer_scheme(spec):
    for path, method, operation in _operations(spec):
        label = f"{method.upper()} {path}"
        if path in _OPEN_PATHS:
            assert "security" not in operation, f"{label}: must stay public"
        else:
            assert operation.get("security") == [{"BearerAuth": []}], label


def test_401_is_documented_everywhere_it_can_happen(spec):
    missing = {
        f"{method.upper()} {path}"
        for path, method, operation in _operations(spec)
        if "401" not in operation["responses"]
    }
    assert missing == {f"GET {p}" for p in NO_401}


def test_no_raw_authorization_header_parameter_leaks_into_the_schema(spec):
    """The header is hidden from parameters and expressed as BearerAuth instead."""
    leaked = [
        f"{method.upper()} {path}"
        for path, method, operation in _operations(spec)
        for parameter in operation.get("parameters", [])
        if parameter.get("name", "").lower() == "authorization"
    ]
    assert leaked == []


# --------------------------------------------------------- error map


def test_error_map_covers_the_whole_surface(spec):
    assert set(_ERROR_RESPONSES) == EXPECTED_PATHS


def test_declared_error_codes_match_the_error_map_exactly(spec):
    for path, expected in _ERROR_RESPONSES.items():
        for code, description in expected.items():
            responses = spec["paths"][path]["get" if "get" in spec["paths"][path] else "post"][
                "responses"
            ]
            assert code in responses, f"{path}: {code} not documented"
            assert responses[code]["description"] == description


def test_500_is_documented_on_every_operation(spec):
    for path, method, operation in _operations(spec):
        assert "500" in operation["responses"], f"{method.upper()} {path}"


def test_503_is_documented_where_dependencies_can_fail(spec):
    missing = {
        f"{method.upper()} {path}"
        for path, method, operation in _operations(spec)
        if "503" not in operation["responses"]
    }
    assert missing == {f"GET {p}" for p in NO_503}


def test_403_is_documented_only_where_roles_can_deny(spec):
    with_403 = {
        path for path, _, operation in _operations(spec) if "403" in operation["responses"]
    }
    # predictions (7.6) and the ask pipeline (8.6) are the analyst+ endpoints
    assert with_403 == {"/api/v1/predictions", "/api/v1/ai/ask"}


def test_lookup_endpoints_document_404_and_catalogues_do_not(spec):
    with_404 = {
        path for path, _, operation in _operations(spec) if "404" in operation["responses"]
    }
    assert with_404 == LOOKUP_PATHS


def test_every_success_response_declares_a_schema(spec):
    for path, method, operation in _operations(spec):
        content = operation["responses"]["200"].get("content", {})
        assert content, f"{method.upper()} {path}: 200 without a schema"
        assert "application/json" in content


def test_the_api_reference_document_covers_every_endpoint():
    """docs/API.md is hand-written; pin it to the schema so it cannot rot."""
    text = Path("docs/API.md").read_text(encoding="utf-8")
    for path in EXPECTED_PATHS:
        assert path in text, f"{path} missing from docs/API.md"
