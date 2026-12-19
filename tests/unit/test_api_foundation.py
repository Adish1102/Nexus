"""Guards for Task 7.2 — backend foundation restructure (config, logging,
security, errors, routers, CLI env wiring).

Backward-compat contract: the Task-6.7 behavior asserted by
tests/unit/test_api.py and tests/integration/test_api.py must remain
byte-identical after the monolith → core/routes/services split.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from nexus.api import create_app
from nexus.api.__main__ import build_parser
from nexus.api.app import TOKEN_ENV_VAR, RecommendationStore
from nexus.api.core.config import AppSettings, cors_origin_list, get_settings
from nexus.api.core.errors import register_exception_handlers
from nexus.api.core.logging import configure_logging
from nexus.api.core.security import require_token
from nexus.api.services.store import RecommendationStore as ServiceStore
from nexus.api.services.store import load_or_raise

# ------------------------------------------------------- structure / compat


def test_store_symbol_is_the_same_class_before_and_after_the_split():
    """app.py re-exports the store: old import paths keep working (Rule 12)."""
    assert RecommendationStore is ServiceStore


def test_existing_openapi_paths_are_preserved_and_ready_is_added():
    app = create_app(Path("tests") / "does_not_exist.json")
    schema = TestClient(app).get("/openapi.json").json()
    paths = set(schema["paths"])
    # Task-6.7 surface + the Task-7.2 readiness probe must all remain present
    # (additive endpoints from later tasks are allowed — subset, not equality)
    assert {
        "/health",
        "/health/ready",
        "/api/v1/summary",
        "/api/v1/recommendations",
        "/api/v1/recommendations/{recommendation_id}",
    } <= paths
    # Task 7.3 analytics surface
    assert {
        "/api/v1/dashboard/overview",
        "/api/v1/analytics/sales",
        "/api/v1/analytics/products",
        "/api/v1/analytics/customers",
        "/api/v1/analytics/operations",
        "/api/v1/customers/segments",
    } <= paths
    assert schema["info"]["title"] == "NEXUS decision engine API"
    assert schema["info"]["version"] == "0.1.0"


# ------------------------------------------------------- health / readiness


def test_health_endpoint_shape_is_byte_identical():
    app = create_app(Path("tests") / "does_not_exist.json")
    r = TestClient(app).get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "artefact_present": False}


def test_ready_is_consistent_with_its_status_code():
    app = create_app()  # committed artefact
    r = TestClient(app).get("/health/ready")
    body = r.json()
    assert set(body) == {"status", "checks"}
    assert set(body["checks"]) == {"recommendation_artefact", "database"}
    assert body["checks"]["recommendation_artefact"]["status"] == "ok"
    assert body["checks"]["database"]["status"] in {"ok", "unavailable"}
    assert (body["status"] == "ready") == (r.status_code == 200)


def test_ready_degrades_to_503_when_artefact_is_missing(tmp_path):
    app = create_app(tmp_path / "absent.json")
    r = TestClient(app).get("/health/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "degraded"
    assert body["checks"]["recommendation_artefact"]["status"] == "error"


# ------------------------------------------------------------- settings


def test_appsettings_reads_nexus_env_variables(monkeypatch):
    monkeypatch.setenv("NEXUS_ENV", "test")
    monkeypatch.setenv("NEXUS_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("NEXUS_API_PORT", "9100")
    s = AppSettings()
    assert s.nexus_env == "test"
    assert s.nexus_log_level == "DEBUG"
    assert s.nexus_api_port == 9100


def test_appsettings_defaults_match_env_example():
    s = AppSettings(_env_file=None)
    assert s.nexus_env == "development"
    assert s.nexus_log_level == "INFO"
    assert s.nexus_api_port == 8000
    assert s.nexus_cors_origins == ""


def test_cors_origin_list_parses_and_drops_blanks():
    assert cors_origin_list("http://localhost:5173, https://x.test , ,") == [
        "http://localhost:5173",
        "https://x.test",
    ]
    assert cors_origin_list("") == []


def test_settings_singleton_is_cached():
    assert get_settings() is get_settings()


# -------------------------------------------------------------- logging


def test_configure_logging_applies_level_and_restores():
    previous = logging.getLogger().level
    try:
        configure_logging("WARNING")
        assert logging.getLogger().level == logging.WARNING
        configure_logging()  # no-arg: falls back to NEXUS_LOG_LEVEL (INFO)
        assert logging.getLogger().level == logging.INFO
    finally:
        logging.getLogger().setLevel(previous)


def test_configure_logging_ignores_unknown_level(monkeypatch):
    monkeypatch.setenv("NEXUS_LOG_LEVEL", "NOT_A_LEVEL")
    get_settings.cache_clear()
    previous = logging.getLogger().level
    try:
        configure_logging()
        assert logging.getLogger().level == logging.INFO
    finally:
        logging.getLogger().setLevel(previous)
        get_settings.cache_clear()


# -------------------------------------------------------------- security


def test_require_token_returns_none_when_env_unset(monkeypatch):
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)
    assert require_token(authorization=None) is None


def test_require_token_enforces_bearer_match_when_env_set(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "secret-token")
    assert require_token(authorization="Bearer secret-token") is None
    with pytest.raises(HTTPException) as exc:
        require_token(authorization=None)
    assert exc.value.status_code == 401
    assert exc.value.headers == {"WWW-Authenticate": "Bearer"}
    with pytest.raises(HTTPException) as exc:
        require_token(authorization="Bearer wrong")
    assert exc.value.status_code == 401


# ------------------------------------------------------- errors / handlers


def test_register_exception_handlers_returns_generic_500():
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("secret internal detail")

    r = TestClient(app, raise_server_exceptions=False).get("/boom")
    assert r.status_code == 500
    assert r.json() == {"detail": "internal server error"}
    assert "secret internal detail" not in r.text


# ------------------------------------------------------------------- CLI


def test_cli_default_port_honors_nexus_api_port(monkeypatch):
    monkeypatch.setenv("NEXUS_API_PORT", "9001")
    assert build_parser().parse_args([]).port == 9001
    # explicit flag wins over the environment
    assert build_parser().parse_args(["--port", "8123"]).port == 8123


@pytest.mark.parametrize("raw", ["not-a-port", "", "0", "70000"])
def test_cli_default_port_falls_back_to_8000_on_bad_env(monkeypatch, raw):
    monkeypatch.setenv("NEXUS_API_PORT", raw)
    assert build_parser().parse_args([]).port == 8000


# ------------------------------------------------------ store error mapping


def test_load_or_raise_maps_missing_file_to_503(tmp_path):
    store = ServiceStore(tmp_path / "absent.json")
    with pytest.raises(HTTPException) as exc:
        load_or_raise(store)
    assert exc.value.status_code == 503
    assert "nexus.prescriptive.unified" in exc.value.detail
