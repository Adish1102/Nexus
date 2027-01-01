"""Task 10.3 — the container contract (approved Q2 decision).

The image and compose service are pinned from the outside: the Dockerfile
must build the SPA and sync locked deps, ``.dockerignore`` must keep secrets
and host state out of the build context, and the compose ``api`` service
must keep the topology the docs promise (warehouse on the host, Neo4j as a
sibling, no hard dependency) **without touching the Phase-9 neo4j service**.
The live smoke that proved the image runs is documented in README's
Deployment section — this guard keeps the file contract honest between
smokes.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "docker" / "Dockerfile"
DOCKERIGNORE = REPO_ROOT / ".dockerignore"
COMPOSE = REPO_ROOT / "docker-compose.yml"


def _compose() -> dict:
    assert COMPOSE.is_file(), "missing docker-compose.yml"
    data = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and data.get("services"), "compose has no services"
    return data


def test_dockerfile_builds_the_spa_and_syncs_locked_deps() -> None:
    """Two-stage build: node builds the SPA, python runs the API from uv.lock."""
    assert DOCKERFILE.is_file(), "missing docker/Dockerfile (Task 10.3)"
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert "FROM node:24-bookworm-slim AS spa" in text, "SPA stage must pin node 24"
    assert "FROM python:3.11-slim" in text, "runtime must pin the requires-python line"
    assert "uv sync --frozen --no-dev --no-install-project" in text, (
        "deps layer must be lockfile-exact and cacheable"
    )
    assert "uv sync --frozen --no-dev" in text, "project install must be lockfile-exact"
    assert "PATH=\"/app/.venv/bin:$PATH\"" in text, "CMD python must resolve the venv"
    assert "EXPOSE 8000" in text
    # The CLI binds 127.0.0.1 by default — unreachable inside a container.
    assert '"--host", "0.0.0.0"' in text, "container must bind all interfaces"
    assert "COPY --from=spa /build/dist ./frontend/dist" in text, (
        "the SPA must come from the build stage, not the host"
    )


def test_dockerignore_keeps_secrets_and_host_state_out() -> None:
    """.env must never enter an image layer; host state must not bloat it."""
    assert DOCKERIGNORE.is_file(), "missing .dockerignore (Task 10.3)"
    patterns = {
        line.strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    for required in (".env", ".venv", ".git", "node_modules", "frontend/dist", "data", "mlruns"):
        assert required in patterns, f".dockerignore must exclude {required}"
    assert ".env.*" in patterns, "dotenv variants must be excluded too"


def test_compose_declares_the_api_service_beside_neo4j() -> None:
    """Topology: warehouse on the host, Neo4j as a sibling, API additive."""
    services = _compose()["services"]
    assert "api" in services, "compose must declare the api service (Task 10.3)"
    api = services["api"]
    assert api["build"] == {"context": ".", "dockerfile": "docker/Dockerfile"}
    assert "8000:8000" in api["ports"]
    assert "host.docker.internal:host-gateway" in api.get("extra_hosts", [])
    env = api.get("environment", {})
    assert env["NEXUS_DB_HOST"] == "host.docker.internal", "warehouse is the host"
    assert env["NEXUS_NEO4J_URI"] == "bolt://neo4j:7687", "graph is the sibling service"
    assert api.get("healthcheck", {}).get("test"), "api needs a healthcheck"
    # Graceful degradation (ADR-048): `docker compose up api` must stay
    # API-only — a depends_on would drag the graph runtime into every start.
    assert "depends_on" not in api, "api must not hard-depend on neo4j"


def test_the_phase9_neo4j_service_is_untouched() -> None:
    """Rule 12: adding the api service must not alter the Phase-9 runtime."""
    neo4j = _compose()["services"]["neo4j"]
    assert neo4j["image"] == "neo4j:5.26.35"
    # The Task-9.6 transaction-ceiling fix must survive every later change.
    assert neo4j["environment"]["NEO4J_dbms_memory_transaction_total_max"] == "1536m"
    assert neo4j["healthcheck"]["test"], "neo4j healthcheck must remain"
    assert "neo4j_data:/data" in neo4j["volumes"]


def test_compose_config_parses_with_the_real_binary() -> None:
    """The file must satisfy the compose binary itself, not just PyYAML.

    Skips honestly when docker (or its compose plugin) is unavailable —
    an observed skip, never a fabricated pass. Failure output carries
    stderr only: `compose config` stdout interpolates .env secrets.
    """
    if shutil.which("docker") is None:
        pytest.skip("docker not installed")
    version = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["docker", "compose", "version"], capture_output=True, text=True, timeout=60
    )
    if version.returncode != 0:
        pytest.skip("docker compose plugin not available")
    config = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["docker", "compose", "config", "--quiet"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert config.returncode == 0, f"docker compose config failed:\n{config.stderr}"
