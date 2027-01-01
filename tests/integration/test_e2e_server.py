"""End-to-end validation against a REAL server (Task 7.12).

Every other API test runs in-process through Starlette's ``TestClient``: it
never opens a socket, never starts uvicorn, and never exercises real static
file serving. This module spawns the production entry point
(``python -m nexus.api``) on a free port and drives it over HTTP, so what is
validated here is the deployed integration — uvicorn, Accept negotiation, the
frontend mount, the auth stack and the warehouse, all on one origin.

Two postures are started, because they are genuinely different code paths
(ADR-038):

* ``open_server`` — no JWT secret and no shared token: the current local
  default, where ``require_auth`` passes everything. Used for the serving
  and frontend-contract checks.
* ``jwt_server``  — ``NEXUS_JWT_SECRET`` set, no shared token: fail-closed
  (a missing/invalid bearer is a 401). Used for the login -> JWT -> RBAC flow.

Deliberately NOT a browser test: ADR-039 records "no JS test framework" — the
serving contract is pinned here from the Python side instead.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any
from urllib.parse import quote

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus import graph
from nexus.api.app import TOKEN_ENV_VAR
from nexus.api.core.auth import JWT_SECRET_ENV_VAR, JWT_TTL_ENV_VAR
from nexus.api.services import users as users_service
from nexus.db.connection import get_engine

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS = REPO_ROOT / "frontend" / "dist" / "assets"
SECRET = "e2e-server-secret-" + "k" * 40  # >= 32 chars
TOP_CUSTOMER = "7b0eaf68a16e4808e5388c67345033c9"  # retention rank 1
PREFIX = "t712_"  # cleanup marker: left(username, 5) = 't712_'

# Endpoint strings the shipped bundle actually contains (observed from
# frontend/dist/assets/*.js). The set is pinned so a new frontend call
# cannot appear without this test proving the backend answers it.
BUNDLE_ENDPOINTS = {
    "/api/v1/ai/ask",
    "/api/v1/ai/schema",
    "/api/v1/analytics/customers",
    "/api/v1/analytics/sales",
    "/api/v1/customers/segments",
    "/api/v1/dashboard/overview",
    "/api/v1/decisions",
    "/api/v1/graph/nodes",
    "/api/v1/graph/nodes/",
    "/api/v1/graph/path",
    "/api/v1/graph/stats",
    "/api/v1/predictions",
    "/api/v1/recommendations",
    "/api/v1/summary",
    "/health",
    "/health/ready",
}


# ------------------------------------------------------------- server spawn


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _server_env(*, jwt: bool) -> dict[str, str]:
    """Clean env for the child: the two auth mechanisms are controlled here,
    never inherited, so the posture under test is exactly the one declared."""
    env = dict(os.environ)
    env.pop(TOKEN_ENV_VAR, None)
    env.pop(JWT_SECRET_ENV_VAR, None)
    env.pop(JWT_TTL_ENV_VAR, None)
    if jwt:
        env[JWT_SECRET_ENV_VAR] = SECRET
    env["NEXUS_CORS_ORIGINS"] = ""  # single origin: no CORS middleware
    env["NEXUS_LOG_LEVEL"] = "WARNING"
    return env


def _log_text(log: IO[bytes]) -> str:
    try:
        log.seek(0)
        return log.read().decode("utf-8", errors="replace")[-4000:]
    except OSError:  # pragma: no cover - only on an already-closed handle
        return "<log unavailable>"


def _wait_ready(proc: subprocess.Popen[Any], url: str, log: IO[bytes]) -> None:
    deadline = time.monotonic() + 90.0  # cold import of the ML stack is slow
    last = "no attempt yet"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"server exited with code {proc.returncode}\n{_log_text(log)}"
            )
        try:
            response = httpx.get(f"{url}/health", timeout=2.0)
            last = f"HTTP {response.status_code}"
            if response.status_code == 200:
                return
        except httpx.HTTPError as exc:
            last = repr(exc)
        time.sleep(0.25)
    raise TimeoutError(f"server not ready after 90s ({last})\n{_log_text(log)}")


def _spawn(*, jwt: bool) -> tuple[subprocess.Popen[Any], str, IO[bytes]]:
    """Start `python -m nexus.api` exactly as production does (ADR-039 Q3).

    cwd MUST be the repo root: DatabaseSettings/AppSettings resolve their
    ``env_file=".env"`` relative to the working directory, and that file
    holds the warehouse credentials.
    """
    port = _free_port()
    log = tempfile.TemporaryFile()  # disk-backed: no pipe-buffer deadlock
    proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-m", "nexus.api", "--host", "127.0.0.1", "--port", str(port)],
        cwd=REPO_ROOT,
        env=_server_env(jwt=jwt),
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        _wait_ready(proc, url, log)
    except Exception:
        proc.kill()
        proc.wait(timeout=15)
        log.close()
        raise
    return proc, url, log


def _stop(proc: subprocess.Popen[Any], log: IO[bytes]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:  # pragma: no cover - stubborn child
        proc.kill()
        proc.wait(timeout=15)
    log.close()


# --------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def open_server() -> Iterator[str]:
    """The default posture: no JWT secret, no shared token (open)."""
    proc, url, log = _spawn(jwt=False)
    try:
        yield url
    finally:
        _stop(proc, log)


@pytest.fixture(scope="module")
def jwt_server() -> Iterator[str]:
    """Fail-closed posture: NEXUS_JWT_SECRET configured, no shared token."""
    proc, url, log = _spawn(jwt=True)
    try:
        yield url
    finally:
        _stop(proc, log)


@pytest.fixture(scope="module")
def client(open_server: str) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=open_server, timeout=60.0) as http:
        yield http


@pytest.fixture(scope="module")
def jwt_client(jwt_server: str) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=jwt_server, timeout=60.0) as http:
        yield http


@pytest.fixture(scope="module")
def db() -> Engine:
    """Project pattern: skip when the warehouse is unreachable."""
    engine = get_engine()
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
    except Exception:  # noqa: BLE001 - any connection failure means skip
        pytest.skip("PostgreSQL not reachable")
    return engine


@pytest.fixture(scope="module")
def creds(db: Engine) -> Iterator[dict[str, tuple[str, str]]]:
    """role -> (username, password); removed at teardown (crash leftovers too)."""
    suffix = uuid.uuid4().hex[:8]
    made = {
        "analyst": (f"t712_an_{suffix}", "analyst-pass-123"),
        "viewer": (f"t712_vw_{suffix}", "viewer-pass-123"),
    }
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM auth.users WHERE left(username, 5) = 't712_'"))
    for role, (name, password) in made.items():
        users_service.create_user(name, role, password)
    try:
        yield made
    finally:
        with get_engine().begin() as conn:
            conn.execute(text("DELETE FROM auth.users WHERE left(username, 5) = 't712_'"))


# ------------------------------------------------------- serving contract


def test_liveness_over_a_real_socket(client: httpx.Client) -> None:
    """/health answers on a real TCP socket with the Task-6.7 body intact."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"status": "ok", "artefact_present": True}


def test_readiness_over_http_confirms_artefact_and_database(
    db: Engine, client: httpx.Client
) -> None:
    """Readiness is the probe that actually touches the warehouse — over HTTP."""
    response = client.get("/health/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["recommendation_artefact"]["status"] == "ok"
    assert body["checks"]["database"]["status"] == "ok"


def test_root_content_negotiation_over_http(client: httpx.Client) -> None:
    """ADR-039: Accept text/html -> SPA, anything else -> the JSON info root."""
    html = client.get("/", headers={"Accept": "text/html"})
    assert html.status_code == 200
    assert html.headers["content-type"].startswith("text/html")
    assert 'id="root"' in html.text

    api = client.get("/", headers={"Accept": "*/*"})
    assert api.status_code == 200
    assert api.headers["content-type"].startswith("application/json")
    assert set(api.json()) == {"name", "version", "docs", "endpoints"}


def test_every_nav_route_serves_the_spa(client: httpx.Client) -> None:
    """Deep links are what a browser actually types — all six must be HTML."""
    for route in ("/", "/dashboard", "/customers", "/decisions", "/ask", "/graph"):
        response = client.get(route, headers={"Accept": "text/html"})
        assert response.status_code == 200, route
        assert response.headers["content-type"].startswith("text/html"), route
        assert 'id="root"' in response.text, route
    # a nested path falls back to index.html rather than 404-ing the SPA
    deep = client.get("/some/nested/link", headers={"Accept": "text/html"})
    assert deep.status_code == 200
    assert 'id="root"' in deep.text


def test_every_asset_index_references_resolves(client: httpx.Client) -> None:
    """The build output the server ships must be complete and readable."""
    index = client.get("/", headers={"Accept": "text/html"}).text
    assets = sorted(set(re.findall(r'(?:src|href)="(/assets/[^"]+)"', index)))
    assert assets, "index.html references no /assets files"
    for asset in assets:
        response = client.get(asset)
        assert response.status_code == 200, asset
        assert len(response.content) > 0, asset
        ctype = response.headers.get("content-type", "")
        assert "javascript" in ctype or "text/css" in ctype, (asset, ctype)


def test_api_misses_keep_json_404_and_never_405(client: httpx.Client) -> None:
    """Unknown API paths must not be swallowed by the SPA fallback (ADR-039)."""
    miss = client.get("/api/v1/does_not_exist")
    assert miss.status_code == 404
    assert miss.headers["content-type"].startswith("application/json")
    assert "detail" in miss.json()

    # POST to an unknown path is 404, not 405: no method surface is advertised
    post = client.post("/api/v1/does_not_exist", json={})
    assert post.status_code == 404

    assert client.get("/assets/nope.js").status_code == 404
    assert client.get("/nope.json").status_code == 404  # dotted path never SPA


def test_openapi_and_docs_are_served_without_a_token(client: httpx.Client) -> None:
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert docs.headers["content-type"].startswith("text/html")

    spec = client.get("/openapi.json")
    assert spec.status_code == 200
    assert len(spec.json()["paths"]) == 25  # 18 since 7.7, +2 in 8.6, +5 in Task 9.5


def test_single_origin_default_sends_no_cors_headers(client: httpx.Client) -> None:
    """Production is same-origin (Q3): with NEXUS_CORS_ORIGINS empty the
    middleware is not installed at all, so no header can leak."""
    response = client.get("/health", headers={"Origin": "http://evil.example"})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_every_endpoint_the_shipped_bundle_calls_answers(
    client: httpx.Client, db: Engine
) -> None:
    """The frontend/backend contract: each endpoint string baked into the
    built JS must answer over the real server, or the page would render an
    error state in production. Needs the warehouse (``db`` skips honestly
    when unreachable — several endpoints answer 503 without it, observed in
    the Task-10.2 CI-parity run)."""
    if not ASSETS.is_dir():
        pytest.skip("frontend not built (npm run build)")
    blob = "".join(
        path.read_text(encoding="utf-8") for path in sorted(ASSETS.glob("*.js"))
    )
    found = set(re.findall(r"/(?:api/v1|health)[A-Za-z0-9_/.\\-]*", blob))
    assert found == BUNDLE_ENDPOINTS, found ^ BUNDLE_ENDPOINTS

    # The graph members are prefixes of template URLs (`/nodes/${id}` …)
    # and the browse needs `?label=`, so they are driven with observed ids
    # and parameters in the dedicated Task-9.6 test below.
    graph_paths = {path for path in found if path.startswith("/api/v1/graph/")}
    for path in sorted(found - graph_paths):
        if path.endswith("/predictions"):
            response = client.post(path, json={"customer_ids": [TOP_CUSTOMER]})
        elif path.endswith("/ai/ask"):
            # analyst+ endpoint (Task 8.6); open mode passes the role guard
            response = client.post(path, json={"question": "safety stock reorder point"})
        else:
            response = client.get(path)
        assert response.status_code == 200, f"{path} -> {response.status_code}"


def test_graph_endpoints_the_shipped_bundle_calls_answer(client: httpx.Client) -> None:
    """Task 9.6: the graph strings baked into the /graph chunk, driven with
    parameters and ids observed from the live graph (never hand-typed).
    Skips cleanly when Neo4j is unreachable — the same posture as the other
    Phase-9 graph modules (tracker rule 9)."""
    if not ASSETS.is_dir():
        pytest.skip("frontend not built (npm run build)")
    blob = "".join(
        path.read_text(encoding="utf-8") for path in sorted(ASSETS.glob("*.js"))
    )
    found = {
        match
        for match in re.findall(r"/(?:api/v1|health)[A-Za-z0-9_/.\\-]*", blob)
        if match.startswith("/api/v1/graph/")
    }
    expected = {path for path in BUNDLE_ENDPOINTS if path.startswith("/api/v1/graph/")}
    assert found == expected, found ^ expected

    try:
        graph.ping()
    except graph.GraphConnectionError as exc:
        pytest.skip(f"Neo4j not reachable — `docker compose up -d neo4j` ({exc})")

    stats = client.get("/api/v1/graph/stats")
    assert stats.status_code == 200
    counts = stats.json()
    assert counts["nodes"] and counts["relationships"]

    # A label observed from the stats themselves — the page's pickers read
    # the same keys at runtime (no label list exists in the frontend source).
    label = sorted(counts["nodes"])[0]
    browse = client.get("/api/v1/graph/nodes", params={"label": label, "limit": 5})
    assert browse.status_code == 200
    rows = browse.json()["nodes"]
    assert rows, f"label {label!r} returned no nodes"
    assert browse.json()["row_count"] <= 5

    detail = client.get(
        f"/api/v1/graph/nodes/{quote(str(rows[0]['id']), safe='')}",
        params={"label": label},
    )
    assert detail.status_code == 200
    assert detail.json()["id"] == rows[0]["id"]

    # A connected pair for the path call, observed through the adjacency
    # itself (labels are walked in sorted order until a hop is found).
    pair: tuple[Any, Any, str] | None = None
    for candidate_label in sorted(counts["nodes"]):
        page = client.get(
            "/api/v1/graph/nodes", params={"label": candidate_label, "limit": 5}
        )
        assert page.status_code == 200
        for candidate in page.json()["nodes"]:
            adj = client.get(
                f"/api/v1/graph/nodes/{quote(str(candidate['id']), safe='')}/neighbours",
                params={"label": candidate_label, "limit": 1},
            )
            assert adj.status_code == 200
            hits = adj.json()["neighbours"]
            if hits:
                pair = (candidate, hits[0], candidate_label)
                break
        if pair is not None:
            break
    if pair is None:
        pytest.skip("no adjacent pair observed in the built graph")
    centre_row, hit, centre_label = pair

    adjacency = client.get(
        f"/api/v1/graph/nodes/{quote(str(centre_row['id']), safe='')}/neighbours",
        params={"label": centre_label, "limit": 5},
    )
    assert adjacency.status_code == 200
    assert adjacency.json()["node"]["id"] == centre_row["id"]

    path_response = client.get(
        "/api/v1/graph/path",
        params={
            "start": centre_row["id"],
            "end": hit["id"],
            "start_label": centre_label,
            "end_label": hit["labels"][0],
        },
    )
    assert path_response.status_code == 200
    assert path_response.json()["length"] >= 1


# ------------------------------------------------------------ auth over HTTP


def test_login_token_and_rbac_over_real_http(
    jwt_client: httpx.Client, creds: dict[str, tuple[str, str]]
) -> None:
    """Fail-closed posture end to end: 401 -> login -> JWT -> role checks."""
    no_token: dict[str, Any] = {"customer_ids": [TOP_CUSTOMER]}
    assert jwt_client.get("/api/v1/summary").status_code == 401
    assert jwt_client.get("/api/v1/auth/me").status_code == 401
    assert jwt_client.post("/api/v1/predictions", json=no_token).status_code == 401

    name, password = creds["analyst"]
    login = jwt_client.post(
        "/api/v1/auth/login", json={"username": name, "password": password}
    )
    assert login.status_code == 200
    assert password not in login.text  # the credential never echoes back
    token = login.json()["access_token"]
    auth = {"Authorization": f"Bearer {token}"}

    me = jwt_client.get("/api/v1/auth/me", headers=auth)
    assert me.status_code == 200
    assert me.json()["role"] == "analyst"
    assert me.json()["auth_mode"] == "jwt"
    assert jwt_client.get("/api/v1/summary", headers=auth).status_code == 200

    scored = jwt_client.post("/api/v1/predictions", json=no_token, headers=auth)
    assert scored.status_code == 200
    prediction = scored.json()["predictions"][0]
    assert prediction["customer_id"] == TOP_CUSTOMER
    # Phase-6 equivalence, now reached through socket + JWT + warehouse
    assert prediction["churn"]["p_reorder_raw"] == pytest.approx(
        0.5119006016500481, abs=1e-12
    )

    viewer_name, viewer_password = creds["viewer"]
    viewer_token = jwt_client.post(
        "/api/v1/auth/login",
        json={"username": viewer_name, "password": viewer_password},
    ).json()["access_token"]
    viewer = {"Authorization": f"Bearer {viewer_token}"}
    assert jwt_client.get("/api/v1/summary", headers=viewer).status_code == 200
    assert (
        jwt_client.post("/api/v1/predictions", json=no_token, headers=viewer).status_code
        == 403
    )


def test_bad_credentials_stay_indistinguishable_over_http(
    jwt_client: httpx.Client, creds: dict[str, tuple[str, str]]
) -> None:
    """Unknown user and wrong password must be byte-identical 401s (ADR-038),
    and the stored password must never appear in any response."""
    name, password = creds["analyst"]
    wrong = jwt_client.post(
        "/api/v1/auth/login", json={"username": name, "password": "wrong-password"}
    )
    ghost = jwt_client.post(
        "/api/v1/auth/login",
        json={"username": "t712_ghost_user", "password": "wrong-password"},
    )
    assert wrong.status_code == ghost.status_code == 401
    assert wrong.json() == ghost.json()
    assert password not in wrong.text
