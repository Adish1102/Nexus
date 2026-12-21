"""Phase-9 live connectivity (Task 9.2, ADR-046): the real Neo4j container.

Skips cleanly when the container is down — ``docker compose up -d neo4j`` —
so the suite never hard-depends on the Docker daemon (the 9.1-confirmed test
posture). Unit coverage of the contract lives in
``tests/unit/test_graph_connection.py``.
"""

from __future__ import annotations

import pytest

from nexus import graph

pytestmark = pytest.mark.neo4j


@pytest.fixture()
def neo4j_ready() -> None:
    """Skip unless the server answers the ping (daemon + container up)."""
    try:
        graph.ping()
    except graph.GraphConnectionError as exc:
        pytest.skip(f"Neo4j not reachable — start it with `docker compose up -d neo4j` ({exc})")


def test_ping_returns_one_against_the_live_server(neo4j_ready: None) -> None:
    assert graph.ping() == 1


def test_server_reports_the_pinned_major_version(neo4j_ready: None) -> None:
    """The container must be the Neo4j 5.x line the compose file pins."""
    driver = graph.get_driver()
    query = "CALL dbms.components() YIELD name, versions RETURN name, versions"
    with driver.session(database="neo4j") as session:
        record = session.run(query).single()
    assert record is not None
    # dbms.components() reports the kernel component as "Neo4j Kernel" (observed)
    assert str(record["name"]).startswith("Neo4j")
    versions: list[str] = record["versions"]
    assert versions and versions[0].split(".")[0] == "5"
