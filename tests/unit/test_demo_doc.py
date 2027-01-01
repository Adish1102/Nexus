"""Task 11.2 — doc-vs-code pins for docs/demo.md (the observed live demo).

The demo document's value is that every block in it came from a real run, so
these guards pin the parts that can drift without anyone re-running the demo:
the health body it quotes must still equal the live endpoint, its route table
must still match the e2e nav-route tuple, its text-to-SQL example must still
pass the static guardrails it claims to traverse, and its honesty section
must keep disclosing what was *not* demonstrated (offline LLM, Gates B/C, CI
never executed here).
"""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from nexus.ai.text_to_sql import validate_sql
from nexus.api import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO = REPO_ROOT / "docs" / "demo.md"
E2E = REPO_ROOT / "tests" / "integration" / "test_e2e_server.py"


def _text() -> str:
    assert DEMO.is_file(), "missing docs/demo.md"
    return DEMO.read_text(encoding="utf-8")


def test_quoted_health_body_matches_the_live_endpoint() -> None:
    text = _text()
    assert '{"status":"ok","artefact_present":true}' in text
    live = TestClient(create_app()).get("/health")
    assert live.status_code == 200
    assert live.text == '{"status":"ok","artefact_present":true}'
    # the readiness quote carries both check keys and the ready status
    assert '"recommendation_artefact"' in text and '"database"' in text
    assert '"status":"ready"' in text


def test_demo_route_table_matches_the_e2e_nav_routes() -> None:
    """The demo's six SPA rows must be exactly the e2e test's route tuple."""
    demo_routes = re.findall(r"^\| `(/[^`]*)`", _text(), re.MULTILINE)
    assert len(demo_routes) == 6, f"demo route table has {len(demo_routes)} rows"

    e2e_source = E2E.read_text(encoding="utf-8")
    match = re.search(r"for route in \(([^)]+)\)", e2e_source)
    assert match, "could not parse the nav-route tuple from test_e2e_server.py"
    e2e_routes = re.findall(r'"(/[^"]*)"', match.group(1))
    assert demo_routes == e2e_routes, (
        f"demo routes {demo_routes} != e2e nav routes {e2e_routes}"
    )


def test_demo_text_to_sql_example_still_passes_the_static_guardrails() -> None:
    """The exact SELECT quoted in §5b must be accepted by validate_sql today."""
    match = re.search(
        r'\{"question":"(SELECT [^"]+)"\}', _text()
    ) or re.search(r"-d '\{\"question\":\"(SELECT [^\"]+)\"\}'", _text())
    assert match, "no SELECT example found in docs/demo.md"
    validated = validate_sql(match.group(1))  # raises SqlGuardError if rejected
    assert validated.upper().startswith("SELECT")


def test_demo_keeps_the_offline_llm_honesty() -> None:
    text = _text()
    # the observed offline answer, verbatim
    assert "No language model is configured" in text
    assert "never invents text" in text
    assert "empty strings" in text, "the doc must say the .env LLM values are empty"
    assert "ADR-040" in text, "offline-by-default must cite its ADR"
    assert '"provider":"offline"' in text


def test_demo_discloses_what_it_did_not_demonstrate() -> None:
    text = _text()
    assert "Gate B" in text and "Gate C" in text
    assert "never executed here" in text, "CI must stay disclosed as never run here"
    assert "2027-01-01" in text, "the observation date must stay on the doc"
