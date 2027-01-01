"""Task 10.4 — the monitoring doc must stay true to the code (Q3 decision).

`docs/monitoring.md` is the ops runbook tying the existing stack together.
These guards pin its claims **to the implementation**, so the doc cannot drift:
the health bodies it quotes are asserted against a live TestClient response,
the log level against `AppSettings`, the MLflow facts against the tracking
module, and the honesty section (no metrics endpoint, `evidently`/`aws`
deferred) against the Q3 scope decision. The doc joins the RAG corpus
(`docs/*.md`, not volatile), so it must never be excluded silently.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from nexus.ai.corpus import VOLATILE_DOCS, corpus_files
from nexus.api import create_app
from nexus.api.core.config import AppSettings
from nexus.tracking.mlflow_tracking import DEFAULT_DB_PATH, EXPERIMENT_NAME

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC = REPO_ROOT / "docs" / "monitoring.md"


def _text() -> str:
    assert DOC.is_file(), "missing docs/monitoring.md (Task 10.4)"
    return DOC.read_text(encoding="utf-8")


def test_monitoring_doc_is_a_corpus_file_and_not_volatile() -> None:
    """The runbook must be indexed by RAG and never silently excluded."""
    rel = DOC.relative_to(REPO_ROOT).as_posix()
    assert rel not in VOLATILE_DOCS, "a hand-written doc must not be volatile"
    assert rel in [p.relative_to(REPO_ROOT).as_posix() for p in corpus_files()]


def test_quoted_health_bodies_match_the_live_endpoints() -> None:
    """The exact bodies the doc quotes are what the API actually returns."""
    text = _text()
    app = create_app()  # committed artefact
    live_health = TestClient(app).get("/health")
    assert live_health.status_code == 200
    assert live_health.json() == {"status": "ok", "artefact_present": True}
    # The doc quotes the compact body byte-for-byte (Rule 11).
    assert '{"status":"ok","artefact_present":true}' in text

    live_ready = TestClient(app).get("/health/ready")
    assert live_ready.status_code == 200
    body = live_ready.json()
    assert body["status"] == "ready"
    assert set(body["checks"]) == {"recommendation_artefact", "database"}
    # Both check keys and the degradation status code appear in the doc.
    for claim in ("recommendation_artefact", "database", "503", "degraded"):
        assert claim in text, f"monitoring doc must document {claim!r}"


def test_log_level_claim_matches_appsettings() -> None:
    """NEXUS_LOG_LEVEL is the documented knob and INFO its observed default."""
    text = _text()
    assert "NEXUS_LOG_LEVEL" in text
    assert AppSettings(_env_file=None).nexus_log_level == "INFO"
    assert "INFO" in text


def test_mlflow_facts_match_the_tracking_module() -> None:
    """Store path and experiment name quoted in the doc come from the code."""
    text = _text()
    assert DEFAULT_DB_PATH.name in text  # mlflow.db
    assert DEFAULT_DB_PATH.parent == REPO_ROOT, "store is colocated at repo root"
    assert EXPERIMENT_NAME in text
    assert "model_version_comparison.md" in text


def test_honesty_section_pins_the_absent_stack() -> None:
    """Q3 scope: no new dependencies — the doc must say what is NOT there."""
    text = _text().lower()
    assert "/metrics" in text, "doc must state there is no metrics endpoint"
    assert "prometheus" in text, "doc must state there is no Prometheus"
    assert "evidently" in text and "deferred" in text
    assert "aws" in text, "the deferred aws/boto3 gate must stay documented"
    assert "adr-007" in text, "re-adding either dependency needs the fresh gate"
