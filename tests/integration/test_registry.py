"""Integration tests for nexus.tracking.model_registry (real Phase-4 evidence).

Backfills the four committed metrics JSONs into a throw-away SQLite store
**twice** (two observable training generations) and then exercises the
registry end to end, proving:

  1. every model has two versions, each tagged with run/bundle/evidence
     provenance and sourced from its run's frozen artefacts;
  2. the champion alias points at the latest version;
  3. re-registration is idempotent (run-id keyed);
  4. comparison of the two generations reports exact-float metrics —
     identical sources produce zero deltas and equal bundle digests;
  5. the generated report is byte-deterministic and the evidence files
     stay byte-identical (sha256 guard);
  6. artefacts never leak out of the temporary store (regression for the
     CWD-relative mlruns/ pollution fixed in Task 5.5).
"""

import hashlib
from pathlib import Path

import mlflow
import pytest

from nexus.evaluation.model_reports import SOURCE_FILES
from nexus.ml.churn import MODELS_DIR
from nexus.tracking.mlflow_tracking import configure_tracking, log_all_runs
from nexus.tracking.model_registry import (
    CHAMPION_ALIAS,
    TAG_BUNDLE_SHA,
    TAG_EVIDENCE_SHA,
    TAG_RUN_ID,
    build_report,
    compare_versions,
    register_versions,
    write_report,
)

SOURCE_PATHS = [MODELS_DIR / name for name in SOURCE_FILES.values()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Two logged generations of the real evidence + registered versions."""
    for path in SOURCE_PATHS:
        assert path.is_file(), f"missing metrics evidence: {path}"
    before = {path: _sha256(path) for path in SOURCE_PATHS}

    root = tmp_path_factory.mktemp("registry")
    db_path = root / "mlflow.db"
    artifact_location = root / "mlruns"
    log_all_runs(db_path=db_path, models_dir=MODELS_DIR,
                 artifact_location=artifact_location)  # generation 1
    log_all_runs(db_path=db_path, models_dir=MODELS_DIR,
                 artifact_location=artifact_location)  # generation 2
    registered = register_versions(db_path=db_path)
    report_path = write_report(db_path=db_path, report_path=root / "report.md")

    after = {path: _sha256(path) for path in SOURCE_PATHS}
    assert before == after, "metrics evidence files were modified"

    configure_tracking(db_path)
    return {
        "db_path": db_path,
        "root": root,
        "registered": registered,
        "report_path": report_path,
        "before": before,
    }


def _versions(model_name: str) -> list:
    client = mlflow.tracking.MlflowClient()
    return sorted(
        (
            client.get_model_version(model_name, s.version)
            for s in client.search_model_versions(f"name='{model_name}'")
        ),
        key=lambda item: int(item.version),
    )


def test_two_versions_per_model_with_full_provenance(registry: dict) -> None:
    for task_key in SOURCE_FILES:
        assert registry["registered"][task_key] == ["1", "2"], task_key
        versions = _versions(f"nexus-{task_key}")
        assert [str(v.version) for v in versions] == ["1", "2"]
        for version in versions:
            run_id = version.tags[TAG_RUN_ID]
            assert len(run_id) == 32
            assert len(version.tags[TAG_BUNDLE_SHA]) == 64
            assert len(version.tags[TAG_EVIDENCE_SHA]) == 64
            assert version.tags["nexus.task_key"] == task_key
            # version source = frozen artefact inside the tmp store
            source = Path(version.source)
            assert source.is_file()
            root = str(registry["root"].resolve()).replace("\\", "/")
            assert str(source.resolve()).replace("\\", "/").startswith(root)


def test_champion_alias_points_at_latest_version(registry: dict) -> None:
    client = mlflow.tracking.MlflowClient()
    for task_key in SOURCE_FILES:
        champion = client.get_model_version_by_alias(
            f"nexus-{task_key}", CHAMPION_ALIAS
        )
        assert str(champion.version) == "2", task_key


def test_reregistration_is_idempotent(registry: dict) -> None:
    again = register_versions(db_path=registry["db_path"])
    assert again == registry["registered"]
    for task_key in SOURCE_FILES:
        assert len(_versions(f"nexus-{task_key}")) == 2


def test_comparison_of_same_sources_reports_zero_deltas(registry: dict) -> None:
    """Both generations were logged from the same evidence files, so the
    exact-float comparison must find no metric delta and equal bundles."""
    for task_key in SOURCE_FILES:
        result = compare_versions(f"nexus-{task_key}", "1", "2")
        assert result["changed"] == 0, task_key
        assert result["identical"] == result["compared"] > 0
        assert not result["only_before"] and not result["only_after"]
        assert result["bundle_sha_a"] == result["bundle_sha_b"]


def test_report_is_deterministic_and_contains_every_model(registry: dict) -> None:
    text = registry["report_path"].read_text(encoding="utf-8")
    for task_key in SOURCE_FILES:
        assert f"## nexus-{task_key}" in text
        assert "No metric changed between the two versions." in text
    assert "## Registry overview" in text
    assert "## Notes" in text

    second = build_report(db_path=registry["db_path"])
    assert second == text  # byte-identical rebuild from the same store


def test_evidence_sources_stay_byte_identical(registry: dict) -> None:
    for path, digest in registry["before"].items():
        assert _sha256(path) == digest, f"evidence modified: {path.name}"


def test_no_artifacts_leak_into_the_repository_store(registry: dict) -> None:
    """Regression: with the Task-5.4 default (CWD-relative artifact root)
    these tests wrote orphan run dirs into the project's mlruns/. Every
    artefact of the tmp store must live under the tmp directory instead."""
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("nexus-model-training")
    root = str(registry["root"].resolve()).replace("\\", "/")
    assert root in experiment.artifact_location.replace("\\", "/")
    for task_key in SOURCE_FILES:
        for version in _versions(f"nexus-{task_key}"):
            source = str(Path(version.source).resolve()).replace("\\", "/")
            assert source.startswith(root), source
