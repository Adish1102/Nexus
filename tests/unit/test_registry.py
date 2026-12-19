"""Unit tests for nexus.tracking.model_registry (local SQLite store).

Contracts:
  1. direction heuristic — name conventions only, silent when unknown;
  2. metric-map comparison — exact floats, verdicts, key-set differences;
  3. artifact location — a fresh store colocates artefacts with its own
     DB file, never the CWD-relative `mlruns/` (Task 5.4 hygiene fix);
  4. registration — idempotent per run id, champion alias on the latest
     version, provenance tags carry sha256 digests;
  5. runs without a model bundle never produce a version (no crash).
"""

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import mlflow
import pytest
from mlflow.exceptions import MlflowException

from nexus.evaluation.model_reports import SOURCE_FILES
from nexus.tracking.mlflow_tracking import (
    EXPERIMENT_NAME,
    configure_tracking,
    log_evidence_run,
)
from nexus.tracking.model_registry import (
    CHAMPION_ALIAS,
    TAG_BUNDLE_SHA,
    TAG_EVIDENCE_SHA,
    TAG_RUN_ID,
    _direction,
    compare_metric_maps,
    compare_versions,
    register_versions,
)


def _payload(ap: float = 0.5) -> dict:
    return {
        "task": "synthetic_task",
        "best_model": "m1",
        "candidates": {"m1": {"test": {"avg_precision": ap, "rmse": 1.25}}},
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _store_with_runs(tmp_path: Path, aps: tuple[float, ...]) -> tuple[Path, list[str]]:
    """Fresh store + one logged 'churn' run per value in aps.

    Returns (db_path, run_ids in logging order).
    """
    db_path = tmp_path / "mlflow.db"
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    bundle = tmp_path / "churn_model.joblib"
    bundle.write_bytes(b"fake model bytes")
    run_ids: list[str] = []
    for ap in aps:
        payload = _payload(ap)
        payload["artifacts"] = {"model_path": str(bundle)}
        source = models_dir / SOURCE_FILES["churn"]
        source.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        configure_tracking(db_path, artifact_location=tmp_path / "mlruns")
        run_ids.append(log_evidence_run("churn", payload, models_dir))
    return db_path, run_ids


def _artifact_dir(run_id: str) -> Path:
    uri = mlflow.get_run(run_id).info.artifact_uri
    return Path(url2pathname(urlparse(uri).path))


def _version_of(client, model_name: str, run_id: str) -> str:
    """Version number whose provenance tag points at this run."""
    for summary in client.search_model_versions(f"name='{model_name}'"):
        full = client.get_model_version(model_name, summary.version)
        if full.tags.get(TAG_RUN_ID) == run_id:
            return str(full.version)
    raise AssertionError(f"no version registered for run {run_id}")


# ------------------------------------------------------------- direction
def test_direction_follows_name_conventions_only() -> None:
    assert _direction("candidates.test.ridge.rmse") == "lower"
    assert _direction("candidates.m1.test.avg_precision") == "higher"
    assert _direction("validation.test.pvalue") is None
    assert _direction("chosen_k") is None
    # lower-convention wins when both patterns appear (documented precedence)
    assert _direction("rmse_score") == "lower"


# -------------------------------------------------------------- compare
def test_compare_metric_maps_is_exact_and_classified() -> None:
    before = {
        "a.avg_precision": 0.5,
        "b.rmse": 1.0,
        "c.pvalue": 0.01,
        "gone": 1.0,
    }
    after = {
        "a.avg_precision": 0.7,
        "b.rmse": 0.9,
        "c.pvalue": 0.02,
        "new": 2.0,
    }

    result = compare_metric_maps(before, after)
    assert result["compared"] == 3
    assert result["changed"] == 3
    assert result["identical"] == 0
    assert result["only_before"] == ["gone"]
    assert result["only_after"] == ["new"]

    rows = {row["key"]: row for row in result["rows"]}
    assert rows["a.avg_precision"]["delta"] == 0.7 - 0.5  # exact, no rounding
    assert rows["a.avg_precision"]["verdict"] == "improved"
    assert rows["b.rmse"]["delta"] == 0.9 - 1.0
    assert rows["b.rmse"]["verdict"] == "improved"  # lower is better
    assert rows["c.pvalue"]["verdict"] == "changed"  # direction unknown


def test_compare_metric_maps_counts_unchanged() -> None:
    result = compare_metric_maps({"x": 1.0, "y": 2.0}, {"x": 1.0, "y": 3.0})
    assert result["compared"] == 2
    assert result["identical"] == 1
    assert result["changed"] == 1
    assert result["rows"][0]["verdict"] == "unchanged"


# ---------------------------------------------------- artifact location
def test_fresh_store_colocates_artifacts_with_its_db(tmp_path: Path) -> None:
    """Regression: tmp stores must not write into the repo's mlruns/."""
    db_path = tmp_path / "sub" / "mlflow.db"
    configure_tracking(db_path)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    location = experiment.artifact_location
    assert location.startswith("file:")
    tmp_str = str(tmp_path.resolve()).replace("\\", "/")
    assert tmp_str in location.replace("\\", "/")

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = _payload()
    payload["artifacts"] = {"model_path": str(tmp_path / "m.joblib")}
    (tmp_path / "m.joblib").write_bytes(b"x")
    (models_dir / SOURCE_FILES["churn"]).write_text(
        json.dumps(payload, allow_nan=False), encoding="utf-8"
    )
    run_id = log_evidence_run("churn", payload, models_dir)
    art_dir = _artifact_dir(run_id)
    assert str(art_dir).replace("\\", "/").startswith(
        str(tmp_path.resolve()).replace("\\", "/")
    )


def test_existing_experiment_keeps_its_location(tmp_path: Path) -> None:
    """Backward compat: an already-created store is never relocated."""
    db_path = tmp_path / "mlflow.db"
    configure_tracking(db_path, artifact_location=tmp_path / "first")
    first = mlflow.get_experiment_by_name(EXPERIMENT_NAME).artifact_location
    configure_tracking(db_path, artifact_location=tmp_path / "second")
    second = mlflow.get_experiment_by_name(EXPERIMENT_NAME).artifact_location
    assert first == second


# ------------------------------------------------------------ register
def test_register_versions_is_idempotent_with_champion_alias(
    tmp_path: Path,
) -> None:
    db_path, run_ids = _store_with_runs(tmp_path, aps=(0.5,))

    first = register_versions(db_path=db_path)
    second = register_versions(db_path=db_path)
    assert first["churn"] == ["1"]
    assert second == first  # re-registration adds nothing

    client = mlflow.tracking.MlflowClient()
    version = client.get_model_version_by_alias("nexus-churn", CHAMPION_ALIAS)
    assert str(version.version) == "1"
    assert version.tags[TAG_RUN_ID] == run_ids[0]
    assert len(version.tags[TAG_BUNDLE_SHA]) == 64
    assert len(version.tags[TAG_EVIDENCE_SHA]) == 64
    # tasks without runs stay unregistered (no empty models)
    assert first["clv"] == [] and first["forecast"] == [] and first["rfm"] == []


def test_champion_alias_points_at_the_latest_version(tmp_path: Path) -> None:
    db_path, run_ids = _store_with_runs(tmp_path, aps=(0.5, 0.7))
    registered = register_versions(db_path=db_path)
    assert registered["churn"] == ["1", "2"]

    client = mlflow.tracking.MlflowClient()
    champion = client.get_model_version_by_alias("nexus-churn", CHAMPION_ALIAS)
    assert str(champion.version) == "2"
    # both versions' sources are the runs' frozen artefacts, not the
    # working tree (which every retrain overwrites)
    for run_id in run_ids:
        version = client.get_model_version(
            "nexus-churn", _version_of(client, "nexus-churn", run_id)
        )
        assert Path(version.source).is_file()
        assert str(tmp_path.resolve()).replace("\\", "/") in version.source.replace(
            "\\", "/"
        )


def test_compare_versions_reads_exact_run_metrics(tmp_path: Path) -> None:
    db_path, run_ids = _store_with_runs(tmp_path, aps=(0.5, 0.7))
    register_versions(db_path=db_path)

    client = mlflow.tracking.MlflowClient()
    v_first = _version_of(client, "nexus-churn", run_ids[0])
    v_second = _version_of(client, "nexus-churn", run_ids[1])
    result = compare_versions("nexus-churn", v_first, v_second)

    rows = {row["key"]: row for row in result["rows"]}
    row = rows["candidates.m1.test.avg_precision"]
    assert row["a"] == 0.5 and row["b"] == 0.7
    assert row["delta"] == 0.7 - 0.5
    assert row["verdict"] == "improved"
    assert len(result["bundle_sha_a"]) == 64
    assert result["bundle_sha_a"] == result["bundle_sha_b"]  # same bundle file


def test_register_skips_runs_without_a_model_bundle(tmp_path: Path) -> None:
    db_path = tmp_path / "mlflow.db"
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = {"task": "no_bundle"}  # no artifacts block at all
    (models_dir / SOURCE_FILES["churn"]).write_text(
        json.dumps(payload, allow_nan=False), encoding="utf-8"
    )
    configure_tracking(db_path, artifact_location=tmp_path / "mlruns")
    log_evidence_run("churn", payload, models_dir)

    registered = register_versions(db_path=db_path)
    assert registered["churn"] == []  # logged run, but no version


def test_unknown_model_version_raises(tmp_path: Path) -> None:
    db_path, _ = _store_with_runs(tmp_path, aps=(0.5,))
    register_versions(db_path=db_path)
    with pytest.raises(MlflowException):
        compare_versions("nexus-churn", 1, 99)
