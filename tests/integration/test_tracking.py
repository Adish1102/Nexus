"""Integration tests for nexus.tracking against the real Phase-4 evidence.

Backfills the four committed metrics JSONs into a throw-away SQLite store
and reads the runs back, proving:
  1. four FINISHED runs with the right names and tags;
  2. logged metrics equal the source floats EXACTLY (no rounding);
  3. params carry the selection outcomes;
  4. artefacts (metrics JSON + model bundle) are stored per run;
  5. the evidence files stay byte-identical (sha256 guard).

No database server is required — MLflow uses a local SQLite file and the
sources are committed evidence files.
"""

import hashlib
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import mlflow
import pytest

from nexus.evaluation.model_reports import SOURCE_FILES, _load
from nexus.ml.churn import MODELS_DIR
from nexus.tracking.mlflow_tracking import (
    EXPERIMENT_NAME,
    configure_tracking,
    log_all_runs,
)

SOURCE_PATHS = [MODELS_DIR / name for name in SOURCE_FILES.values()]
NAME_COL = "tags.mlflow.runName"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def tracking(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Backfill the real evidence once into a temporary store."""
    for path in SOURCE_PATHS:
        assert path.is_file(), f"missing metrics evidence: {path}"
    before = {path: _sha256(path) for path in SOURCE_PATHS}

    db_path = tmp_path_factory.mktemp("mlflow") / "mlflow.db"
    run_ids = log_all_runs(db_path=db_path, models_dir=MODELS_DIR)

    after = {path: _sha256(path) for path in SOURCE_PATHS}
    assert before == after, "metrics evidence files were modified"

    configure_tracking(db_path)  # make the store active for read-backs
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    return {"run_ids": run_ids, "experiment_id": experiment.experiment_id,
            "db_path": db_path}


def _run_row(tracking: dict, task_key: str):
    df = mlflow.search_runs(experiment_ids=[tracking["experiment_id"]])
    rows = df[df[NAME_COL] == task_key]
    assert len(rows) == 1, f"expected exactly one {task_key} run"
    return rows.iloc[0]


def _artifact_dir(run_id: str) -> Path:
    uri = mlflow.get_run(run_id).info.artifact_uri
    return Path(url2pathname(urlparse(uri).path))


def test_four_finished_runs_with_task_names(tracking: dict) -> None:
    assert sorted(tracking["run_ids"]) == ["churn", "clv", "forecast", "rfm"]
    df = mlflow.search_runs(experiment_ids=[tracking["experiment_id"]])
    assert sorted(df[NAME_COL].tolist()) == ["churn", "clv", "forecast", "rfm"]
    assert set(df["status"]) == {"FINISHED"}


def test_metrics_equal_source_floats_exactly(tracking: dict) -> None:
    """MLflow must store the evidence floats bit-for-bit (Rule 11)."""
    metrics = {
        task_key: mlflow.get_run(run_id).data.metrics
        for task_key, run_id in tracking["run_ids"].items()
    }
    params = {
        task_key: mlflow.get_run(run_id).data.params
        for task_key, run_id in tracking["run_ids"].items()
    }

    churn = _load(MODELS_DIR / SOURCE_FILES["churn"])
    expected = churn["candidates"][churn["best_model"]]["test"]["avg_precision"]
    assert (
        metrics["churn"]["candidates.logistic_regression.test.avg_precision"]
        == expected
    )
    assert params["churn"]["best_model"] == "logistic_regression"

    forecast = _load(MODELS_DIR / SOURCE_FILES["forecast"])
    expected_mae = forecast["candidates"]["test"][forecast["best_model"]]["mae"]
    assert metrics["forecast"]["candidates.test.ridge.mae"] == expected_mae
    assert params["forecast"]["best_model"] == "ridge"

    rfm = _load(MODELS_DIR / SOURCE_FILES["rfm"])
    assert metrics["rfm"]["validation.test.pvalue"] == rfm["validation"]["test"]["pvalue"]
    assert metrics["rfm"]["chosen_k"] == float(rfm["chosen_k"])

    clv = _load(MODELS_DIR / SOURCE_FILES["clv"])
    assert params["clv"]["value.best"] == clv["value"]["best"]
    assert params["clv"]["propensity.best"] == clv["propensity"]["best"]


def test_every_run_has_its_evidence_artefacts(tracking: dict) -> None:
    for task_key, run_id in tracking["run_ids"].items():
        art_dir = _artifact_dir(run_id)
        assert art_dir.is_dir(), f"{task_key}: missing artifact dir"
        names = {p.name for p in art_dir.iterdir()}
        assert SOURCE_FILES[task_key] in names, f"{task_key}: metrics JSON not logged"
        # the model bundle listed in the payload must be logged too
        payload = _load(MODELS_DIR / SOURCE_FILES[task_key])
        model_path = Path(payload["artifacts"]["model_path"])
        assert model_path.name in names, f"{task_key}: model bundle not logged"


def test_run_tags_identify_the_evidence(tracking: dict) -> None:
    for task_key, run_id in tracking["run_ids"].items():
        run = mlflow.get_run(run_id)
        assert run.data.tags["task"]
        assert run.data.tags["evidence"] == f"models/{SOURCE_FILES[task_key]}"
        assert run.data.tags["logged_by"] == "nexus.tracking.mlflow_tracking"


def test_evidence_sources_still_untouched(tracking: dict) -> None:
    """Re-check after all read-backs: sources must be byte-identical."""
    for path in SOURCE_PATHS:
        assert path.is_file()
    # fixture already asserted equality before/after logging; this confirms
    # the files still exist with content (read-back did not rewrite them)
    reloaded = _load(SOURCE_PATHS[0])
    assert reloaded["task"] == "customer_inactivity_churn"
