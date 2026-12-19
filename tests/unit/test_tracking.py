"""Unit tests for nexus.tracking.mlflow_tracking (local SQLite store).

Contracts:
  1. param/metric splitting — strings/bools at depth <= 2 become params,
     every numeric leaf becomes a metric, noisy text lists stay out;
  2. key sanitisation to MLflow's charset;
  3. runs are readable back with EXACT source floats (no rounding);
  4. evidence files stay byte-identical (sha256 guard).
"""

import hashlib
import json
from pathlib import Path

import mlflow

from nexus.tracking.mlflow_tracking import (
    EXPERIMENT_NAME,
    _safe_key,
    configure_tracking,
    log_all_runs,
    log_evidence_run,
    split_params_metrics,
)


def _payload() -> dict:
    return {
        "task": "synthetic_task",
        "best_model": "m1",
        "config": {"snapshot": "2018-06-01", "seed": 42, "flag": True},
        "deep": {"level1": {"level2": "hidden"}},
        "limitations": ["limitation text"],
        "feature_names": ["f1", "f2"],
        "candidates": {"m1": {"test": {"ap": 0.5, "auc": 0.6}}},
        "matrix": [[1, 2], [3, 4]],
        "nothing": None,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------- splitting
def test_split_params_depth_and_exclusions() -> None:
    params, metrics = split_params_metrics(_payload())

    # params: top-level and depth-2 strings/bools only
    assert params["task"] == "synthetic_task"
    assert params["best_model"] == "m1"
    assert params["config.snapshot"] == "2018-06-01"
    assert params["config.flag"] == "True"
    # depth-3 string must NOT become a param
    assert not any("level2" in key for key in params)
    # excluded noisy roots stay out even at shallow depth
    assert not any(key.startswith("limitations") for key in params)
    assert not any(key.startswith("feature_names") for key in params)

    # metrics: every numeric leaf, any depth, lists indexed
    assert metrics["config.seed"] == 42.0
    assert metrics["candidates.m1.test.ap"] == 0.5
    assert metrics["candidates.m1.test.auc"] == 0.6
    assert metrics[_safe_key("matrix[0][0]")] == 1.0
    assert metrics[_safe_key("matrix[1][1]")] == 4.0

    # None and hidden strings appear nowhere
    assert not any("nothing" in key for key in params | metrics)
    assert len(metrics) == 7


def test_split_handles_empty_payload() -> None:
    params, metrics = split_params_metrics({})
    assert params == {} and metrics == {}


def test_safe_key_sanitises_brackets_and_is_deterministic() -> None:
    key = _safe_key("combined.deciles[0].mean_score")
    assert "[" not in key and "]" not in key
    assert key == "combined.deciles_0_.mean_score"
    assert _safe_key(key) == key  # idempotent
    assert len(_safe_key("x" * 500)) <= 250


# ---------------------------------------------------------------- configure
def test_configure_tracking_uses_sqlite(tmp_path: Path) -> None:
    uri = configure_tracking(tmp_path / "mlflow.db")
    assert uri.startswith("sqlite:///")
    assert mlflow.get_tracking_uri() == uri
    assert mlflow.get_experiment_by_name(EXPERIMENT_NAME) is not None
    assert (tmp_path / "mlflow.db").is_file()


# ------------------------------------------------------------ log roundtrip
def test_log_evidence_run_roundtrip(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = _payload()
    model_file = tmp_path / "synthetic.joblib"
    model_file.write_bytes(b"fake model bytes")
    payload["artifacts"] = {
        "model_path": str(model_file),
        "metrics_path": str(models_dir / "churn_metrics.json"),
    }
    source = models_dir / "churn_metrics.json"
    source.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    before = _sha256(source)

    configure_tracking(tmp_path / "mlflow.db")
    run_id = log_evidence_run("churn", payload, models_dir)

    run = mlflow.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["best_model"] == "m1"
    # exact float round-trip: no rounding anywhere
    assert run.data.metrics["candidates.m1.test.ap"] == 0.5
    assert run.data.tags["task"] == "synthetic_task"
    assert run.data.tags["evidence"] == "models/churn_metrics.json"

    from urllib.parse import urlparse
    from urllib.request import url2pathname

    art_dir = Path(url2pathname(urlparse(run.info.artifact_uri).path))
    logged = sorted(p.name for p in art_dir.iterdir())
    assert logged == ["churn_metrics.json", "synthetic.joblib"]
    assert _sha256(source) == before  # evidence untouched


def test_log_evidence_run_skips_missing_artefacts(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = _payload()
    payload["artifacts"] = {"model_path": str(tmp_path / "absent.joblib")}
    (models_dir / "churn_metrics.json").write_text(
        json.dumps(payload, allow_nan=False), encoding="utf-8"
    )
    configure_tracking(tmp_path / "mlflow.db")
    run_id = log_evidence_run("churn", payload, models_dir)  # must not raise
    run = mlflow.get_run(run_id)
    assert run.info.status == "FINISHED"


def test_log_all_runs_logs_four_and_is_read_only(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    files = {
        "churn_metrics.json": _payload(),
        "clv_metrics.json": _payload(),
        "forecast_metrics.json": _payload(),
        "rfm_segments.json": _payload(),
    }
    for name, payload in files.items():
        (models_dir / name).write_text(
            json.dumps(payload, allow_nan=False), encoding="utf-8"
        )
    before = {name: _sha256(models_dir / name) for name in files}

    run_ids = log_all_runs(db_path=tmp_path / "mlflow.db", models_dir=models_dir)
    assert sorted(run_ids) == ["churn", "clv", "forecast", "rfm"]
    assert all(len(run_id) == 32 for run_id in run_ids.values())

    after = {name: _sha256(models_dir / name) for name in files}
    assert before == after, "evidence files were modified"

    df = mlflow.search_runs()
    name_col = "tags.mlflow.runName"
    assert name_col in df.columns
    assert sorted(df[name_col].tolist()) == ["churn", "clv", "forecast", "rfm"]
    assert set(df["status"]) == {"FINISHED"}


def test_payload_without_numerics_logs_cleanly(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = {"task": "no_numbers", "note": "text only"}
    (models_dir / "churn_metrics.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    configure_tracking(tmp_path / "mlflow.db")
    run_id = log_evidence_run("churn", payload, models_dir)  # no metrics logged
    run = mlflow.get_run(run_id)
    assert run.data.metrics == {}
    assert run.data.params["note"] == "text only"
