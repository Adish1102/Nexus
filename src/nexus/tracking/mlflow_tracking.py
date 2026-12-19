"""Task 5.4 — MLflow experiment tracking (artefact-sync pattern).

Logs the four Phase-4 training outcomes as MLflow runs in a **local
SQLite store** (``mlflow.db``, gitignored — no server, ADR-007/ADR-029).
MLflow 3.18 refuses the legacy filesystem store by default (observed
``MlflowException``: "in maintenance mode"), so the database backend is
used; run artefacts are stored under ``mlruns/`` (also gitignored).

Design: *artefact-sync* — runs are derived from the committed metrics
JSONs (the single source of truth), so no Phase-4 training code changes
(Rule 2) and no metric is recomputed (Rule 11): MLflow mirrors the
evidence, it does not replace it.

Mapping:
  * **params** — string/bool leaves at depth <= 2 (configs, selections,
    narrative notes), excluding noisy text lists (limitations,
    feature_names, ...);
  * **metrics** — every numeric leaf at any depth as dotted/indexed keys,
    sanitised to MLflow's key charset (no rounding: exact source floats);
  * **artefacts** — the metrics JSON itself plus every existing file
    listed in its ``artifacts`` block (model bundle, task report).

``mlruns/`` is an append-only log store: runs carry MLflow's own ids and
timestamps. That is inherent to a tracking database and does not affect
the no-timestamp determinism rule that governs our committed artefacts.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import mlflow

from nexus.evaluation.model_reports import SOURCE_FILES, _load
from nexus.ml.churn import MODELS_DIR

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = REPO_ROOT / "mlflow.db"
EXPERIMENT_NAME = "nexus-model-training"

# shallow string/bool leaves become params; noisy text lists stay out
MAX_PARAM_DEPTH = 2
PARAM_EXCLUDED_ROOTS = frozenset(
    {
        "limitations",
        "feature_names",
        "state_categories_train_only",
        "assumptions",
        "notes",
        "sample_sizes",
    }
)
_UNSAFE_KEY_CHARS = re.compile(r"[^A-Za-z0-9_.\-/ ]")


def _safe_key(key: str) -> str:
    """Sanitise a dotted/indexed path to MLflow's key charset."""
    cleaned = _UNSAFE_KEY_CHARS.sub("_", key)
    return cleaned[:250] or "key"


def _root_key(path: str) -> str:
    return path.split(".", 1)[0].split("[", 1)[0]


def split_params_metrics(
    payload: dict[str, Any],
) -> tuple[dict[str, str], dict[str, float]]:
    """Split one metrics JSON into MLflow params (str/bool, depth <= 2)
    and metrics (all numeric leaves at any depth)."""
    params: dict[str, str] = {}
    metrics: dict[str, float] = {}

    def walk(obj: Any, path: str, depth: int) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                child = f"{path}.{key}" if path else str(key)
                walk(value, child, depth + 1)
        elif isinstance(obj, list):
            for index, value in enumerate(obj):
                walk(value, f"{path}[{index}]", depth + 1)
        elif isinstance(obj, bool):  # before int: bool subclasses int
            if depth <= MAX_PARAM_DEPTH and _root_key(path) not in PARAM_EXCLUDED_ROOTS:
                params[_safe_key(path)] = str(obj)
        elif isinstance(obj, (int, float)):
            metrics[_safe_key(path)] = float(obj)
        elif isinstance(obj, str):
            if depth <= MAX_PARAM_DEPTH and _root_key(path) not in PARAM_EXCLUDED_ROOTS:
                params[_safe_key(path)] = obj
        # None and any other type are skipped

    walk(payload, "", 0)
    return params, metrics


def configure_tracking(
    db_path: Path = DEFAULT_DB_PATH,
    artifact_location: str | Path | None = None,
) -> str:
    """Point MLflow at a local SQLite store and select the experiment.

    When the experiment does not exist yet it is created with an explicit
    artifact location. MLflow's own default for a SQL store is the
    *CWD-relative* ``mlruns/<experiment_id>``, which silently wrote test
    artefacts into the repository store whenever the DB lived in a
    temporary directory (observed: orphan run dirs under ``mlruns/1/``).
    The default here therefore colocates artefacts with the store file
    (``<db dir>/mlruns``); the repository store is unaffected because its
    experiment already exists. ``artifact_location`` overrides it, and
    only applies at experiment creation (MLflow locations are immutable).
    """
    db_path = Path(db_path).resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        location = (
            Path(artifact_location).resolve()
            if artifact_location is not None
            else db_path.parent / "mlruns"
        )
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=location.as_uri())
    # always activate by name: create_experiment does not, and the fluent
    # layer's active-experiment id is global state that survives a tracking
    # URI change (a stale id would silently log into the wrong experiment)
    mlflow.set_experiment(EXPERIMENT_NAME)
    return uri


def log_evidence_run(
    task_key: str,
    payload: dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> str:
    """Log one metrics JSON as an MLflow run. Requires configure_tracking()
    to have been called first (MLflow's global-idiom). Returns the run id."""
    params, metrics = split_params_metrics(payload)
    with mlflow.start_run(run_name=task_key) as active_run:
        if params:
            mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        mlflow.set_tag("task", str(payload.get("task", task_key)))
        mlflow.set_tag("evidence", f"models/{SOURCE_FILES[task_key]}")
        mlflow.set_tag("logged_by", "nexus.tracking.mlflow_tracking")

        seen: set[Path] = set()
        candidates = [models_dir / SOURCE_FILES[task_key]]
        artefacts = payload.get("artifacts", {})
        if isinstance(artefacts, dict):
            candidates += [
                Path(value)
                for value in artefacts.values()
                if isinstance(value, str)
            ]
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if resolved.is_file():
                mlflow.log_artifact(str(resolved))
            else:
                logger.warning("artefact missing, skipped: %s", resolved)
        run_id = active_run.info.run_id
    logger.info("logged %s -> run %s", task_key, run_id)
    return run_id


def log_all_runs(
    db_path: Path = DEFAULT_DB_PATH,
    models_dir: Path = MODELS_DIR,
    artifact_location: str | Path | None = None,
) -> dict[str, str]:
    """Configure tracking and log all four evidence JSONs as runs."""
    uri = configure_tracking(db_path, artifact_location=artifact_location)
    run_ids: dict[str, str] = {}
    for task_key, filename in SOURCE_FILES.items():
        payload = _load(models_dir / filename)
        run_ids[task_key] = log_evidence_run(task_key, payload, models_dir)
    logger.info("tracking store: %s (%d runs)", uri, len(run_ids))
    return run_ids


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_ids = log_all_runs()
    for task_key, run_id in run_ids.items():
        logger.info("run %s: %s", task_key, run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
