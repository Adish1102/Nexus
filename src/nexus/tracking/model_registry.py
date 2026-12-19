"""Task 5.5 — model version management + comparison (MLflow Model Registry).

Runs the Model Registry against the same local SQLite store as Task 5.4
(ADR-029): registry tables live in ``mlflow.db``, so no server is needed.
Observed on MLflow 3.18.1:

  * ``mlflow.register_model("runs:/...")`` **fails** for raw joblib
    artefacts (it requires MLflow-logged models), so versions are created
    with ``create_model_version(source=<run artefact file>)`` — the file
    already frozen under ``mlruns/`` by the Task-5.4 run;
  * aliases work (``set_registered_model_alias``), so the current
    champion is addressable as ``models:/nexus-<task>@champion``.

Design (Rule 11 — nothing is recomputed):
  * a **version** is one logged run: bundle + evidence JSON are read from
    that run's own artefact directory, so the version source is immutable
    even though ``models/*.joblib`` is overwritten by every retrain;
  * provenance is stored as version tags (run id, bundle sha256, evidence
    sha256); registration is idempotent on the run id;
  * **comparison** reads both versions' metrics back from their runs and
    reports exact-float deltas; the improved/regressed verdict uses a
    documented metric-name direction heuristic and stays silent when the
    direction is unknown (no invented interpretations).

Output: ``docs/model_version_comparison.md`` — deterministic Markdown
(no timestamps; same store state produces byte-identical bytes).
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from nexus.evaluation.model_reports import SOURCE_FILES, _f, _load
from nexus.explainability.shap_explain import _table
from nexus.tracking.mlflow_tracking import (
    DEFAULT_DB_PATH,
    EXPERIMENT_NAME,
    configure_tracking,
)

logger = logging.getLogger(__name__)

REPORT_PATH = Path(__file__).resolve().parents[3] / "docs" / "model_version_comparison.md"

MODEL_PREFIX = "nexus-"
CHAMPION_ALIAS = "champion"

TAG_RUN_ID = "nexus.run_id"
TAG_TASK = "nexus.task_key"
TAG_BUNDLE_SHA = "nexus.bundle_sha256"
TAG_EVIDENCE_SHA = "nexus.evidence_sha256"

# direction heuristic: name conventions only (documented in the report)
LOWER_IS_BETTER = ("rmse", "mae", "mse", "mape", "mad", "medae", "loss", "error")
HIGHER_IS_BETTER = (
    "avg_precision",
    "average_precision",
    "accuracy",
    "roc_auc",
    "auc",
    "f1",
    "precision",
    "recall",
    "r2",
    "silhouette",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _direction(metric_key: str) -> str | None:
    """'lower' / 'higher' from name conventions, None when unspecified."""
    key = metric_key.lower()
    if any(pattern in key for pattern in LOWER_IS_BETTER):
        return "lower"
    if any(pattern in key for pattern in HIGHER_IS_BETTER):
        return "higher"
    return None


def compare_metric_maps(
    before: dict[str, float], after: dict[str, float]
) -> dict[str, Any]:
    """Exact-float comparison of two metric snapshots (pure, no I/O)."""
    common = sorted(set(before) & set(after))
    rows: list[dict[str, Any]] = []
    changed = 0
    for key in common:
        value_a, value_b = before[key], after[key]
        delta = value_b - value_a
        direction = _direction(key)
        if delta == 0.0:
            verdict = "unchanged"
        elif direction is None:
            verdict = "changed"
        elif direction == "higher":
            verdict = "improved" if delta > 0 else "regressed"
        else:
            verdict = "improved" if delta < 0 else "regressed"
        if delta != 0.0:
            changed += 1
        rows.append(
            {
                "key": key,
                "a": value_a,
                "b": value_b,
                "delta": delta,
                "direction": direction,
                "verdict": verdict,
            }
        )
    return {
        "rows": rows,
        "compared": len(common),
        "changed": changed,
        "identical": len(common) - changed,
        "only_before": sorted(set(before) - set(after)),
        "only_after": sorted(set(after) - set(before)),
    }


# ------------------------------------------------------------- registration
def _artifact_dir(run: Any) -> Path:
    return Path(url2pathname(urlparse(run.info.artifact_uri).path))


def _registered_version(client: MlflowClient, name: str, version: str) -> Any:
    """Fetch a version with its tags (search does not always populate)."""
    return client.get_model_version(name, version)


def _existing_run_ids(client: MlflowClient, name: str) -> set[str]:
    ids: set[str] = set()
    try:
        summaries = client.search_model_versions(f"name='{name}'")
    except MlflowException:
        return ids
    for summary in summaries:
        full = _registered_version(client, name, summary.version)
        run_id = full.tags.get(TAG_RUN_ID)
        if run_id:
            ids.add(run_id)
    return ids


def register_versions(db_path: Path = DEFAULT_DB_PATH) -> dict[str, list[str]]:
    """Register every logged evidence run as a model version (idempotent).

    Returns ``{task_key: [version numbers in registration order]}``.
    A run is registered at most once (tagged with its run id); the
    ``champion`` alias always points at the highest version number.
    """
    configure_tracking(db_path)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise MlflowException(f"experiment {EXPERIMENT_NAME!r} not found")

    registered: dict[str, list[str]] = {}
    for task_key, source_name in SOURCE_FILES.items():
        model_name = MODEL_PREFIX + task_key
        runs = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.mlflow.runName = '{task_key}'",
            order_by=["attributes.start_time ASC"],
        )
        already = _existing_run_ids(client, model_name)
        for run in runs:
            if run.info.run_id in already:
                continue
            art_dir = _artifact_dir(run)
            evidence_file = art_dir / source_name
            if not evidence_file.is_file():
                logger.warning("%s: evidence missing, skipped: %s", task_key, evidence_file)
                continue
            payload = _load(evidence_file)  # NaN-refusing (project rule)
            model_ref = payload.get("artifacts", {}).get("model_path")
            bundle_name = Path(str(model_ref)).name if model_ref else ""
            bundle_file = art_dir / bundle_name
            if not bundle_name or not bundle_file.is_file():
                logger.warning("%s: bundle missing in %s, skipped", task_key, art_dir)
                continue
            try:
                client.get_registered_model(model_name)
            except MlflowException:
                client.create_registered_model(model_name)
            version = client.create_model_version(
                name=model_name, source=str(bundle_file)
            )
            client.set_model_version_tag(model_name, version.version, TAG_RUN_ID, run.info.run_id)
            client.set_model_version_tag(model_name, version.version, TAG_TASK, task_key)
            client.set_model_version_tag(
                model_name, version.version, TAG_BUNDLE_SHA, _sha256(bundle_file)
            )
            client.set_model_version_tag(
                model_name, version.version, TAG_EVIDENCE_SHA, _sha256(evidence_file)
            )
            logger.info(
                "registered %s v%s from run %s",
                model_name,
                version.version,
                run.info.run_id[:8],
            )

        versions = sorted(
            (str(v.version) for v in client.search_model_versions(f"name='{model_name}'")),
            key=int,
        )
        if versions:
            client.set_registered_model_alias(model_name, CHAMPION_ALIAS, versions[-1])
        registered[task_key] = versions
    return registered


# --------------------------------------------------------------- comparison
def compare_versions(
    model_name: str, version_a: str | int, version_b: str | int
) -> dict[str, Any]:
    """Compare two registered versions via their runs' logged metrics."""
    client = MlflowClient()
    va = _registered_version(client, model_name, str(version_a))
    vb = _registered_version(client, model_name, str(version_b))
    run_a = client.get_run(va.tags[TAG_RUN_ID]).data.metrics
    run_b = client.get_run(vb.tags[TAG_RUN_ID]).data.metrics

    result = compare_metric_maps(run_a, run_b)
    result.update(
        {
            "model": model_name,
            "version_a": str(version_a),
            "version_b": str(version_b),
            "run_a": va.tags.get(TAG_RUN_ID, ""),
            "run_b": vb.tags.get(TAG_RUN_ID, ""),
            "bundle_a": va.source,
            "bundle_b": vb.source,
        }
    )
    source_a, source_b = Path(va.source), Path(vb.source)
    result["bundle_sha_a"] = _sha256(source_a) if source_a.is_file() else None
    result["bundle_sha_b"] = _sha256(source_b) if source_b.is_file() else None
    return result


def _short(sha: str | None) -> str:
    return sha[:16] if sha else "unavailable"


def _version_table(client: MlflowClient, model_name: str) -> list[str]:
    return _table(
        ["version", "run", "bundle sha256", "evidence sha256"],
        [
            [
                v.version,
                v.tags.get(TAG_RUN_ID, "?")[:8],
                _short(v.tags.get(TAG_BUNDLE_SHA)),
                _short(v.tags.get(TAG_EVIDENCE_SHA)),
            ]
            for v in sorted(
                (
                    _registered_version(client, model_name, s.version)
                    for s in client.search_model_versions(f"name='{model_name}'")
                ),
                key=lambda item: int(item.version),
            )
        ],
    )


def _comparison_section(comparison: dict[str, Any]) -> list[str]:
    lines = [
        f"### Version {comparison['version_a']} → {comparison['version_b']}",
        "",
        (
            f"- metrics compared: {comparison['compared']} · "
            f"identical: {comparison['identical']} · changed: {comparison['changed']}"
        ),
    ]
    sha_a, sha_b = comparison["bundle_sha_a"], comparison["bundle_sha_b"]
    if sha_a and sha_b and sha_a == sha_b:
        lines.append(f"- bundle bytes: identical (`{_short(sha_a)}`)")
    else:
        lines.append(
            f"- bundle bytes: differ (`{_short(sha_a)}` vs `{_short(sha_b)}`)"
        )
    if comparison["only_before"] or comparison["only_after"]:
        lines.append(
            f"- keys only in one version: {len(comparison['only_before'])} / "
            f"{len(comparison['only_after'])}"
        )
    lines.append("")
    changed_rows = [row for row in comparison["rows"] if row["delta"] != 0.0]
    if not changed_rows:
        lines += ["No metric changed between the two versions.", ""]
        return lines
    lines += _table(
        ["metric", "v" + comparison["version_a"], "v" + comparison["version_b"],
         "delta", "direction", "verdict"],
        [
            [
                row["key"],
                _f(row["a"]),
                _f(row["b"]),
                _f(row["delta"]),
                row["direction"] or "–",
                row["verdict"],
            ]
            for row in changed_rows
        ],
    )
    lines.append("")
    return lines


def build_report(db_path: Path = DEFAULT_DB_PATH) -> str:
    """Render the version registry + comparison as deterministic Markdown."""
    configure_tracking(db_path)
    client = MlflowClient()

    lines = [
        "# Model Version Comparison",
        "",
        "Generated from the local MLflow registry (`mlflow.db`, ADR-029/030) by",
        "`uv run python -m nexus.tracking.model_registry`. Every value is read",
        "back from the store: run metrics are the exact floats logged by Task 5.4,",
        "bundle/evidence digests are sha256 of the files frozen in each run's",
        "artefact directory (shown truncated to 16 hex characters). Nothing is",
        "retrained or recomputed (Rule 11); no timestamps appear (determinism rule).",
        "",
        "## Registry overview",
        "",
    ]
    overview: list[list[str]] = []
    comparisons: dict[str, dict[str, Any] | None] = {}
    for task_key in SOURCE_FILES:
        model_name = MODEL_PREFIX + task_key
        versions = sorted(
            (s.version for s in client.search_model_versions(f"name='{model_name}'")),
            key=int,
        )
        try:
            champion = client.get_model_version_by_alias(model_name, CHAMPION_ALIAS).version
        except MlflowException:
            champion = "–"
        latest_sha = "–"
        if versions:
            latest = _registered_version(client, model_name, versions[-1])
            latest_sha = _short(latest.tags.get(TAG_BUNDLE_SHA))
        overview.append([model_name, str(len(versions)), champion, latest_sha])
        comparisons[task_key] = (
            compare_versions(model_name, versions[0], versions[-1])
            if len(versions) >= 2
            else None
        )
    lines += _table(["model", "versions", "champion", "latest bundle sha256"], overview)
    lines.append("")

    for task_key in SOURCE_FILES:
        model_name = MODEL_PREFIX + task_key
        lines += [f"## {model_name}", ""]
        lines += _version_table(client, model_name)
        lines.append("")
        comparison = comparisons[task_key]
        if comparison is None:
            lines += [
                "Single version — no earlier version to compare against yet.",
                "",
            ]
        else:
            lines += _comparison_section(comparison)

    lines += [
        "## Notes",
        "",
        "- A version is one logged training run; its source file lives under",
        "  `mlruns/` and does not change when `models/*.joblib` is regenerated.",
        "- The improved/regressed verdict is inferred from metric-name conventions",
        "  (error-like names: lower is better; score-like names: higher is better).",
        "  Metrics whose direction is not implied by their name are reported as",
        "  `changed` without a verdict.",
        "- Deltas are exact float differences; where both version columns render",
        "  identically at 6 significant digits, the difference lies below the",
        "  report's display resolution and is a last-bits artefact of retraining",
        "  arithmetic rather than a different displayed value.",
        "- Re-running the command is idempotent: already-registered runs are",
        "  skipped, so the report stays byte-identical until a new run is logged.",
        "",
    ]
    return "\n".join(lines)


def write_report(
    db_path: Path = DEFAULT_DB_PATH, report_path: Path = REPORT_PATH
) -> Path:
    report = build_report(db_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    logger.info("wrote %s", report_path)
    return report_path


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    registered = register_versions()
    for task_key, versions in registered.items():
        logger.info("%s: versions %s", task_key, ", ".join(versions) or "none")
    write_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
