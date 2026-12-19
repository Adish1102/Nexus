"""Integration tests for nexus.evaluation against the real metrics evidence.

The four Phase-4 metrics JSONs are the source of truth: this suite proves
the generated report (a) quotes them read-only (sha256 guard), (b) contains
values derived from them at display precision, (c) is byte-deterministic.

No database is required — the task reads committed evidence files only.
"""

import hashlib
from pathlib import Path

import pytest

from nexus.evaluation.model_reports import (
    REPORT_PATH,
    SOURCE_FILES,
    _f,
    load_metrics,
    run_evaluation_task,
)
from nexus.ml.churn import MODELS_DIR

SOURCE_PATHS = [MODELS_DIR / name for name in SOURCE_FILES.values()]

SECTION_HEADINGS = [
    "# Model Evaluation Report",
    "## Cross-model summary",
    "## 1. Customer churn (will_reorder)",
    "## 2. Customer lifetime value (two-part hurdle)",
    "## 3. Demand forecast (orders/day)",
    "## 4. RFM segments (KMeans)",
    "## Reproducibility",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def report_path() -> Path:
    """Run the task once; assert the evidence files come back identical."""
    for path in SOURCE_PATHS:
        assert path.is_file(), f"missing metrics evidence: {path}"
    before = {path: _sha256(path) for path in SOURCE_PATHS}
    out = run_evaluation_task()
    after = {path: _sha256(path) for path in SOURCE_PATHS}
    assert before == after, "metrics evidence files were modified"
    return out


def test_report_written_at_expected_path(report_path: Path) -> None:
    assert report_path == REPORT_PATH
    assert report_path.is_file()
    assert report_path.stat().st_size > 0


def test_all_sections_present(report_path: Path) -> None:
    content = report_path.read_text(encoding="utf-8")
    for heading in SECTION_HEADINGS:
        assert heading in content, heading
    assert "NaN" not in content and "Infinity" not in content


def test_selected_models_quoted(report_path: Path) -> None:
    content = report_path.read_text(encoding="utf-8")
    # selection outcomes observed in Phase 4 (re-quoted, never re-selected)
    assert "logistic_regression **best**" in content
    assert "lightgbm_value **best**" in content
    assert "ridge **best**" in content
    assert "KMeans k=2" in content and "k=2 **chosen**" in content


def test_headline_values_trace_to_sources(report_path: Path) -> None:
    """Every headline must equal fmt(source value) — quoting, not inventing."""
    content = report_path.read_text(encoding="utf-8")
    metrics = load_metrics()

    churn_best = metrics["churn"]["candidates"][metrics["churn"]["best_model"]]
    assert _f(churn_best["test"]["avg_precision"]) in content
    assert _f(churn_best["test"]["base_rate_reorder"]) in content

    value = metrics["clv"]["value"]
    assert _f(value["test"][value["best"]]["mae"]) in content
    delta = value["test_mae_improvement_vs_mean_value"]
    assert _f(delta["low"]) in content and _f(delta["high"]) in content

    forecast_best = metrics["forecast"]["candidates"]["test"][
        metrics["forecast"]["best_model"]
    ]
    assert _f(forecast_best["mae"]) in content
    assert _f(forecast_best["mase"]) in content

    rfm = metrics["rfm"]
    chosen = next(row for row in rfm["selection"] if row["k"] == rfm["chosen_k"])
    assert _f(chosen["silhouette"]) in content
    chi = rfm["validation"]["test"]
    assert _f(chi["pvalue"]) in content and _f(chi["effect_size"]) in content


def test_summary_has_five_task_rows(report_path: Path) -> None:
    content = report_path.read_text(encoding="utf-8")
    summary = content.split("## Cross-model summary")[1].split("\n## ")[0]
    data_rows = [
        line
        for line in summary.splitlines()
        if line.startswith("| ") and "---" not in line
    ]
    assert len(data_rows) == 1 + 5  # header + five tasks


def test_limitations_sections_quoted(report_path: Path) -> None:
    content = report_path.read_text(encoding="utf-8")
    assert content.count("### Limitations (quoted from source)") == 3  # clv/fc/rfm
    # an observed CLV limitation string must appear verbatim
    metrics = load_metrics()
    assert metrics["clv"]["limitations"][0] in content
    assert metrics["forecast"]["limitations"][0] in content
    assert metrics["rfm"]["limitations"][0] in content


def test_second_run_is_byte_identical_and_read_only(report_path: Path) -> None:
    first = report_path.read_bytes()
    before = {path: _sha256(path) for path in SOURCE_PATHS}
    run_evaluation_task()
    second = report_path.read_bytes()
    after = {path: _sha256(path) for path in SOURCE_PATHS}
    assert first == second, "report is not deterministic"
    assert before == after, "metrics evidence files were modified"
