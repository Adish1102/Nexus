"""Unit tests for nexus.evaluation.model_reports (no database).

Synthetic metrics JSONs with hand-written expectations. Contracts:
  1. read-only load that refuses missing files and NaN/Infinity literals;
  2. report structure — every section, best-model markers, sources listed;
  3. display rounding is pure formatting (values trace back to source);
  4. deterministic output and byte-identical artefacts.
"""

import hashlib
import json
from pathlib import Path

from nexus.evaluation.model_reports import (
    _f,
    _load,
    build_report,
    load_metrics,
    run_evaluation_task,
)


def _write_sources(models_dir: Path) -> dict[str, str]:
    """Write four minimal-but-complete metrics JSONs; return raw texts."""
    models_dir.mkdir(parents=True, exist_ok=True)

    churn = {
        "task": "customer_inactivity_churn",
        "label": "synthetic label text",
        "positive_class": "will_reorder",
        "config": {"snapshot": "2018-06-01", "horizon_days": 60},
        "cohorts": {
            "train": {
                "n": 100,
                "first_order_min": "2016-01-01",
                "first_order_max": "2017-01-01",
                "will_reorder_n": 1,
                "will_reorder_rate": 0.01,
            },
            "val": {
                "n": 50,
                "first_order_min": "2017-01-02",
                "first_order_max": "2017-06-30",
                "will_reorder_n": 1,
                "will_reorder_rate": 0.02,
            },
            "test": {
                "n": 80,
                "first_order_min": "2017-07-01",
                "first_order_max": "2017-12-31",
                "will_reorder_n": 2,
                "will_reorder_rate": 0.025,
            },
        },
        "candidates": {
            "majority_baseline": {
                "validation": {"avg_precision": 0.01, "roc_auc": 0.5},
                "test": {
                    "avg_precision": 0.02,
                    "roc_auc": 0.5,
                    "base_rate_reorder": 0.02,
                    "lift_at_k_reorder": 1.0,
                },
            },
            "logistic_regression": {
                "validation": {"avg_precision": 0.05, "roc_auc": 0.6},
                "test": {
                    "avg_precision": 0.03,
                    "roc_auc": 0.55,
                    "base_rate_reorder": 0.02,
                    "lift_at_k_reorder": 1.5,
                },
            },
        },
        "best_model": "logistic_regression",
        "selection_metric": "validation avg_precision",
        "rare_event_note": "synthetic rare-event note",
    }

    clv = {
        "contract": "two-part hurdle contract",
        "population": {
            "customers": 1000,
            "reorderers": 5,
            "reorder_rate": 0.005,
            "window_revenue_total": 5000.0,
        },
        "propensity": {
            "selection": "validation AP",
            "best": "logistic_regression",
            "candidates": churn["candidates"],
        },
        "value": {
            "selection": "validation MAE",
            "best": "lightgbm_value",
            "validation": {
                "mean_value": {"mae": 120.0, "rmse": 200.0},
                "lightgbm_value": {"mae": 123.456789, "rmse": 190.0},
            },
            "test": {
                "mean_value": {"mae": 130.0, "rmse": 210.0},
                "lightgbm_value": {"mae": 111.111111, "rmse": 195.0},
            },
            "test_mae_ci": {
                "low": 90.0,
                "high": 140.0,
                "method": "percentile_bootstrap",
                "n_resamples": 1000,
            },
            "test_mae_improvement_vs_mean_value": {
                "estimate": 18.888889,
                "low": 1.0,
                "high": 30.0,
                "definition": "paired bootstrap definition",
            },
        },
        "calibration": {
            "mean_p_raw_test": 0.5,
            "score_ratio_raw": 85.0,
            "mean_p_calibrated_test": 0.004,
            "score_ratio_calibrated": 0.6,
            "test_base_rate": 0.005,
        },
        "combined": {
            "spearman": -0.006,
            "top_decile_capture_pct": 10.6,
            "top_decile_lift": 1.06,
            "propensity_component": {"spearman": 0.01},
            "value_component": {"spearman": -0.01},
            "calibration_ratio": 0.6,
        },
        "limitations": ["clv limitation A", "clv limitation B"],
    }

    forecast = {
        "protocol": "walk-forward protocol text",
        "series": {
            "start": "2017-05-01",
            "end": "2018-08-23",
            "days": 480,
            "mean_daily": 189.69791666666666,
        },
        "mase_scale": {"value": 36.54957507082153, "computed_on": "train split only"},
        "best_model": "ridge",
        "selection_metric": "validation MAE",
        "candidates": {
            "validation": {
                "naive_last": {"mae": 36.95, "mase": 1.01, "smape": 17.13},
                "ridge": {"mae": 26.68, "mase": 0.73, "smape": 12.66},
            },
            "test": {
                "naive_last": {"mae": 37.95, "mase": 1.04, "smape": 17.44},
                "ridge": {"mae": 27.81, "mase": 0.76, "smape": 12.68},
            },
        },
        "splits": {
            "train": {"start": "s1", "end": "e1", "days": 360},
            "val": {"start": "s2", "end": "e2", "days": 60},
            "test": {"start": "s3", "end": "e3", "days": 60},
        },
        "limitations": ["forecast limitation"],
    }

    rfm = {
        "selection_rule": "highest silhouette; ties -> smaller k",
        "chosen_k": 2,
        "selection": [
            {
                "k": 2,
                "silhouette": 0.71259,
                "calinski_harabasz": 36611.8,
                "davies_bouldin": 0.468742,
                "inertia": 158732.0,
            },
            {
                "k": 3,
                "silhouette": 0.395974,
                "calinski_harabasz": 48665.7,
                "davies_bouldin": 0.851057,
                "inertia": 103699.77229409663,
            },
        ],
        "segments": [
            {
                "segment": 0,
                "name": "Recent - Low-value",
                "n": 75435,
                "share": 0.9695018507094386,
                "median_recency_days": 178.0,
                "median_frequency": 1.0,
                "median_monetary_brl": 104.42,
                "total_revenue_brl": 12030228.22,
                "revenue_share": 0.9429059009276275,
                "repeat_share": 0.0,
            },
            {
                "segment": 1,
                "name": "High-value",
                "n": 2373,
                "share": 0.030498149290561383,
                "median_recency_days": 161.0,
                "median_frequency": 2.0,
                "median_monetary_brl": 221.93,
                "total_revenue_brl": 728444.95,
                "revenue_share": 0.05709409907237242,
                "repeat_share": 1.0,
            },
        ],
        "validation": {
            "per_segment": [
                {
                    "segment": 0,
                    "n": 75435,
                    "reorder_n": 285,
                    "reorder_rate": 0.003778087094849871,
                    "ci_low": 0.003364838075918987,
                    "ci_high": 0.004241872840153779,
                },
                {
                    "segment": 1,
                    "n": 2373,
                    "reorder_n": 32,
                    "reorder_rate": 0.0134850400337126,
                    "ci_low": 0.009568269010345923,
                    "ci_high": 0.018974425147452338,
                },
            ],
            "overall_n": 77808,
            "overall_reorder_n": 317,
            "overall_rate": 0.00407413119473576,
            "test": {
                "test": "Chi-square test of independence",
                "statistic": 51.06015041942974,
                "pvalue": 8.957848070136764e-13,
                "alpha": 0.05,
                "effect_size": 0.025617038372723465,
                "effect_size_name": "cramers_v",
                "verdict": "reject H0",
            },
        },
        "frequency_degeneracy": {
            "share_single_order": 0.9695018507094386,
            "customers_with_orders_ge_2": 2373,
        },
        "limitations": ["rfm limitation"],
    }

    sources = {
        "churn_metrics.json": churn,
        "clv_metrics.json": clv,
        "forecast_metrics.json": forecast,
        "rfm_segments.json": rfm,
    }
    texts: dict[str, str] = {}
    for name, payload in sources.items():
        text = json.dumps(payload, indent=2, allow_nan=False)
        (models_dir / name).write_text(text, encoding="utf-8")
        texts[name] = text
    return texts


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ loading
def test_load_metrics_returns_all_four_sources(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    metrics = load_metrics(tmp_path)
    assert set(metrics) == {"churn", "clv", "forecast", "rfm"}
    assert metrics["churn"]["best_model"] == "logistic_regression"
    assert metrics["rfm"]["chosen_k"] == 2


def test_load_metrics_missing_file_fails_loudly(tmp_path: Path) -> None:
    try:
        load_metrics(tmp_path)
    except FileNotFoundError as exc:
        assert "churn_metrics.json" in str(exc)
    else:
        raise AssertionError("missing evidence must raise FileNotFoundError")


def test_load_refuses_nan_literal(tmp_path: Path) -> None:
    bad = tmp_path / "churn_metrics.json"
    bad.write_text('{"task": NaN}', encoding="utf-8")
    try:
        _load(bad)
    except ValueError as exc:
        assert "refused non-finite literal" in str(exc)
    else:
        raise AssertionError("NaN literal must be refused")


# ----------------------------------------------------------------- report
def test_report_contains_every_section(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    report = build_report(load_metrics(tmp_path))
    for heading in (
        "# Model Evaluation Report",
        "## Cross-model summary",
        "## 1. Customer churn (will_reorder)",
        "## 2. Customer lifetime value (two-part hurdle)",
        "## 3. Demand forecast (orders/day)",
        "## 4. RFM segments (KMeans)",
        "## Reproducibility",
    ):
        assert heading in report, heading
    assert "Rule 11" in report
    assert "NaN" not in report and "Infinity" not in report


def test_best_models_are_marked(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    report = build_report(load_metrics(tmp_path))
    assert "logistic_regression **best**" in report
    assert "lightgbm_value **best**" in report
    assert "ridge **best**" in report
    assert "k=2 **chosen**" in report
    assert "KMeans k=2" in report


def test_summary_lists_all_five_tasks(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    report = build_report(load_metrics(tmp_path))
    summary = report.split("## Cross-model summary")[1].split("\n## ")[0]
    data_rows = [
        line
        for line in summary.splitlines()
        if line.startswith("| ") and "---" not in line
    ]
    assert len(data_rows) == 1 + 5  # header + five tasks


def test_display_rounding_is_pure_formatting(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    report = build_report(load_metrics(tmp_path))
    # 123.456789 -> %.6g -> "123.457"; 111.111111 -> "111.111"
    assert "123.457" in report and "111.111" in report
    # values are quoted, not recomputed: the raw source number is absent
    assert "123.456789" not in report


def test_f_format_helpers() -> None:
    assert _f(42) == "42"
    assert _f("text") == "text"
    assert _f(123.456789) == "123.457"
    assert _f(8.957848070136764e-13) == "8.95785e-13"


def test_build_report_is_deterministic(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    metrics = load_metrics(tmp_path)
    assert build_report(metrics) == build_report(metrics)


def test_sources_listed_in_report(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    report = build_report(load_metrics(tmp_path))
    for name in (
        "churn_metrics.json",
        "clv_metrics.json",
        "forecast_metrics.json",
        "rfm_segments.json",
    ):
        assert f"`models/{name}`" in report


# ------------------------------------------------------------ run + write
def test_run_writes_report_and_leaves_sources_byte_identical(
    tmp_path: Path,
) -> None:
    texts = _write_sources(tmp_path)
    before = {name: _sha256(tmp_path / name) for name in texts}
    out = run_evaluation_task(
        models_dir=tmp_path, report_path=tmp_path / "out" / "report.md"
    )
    after = {name: _sha256(tmp_path / name) for name in texts}
    assert before == after, "metrics evidence was modified"
    written = out.read_text(encoding="utf-8")
    assert written == build_report(load_metrics(tmp_path))
    assert written.startswith("# Model Evaluation Report")
    assert "NaN" not in written


def test_run_is_byte_deterministic(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    run_evaluation_task(models_dir=tmp_path, report_path=first)
    run_evaluation_task(models_dir=tmp_path, report_path=second)
    assert first.read_bytes() == second.read_bytes()
