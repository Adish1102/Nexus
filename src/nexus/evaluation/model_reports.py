"""Task 5.3 — model evaluation reports (read-only aggregation).

Aggregates the four Phase-4 metrics artefacts into a single evaluation
report at ``docs/model_evaluation_report.md``.

Contracts:
  * nothing is retrained, recomputed or re-evaluated — every number is
    quoted from ``models/*.json`` with display rounding only (Rule 11);
  * source files are opened read-only and must come back byte-identical
    (asserted by tests via sha256);
  * output is deterministic: no timestamps, fixed section order, the same
    inputs always produce byte-identical bytes.

The markdown helpers (``_fmt``, ``_table``) are reused from Task 5.2 so
every generated document shares one table convention (Rule 3), and
``MODELS_DIR`` comes from ``nexus.ml.churn`` as in all other ML tasks.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from nexus.explainability.shap_explain import _fmt, _table
from nexus.ml.churn import MODELS_DIR

logger = logging.getLogger(__name__)

REPORT_PATH = Path(__file__).resolve().parents[3] / "docs" / "model_evaluation_report.md"

SOURCE_FILES: dict[str, str] = {
    "churn": "churn_metrics.json",
    "clv": "clv_metrics.json",
    "forecast": "forecast_metrics.json",
    "rfm": "rfm_segments.json",
}

DIGITS = 6  # display precision (%.6g) applied to every quoted float


def _f(value: Any) -> str:
    """Display-format a quoted metric (strings and ints pass through)."""
    return _fmt(value, digits=DIGITS)


def _load(path: Path) -> dict[str, Any]:
    """Read one metrics JSON, refusing NaN/Infinity literals (project rule)."""

    def _reject(constant: str) -> Any:
        raise ValueError(f"{path.name}: refused non-finite literal {constant!r}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def load_metrics(models_dir: Path = MODELS_DIR) -> dict[str, dict[str, Any]]:
    """Load all four metrics JSONs read-only; fail loudly if any is missing."""
    missing = [
        name for name in SOURCE_FILES.values() if not (models_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"missing metrics evidence in {models_dir}: {', '.join(missing)}"
        )
    return {key: _load(models_dir / name) for key, name in SOURCE_FILES.items()}


# --------------------------------------------------------------- sections
def _summary_section(metrics: dict[str, dict[str, Any]]) -> list[str]:
    churn = metrics["churn"]
    clv = metrics["clv"]
    fc = metrics["forecast"]
    rfm = metrics["rfm"]

    churn_best = churn["candidates"][churn["best_model"]]["test"]
    prop = clv["propensity"]
    prop_best = prop["candidates"][prop["best"]]["test"]
    val = clv["value"]
    val_test = val["test"][val["best"]]
    val_base = val["test"]["mean_value"]
    delta = val["test_mae_improvement_vs_mean_value"]
    fc_best = fc["candidates"]["test"][fc["best_model"]]
    chi = rfm["validation"]["test"]

    rows = [
        [
            "Churn (reorder)",
            churn["best_model"],
            churn["selection_metric"],
            f"test AP {_f(churn_best['avg_precision'])} "
            f"vs base rate {_f(churn_best['base_rate_reorder'])}",
        ],
        [
            "CLV propensity",
            prop["best"],
            prop["selection"],
            f"test AP {_f(prop_best['avg_precision'])} "
            f"vs base rate {_f(prop_best['base_rate_reorder'])}",
        ],
        [
            "CLV value (BRL)",
            val["best"],
            val["selection"],
            f"test MAE {_f(val_test['mae'])} vs baseline {_f(val_base['mae'])}; "
            f"paired Δ CI [{_f(delta['low'])}, {_f(delta['high'])}]",
        ],
        [
            "Demand forecast",
            fc["best_model"],
            fc["selection_metric"],
            f"test MAE {_f(fc_best['mae'])}, MASE {_f(fc_best['mase'])}",
        ],
        [
            "RFM segments",
            f"KMeans k={rfm['chosen_k']}",
            rfm["selection_rule"],
            f"χ² p={_f(chi['pvalue'])}, {chi['effect_size_name']}="
            f"{_f(chi['effect_size'])} ({chi['verdict']})",
        ],
    ]
    return [
        "## Cross-model summary",
        "",
        *_table(
            ["task", "selected", "selection criterion", "headline (test)"], rows
        ),
        "",
    ]


def _churn_section(data: dict[str, Any]) -> list[str]:
    lines = [
        "## 1. Customer churn (will_reorder)",
        "",
        f"- Source: `models/{SOURCE_FILES['churn']}` (read-only)",
        f"- Positive class: `{data['positive_class']}` — {data['label']}",
        f"- Snapshot {data['config']['snapshot']}, "
        f"horizon {data['config']['horizon_days']} days",
        f"- Selected: **{data['best_model']}** — {data['selection_metric']}",
        "",
        "### Cohorts",
        "",
    ]
    cohort_rows = [
        [
            name,
            cohort["n"],
            f"{cohort['first_order_min']} .. {cohort['first_order_max']}",
            cohort["will_reorder_n"],
            _f(cohort["will_reorder_rate"]),
        ]
        for name, cohort in data["cohorts"].items()
    ]
    lines += _table(
        ["cohort", "n", "first orders", "will_reorder n", "rate"], cohort_rows
    )

    lines += ["", "### Candidates", ""]
    best = data["best_model"]
    cand_rows = []
    for name, cand in data["candidates"].items():
        marker = " **best**" if name == best else ""
        cand_rows.append(
            [
                name + marker,
                _f(cand["validation"]["avg_precision"]),
                _f(cand["validation"]["roc_auc"]),
                _f(cand["test"]["avg_precision"]),
                _f(cand["test"]["roc_auc"]),
                _f(cand["test"]["lift_at_k_reorder"]),
            ]
        )
    lines += _table(
        ["model", "val AP", "val ROC-AUC", "test AP", "test ROC-AUC", "test lift@K"],
        cand_rows,
    )
    lines += ["", f"> {data['rare_event_note']}", ""]
    return lines


def _clv_section(data: dict[str, Any]) -> list[str]:
    prop = data["propensity"]
    val = data["value"]
    lines = [
        "## 2. Customer lifetime value (two-part hurdle)",
        "",
        f"- Source: `models/{SOURCE_FILES['clv']}` (read-only)",
        f"- Contract: {data['contract']}",
        f"- Population: {data['population']['customers']:,} customers, "
        f"{data['population']['reorderers']} reorderers "
        f"(rate {_f(data['population']['reorder_rate'])}), "
        f"window revenue {_f(data['population']['window_revenue_total'])} BRL",
        "",
        "### Part 1 — propensity",
        "",
        f"- Selected: **{prop['best']}** — {prop['selection']}",
        "",
    ]
    prop_rows = []
    for name, cand in prop["candidates"].items():
        marker = " **best**" if name == prop["best"] else ""
        prop_rows.append(
            [
                name + marker,
                _f(cand["validation"]["avg_precision"]),
                _f(cand["validation"]["roc_auc"]),
                _f(cand["test"]["avg_precision"]),
                _f(cand["test"]["roc_auc"]),
            ]
        )
    lines += _table(
        ["model", "val AP", "val ROC-AUC", "test AP", "test ROC-AUC"], prop_rows
    )

    lines += [
        "",
        "### Part 2 — value given reorder (BRL)",
        "",
        f"- Selected: **{val['best']}** — {val['selection']}",
        "",
    ]
    val_rows = []
    for name, metrics_v in val["validation"].items():
        marker = " **best**" if name == val["best"] else ""
        val_rows.append(
            [
                name + marker,
                _f(metrics_v["mae"]),
                _f(val["test"][name]["mae"]),
                _f(metrics_v["rmse"]),
                _f(val["test"][name]["rmse"]),
            ]
        )
    lines += _table(
        ["model", "val MAE", "test MAE", "val RMSE", "test RMSE"], val_rows
    )

    ci = val["test_mae_ci"]
    delta = val["test_mae_improvement_vs_mean_value"]
    lines += [
        "",
        f"- Test MAE 95% CI: [{_f(ci['low'])}, {_f(ci['high'])}] "
        f"({ci['method']}, {ci['n_resamples']} resamples)",
        f"- Paired improvement vs mean-value baseline: {_f(delta['estimate'])} BRL, "
        f"CI [{_f(delta['low'])}, {_f(delta['high'])}] — {delta['definition']}",
        "",
        "### Calibration (Platt on validation logits)",
        "",
    ]
    cal = data["calibration"]
    lines += _table(
        ["quantity", "value", "ratio vs test base rate"],
        [
            ["raw mean p (test)", _f(cal["mean_p_raw_test"]), _f(cal["score_ratio_raw"])],
            [
                "calibrated mean p (test)",
                _f(cal["mean_p_calibrated_test"]),
                _f(cal["score_ratio_calibrated"]),
            ],
        ],
    )
    comb = data["combined"]
    lines += [
        "",
        f"- Test base rate: {_f(cal['test_base_rate'])}",
        "",
        "### Combined score honesty",
        "",
        *_table(
            ["metric", "value"],
            [
                ["Spearman (score vs actual revenue)", _f(comb["spearman"])],
                [
                    "top-decile capture",
                    f"{_f(comb['top_decile_capture_pct'])}% "
                    f"(lift {_f(comb['top_decile_lift'])})",
                ],
                [
                    "propensity component Spearman",
                    _f(comb["propensity_component"]["spearman"]),
                ],
                ["value component Spearman", _f(comb["value_component"]["spearman"])],
                [
                    "calibration ratio (predicted/actual)",
                    _f(comb["calibration_ratio"]),
                ],
            ],
        ),
        "",
        "### Limitations (quoted from source)",
        "",
    ]
    lines += [f"- {item}" for item in data["limitations"]]
    lines += [""]
    return lines


def _forecast_section(data: dict[str, Any]) -> list[str]:
    lines = [
        "## 3. Demand forecast (orders/day)",
        "",
        f"- Source: `models/{SOURCE_FILES['forecast']}` (read-only)",
        f"- Protocol: {data['protocol']}",
        f"- Series: {data['series']['start']} .. {data['series']['end']} "
        f"({data['series']['days']} days, mean "
        f"{_f(data['series']['mean_daily'])} orders/day)",
        f"- MASE scale: {_f(data['mase_scale']['value'])} — "
        f"{data['mase_scale']['computed_on']}",
        f"- Selected: **{data['best_model']}** — {data['selection_metric']}",
        "",
        "### Candidates",
        "",
    ]
    val_c = data["candidates"]["validation"]
    test_c = data["candidates"]["test"]
    rows = []
    for name, m in val_c.items():
        t = test_c[name]
        marker = " **best**" if name == data["best_model"] else ""
        rows.append(
            [
                name + marker,
                _f(m["mae"]),
                _f(m["mase"]),
                _f(t["mae"]),
                _f(t["mase"]),
                _f(t["smape"]),
            ]
        )
    lines += _table(
        ["model", "val MAE", "val MASE", "test MAE", "test MASE", "test sMAPE"],
        rows,
    )
    lines += ["", "### Splits", ""]
    lines += _table(
        ["split", "start", "end", "days"],
        [[name, s["start"], s["end"], s["days"]] for name, s in data["splits"].items()],
    )
    lines += ["", "### Limitations (quoted from source)", ""]
    lines += [f"- {item}" for item in data["limitations"]]
    lines += [""]
    return lines


def _rfm_section(data: dict[str, Any]) -> list[str]:
    lines = [
        "## 4. RFM segments (KMeans)",
        "",
        f"- Source: `models/{SOURCE_FILES['rfm']}` (read-only)",
        f"- Selection rule: {data['selection_rule']}",
        f"- Chosen k: **{data['chosen_k']}**",
        "",
        "### k selection table",
        "",
    ]
    k_rows = []
    for row in data["selection"]:
        marker = " **chosen**" if row["k"] == data["chosen_k"] else ""
        k_rows.append(
            [
                f"k={row['k']}{marker}",
                _f(row["silhouette"]),
                _f(row["calinski_harabasz"]),
                _f(row["davies_bouldin"]),
                _f(row["inertia"]),
            ]
        )
    lines += _table(
        ["k", "silhouette", "Calinski-Harabasz", "Davies-Bouldin", "inertia"],
        k_rows,
    )

    lines += ["", "### Segments", ""]
    seg_rows = []
    for seg in data["segments"]:
        seg_rows.append(
            [
                seg["segment"],
                seg["name"],
                f"{seg['n']:,}",
                _f(seg["share"]),
                _f(seg["median_recency_days"]),
                _f(seg["median_frequency"]),
                _f(seg["median_monetary_brl"]),
                _f(seg["revenue_share"]),
                _f(seg["repeat_share"]),
            ]
        )
    lines += _table(
        [
            "id",
            "name",
            "n",
            "share",
            "median recency (d)",
            "median freq",
            "median monetary (BRL)",
            "revenue share",
            "repeat share",
        ],
        seg_rows,
    )

    val = data["validation"]
    lines += ["", "### External validation (60-day reorder label)", ""]
    val_rows = [
        [
            row["segment"],
            row["n"],
            row["reorder_n"],
            _f(row["reorder_rate"]),
            f"[{_f(row['ci_low'])}, {_f(row['ci_high'])}]",
        ]
        for row in val["per_segment"]
    ]
    val_rows.append(
        [
            "**overall**",
            val["overall_n"],
            val["overall_reorder_n"],
            _f(val["overall_rate"]),
            "—",
        ]
    )
    lines += _table(
        ["segment", "n", "reorder n", "reorder rate", "Wilson 95% CI"], val_rows
    )
    chi = val["test"]
    degeneracy = data["frequency_degeneracy"]
    lines += [
        "",
        f"- Test: {chi['test']} — statistic {_f(chi['statistic'])}, "
        f"p {_f(chi['pvalue'])} (α {chi['alpha']}), "
        f"{chi['effect_size_name']} {_f(chi['effect_size'])} "
        f"→ **{chi['verdict']}**",
        f"- Frequency degeneracy: share of single-order customers "
        f"{_f(degeneracy['share_single_order'])} "
        f"({degeneracy['customers_with_orders_ge_2']:,} customers have ≥2 orders)",
        "",
        "### Limitations (quoted from source)",
        "",
    ]
    lines += [f"- {item}" for item in data["limitations"]]
    lines += [""]
    return lines


# ------------------------------------------------------------------ build
def build_report(metrics: dict[str, dict[str, Any]]) -> str:
    """Render the aggregate evaluation report as deterministic Markdown."""
    lines = [
        "# Model Evaluation Report",
        "",
        "All values are quoted **read-only** from the Phase-4 metrics artefacts;",
        "the only transformation applied is display rounding (6 significant",
        "digits). No model was retrained and no metric was recomputed to",
        "produce this report (Rule 11).",
        "",
        "Sources:",
        "",
    ]
    lines += [f"- `models/{name}`" for name in SOURCE_FILES.values()]
    lines += ["", *_summary_section(metrics)]
    lines += _churn_section(metrics["churn"])
    lines += _clv_section(metrics["clv"])
    lines += _forecast_section(metrics["forecast"])
    lines += _rfm_section(metrics["rfm"])
    lines += [
        "## Reproducibility",
        "",
        "- Command: `uv run python -m nexus.evaluation.model_reports`",
        "- Sources are read-only; tests assert their sha256 is unchanged.",
        "- Output is deterministic: the same inputs produce byte-identical bytes.",
        "",
    ]
    return "\n".join(lines)


def run_evaluation_task(
    models_dir: Path = MODELS_DIR, report_path: Path = REPORT_PATH
) -> Path:
    """Load the four metrics JSONs read-only and write the report."""
    metrics = load_metrics(models_dir)
    report = build_report(metrics)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    logger.info("wrote %s", report_path)
    return report_path


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_evaluation_task()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
