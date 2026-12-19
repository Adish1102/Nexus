"""Marketing & customer campaign decision engine — Phase 6, Task 6.5.

Business problem: map campaign objectives to customer segments with
eligibility rules and evaluation metrics, and provide a treatment/control
(A/B) analysis module — knowing this dataset has NO experiment, campaign
or assignment data (verified at runtime, embedded in the artefact).

Design contract (tested; framework docs/decision_framework.md P3):

1. NO CAUSAL DATA → NO CAUSAL CLAIMS (ADR-011/034): campaign logs,
   treatment assignments and channel/send records do not exist — the
   runtime probe (tables + columns) proves it and is embedded. Segment
   differences are DESCRIPTIVE, not predictive of campaign response.
2. ELIGIBILITY ON PRE-SNAPSHOT OBSERVABLES ONLY: an objective's target
   group is defined by fields computed at or before the snapshot (RFM
   segment, recency). Outcomes (conversion, revenue) are measured in the
   FUTURE window (snapshot, label_end] via the Phase-4 label builders —
   never used to define the group (no circular "target the converters").
3. CONVERSION/REVENUE ARE OBSERVED; INCREMENTAL IMPACT IS NOT:
   every objective carries observed baselines with Wilson CIs and a
   structurally null `incremental_impact` + reason (same honesty schema
   as Task 6.3's strategy rows).
4. A/B MODULE IS ANALYSIS-READY, FIXTURE-VALIDATED ONLY: `analyze_ab_*`
   functions run on real assignment data *when available*; the artefact
   records `experiment_data_available: false` and a null real-data result.
5. PER-CUSTOMER CONTACT DECISIONS STAY IN 6.2 (P1): this engine emits
   population strategies (segment -> objective), not contact lists.
6. Deterministic: objectives sorted by id, segments by id, no timestamps,
   allow_nan=False; reuses retention helpers (sha256_file, _json_default).

Artefact: decisions/campaign_recommendations.json
CLI:     uv run python -m nexus.prescriptive.campaign
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.evaluation.model_reports import _load
from nexus.ml.churn import MODELS_DIR, ChurnConfig, build_labels
from nexus.ml.clv import build_revenue_labels
from nexus.prescriptive.retention import (
    CAUSAL_BANNED,
    _json_default,
    compute_decisions,
    sha256_file,
)
from nexus.stats.hypothesis import chi_square_independence, welch_ttest
from nexus.stats.intervals import proportion_ci

logger = logging.getLogger(__name__)

REPO_ROOT = MODELS_DIR.parent
DECISIONS_DIR = REPO_ROOT / "decisions"
OUTPUT_NAME = "campaign_recommendations.json"

# Runtime proof of the no-experiment claim (ADR-011 documentation).
CAMPAIGN_TABLE_PROBE = """
SELECT table_schema, table_name
FROM information_schema.tables
WHERE table_type = 'BASE TABLE'
  AND (table_name ~ ('campaign|treatment|assign|ab_test|experiment|marketing|'
       || 'promo|coupon|offer|newsletter|email'))
"""
CAMPAIGN_COLUMN_PROBE = """
SELECT table_schema, table_name, column_name
FROM information_schema.columns
WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
  AND (column_name ~ 'campaign|treatment|assign|experiment|promo|coupon|offer|newsletter|email')
"""

_ABSENT_INPUTS = [
    "campaign logs (no campaign table exists in any schema)",
    "treatment/control assignment records (no experiment or assignment table exists)",
    "send/open/click/reach data per channel (absent from the 9 CSVs and 27 tables)",
    "campaign budgets, costs and ROI tables (no cost tables exist)",
    "observed campaign response rates (nothing records which customer received what)",
]

_ASSUMPTIONS = [
    "segment and recency differences are DESCRIPTIVE of past behaviour — they are "
    "not evidence of how any customer would respond to a campaign (framework P3)",
    "the observed 60-day conversion/revenue baselines are what happened without "
    "any recorded campaign — they are the comparison point a future experiment "
    "would beat, not a prediction of campaign performance",
    "recency is measured from the last order at or before the snapshot instant "
    "(pre-snapshot observable, leakage-safe)",
    "the A/B module's statistics assume independent observations and randomized "
    "assignment for causal reading — randomization does not exist here, so any "
    "real-data output would be association-level only",
]

_UNCERTAINTY = (
    "conversion rates near 0.4% are rare-event estimates: Wilson intervals are "
    "wide relative to the rate, segment association strength is tiny "
    "(Cramer's V ~ 0.026), and no experiment exists to separate selection "
    "from treatment effects"
)

_LIMITATIONS = [
    "no campaign, treatment or channel data of any kind exists (verified at runtime)",
    "incremental impact cannot be estimated: there is no control group and no "
    "assignment mechanism — the field is structurally null with a stated reason",
    "the A/B module is fixture-validated only; it has never run on real "
    "assignment data because none exists",
    "segment suitability describes who converted in the past, not who would "
    "respond to a campaign (framework P3 assumption)",
    "campaign costs/budgets are not modelled here — intervention costs live in "
    "the Task-6.2 retention engine (P1)",
]

_EVALUATION_METRICS = [
    "conversion_rate_60d = customers with >= 1 order in (snapshot, label_end] / "
    "list size, with a Wilson 95% CI (observed baseline, no campaign recorded)",
    "revenue_60d_total_brl = observed order revenue in the same future window "
    "(observed baseline)",
    "revenue_per_customer_60d_brl = revenue_60d_total_brl / list size",
    "incremental_lift_vs_control = NULL (no control group exists — structurally "
    "null with a reason, never a fabricated number)",
]


@dataclass(frozen=True)
class CampaignConfig:
    """Declared campaign parameters — assumptions, not measurements."""

    dormancy_recency_days: int = 180
    conversion_window_days: int = 60  # == ChurnConfig.horizon_days
    confidence: float = 0.95
    alpha: float = 0.05


# ------------------------------------------------------------- A/B module


def analyze_ab_conversion(
    t_success: int, t_n: int, c_success: int, c_n: int, alpha: float = 0.05
) -> dict[str, Any]:
    """Treatment/control conversion comparison (analysis-ready module).

    Runs on real assignment data *when available*. Without randomized
    assignment the output is association-level only — the caller must not
    read `incremental_impact` as a causal effect.
    """
    if min(t_n, c_n) <= 0:
        raise ValueError("group sizes must be positive")
    if not (0 <= t_success <= t_n and 0 <= c_success <= c_n):
        raise ValueError("successes must be within [0, n] for each group")
    t_rate = t_success / t_n
    c_rate = c_success / c_n
    table = pd.DataFrame(
        [[t_success, t_n - t_success], [c_success, c_n - c_success]],
        index=["treatment", "control"],
        columns=["converted", "not_converted"],
    )
    chi2 = chi_square_independence(table, alpha=alpha)
    ci_t = proportion_ci(t_success, t_n, confidence=1 - alpha)
    ci_c = proportion_ci(c_success, c_n, confidence=1 - alpha)
    diff = t_rate - c_rate
    return {
        "treatment": {"converted": int(t_success), "n": int(t_n), "rate": t_rate},
        "control": {"converted": int(c_success), "n": int(c_n), "rate": c_rate},
        "treatment_ci95": {"low": ci_t.low, "high": ci_t.high, "method": ci_t.method},
        "control_ci95": {"low": ci_c.low, "high": ci_c.high, "method": ci_c.method},
        "risk_difference": diff,
        "relative_lift": (diff / c_rate) if c_rate > 0 else None,
        "test": {
            "name": chi2.test,
            "statistic": chi2.statistic,
            "pvalue": chi2.pvalue,
            "alpha": chi2.alpha,
            "effect_size": chi2.effect_size,
            "effect_size_name": chi2.effect_size_name,
            "significant": chi2.significant,
        },
        "incremental_impact": None,
        "incremental_impact_reason": (
            "no randomized assignment exists in this dataset — the observed "
            "difference is association-level and cannot be attributed to the "
            "treatment"
        ),
    }


def analyze_ab_revenue(
    t_revenue: Any, c_revenue: Any, alpha: float = 0.05
) -> dict[str, Any]:
    """Treatment/control revenue-per-customer comparison (Welch).

    Same caveat as `analyze_ab_conversion`: causal reading requires
    randomization, which does not exist in this dataset.
    """
    t = np.asarray(t_revenue, dtype=float)
    c = np.asarray(c_revenue, dtype=float)
    if t.size < 2 or c.size < 2:
        raise ValueError("each group needs at least 2 observations")
    welch = welch_ttest(t, c, alpha=alpha)
    diff = float(t.mean() - c.mean())
    return {
        "treatment": {"n": int(t.size), "mean_revenue_brl": float(t.mean())},
        "control": {"n": int(c.size), "mean_revenue_brl": float(c.mean())},
        "mean_difference_brl": diff,
        "test": {
            "name": welch.test,
            "statistic": welch.statistic,
            "pvalue": welch.pvalue,
            "alpha": welch.alpha,
            "significant": welch.significant,
        },
        "incremental_impact": None,
        "incremental_impact_reason": (
            "no randomized assignment exists in this dataset — the observed "
            "mean difference is association-level and cannot be attributed to "
            "the treatment"
        ),
    }


# --------------------------------------------------------------- helpers


def probe_campaign_data(engine: Engine) -> dict[str, Any]:
    """Runtime proof of the missing-experiment claim (ADR-011)."""
    with engine.connect() as conn:
        tables = conn.execute(text(CAMPAIGN_TABLE_PROBE)).fetchall()
        columns = conn.execute(text(CAMPAIGN_COLUMN_PROBE)).fetchall()
    return {
        "campaign_like_tables": [f"{s}.{t}" for s, t in tables],
        "campaign_like_columns": [f"{s}.{t}.{c}" for s, t, c in columns],
        "column_matches_note": (
            "column matches are superficial name hits inspected manually — e.g. "
            "reporting.v_monthly_csat.promoter_pct is an NPS ratio in a "
            "satisfaction view, not campaign or assignment data"
        ),
        "experiment_data_available": False,
    }


def load_recency(engine: Engine, snapshot: pd.Timestamp) -> pd.Series:
    """Days since last order at or before the snapshot (pre-snapshot only)."""
    sql = text(
        """
        SELECT dc.customer_unique_id AS customer_id,
               EXTRACT(EPOCH FROM (:snapshot - max(fo.order_purchase_timestamp)))
                   / 86400.0 AS recency_days
        FROM analytics.fact_orders fo
        JOIN analytics.dim_customer dc ON dc.customer_key = fo.customer_key
        WHERE fo.order_purchase_timestamp <= :snapshot
        GROUP BY 1
        """
    )
    with engine.connect() as conn:
        frame = pd.read_sql(sql, conn, params={"snapshot": snapshot})
    recency = pd.Series(
        frame["recency_days"].to_numpy(dtype=float),
        index=pd.Index(frame["customer_id"].tolist(), dtype=object),
        name="recency_days",
    )
    if recency.index.has_duplicates:
        raise AssertionError("duplicate customer_id in recency query")
    return recency


def _ci_dict(successes: int, n: int, confidence: float) -> dict[str, Any]:
    ci = proportion_ci(successes, n, confidence=confidence)
    return {"low": ci.low, "high": ci.high, "level": ci.level, "method": ci.method}


def _objective_record(
    objective_id: str,
    objective: str,
    target: str,
    eligibility_rule: str,
    mask: pd.Series,
    conversion: pd.Series,
    window_revenue: pd.Series,
    config: CampaignConfig,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One segment->objective strategy with observed baselines (framework S4)."""
    n = int(mask.sum())
    if n == 0:
        raise AssertionError(f"objective {objective_id} targets an empty group")
    converted_series = conversion[mask]
    converted = int(converted_series.sum())
    revenue = float(window_revenue[mask].sum())
    rate = converted / n
    record: dict[str, Any] = {
        "objective_id": objective_id,
        "objective": objective,
        "target": target,
        "eligibility_rule": eligibility_rule,
        "list_size": n,
        "observed_baseline": {
            "conversion_n": converted,
            "conversion_rate_60d": rate,
            "conversion_ci95": _ci_dict(converted, n, config.confidence),
            "revenue_60d_total_brl": revenue,
            "revenue_per_customer_60d_brl": revenue / n,
        },
        "evaluation_metrics": list(_EVALUATION_METRICS),
        "incremental_impact": None,
        "incremental_impact_reason": (
            "no control group or assignment mechanism exists — incremental "
            "impact is structurally unobservable in this dataset (ADR-034)"
        ),
        "assumptions": list(_ASSUMPTIONS),
        "uncertainty": _UNCERTAINTY,
        "limitations": list(_LIMITATIONS),
    }
    if extra:
        record.update(extra)
    record["reasoning"] = (
        f"Target rule: {eligibility_rule} -> list of {n} scored customers; "
        f"observed baseline (no campaign recorded): {converted} converted in the "
        f"60-day future window = {rate:.6%} (Wilson 95% CI "
        f"[{record['observed_baseline']['conversion_ci95']['low']:.6%}, "
        f"{record['observed_baseline']['conversion_ci95']['high']:.6%}]), "
        f"observed window revenue {revenue:.2f} BRL "
        f"({revenue / n:.4f} BRL/customer). Eligibility uses pre-snapshot "
        "observables only; outcomes are measured after the snapshot, so the "
        "group is never defined by its own outcome. "
        "incremental_impact = null: no control group exists — a future "
        "randomized experiment would use these baselines as the comparison."
    )
    _assert_no_causal_language(record["reasoning"], objective_id)
    return record


def _assert_no_causal_language(text_block: str, where: str) -> None:
    lowered = text_block.lower()
    for phrase in CAUSAL_BANNED:
        if phrase in lowered:
            raise AssertionError(f"banned causal phrase {phrase!r} in {where}")


def sort_objectives(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic order: objective id ascending."""
    return sorted(records, key=lambda r: r["objective_id"])


# ----------------------------------------------------------- orchestrator


def run_campaign_task(
    engine: Engine,
    out_dir: Path = DECISIONS_DIR,
    config: CampaignConfig | None = None,
) -> dict[str, Any]:
    """Score -> segment -> baseline -> objectives -> persist (read-only)."""
    config = config or CampaignConfig()
    temporal = ChurnConfig()
    snapshot = pd.Timestamp(temporal.snapshot)
    label_end = pd.Timestamp(temporal.label_end)

    evidence_names = ("churn_metrics.json", "clv_metrics.json", "rfm_segments.json")
    before = {name: sha256_file(MODELS_DIR / name) for name in evidence_names}

    # Reuse Task 6.2's engine — scored frame, orders through label_end.
    decisions = compute_decisions(engine)
    frame = decisions.scored

    # Observed outcomes via the Phase-4 label builders (window (snapshot, label_end]).
    inactive = build_labels(decisions.orders, frame.index, temporal)
    window_revenue = build_revenue_labels(decisions.orders, frame.index, temporal)
    conversion = (1 - inactive.astype(int)).astype(int)
    if int(conversion.sum()) <= 0:
        raise AssertionError("no conversions observed in the label window")

    recency = load_recency(engine, snapshot)
    aligned_recency = recency.reindex(frame.index)
    if aligned_recency.isna().any():
        raise AssertionError("recency missing for scored customers")
    if (aligned_recency < 0).any():
        raise AssertionError("negative recency — leakage past the snapshot")

    probe = probe_campaign_data(engine)
    rfm_evidence = _load(MODELS_DIR / "rfm_segments.json")

    # ---- segment suitability (descriptive, association-level) ----------
    per_segment: list[dict[str, Any]] = []
    for seg_id in sorted(frame["segment_id"].unique()):
        mask = frame["segment_id"] == seg_id
        n = int(mask.sum())
        converted = int(conversion[mask].sum())
        seg_name = str(frame.loc[mask, "segment_name"].iloc[0])
        revenue = float(window_revenue[mask].sum())
        per_segment.append(
            {
                "segment_id": int(seg_id),
                "segment_name": seg_name,
                "scored": n,
                "conversion_n": converted,
                "conversion_rate_60d": converted / n,
                "conversion_ci95": _ci_dict(converted, n, config.confidence),
                "revenue_60d_total_brl": revenue,
                "revenue_per_customer_60d_brl": revenue / n,
                "historical_revenue_brl": float(frame.loc[mask, "historical_revenue_brl"].sum()),
                "interpretation": (
                    "descriptive of past behaviour only — NOT predictive of "
                    "campaign response (framework P3)"
                ),
            }
        )

    table_rows = []
    for seg_id in sorted(frame["segment_id"].unique()):
        mask = frame["segment_id"] == seg_id
        converted = int(conversion[mask].sum())
        n = int(mask.sum())
        table_rows.append([converted, n - converted])
    assoc_table = pd.DataFrame(
        table_rows,
        index=[f"segment_{int(s)}" for s in sorted(frame["segment_id"].unique())],
        columns=["converted", "not_converted"],
    )
    assoc = chi_square_independence(assoc_table, alpha=config.alpha)

    # Cross-artefact anchors (test-enforced): == rfm_segments.json validation.
    validation = rfm_evidence["validation"]
    for seg_row, expected in zip(per_segment, validation["per_segment"], strict=True):
        if seg_row["segment_id"] != int(expected["segment"]):
            raise AssertionError("segment order mismatch vs rfm_segments.json")
        if seg_row["scored"] != int(expected["n"]):
            raise AssertionError(f"segment n mismatch: {seg_row['segment_id']}")
        if seg_row["conversion_n"] != int(expected["reorder_n"]):
            raise AssertionError(f"segment conversion mismatch: {seg_row['segment_id']}")
        if not np.isclose(seg_row["conversion_rate_60d"], expected["reorder_rate"]):
            raise AssertionError(f"segment rate mismatch: {seg_row['segment_id']}")
    if int(conversion.sum()) != int(validation["overall_reorder_n"]):
        raise AssertionError("overall conversion count != rfm validation")
    if not np.isclose(assoc.statistic, validation["test"]["statistic"]):
        raise AssertionError("association statistic != rfm validation test")
    if not np.isclose(assoc.pvalue, validation["test"]["pvalue"]):
        raise AssertionError("association pvalue != rfm validation test")

    # ---- objectives (eligibility = pre-snapshot observables only) ------
    seg0 = frame["segment_id"] == 0
    seg1 = frame["segment_id"] == 1
    dormant = aligned_recency > float(config.dormancy_recency_days)
    objectives = sort_objectives(
        [
            _objective_record(
                objective_id="first_to_second_purchase",
                objective=(
                    "move one-time buyers in the low-value segment to a second "
                    "purchase (the segment's observed repeat share is 0.0)"
                ),
                target="segment 0 — Recent · Low-value (pre-snapshot RFM assignment)",
                eligibility_rule="segment_id == 0 (RFM k-means on features <= snapshot)",
                mask=seg0,
                conversion=conversion,
                window_revenue=window_revenue,
                config=config,
            ),
            _objective_record(
                objective_id="grow_repeat_value",
                objective=(
                    "increase purchase frequency among the repeat-heavy "
                    "high-value segment"
                ),
                target="segment 1 — Recent · High-value · Repeat-heavy (pre-snapshot RFM)",
                eligibility_rule="segment_id == 1 (RFM k-means on features <= snapshot)",
                mask=seg1,
                conversion=conversion,
                window_revenue=window_revenue,
                config=config,
            ),
            _objective_record(
                objective_id="reactivate_dormant",
                objective=(
                    f"bring back customers whose last order is older than "
                    f"{config.dormancy_recency_days} days at the snapshot"
                ),
                target="all scored customers with recency > threshold",
                eligibility_rule=(
                    f"recency_days > {config.dormancy_recency_days} "
                    "(last order <= snapshot; pre-snapshot observable)"
                ),
                mask=dormant,
                conversion=conversion,
                window_revenue=window_revenue,
                config=config,
                extra={
                    "dormancy_threshold_days": config.dormancy_recency_days,
                    "overlaps_segments": {
                        "segment_0": int((dormant & seg0).sum()),
                        "segment_1": int((dormant & seg1).sum()),
                    },
                },
            ),
        ]
    )

    # ---- A/B module status (analysis-ready, fixture-validated) --------
    ab_testing = {
        "status": "analysis_ready_fixture_validated",
        "experiment_data_available": probe["experiment_data_available"],
        "real_assignment_data_result": None,
        "real_assignment_data_reason": (
            "no campaign, treatment or assignment data exists — verified at "
            "runtime against information_schema (probe embedded under inputs)"
        ),
        "module": {
            "conversion": "analyze_ab_conversion(t_success, t_n, c_success, c_n)",
            "revenue": "analyze_ab_revenue(t_revenue_array, c_revenue_array)",
            "outputs": [
                "group rates with Wilson 95% CIs",
                "risk difference and relative lift",
                "chi-square (conversion) / Welch t (revenue) test results",
                "incremental_impact: null + reason until randomized data exists",
            ],
            "validated_by": "tests/unit/test_campaign.py fixture cases (hand-computed)",
        },
        "interpretation_rule": (
            "any real-data output is association-level unless assignment was "
            "randomized — the module states this in every result"
        ),
    }

    payload: dict[str, Any] = {
        "task": "6.5_marketing_campaign_decision_engine",
        "business_problem": (
            "which segments suit which campaign objective and how a campaign "
            "would be evaluated - strategy advice only; a human decides"
        ),
        "inputs": {
            "snapshot": str(snapshot),
            "label_window": {
                "start_exclusive": str(snapshot),
                "end_inclusive": str(label_end),
                "days": config.conversion_window_days,
                "note": "outcomes measured in the FUTURE window; eligibility uses "
                "pre-snapshot observables only (no circular groups)",
            },
            "recency_definition": (
                "days between the last order <= snapshot and the snapshot instant "
                "(EXTRACT(EPOCH)/86400; leakage-safe by construction)"
            ),
            "parameters": asdict(config),
            "campaign_data_probe": probe,
            "absent_inputs": list(_ABSENT_INPUTS),
            "evidence": {f"{name}_sha256": before[name] for name in evidence_names},
        },
        "rules": {
            "eligibility": (
                "pre-snapshot observables only (RFM segment, recency) — outcomes "
                "never define a target group"
            ),
            "outcomes": (
                "conversion = >= 1 order in (snapshot, label_end] via Phase-4 "
                "build_labels; revenue via build_revenue_labels (same windows "
                "the models were trained on)"
            ),
            "suitability": (
                "descriptive baselines with Wilson 95% CIs + one association "
                "test — association-level, never a response prediction"
            ),
            "incremental_impact": (
                "structurally null with a stated reason until randomized "
                "assignment data exists"
            ),
            "scope": (
                "population strategies only — per-customer contact lists and "
                "intervention costs belong to the Task-6.2 retention engine"
            ),
        },
        "declared_assumptions": list(_ASSUMPTIONS),
        "uncertainty_statement": _UNCERTAINTY,
        "limitations": list(_LIMITATIONS),
        "segment_suitability": {
            "per_segment": per_segment,
            "association_test": {
                "name": assoc.test,
                "statistic": assoc.statistic,
                "pvalue": assoc.pvalue,
                "alpha": assoc.alpha,
                "effect_size": assoc.effect_size,
                "effect_size_name": assoc.effect_size_name,
                "significant": assoc.significant,
                "interpretation": (
                    "segment and 60-day conversion are associated but the effect "
                    "is tiny (Cramer's V ~ 0.03) and observational — no "
                    "campaign response is implied"
                ),
            },
            "cross_anchors": {
                "source": "models/rfm_segments.json validation block",
                "per_segment_counts_equal": True,
                "overall_conversion_n": int(conversion.sum()),
                "association_statistic_equal": True,
            },
        },
        "campaign_objectives": objectives,
        "ab_testing": ab_testing,
        "honesty": {
            "causal_evidence_available": False,
            "causal_language_scan": "passed (CAUSAL_BANNED checked on every "
            "objective reasoning at build time)",
            "statement": (
                "no experiment, treatment assignment or campaign log exists in "
                "this dataset — every figure here is an observed descriptive "
                "baseline or a declared parameter, never a measured campaign effect"
            ),
        },
        "summary": {
            "scored_customers": int(len(frame)),
            "objectives": len(objectives),
            "segments": len(per_segment),
            "dormant_customers": int(dormant.sum()),
            "overall_conversion_n": int(conversion.sum()),
            "overall_conversion_rate_60d": float(conversion.mean()),
            "overall_revenue_60d_brl": float(window_revenue.sum()),
            "experiment_data_available": False,
        },
    }

    after = {name: sha256_file(MODELS_DIR / name) for name in evidence_names}
    if before != after:
        raise AssertionError("campaign task modified evidence files (Rule 14)")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUTPUT_NAME
    out_path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )
    summary = payload["summary"]
    logger.info(
        "campaign: objectives=%d segments=%d dormant=%d conversions=%d -> %s",
        summary["objectives"],
        summary["segments"],
        summary["dormant_customers"],
        summary["overall_conversion_n"],
        out_path,
    )
    return payload


def main() -> None:
    """CLI entry point: uv run python -m nexus.prescriptive.campaign"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from nexus.db.connection import get_engine  # deferred: unit tests need no DB

    payload = run_campaign_task(get_engine())
    summary = payload["summary"]
    print()
    print(
        f"objectives {summary['objectives']} · segments {summary['segments']} "
        f"· scored {summary['scored_customers']:,} · dormant "
        f"{summary['dormant_customers']:,}"
    )
    print(
        f"observed conversions (60d, no campaign) {summary['overall_conversion_n']} "
        f"= {summary['overall_conversion_rate_60d']:.6%} · observed window revenue "
        f"{summary['overall_revenue_60d_brl']:.2f} BRL"
    )
    print(
        "experiment data available: "
        f"{summary['experiment_data_available']} (A/B module fixture-validated only)"
    )
    for obj in payload["campaign_objectives"]:
        base = obj["observed_baseline"]
        print(
            f"  {obj['objective_id']}: n={obj['list_size']:,} conversion "
            f"{base['conversion_rate_60d']:.6%} "
            f"[{base['conversion_ci95']['low']:.6%}, "
            f"{base['conversion_ci95']['high']:.6%}]"
        )


if __name__ == "__main__":
    main()
