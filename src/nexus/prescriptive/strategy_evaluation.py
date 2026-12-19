"""Retention strategy evaluation and prioritisation — Phase 6, Task 6.3.

Business problem: before the contact budget is spent, compare the
candidate interventions, expose how much the plan depends on the declared
recovery-rate assumption, and show which ranking criterion concentrates
observed outcomes — without presenting any of it as a measured effect.

Contract (docs/decision_framework.md P1 + cross-cutting rules 1/4/5):

1. REUSE, no duplication: decisions come from
   `nexus.prescriptive.retention.compute_decisions` (the Task-6.2 engine,
   run once); observed outcomes come from the Phase-4 label builders
   `build_labels` / `build_revenue_labels`, whose window is exactly the
   training label window `(snapshot, label_end]` (ADR-023/024) — the
   evaluation cannot drift from the models' own target window.
2. PREDICTION vs EFFECT (rule 4): `predicted_*` keys are model outputs;
   `observed_*` keys are the population's natural post-snapshot behaviour
   (no customer was actually contacted); `incremental_effect` is ALWAYS
   null with a stated reason — no experiment exists in this dataset.
3. Sensitivity over the declared recovery rate makes that assumption's
   leverage visible instead of hiding it (S1: formulas are unit-tested
   against hand-computed examples).
4. Deterministic: same inputs => byte-identical JSON; no timestamps;
   allow_nan=False; display rounding %.6g in rendered text only.

Artefact: decisions/retention_strategy_evaluation.json
CLI:     uv run python -m nexus.prescriptive.strategy_evaluation
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine

from nexus.ml.churn import MODELS_DIR, ChurnConfig, build_labels
from nexus.ml.clv import build_revenue_labels
from nexus.prescriptive.retention import (
    _LIMITATIONS,
    _UNCERTAINTY,
    BUNDLES,
    DECISIONS_DIR,
    EVIDENCE_JSONS,
    RetentionConfig,
    _assumptions,
    _json_default,
    annotate_eligible,
    compute_decisions,
    select_contact_list,
    sha256_file,
)
from nexus.prescriptive.retention import (
    OUTPUT_NAME as RECOMMENDATIONS_NAME,
)

logger = logging.getLogger(__name__)

OUTPUT_NAME = "retention_strategy_evaluation.json"

# Declared, fixed order — the criteria table is read top to bottom.
CRITERIA = (
    "composite_priority",
    "revenue_at_risk_only",
    "churn_risk_only",
    "customer_id_reference",
)

SENSITIVITY_RATES = (0.05, 0.10, 0.20)

_PREDICTED_VS_INCREMENTAL = (
    "Predicted retention probability ranks customers by how likely they are to "
    "reorder on their own; incremental treatment effect would measure how much an "
    "intervention CHANGES that probability. The first exists here as a model output "
    "(discrimination is weak — see models/churn_metrics.json); the second does not: "
    "no experiment, treatment log or control group exists in this dataset, so every "
    "benefit figure in this artefact is a declared-assumption projection."
)

_CAUSAL_EVIDENCE_REASON = (
    "no treatment/control groups, campaign log or assignment data exists in the "
    "9 CSVs or 27 tables (observed during the Phase-6 pre-inspection)"
)

_OBSERVED_NOTE = (
    "observed_* values are the marketplace's natural behaviour in the 60 days after "
    "the scoring snapshot: no customer in this project was contacted, so these "
    "outcomes validate ranking association only and can never be attributed to an "
    "intervention"
)

_PRED = "model prediction (Platt-calibrated propensity) — not an outcome"
_OBS = "observed natural outcome in (snapshot, label_end] — association only"
_OBSREV = "observed natural outcome window revenue — association only"
_HIST = "observed history (60 days before the snapshot)"
_COST = "declared parameter x rule table — not an observed spend"
_BEN = "declared recovery-rate projection — not a measured effect"

_METRIC_PROVENANCE = {
    "predicted_reorder_rate": _PRED,
    "top_k_predicted_reorder_rate": _PRED,
    "observed_reorder_rate_60d": _OBS,
    "top_k_observed_reorder_rate_60d": _OBS,
    "observed_future_revenue_brl": _OBSREV,
    "top_k_observed_future_revenue_brl": _OBSREV,
    "revenue_at_risk_brl": _HIST,
    "top_k_revenue_at_risk_brl": _HIST,
    "contact_list_cost_brl": _COST,
    "total_cost_brl": _COST,
    "contact_list_declared_benefit_brl": _BEN,
    "total_declared_benefit_brl": _BEN,
    "incremental_effect": "always null — no experimental or causal evidence exists",
}

# annotate_eligible needs these; sensitivity re-derives them per rate.
BASE_COLUMNS = (
    "customer_id",
    "segment_id",
    "revenue_at_risk_brl",
    "aov_brl",
    "share_orders_late",
    "churn_risk",
    "observed_will_reorder",
    "observed_future_revenue_brl",
)


# ------------------------------------------------------------------ sections

def attach_outcomes(result: Any, temporal: ChurnConfig) -> pd.DataFrame:
    """Add observed 60-day outcomes to the eligible frame (Phase-4 windows)."""
    eligible = result.eligible
    inactive = build_labels(result.orders, eligible.index, temporal)
    future = build_revenue_labels(result.orders, eligible.index, temporal)
    out = eligible.copy()
    out["observed_will_reorder"] = 1 - inactive.astype(int)
    out["observed_future_revenue_brl"] = future.astype(float)
    return out


def cost_table(config: RetentionConfig) -> dict[str, Any]:
    """Declared intervention costs — parameters, not observed vendor prices."""
    return {
        "service_recovery": {"fixed_brl": config.cost_service_recovery_brl},
        "loyalty_recognition": {"fixed_brl": config.cost_loyalty_recognition_brl},
        "automated_reengagement": {"fixed_brl": config.cost_automated_reengagement_brl},
        "discount_10pct": {
            "proportional_rate": config.discount_rate,
            "basis": "customer AOV",
            "min_revenue_at_risk_brl": config.discount_min_revenue_at_risk_brl,
        },
        "no_action": {"fixed_brl": 0.0},
        "provenance": "declared parameters in RetentionConfig — not observed costs",
    }


def _rate(value: float | None) -> float | None:
    """Guarded ratio: null instead of division-by-zero (allow_nan=False)."""
    return None if value is None else float(value)


def strategy_comparison(
    eligible: pd.DataFrame, contact: pd.DataFrame, config: RetentionConfig
) -> list[dict[str, Any]]:
    """One row per intervention actually present in the eligible population.

    Costs/benefits are counted on the CONTACT list (money only moves when
    someone is contacted); predicted vs observed rates are computed over
    ALL eligible recipients of that intervention.
    """
    total_rar = float(eligible["revenue_at_risk_brl"].sum())
    rows: list[dict[str, Any]] = []
    for name in sorted(eligible["intervention"].unique()):
        sub = eligible[eligible["intervention"] == name]
        csub = contact[contact["intervention"] == name]
        cost = float(csub["cost_brl"].sum())
        benefit = float(csub["expected_benefit_brl"].sum())
        sub_rar = float(sub["revenue_at_risk_brl"].sum())
        rows.append(
            {
                "intervention": str(name),
                "eligible_count": int(len(sub)),
                "contact_list_count": int(len(csub)),
                "revenue_at_risk_brl": sub_rar,
                "share_of_at_risk_revenue": _rate(sub_rar / total_rar) if total_rar else None,
                "contact_list_cost_brl": cost,
                "contact_list_declared_benefit_brl": benefit,
                "benefit_cost_ratio": _rate(benefit / cost) if cost > 0 else None,
                "mean_priority_score": float(sub["priority_score"].mean()),
                "predicted_reorder_rate": float(sub["p_reorder_calibrated"].mean()),
                "observed_reorder_rate_60d": float(sub["observed_will_reorder"].mean()),
                "observed_future_revenue_brl": float(sub["observed_future_revenue_brl"].sum()),
                "incremental_effect": None,
                "incremental_effect_reason": _CAUSAL_EVIDENCE_REASON,
            }
        )
    return rows


def ranking_criteria_comparison(
    eligible: pd.DataFrame, config: RetentionConfig, k: int
) -> list[dict[str, Any]]:
    """Top-k under four declared criteria, measured on OBSERVED outcomes.

    Association-level only (framework S7): the outcome columns describe
    what happened to the ranked customers naturally — nobody was
    contacted, so no criterion can be credited with them.
    """
    total_rar = float(eligible["revenue_at_risk_brl"].sum())
    total_obs_rev = float(eligible["observed_future_revenue_brl"].sum())
    ordered = {
        "composite_priority": eligible.sort_values(
            ["priority_score", "customer_id"], ascending=[False, True], kind="mergesort"
        ),
        "revenue_at_risk_only": eligible.sort_values(
            ["revenue_at_risk_brl", "customer_id"], ascending=[False, True], kind="mergesort"
        ),
        "churn_risk_only": eligible.sort_values(
            ["churn_risk", "customer_id"], ascending=[False, True], kind="mergesort"
        ),
        "customer_id_reference": eligible.sort_values(
            ["customer_id"], kind="mergesort"
        ),
    }
    rows: list[dict[str, Any]] = []
    for criterion in CRITERIA:
        top = ordered[criterion].head(k)
        top_rar = float(top["revenue_at_risk_brl"].sum())
        top_obs_rev = float(top["observed_future_revenue_brl"].sum())
        rows.append(
            {
                "criterion": criterion,
                "top_k": int(len(top)),
                "top_k_revenue_at_risk_brl": top_rar,
                "share_of_at_risk_revenue": _rate(top_rar / total_rar) if total_rar else None,
                "top_k_predicted_reorder_rate": float(top["p_reorder_calibrated"].mean()),
                "top_k_observed_reorders_60d": int(top["observed_will_reorder"].sum()),
                "top_k_observed_reorder_rate_60d": (
                    float(top["observed_will_reorder"].mean()) if len(top) else None
                ),
                "top_k_observed_future_revenue_brl": top_obs_rev,
                "share_of_observed_future_revenue": (
                    _rate(top_obs_rev / total_obs_rev) if total_obs_rev else None
                ),
                "interpretation": (
                    "association-level: natural outcomes of the ranked customers; "
                    "no intervention was delivered to anyone"
                ),
            }
        )
    return rows


def sensitivity_analysis(
    eligible: pd.DataFrame, config: RetentionConfig, rates: tuple[float, ...]
) -> list[dict[str, Any]]:
    """Re-run the rule table at each declared recovery rate (pure, DB-free).

    Exposes how much of the plan is an assumption: the cost gate moves
    with the rate, the ranking does not (priority ignores it by design).
    """
    base = eligible.loc[:, list(BASE_COLUMNS)]
    rows: list[dict[str, Any]] = []
    for rate in rates:
        cfg = replace(config, recovery_rate=rate)
        annotated = annotate_eligible(base, cfg)
        counts = {
            str(k): int(v)
            for k, v in sorted(annotated["intervention"].value_counts().items())
        }
        actioned = annotated[annotated["intervention"] != "no_action"]
        contact = select_contact_list(annotated, cfg)
        rows.append(
            {
                "recovery_rate": float(rate),
                "intervention_counts": counts,
                "actioned": int(len(actioned)),
                "contact_list_size": int(len(contact)),
                "total_cost_brl": float(contact["cost_brl"].sum()),
                "total_declared_benefit_brl": float(contact["expected_benefit_brl"].sum()),
                "actioned_observed_reorders_60d": int(actioned["observed_will_reorder"].sum()),
                "actioned_observed_reorder_rate_60d": (
                    float(actioned["observed_will_reorder"].mean())
                    if len(actioned)
                    else None
                ),
            }
        )
    return rows


def honesty_block() -> dict[str, Any]:
    """The rule-4 statement, in one testable place."""
    return {
        "predicted_vs_incremental": _PREDICTED_VS_INCREMENTAL,
        "causal_evidence_available": False,
        "causal_evidence_reason": _CAUSAL_EVIDENCE_REASON,
        "observed_outcome_note": _OBSERVED_NOTE,
    }


def population_outcomes(
    scored_index: pd.Index,
    eligible: pd.DataFrame,
    contact: pd.DataFrame,
    orders: pd.DataFrame,
    temporal: ChurnConfig,
) -> dict[str, Any]:
    """Observed 60-day outcomes per population slice (natural behaviour)."""
    inactive_all = build_labels(orders, scored_index, temporal)
    observed_all = 1 - inactive_all.astype(int)
    future_all = build_revenue_labels(orders, scored_index, temporal)

    def slice_stats(n: int, reorders: int, revenue: float) -> dict[str, Any]:
        return {
            "n": int(n),
            "observed_reorders_60d": int(reorders),
            "observed_reorder_rate_60d": float(reorders / n) if n else None,
            "observed_future_revenue_brl": float(revenue),
        }

    scored_stats = slice_stats(
        len(scored_index), int(observed_all.sum()), float(future_all.sum())
    )
    eligible_stats = slice_stats(
        len(eligible),
        int(eligible["observed_will_reorder"].sum()),
        float(eligible["observed_future_revenue_brl"].sum()),
    )
    contact_stats = slice_stats(
        len(contact),
        int(contact["observed_will_reorder"].sum()),
        float(contact["observed_future_revenue_brl"].sum()),
    )
    base = eligible_stats["observed_reorder_rate_60d"]
    contact_rate = contact_stats["observed_reorder_rate_60d"]
    return {
        "scored": scored_stats,
        "eligible": eligible_stats,
        "contact_list": contact_stats,
        "S7_preliminary": {
            "status": "preliminary — formally validated at Task 6.9 (criterion S7)",
            "contact_list_vs_eligible_base_rate_ratio": (
                _rate(contact_rate / base) if base and contact_rate is not None else None
            ),
            "note": (
                "association-level validation of ranking usefulness on held-out "
                "outcomes; not evidence that contacting produces reorders"
            ),
        },
    }


# --------------------------------------------------------------- orchestrator

def run_evaluation(
    engine: Engine,
    out_dir: Path = DECISIONS_DIR,
    config: RetentionConfig | None = None,
) -> dict[str, Any]:
    """Score once via Task 6.2's engine -> evaluate -> persist (read-only)."""
    config = config or RetentionConfig()
    temporal = ChurnConfig()

    guard_paths = [MODELS_DIR / name for name in (*EVIDENCE_JSONS, *BUNDLES)]
    # the 6.2 artefact is consumed from its canonical home regardless of
    # where THIS run writes its own output
    recommendations_path = DECISIONS_DIR / RECOMMENDATIONS_NAME
    if recommendations_path.is_file():
        guard_paths.append(recommendations_path)
    before = {path: sha256_file(path) for path in guard_paths}

    result = compute_decisions(engine, config)
    eligible = attach_outcomes(result, temporal)
    contact = result.contact.merge(
        eligible[["customer_id", "observed_will_reorder", "observed_future_revenue_brl"]],
        on="customer_id",
        how="left",
    )
    if contact[["observed_will_reorder", "observed_future_revenue_brl"]].isna().any().any():
        raise AssertionError("contact-list outcomes missing — eligible/ contact drift")

    payload: dict[str, Any] = {
        "task": "6.3_retention_strategy_evaluation_and_prioritisation",
        "business_problem": (
            "compare retention interventions, expose assumption leverage and rank "
            "criteria before the contact budget is spent - advice only; a human decides"
        ),
        "inputs": {
            "engine": "nexus.prescriptive.retention.compute_decisions (Task 6.2, reused)",
            "parameters": asdict(config),
            "eligibility_rule": (
                f"observed revenue > 0 in (snapshot - {config.revenue_window_days}d, snapshot]"
            ),
            "cost_gate": "paid intervention only if recovery_rate * revenue_at_risk >= cost",
            "cost_table": cost_table(config),
            "outcome_window": (
                f"(snapshot, label_end] = ({temporal.snapshot}, {temporal.label_end}] - "
                "the Phase-4 training label window, reused unchanged"
            ),
        },
        "honesty": honesty_block(),
        "metric_provenance": dict(_METRIC_PROVENANCE),
        "declared_assumptions": [
            *_assumptions(config),
            f"sensitivity rates {list(SENSITIVITY_RATES)} are declared scenarios, not estimates",
        ],
        "uncertainty_statement": _UNCERTAINTY,
        "limitations": [
            *_LIMITATIONS,
            "observed outcomes predate any intervention: this project ran no contact campaign",
            "strategy-level observed rates are unadjusted natural base rates — no control "
            "group exists to adjust them against",
        ],
        "strategy_comparison": strategy_comparison(eligible, contact, config),
        "ranking_criteria_comparison": ranking_criteria_comparison(
            eligible, config, config.max_contacts
        ),
        "ranking_decision": (
            "the composite priority formula (Task 6.2, ADR-031) remains the canonical "
            "ranking; the criteria table is association-level evidence for that choice, "
            "not a switch — changing the criterion would change who gets contacted"
        ),
        "sensitivity_recovery_rate": sensitivity_analysis(
            eligible, config, SENSITIVITY_RATES
        ),
        "population_outcomes_60d": population_outcomes(
            result.scored.index, eligible, contact, result.orders, temporal
        ),
        "evidence": {
            **{f"{name}_sha256": sha256_file(MODELS_DIR / name) for name in EVIDENCE_JSONS},
            **{f"{name}_sha256": sha256_file(MODELS_DIR / name) for name in BUNDLES},
            **(
                {f"{RECOMMENDATIONS_NAME}_sha256": sha256_file(recommendations_path)}
                if recommendations_path.is_file()
                else {}
            ),
        },
    }

    after = {path: sha256_file(path) for path in guard_paths}
    if before != after:
        raise AssertionError("evaluation modified an input file (Rule 14 violation)")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUTPUT_NAME
    out_path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )
    logger.info(
        "evaluation: strategies=%d criteria=%d sensitivity_rates=%d -> %s",
        len(payload["strategy_comparison"]),
        len(payload["ranking_criteria_comparison"]),
        len(payload["sensitivity_recovery_rate"]),
        out_path,
    )
    return payload


def main() -> None:
    """CLI entry point: uv run python -m nexus.prescriptive.strategy_evaluation"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from nexus.db.connection import get_engine  # deferred: unit tests need no DB

    payload = run_evaluation(get_engine())
    print()
    print("strategy comparison (contact-list money, eligible-population rates):")
    for row in payload["strategy_comparison"]:
        ratio = row["benefit_cost_ratio"]
        print(
            f"  {row['intervention']:<24} eligible {row['eligible_count']:>6,} "
            f"contacted {row['contact_list_count']:>5,} "
            f"cost {row['contact_list_cost_brl']:>8.2f} "
            f"benefit {row['contact_list_declared_benefit_brl']:>10.2f} "
            f"b/c {'n/a' if ratio is None else f'{ratio:.6g}'} "
            f"obs60d {row['observed_reorder_rate_60d']:.4f}"
        )
    print("sensitivity (declared recovery rate):")
    for row in payload["sensitivity_recovery_rate"]:
        print(
            f"  rate {row['recovery_rate']:.0%}: actioned {row['actioned']:,} "
            f"contacted {row['contact_list_size']:,} "
            f"cost {row['total_cost_brl']:.2f} benefit {row['total_declared_benefit_brl']:.2f}"
        )
    outcomes = payload["population_outcomes_60d"]
    print(
        f"observed 60d: scored {outcomes['scored']['observed_reorders_60d']:,} reorders "
        f"({outcomes['scored']['observed_reorder_rate_60d']:.4f}) · "
        f"contact list {outcomes['contact_list']['observed_reorders_60d']:,} "
        f"({outcomes['contact_list']['observed_reorder_rate_60d']:.4f})"
    )


if __name__ == "__main__":
    main()
