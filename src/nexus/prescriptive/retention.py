"""Customer retention decision engine — Phase 6, Task 6.2.

Business problem: at the scoring snapshot, decide which customers to
contact this cycle, with which intervention, under a declared contact
cap — and be able to explain every recommendation.

Design contract (tested; the framework is docs/decision_framework.md):

1. READ-ONLY inputs: the three saved bundles (churn, CLV, RFM) and the
   metrics JSONs are consumed exactly as shipped — no refitting, no
   Phase-4 edits. Scoring reuses the training feature builders
   (load_churn_data -> build_features -> build_matrix with the bundle's
   own state_categories/fill_values), so scores are the models' outputs
   on the same contract they were validated under.
2. Value sizing uses OBSERVED history only: revenue at risk = revenue
   in the N-day window before the snapshot. The CLV value model is
   emitted as a supporting prediction but never sizes recommendations
   (its MAE edge over baseline is not statistically distinguishable —
   docs/decision_framework.md §2.2).
3. Cost gate: a paid intervention is recommended only when
   expected benefit = declared recovery rate x observed at-risk revenue
   >= its declared cost. Churn probability NEVER selects an
   intervention; it only contributes to ranking.
4. Discounts additionally require segment-1 value justification — a
   discount is never recommended because churn probability is high.
5. Every recommendation carries reasoning, assumptions, uncertainty
   and limitations (framework S4); benefit figures are declared-assumption
   projections, never measured effects (framework S5).
6. Deterministic: same warehouse + same bundles => byte-identical JSON
   (sorted by priority desc then customer id; no timestamps;
   allow_nan=False).

Artefact: decisions/retention_recommendations.json
CLI:     uv run python -m nexus.prescriptive.retention

Task 6.3 reuses `compute_decisions` verbatim (no second scoring path);
`run_retention_task` is the same computation plus the JSON write.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.engine import Engine

from nexus.evaluation.model_reports import _load
from nexus.ml.churn import (
    MODELS_DIR,
    ChurnConfig,
    build_features,
    build_matrix,
    load_churn_data,
    positive_proba,
)
from nexus.ml.clv import apply_platt_calibrator, predict_value
from nexus.ml.rfm import build_rfm

logger = logging.getLogger(__name__)

REPO_ROOT = MODELS_DIR.parent
DECISIONS_DIR = REPO_ROOT / "decisions"
OUTPUT_NAME = "retention_recommendations.json"

EVIDENCE_JSONS = ("churn_metrics.json", "clv_metrics.json", "rfm_segments.json")
BUNDLES = ("churn_model.joblib", "clv_model.joblib", "rfm_model.joblib")

# Phrases banned from generated artefacts (framework S5 honesty gate).
CAUSAL_BANNED = (
    "uplift",
    "will increase",
    "causes",
    "caused by",
    "guaranteed",
    "proven to",
)

_UNCERTAINTY = (
    "No treatment-effect estimate exists for this customer: the probability is a "
    "model output from observational data and the expected benefit is an "
    "assumption-based projection, not a measured effect."
)

_LIMITATIONS = [
    "observational data only — no treatment/control groups exist in this dataset",
    "single marketplace snapshot (2016-2018); reorder base rate below 1% in every cohort",
    "value model's MAE edge over the mean baseline is not statistically distinguishable "
    "(paired CI spans 0) — sizing uses observed revenue only",
    "calibrated probability level rests on Platt scaling fitted on the validation cohort",
]


@dataclass(frozen=True)
class RetentionConfig:
    """Declared planning parameters — every one is an assumption, not a measurement."""

    recovery_rate: float = 0.10
    revenue_window_days: int = 60
    max_contacts: int = 2000
    cost_service_recovery_brl: float = 25.0
    cost_loyalty_recognition_brl: float = 5.0
    cost_automated_reengagement_brl: float = 1.0
    discount_rate: float = 0.10
    discount_min_revenue_at_risk_brl: float = 100.0
    weight_value: float = 0.5
    weight_risk: float = 0.3
    weight_segment: float = 0.2


# ------------------------------------------------------------------ helpers

def sha256_file(path: Path) -> str:
    """Content digest of an input file (provenance, Rule 14)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revenue_at_risk(
    orders: pd.DataFrame,
    config: RetentionConfig,
    temporal: ChurnConfig,
) -> pd.Series:
    """Observed revenue per customer in (snapshot - window, snapshot].

    Strict lower bound, inclusive upper bound — the same midnight-instant
    convention as the feature contract (ADR-023). Customers with no order
    in the window are absent; callers fill them with 0.
    """
    snap = pd.Timestamp(temporal.snapshot)
    past = orders[orders["order_purchase_timestamp"] <= snap]
    start = snap - pd.Timedelta(days=config.revenue_window_days)
    window = past[past["order_purchase_timestamp"] > start]
    return window.groupby("customer_unique_id")["revenue"].sum().astype(float)


def assign_intervention(
    segment_id: int,
    revenue_at_risk_brl: float,
    aov_brl: float,
    share_orders_late: float,
    config: RetentionConfig,
) -> tuple[str, float]:
    """(intervention, cost_brl) — deterministic rule table, no randomness.

    Precedence (documented, not emergent):
      segment 1: service failure -> service recovery (fix cause before discounting);
                 else value-gated discount; else low-cost recognition; else nothing.
      segment 0: automated re-engagement when the cost gate passes; never a discount.
    Every paid branch re-checks benefit >= cost (the cost gate). Churn
    probability is not an argument here by design.
    """
    if revenue_at_risk_brl <= 0:
        return "no_action", 0.0
    benefit = config.recovery_rate * revenue_at_risk_brl
    if segment_id == 1:
        if share_orders_late > 0 and benefit >= config.cost_service_recovery_brl:
            return "service_recovery", config.cost_service_recovery_brl
        discount_cost = config.discount_rate * aov_brl
        if (
            aov_brl > 0
            and revenue_at_risk_brl >= config.discount_min_revenue_at_risk_brl
            and benefit >= discount_cost
        ):
            return "discount_10pct", float(discount_cost)
        if benefit >= config.cost_loyalty_recognition_brl:
            return "loyalty_recognition", config.cost_loyalty_recognition_brl
        return "no_action", 0.0
    if benefit >= config.cost_automated_reengagement_brl:
        return "automated_reengagement", config.cost_automated_reengagement_brl
    return "no_action", 0.0


def priority_scores(frame: pd.DataFrame, config: RetentionConfig) -> pd.Series:
    """0-100 transparent composition over the eligible population.

    priority = 100 * (w_value * pct(revenue_at_risk)
                    + w_risk  * pct(churn_risk)
                    + w_seg   * segment_weight)
    Percentiles use average ranks (ties share a score); segment weight is
    1.0 for the high-value segment, 0.0 otherwise. Weights sum to 1.0.
    """
    value_pct = frame["revenue_at_risk_brl"].rank(method="average", pct=True)
    risk_pct = frame["churn_risk"].rank(method="average", pct=True)
    segment_weight = (frame["segment_id"] == 1).astype(float)
    score = 100.0 * (
        config.weight_value * value_pct
        + config.weight_risk * risk_pct
        + config.weight_segment * segment_weight
    )
    return score.astype(float)


def annotate_eligible(eligible: pd.DataFrame, config: RetentionConfig) -> pd.DataFrame:
    """Add intervention, cost, expected benefit and priority (pure, DB-free)."""
    out = eligible.copy()
    names: list[str] = []
    costs: list[float] = []
    benefits: list[float] = []
    for row in out.itertuples(index=False):
        name, cost = assign_intervention(
            int(row.segment_id),
            float(row.revenue_at_risk_brl),
            float(row.aov_brl),
            float(row.share_orders_late),
            config,
        )
        names.append(name)
        costs.append(cost)
        benefits.append(
            config.recovery_rate * float(row.revenue_at_risk_brl)
            if name != "no_action"
            else 0.0
        )
    out["intervention"] = names
    out["cost_brl"] = costs
    out["expected_benefit_brl"] = benefits
    out["priority_score"] = priority_scores(out, config).to_numpy()
    return out


def select_contact_list(annotated: pd.DataFrame, config: RetentionConfig) -> pd.DataFrame:
    """Actioned customers in deterministic priority order, capped at max_contacts."""
    actioned = annotated[annotated["intervention"] != "no_action"]
    ordered = actioned.sort_values(
        ["priority_score", "customer_id"], ascending=[False, True], kind="mergesort"
    )
    capped = ordered.head(config.max_contacts).reset_index(drop=True)
    capped.insert(0, "rank", range(1, len(capped) + 1))
    return capped


def _assumptions(config: RetentionConfig) -> list[str]:
    return [
        f"declared recovery rate {config.recovery_rate:.0%} of at-risk revenue — "
        "planning assumption with no experimental evidence behind it",
        "revenue at risk is observed history (window before the snapshot), not a forecast",
        "intervention costs are declared parameters, not vendor quotes",
        "cost gate: expected benefit >= cost for every paid intervention",
    ]


def _reasoning(row: Any, config: RetentionConfig) -> str:
    return (
        f"Observed {config.revenue_window_days}-day revenue at risk "
        f"{float(row.revenue_at_risk_brl):.2f} BRL (historical total "
        f"{float(row.historical_revenue_brl):.2f} BRL, AOV {float(row.aov_brl):.2f} BRL); "
        f"calibrated P(reorder)={float(row.p_reorder_calibrated):.4f} -> churn risk "
        f"{float(row.churn_risk):.4f}; RFM segment {int(row.segment_id)} "
        f"'{row.segment_name}'; {row.intervention} at declared cost "
        f"{float(row.cost_brl):.2f} BRL vs declared expected benefit "
        f"{float(row.expected_benefit_brl):.2f} BRL ({config.recovery_rate:.0%} of "
        "at-risk revenue) - cost gate passed; contact rank "
        f"{int(row.rank)} within the {config.max_contacts}-contact cap."
    )


def make_record(row: Any, config: RetentionConfig) -> dict[str, Any]:
    """One contact-list record with the four explanation fields (framework S4)."""
    return {
        "customer_id": str(row.customer_id),
        "rank": int(row.rank),
        "priority_score": float(row.priority_score),
        "segment_id": int(row.segment_id),
        "segment_name": str(row.segment_name),
        "churn_risk": float(row.churn_risk),
        "p_reorder_calibrated": float(row.p_reorder_calibrated),
        "p_reorder_raw": float(row.p_reorder_raw),
        "revenue_at_risk_brl": float(row.revenue_at_risk_brl),
        "historical_revenue_brl": float(row.historical_revenue_brl),
        "aov_brl": float(row.aov_brl),
        "value_pred_60d_brl": float(row.value_pred_60d_brl),
        "intervention": str(row.intervention),
        "cost_brl": float(row.cost_brl),
        "expected_benefit_brl": float(row.expected_benefit_brl),
        "expected_benefit_basis": (
            f"declared recovery rate {config.recovery_rate:.0%} x observed "
            f"{config.revenue_window_days}-day revenue at risk - assumption-based "
            "projection, not a measured effect"
        ),
        "within_budget": True,
        "reasoning": _reasoning(row, config),
        "assumptions": _assumptions(config),
        "uncertainty": _UNCERTAINTY,
        "limitations": list(_LIMITATIONS),
    }


def _json_default(obj: Any) -> Any:
    """numpy scalars -> python scalars; anything else fails loudly."""
    if isinstance(obj, np.integer | np.floating | np.bool_):
        return obj.item()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


# -------------------------------------------------------------- orchestrator

@dataclass(frozen=True)
class DecisionResult:
    """Everything Task 6.3 evaluates over — computed once, never re-implemented."""

    payload: dict[str, Any]
    scored: pd.DataFrame  # every scored customer (index = customer id)
    eligible: pd.DataFrame  # eligible, annotated: intervention/cost/benefit/priority
    contact: pd.DataFrame  # capped contact list with rank
    orders: pd.DataFrame  # orders through label_end — feeds observed outcomes


def compute_decisions(
    engine: Engine,
    config: RetentionConfig | None = None,
) -> DecisionResult:
    """Score -> rank -> intervene -> explain (read-only inputs, no write)."""
    config = config or RetentionConfig()
    temporal = ChurnConfig()

    churn_b = joblib.load(MODELS_DIR / "churn_model.joblib")
    clv_b = joblib.load(MODELS_DIR / "clv_model.joblib")
    rfm_b = joblib.load(MODELS_DIR / "rfm_model.joblib")

    # All three bundles must share the scoring snapshot they were trained on.
    for name, snapshot in (
        ("churn_model.joblib", str(churn_b["config"]["snapshot"])),
        ("clv_model.joblib", str(clv_b["config"]["snapshot"])),
        ("rfm_model.joblib", str(rfm_b["temporal_config"]["snapshot"])),
    ):
        if snapshot != str(temporal.snapshot):
            raise ValueError(
                f"{name} snapshot {snapshot} != scoring snapshot {temporal.snapshot}"
            )

    segment_names = {
        int(s["segment"]): str(s["name"])
        for s in _load(MODELS_DIR / "rfm_segments.json")["segments"]
    }

    data = load_churn_data(engine, temporal)
    features = build_features(data["orders"], data["items"], data["payments"], temporal)

    # -- churn risk: raw from the churn bundle, level from CLV's Platt ----
    X_churn = build_matrix(
        features, churn_b["state_categories"], pd.Series(churn_b["fill_values"])
    )
    p_raw_churn = positive_proba(churn_b["model"], X_churn[churn_b["feature_names"]])

    X_clv = build_matrix(features, clv_b["state_categories"], pd.Series(clv_b["fill_values"]))
    clv_cols = clv_b["feature_names"]
    p_raw_clv = positive_proba(clv_b["propensity_model"], X_clv[clv_cols])
    p_calibrated = apply_platt_calibrator(clv_b["platt_calibrator"], p_raw_clv)
    value_pred = predict_value(clv_b["value_model"], X_clv[clv_cols])
    # Phase 4 claims part 1 reproduces churn bit-for-bit; keep the observed
    # difference as evidence instead of asserting it away.
    raw_proba_max_diff = float(np.max(np.abs(p_raw_churn - p_raw_clv)))

    # -- segment: bundle scaler + kmeans (rfm_matrix refits — never use it
    #    at scoring time; rebuild the raw features with its formula) -------
    rfm = build_rfm(data["orders"], temporal)
    raw_matrix = pd.DataFrame(
        {
            "recency_days": rfm["recency_days"].astype(float),
            "log1p_frequency": np.log1p(rfm["frequency_orders"].astype(float)),
            "log1p_monetary": np.log1p(rfm["monetary_total"].astype(float)),
        },
        index=rfm.index,
    )
    scaled = rfm_b["scaler"].transform(raw_matrix[rfm_b["feature_names"]])
    X_segment = pd.DataFrame(
        scaled, index=raw_matrix.index, columns=rfm_b["feature_names"]
    )
    segment = pd.Series(
        rfm_b["kmeans"].predict(X_segment),
        index=rfm.index,
        name="segment_id",
    )

    # -- observed value at risk ------------------------------------------
    rar = revenue_at_risk(data["orders"], config, temporal)

    frame = pd.DataFrame(index=features.index)
    frame["p_reorder_raw"] = p_raw_churn
    frame["p_reorder_calibrated"] = p_calibrated
    frame["value_pred_60d_brl"] = value_pred
    frame["historical_revenue_brl"] = features["monetary_total"].astype(float)
    frame["aov_brl"] = features["monetary_mean"].astype(float)
    frame["share_orders_late"] = features["share_orders_late"].astype(float)
    aligned_segment = segment.reindex(frame.index)
    if aligned_segment.isna().any():
        raise AssertionError("segment assignment missing for scored customers")
    frame["segment_id"] = aligned_segment.astype(int)
    frame["segment_name"] = frame["segment_id"].map(segment_names)
    if frame["segment_name"].isna().any():
        raise AssertionError("segment name missing in rfm_segments.json")
    frame["revenue_at_risk_brl"] = rar.reindex(frame.index).fillna(0.0).astype(float)
    frame["churn_risk"] = 1.0 - frame["p_reorder_calibrated"]

    eligible = frame[frame["revenue_at_risk_brl"] > 0].copy()
    eligible.insert(0, "customer_id", eligible.index.astype(str))
    annotated = annotate_eligible(eligible, config)
    contact = select_contact_list(annotated, config)
    recommendations = [make_record(row, config) for row in contact.itertuples(index=False)]

    counts = {str(k): int(v) for k, v in sorted(annotated["intervention"].value_counts().items())}
    actioned = int(len(annotated) - counts.get("no_action", 0))
    by_segment: dict[str, dict[str, Any]] = {}
    for seg_id in sorted(frame["segment_id"].unique()):
        mask = frame["segment_id"] == seg_id
        by_segment[str(int(seg_id))] = {
            "name": str(frame.loc[mask, "segment_name"].iloc[0]),
            "scored": int(mask.sum()),
            "eligible": int((mask & (frame["revenue_at_risk_brl"] > 0)).sum()),
        }

    payload: dict[str, Any] = {
        "task": "6.2_customer_retention_decision_engine",
        "business_problem": (
            "prioritise which customers to contact this cycle, with which intervention, "
            "under a declared contact cap - advice only; a human decides"
        ),
        "parameters": asdict(config),
        "rules": {
            "eligibility": (
                f"observed revenue > 0 in (snapshot - {config.revenue_window_days}d, snapshot]"
            ),
            "cost_gate": "paid intervention only if recovery_rate * revenue_at_risk >= cost",
            "discount_rule": (
                "segment 1 only + value floor + cost gate; churn probability never "
                "selects a discount"
            ),
            "ranking": (
                "priority = 100 * (w_value*pct(revenue_at_risk) + w_risk*pct(churn_risk) "
                "+ w_segment*segment_weight); ties by customer_id"
            ),
            "contact_cap": config.max_contacts,
        },
        "declared_assumptions": _assumptions(config),
        "uncertainty_statement": _UNCERTAINTY,
        "limitations": list(_LIMITATIONS),
        "evidence": {
            **{f"{name}_sha256": sha256_file(MODELS_DIR / name) for name in EVIDENCE_JSONS},
            **{f"{name}_sha256": sha256_file(MODELS_DIR / name) for name in BUNDLES},
            "churn_vs_clv_raw_proba_max_abs_diff": raw_proba_max_diff,
        },
        "population": {
            "scored": int(len(frame)),
            "eligible": int(len(eligible)),
            "excluded_no_recent_revenue": int(len(frame) - len(eligible)),
            "revenue_at_risk_total_brl": float(eligible["revenue_at_risk_brl"].sum()),
            "by_segment": by_segment,
        },
        "summary": {
            "intervention_counts_all_eligible": counts,
            "gate_failed_no_action": int(counts.get("no_action", 0)),
            "actioned": actioned,
            "beyond_budget": int(actioned - len(contact)),
            "contact_list_size": int(len(contact)),
            "total_cost_brl": float(contact["cost_brl"].sum()),
            "total_expected_benefit_brl": float(contact["expected_benefit_brl"].sum()),
        },
        "recommendations": recommendations,
    }

    return DecisionResult(
        payload=payload,
        scored=frame,
        eligible=annotated,
        contact=contact,
        orders=data["orders"],
    )


def run_retention_task(
    engine: Engine,
    out_dir: Path = DECISIONS_DIR,
    config: RetentionConfig | None = None,
) -> dict[str, Any]:
    """compute_decisions -> persist the JSON artefact (byte-stable output)."""
    result = compute_decisions(engine, config)
    payload = result.payload

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUTPUT_NAME
    out_path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )
    logger.info(
        "retention: scored=%d eligible=%d contact_list=%d total_cost=%.2f -> %s",
        payload["population"]["scored"],
        payload["population"]["eligible"],
        payload["summary"]["contact_list_size"],
        payload["summary"]["total_cost_brl"],
        out_path,
    )
    return payload


def main() -> None:
    """CLI entry point: uv run python -m nexus.prescriptive.retention"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from nexus.db.connection import get_engine  # deferred: unit tests need no DB

    payload = run_retention_task(get_engine())
    pop, summary = payload["population"], payload["summary"]
    print()
    print(f"scored {pop['scored']:,} · eligible {pop['eligible']:,} · "
          f"contact list {summary['contact_list_size']:,}")
    print(f"interventions: {summary['intervention_counts_all_eligible']}")
    print(f"declared cost {summary['total_cost_brl']:.2f} BRL · "
          f"declared expected benefit {summary['total_expected_benefit_brl']:.2f} BRL")


if __name__ == "__main__":
    main()
