"""Unified recommendation engine — Phase 6, Task 6.6 (framework P4).

Merges the three decision engines' outputs — retention (P1), inventory
(P2), campaign (P3) — into ONE consistent, prioritised, filterable
recommendation stream for the human decision-maker.

Design contract (tested; docs/decision_framework.md P4):

1. ONE SCHEMA (P4 constraint): every record carries recommendation_id,
   source_engine, recommendation_type, target_entity, priority,
   supporting_metrics, reasoning, assumptions, uncertainty, limitations.
   Explanation fields are carried VERBATIM from the source engine — the
   merge adds no new claims (Rule 3: reuse, never re-derive).
2. INPUTS = OUTPUTS OF P1-P3: the three committed `decisions/*.json`
   artefacts are read strictly (NaN/Infinity refused) and their shas are
   recorded and re-verified after the write (Rule 14). Source invariants
   (contact list size, category count, objective count) must hold.
3. TRANSPARENT RANKING: each record keeps its engine's own rank with a
   declared basis; `priority_percentile` = within-engine ordering
   strength only — explicitly NOT a cross-domain value comparison (a
   customer intervention and a category plan are not economically
   comparable). Campaign objectives have no economic rank: percentile is
   null with a stated reason and they sort after ranked records.
   Global order = (ranked first) percentile desc, source_engine asc,
   recommendation_id asc — fully deterministic.
4. DEDUPE + CONTRADICTION PREVENTION (P4 constraint): one record per
   (entity_type, entity_id); structural contradiction rules are checked
   (discount => segment 1, paid => cost gate, inventory flag/type
   consistency, engine scope rules). Any violation aborts the merge —
   the integrity block proves zero violations in the artefact.
5. Deterministic: sorted input order, no timestamps, allow_nan=False.

Artefact: decisions/unified_recommendations.json
CLI:     uv run python -m nexus.prescriptive.unified
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from nexus.evaluation.model_reports import _load
from nexus.prescriptive.retention import (
    CAUSAL_BANNED,
    DECISIONS_DIR,
    _json_default,
    sha256_file,
)

logger = logging.getLogger(__name__)

OUTPUT_NAME = "unified_recommendations.json"

RETENTION_FILE = "retention_recommendations.json"
INVENTORY_FILE = "inventory_recommendations.json"
CAMPAIGN_FILE = "campaign_recommendations.json"

# The 6.2 rule table's action set (observed in decisions/retention_...json).
RETENTION_TYPES = frozenset(
    {
        "automated_reengagement",
        "discount_10pct",
        "loyalty_recognition",
        "no_action",
        "service_recovery",
    }
)
INVENTORY_TYPES = frozenset({"reorder_point_plan", "no_replenishment"})

SCHEMA_FIELDS = (
    "recommendation_id",
    "source_engine",
    "recommendation_type",
    "target_entity",
    "priority",
    "supporting_metrics",
    "reasoning",
    "assumptions",
    "uncertainty",
    "limitations",
)

PERCENTILE_NOTE = (
    "within-engine ordering strength only — NOT a cross-domain value "
    "comparison (a customer intervention and a category plan are not "
    "economically comparable)"
)
UNRANKED_NOTE = (
    "campaign objectives are population strategies, not a ranked queue — "
    "no economic rank exists; percentile is null and these records sort "
    "after all ranked records (declared deterministic rule)"
)

_ASSUMPTIONS = [
    "each source engine's own declared assumptions apply unchanged and are "
    "carried on every record — the merge adds no new economic assumptions",
    "priority percentiles express within-engine ordering strength only; "
    "cross-domain ordering is presentation-level, not economic",
    "human remains the decider; engines advise with evidence attached (P4)",
]

_UNCERTAINTY = (
    "all underlying estimates keep their source engines' uncertainty "
    "(declared parameters, rare-event baselines, observed-only value) — "
    "merging cannot reduce it, and cross-domain rank ties are broken by "
    "declared deterministic rules rather than by any value judgement"
)

_LIMITATIONS = [
    "cross-engine economic comparison is not supported: the engines score "
    "different entities on different bases (money at risk, plan exposure, "
    "descriptive baselines)",
    "campaign objectives carry no economic rank (sorted last with a reason)",
    "dedupe/contradiction checks are structural — they enforce the schema "
    "and the source engines' own hard rules, not semantic conflicts those "
    "rules already forbid",
    "the exposure layer (API 6.7, dashboard 6.8) is not part of this engine",
]


# ------------------------------------------- metric provenance (Task 6.8)
#
# The dashboard exposure layer must distinguish actual metrics, model
# predictions and estimated outcomes (Phase-6 brief, Task 6.8). Every
# numeric leaf under `supporting_metrics` is declared here exactly once:
#
#   actual            - observed fact in the Phase 0-5 evidence
#   model_prediction  - output of a fitted model (not an outcome)
#   estimated_outcome - derived by formula or declared parameter (projection)
#
# Text, booleans (rule flags) and dimensions are not metrics and are
# excluded explicitly below. `classify_metrics` fails on any numeric leaf
# that is neither classified nor excluded, so a new engine metric cannot
# reach a dashboard without a declared class.

METRIC_CLASS_ACTUAL = "actual"
METRIC_CLASS_MODEL = "model_prediction"
METRIC_CLASS_ESTIMATED = "estimated_outcome"

METRIC_CLASSES: dict[str, tuple[str, str]] = {
    # retention (Task 6.2)
    "churn_risk": (
        METRIC_CLASS_MODEL,
        "model prediction (Platt-calibrated propensity) - not an outcome",
    ),
    "priority_score": (
        METRIC_CLASS_MODEL,
        "composite rank score from observed value, model risk and segment "
        "(ADR-031) - ordering only, not an outcome",
    ),
    "revenue_at_risk_brl": (
        METRIC_CLASS_ACTUAL,
        "observed revenue in the 60 days before the snapshot - actual history",
    ),
    "cost_brl": (
        METRIC_CLASS_ESTIMATED,
        "declared parameter x rule table - not an observed spend",
    ),
    "expected_benefit_brl": (
        METRIC_CLASS_ESTIMATED,
        "declared recovery-rate projection - not a measured effect",
    ),
    # inventory (Task 6.4)
    "units_90d": (
        METRIC_CLASS_ACTUAL,
        "observed sales in the trailing 90-day window - actual",
    ),
    "daily_demand_mean": (
        METRIC_CLASS_ACTUAL,
        "observed daily demand mean over active days - actual",
    ),
    "lead_time_demand_units": (
        METRIC_CLASS_ESTIMATED,
        "observed demand mean x declared lead-time proxy - planning estimate",
    ),
    "safety_stock_units": (
        METRIC_CLASS_ESTIMATED,
        "normal-approximation formula at a declared service level - "
        "planning estimate",
    ),
    "reorder_point_units": (
        METRIC_CLASS_ESTIMATED,
        "lead-time demand + safety stock - planning estimate",
    ),
    # campaign (Task 6.5)
    "list_size": (
        METRIC_CLASS_ACTUAL,
        "observed customers matching the eligibility rule - actual",
    ),
    "conversion_rate_60d": (
        METRIC_CLASS_ACTUAL,
        "observed 60-day conversion in the eligible population - "
        "association only",
    ),
    "revenue_60d_total_brl": (
        METRIC_CLASS_ACTUAL,
        "observed revenue in the 60-day window - actual",
    ),
    "conversion_ci95.low": (
        METRIC_CLASS_ESTIMATED,
        "lower bound of the confidence interval around the observed rate - "
        "interval estimate",
    ),
    "conversion_ci95.high": (
        METRIC_CLASS_ESTIMATED,
        "upper bound of the confidence interval around the observed rate - "
        "interval estimate",
    ),
}

# Numeric leaves that are deliberately NOT metrics - declared, not dropped.
EXCLUDED_NUMERIC: dict[str, str] = {
    "segment_id": "dimension (customer segment label), not a metric",
    "conversion_ci95.level": "declared confidence level parameter, not a metric",
}


def classify_metrics(supporting_metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten numeric leaves into declared-class metric records.

    Returns {metric_name, metric_class, metric_value, provenance} per leaf.
    Raises on a numeric leaf that is neither in METRIC_CLASSES nor
    EXCLUDED_NUMERIC (completeness guard for the dashboard layer).
    """
    out: list[dict[str, Any]] = []

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, bool):  # rule flags are classifications, not metrics
            return
        if isinstance(value, (int, float)):
            if prefix in EXCLUDED_NUMERIC:
                return
            if prefix not in METRIC_CLASSES:
                raise KeyError(
                    f"unclassified metric {prefix!r} - declare it in "
                    "unified.METRIC_CLASSES (or EXCLUDED_NUMERIC) so the "
                    "dashboard can label it honestly"
                )
            cls, provenance = METRIC_CLASSES[prefix]
            out.append(
                {
                    "metric_name": prefix,
                    "metric_class": cls,
                    "metric_value": value,
                    "provenance": provenance,
                }
            )
            return
        if isinstance(value, dict):
            for key in value:
                walk(f"{prefix}.{key}" if prefix else key, value[key])
        # strings and lists are context (basis text, eligibility rules), not
        # metrics - they carry their own provenance on the record itself.

    walk("", supporting_metrics)
    return out


def priority_band(percentile: float | None) -> str:
    """Presentation-only priority band for dashboards (Task 6.8).

    high >= 0.75, medium >= 0.25, low < 0.25, unranked when the percentile
    is null (population strategies). Within-engine ordering semantics only -
    the same caveat as priority_percentile: bands are NOT a cross-domain
    value comparison.
    """
    if percentile is None:
        return "unranked"
    p = float(percentile)
    if p >= 0.75:
        return "high"
    if p >= 0.25:
        return "medium"
    return "low"


# ----------------------------------------------------------------- loaders


def load_sources(source_dir: Path = DECISIONS_DIR) -> dict[str, dict[str, Any]]:
    """Read the three P1-P3 artefacts strictly; record shas for guard rails."""
    paths = {
        "retention": source_dir / RETENTION_FILE,
        "inventory": source_dir / INVENTORY_FILE,
        "campaign": source_dir / CAMPAIGN_FILE,
    }
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"missing source artefact(s): {missing} — run the Task 6.2/6.4/6.5 "
            "CLIs first (uv run python -m nexus.prescriptive.<module>)"
        )
    return {
        name: {"path": path, "sha256": sha256_file(path), "data": _load(path)}
        for name, path in paths.items()
    }


# -------------------------------------------------------- record builders


def percentile_from_rank(rank: int, n: int) -> float:
    """Within-engine percentile: top rank -> 1.0, bottom -> 1/n."""
    if n <= 0 or not 1 <= rank <= n:
        raise ValueError(f"rank {rank} outside 1..{n}")
    return 1.0 - (rank - 1) / n


def _retention_unified(rec: dict[str, Any], n: int) -> dict[str, Any]:
    rank = int(rec["rank"])
    return {
        "recommendation_id": f"retention:customer:{rec['customer_id']}",
        "source_engine": "retention",
        "recommendation_type": str(rec["intervention"]),
        "target_entity": {"entity_type": "customer", "entity_id": str(rec["customer_id"])},
        "priority": {
            "source_rank": rank,
            "source_basis": (
                "ADR-031 composite priority 100*(0.5*pct(value) + 0.3*pct(risk) "
                "+ 0.2*segment), ties by customer id (Task 6.2)"
            ),
            "priority_percentile": percentile_from_rank(rank, n),
            "percentile_note": PERCENTILE_NOTE,
        },
        "supporting_metrics": {
            "priority_score": rec["priority_score"],
            "churn_risk": rec["churn_risk"],
            "revenue_at_risk_brl": rec["revenue_at_risk_brl"],
            "cost_brl": rec["cost_brl"],
            "expected_benefit_brl": rec["expected_benefit_brl"],
            "expected_benefit_basis": rec["expected_benefit_basis"],
            "segment_id": rec["segment_id"],
            "segment_name": rec["segment_name"],
        },
        "reasoning": rec["reasoning"],
        "assumptions": list(rec["assumptions"]),
        "uncertainty": rec["uncertainty"],
        "limitations": list(rec["limitations"]),
    }


def _inventory_unified(rec: dict[str, Any], n: int) -> dict[str, Any]:
    rank = int(rec["priority_rank"])
    return {
        "recommendation_id": f"inventory:category:{rec['category']}",
        "source_engine": "inventory",
        "recommendation_type": str(rec["recommendation"]),
        "target_entity": {"entity_type": "product_category", "entity_id": str(rec["category"])},
        "priority": {
            "source_rank": rank,
            "source_basis": (
                "stockout_risk first, then lead-time demand desc, then category "
                "asc (Task 6.4)"
            ),
            "priority_percentile": percentile_from_rank(rank, n),
            "percentile_note": PERCENTILE_NOTE,
        },
        "supporting_metrics": {
            "units_90d": rec["units_90d"],
            "daily_demand_mean": rec["daily_demand_mean"],
            "lead_time_demand_units": rec["lead_time_demand_units"],
            "safety_stock_units": rec["safety_stock_units"],
            "reorder_point_units": rec["reorder_point_units"],
            "flags": dict(rec["flags"]),
        },
        "reasoning": rec["reasoning"],
        "assumptions": list(rec["assumptions"]),
        "uncertainty": rec["uncertainty"],
        "limitations": list(rec["limitations"]),
    }


def _campaign_unified(rec: dict[str, Any], source_rank: int) -> dict[str, Any]:
    base = rec["observed_baseline"]
    return {
        "recommendation_id": f"campaign:objective:{rec['objective_id']}",
        "source_engine": "campaign",
        "recommendation_type": str(rec["objective_id"]),
        "target_entity": {
            "entity_type": "campaign_objective",
            "entity_id": str(rec["objective_id"]),
        },
        "priority": {
            "source_rank": source_rank,
            "source_basis": "objective id order — objectives are not ranked (Task 6.5)",
            "priority_percentile": None,
            "percentile_note": UNRANKED_NOTE,
        },
        "supporting_metrics": {
            "list_size": rec["list_size"],
            "conversion_rate_60d": base["conversion_rate_60d"],
            "conversion_ci95": dict(base["conversion_ci95"]),
            "revenue_60d_total_brl": base["revenue_60d_total_brl"],
            "eligibility_rule": rec["eligibility_rule"],
        },
        "reasoning": rec["reasoning"],
        "assumptions": list(rec["assumptions"]),
        "uncertainty": rec["uncertainty"],
        "limitations": list(rec["limitations"]),
    }


# ---------------------------------------------------- ranking & filtering


def global_sort_key(record: dict[str, Any]) -> tuple[Any, ...]:
    """Declared global order: ranked records first (percentile desc), then
    source_engine asc, then recommendation_id asc; unranked (null
    percentile) records last in the same deterministic tie-break."""
    pct = record["priority"]["priority_percentile"]
    if pct is None:
        return (1, 0.0, record["source_engine"], record["recommendation_id"])
    return (0, -float(pct), record["source_engine"], record["recommendation_id"])


def filter_recommendations(
    records: list[dict[str, Any]],
    *,
    source_engine: str | None = None,
    recommendation_type: str | None = None,
    entity_type: str | None = None,
    min_priority_percentile: float | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Transparent filtering for the exposure layer (6.7/6.8).

    `min_priority_percentile` excludes unranked (null-percentile) records —
    they have no percentile to compare (declared semantics). Invalid inputs
    fail fast (Task 6.9): `limit` must be >= 1 and the percentile bound must
    lie in 0..1, mirroring `percentile_from_rank`. Unknown *values* (e.g. an
    engine name not in the stream) are ordinary filtering and return [].
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit {limit} must be >= 1")
    if min_priority_percentile is not None and not 0.0 <= min_priority_percentile <= 1.0:
        raise ValueError(f"min_priority_percentile {min_priority_percentile} outside 0..1")
    out = []
    for r in records:
        if source_engine is not None and r["source_engine"] != source_engine:
            continue
        if recommendation_type is not None and r["recommendation_type"] != recommendation_type:
            continue
        if entity_type is not None and r["target_entity"]["entity_type"] != entity_type:
            continue
        if min_priority_percentile is not None:
            pct = r["priority"]["priority_percentile"]
            if pct is None or pct < min_priority_percentile:
                continue
        out.append(r)
    if limit is not None:
        out = out[:limit]
    return out


# ------------------------------------------------- dedupe & contradictions


def check_schema(records: list[dict[str, Any]]) -> list[str]:
    """Every record must carry every P4 schema field (non-empty)."""
    violations = []
    for r in records:
        for field in SCHEMA_FIELDS:
            if field not in r or r[field] in (None, "", [], {}):
                violations.append(
                    f"{r.get('recommendation_id', '?')}: missing/empty field {field!r}"
                )
    return violations


def check_duplicates(records: list[dict[str, Any]]) -> list[str]:
    """One record per (entity_type, entity_id) — same key with a different
    action is reported as a conflicting duplicate."""
    seen: dict[tuple[str, str], str] = {}
    violations = []
    for r in records:
        ent = r["target_entity"]
        key = (str(ent["entity_type"]), str(ent["entity_id"]))
        if key in seen:
            kind = "conflicting duplicate" if seen[key] != r["recommendation_type"] else "duplicate"
            violations.append(f"{kind}: {key} -> {seen[key]!r} vs {r['recommendation_type']!r}")
        seen[key] = r["recommendation_type"]
    return violations


def check_contradictions(records: list[dict[str, Any]]) -> list[str]:
    """Structural contradiction rules (documented in payload `rules`)."""
    violations: list[str] = []
    for r in records:
        rid = r["recommendation_id"]
        src = r["source_engine"]
        rtype = r["recommendation_type"]
        ent_type = r["target_entity"]["entity_type"]
        metrics = r["supporting_metrics"]

        # engine scope: which entity types each engine may target
        expected_scope = {
            "retention": "customer",
            "inventory": "product_category",
            "campaign": "campaign_objective",
        }.get(src)
        if expected_scope is None:
            violations.append(f"{rid}: unknown source_engine {src!r}")
        elif ent_type != expected_scope:
            violations.append(f"{rid}: entity_type {ent_type!r} outside {src} scope")

        if src == "retention":
            if rtype not in RETENTION_TYPES:
                violations.append(f"{rid}: unknown retention type {rtype!r}")
            if "segment_id" not in metrics:
                violations.append(f"{rid}: missing supporting_metrics.segment_id")
            elif rtype == "discount_10pct" and int(metrics["segment_id"]) != 1:
                violations.append(f"{rid}: discount outside segment 1 (ADR-031)")
            if "cost_brl" not in metrics or "expected_benefit_brl" not in metrics:
                violations.append(f"{rid}: missing cost/benefit metrics")
            else:
                cost = float(metrics["cost_brl"])
                benefit = float(metrics["expected_benefit_brl"])
                if cost > 0 and benefit < cost:
                    violations.append(
                        f"{rid}: paid intervention fails the cost gate "
                        f"(benefit {benefit} < cost {cost})"
                    )
        elif src == "inventory":
            if rtype not in INVENTORY_TYPES:
                violations.append(f"{rid}: unknown inventory type {rtype!r}")
            flags = metrics.get("flags")
            if not isinstance(flags, dict):
                violations.append(f"{rid}: missing supporting_metrics.flags")
                continue
            no_recent = bool(flags["no_recent_demand"])
            if (rtype == "no_replenishment") != no_recent:
                violations.append(
                    f"{rid}: type {rtype!r} inconsistent with no_recent_demand={no_recent}"
                )
            if flags["stockout_risk"] and rtype != "reorder_point_plan":
                violations.append(f"{rid}: stockout risk cannot coexist with {rtype!r}")
        elif src == "campaign":
            if rtype != r["target_entity"]["entity_id"]:
                violations.append(f"{rid}: campaign type must equal its objective id")
    return violations


def check_banned_language(records: list[dict[str, Any]]) -> list[str]:
    """No causal language anywhere in the merged stream (S5)."""
    violations = []
    for r in records:
        lowered = str(r["reasoning"]).lower()
        for phrase in CAUSAL_BANNED:
            if phrase in lowered:
                violations.append(f"{r['recommendation_id']}: banned phrase {phrase!r}")
    return violations


# ----------------------------------------------------------- orchestrator


def run_unified_task(
    out_dir: Path = DECISIONS_DIR,
    source_dir: Path | None = None,
) -> dict[str, Any]:
    """Load P1-P3 outputs -> one schema -> rank -> dedupe/contradiction -> persist.

    Sources always come from `source_dir` (default: the committed decisions
    directory) — only the output location varies, so tests can write to a
    temp dir without losing the real inputs.
    """
    source_dir = source_dir if source_dir is not None else DECISIONS_DIR
    sources = load_sources(source_dir)
    before = {name: meta["sha256"] for name, meta in sources.items()}

    ret_data = sources["retention"]["data"]
    inv_data = sources["inventory"]["data"]
    cam_data = sources["campaign"]["data"]

    ret_records = list(ret_data["recommendations"])
    inv_records = list(inv_data["categories"])
    cam_records = list(cam_data["campaign_objectives"])

    # source invariants: the merged counts must equal each engine's own summary
    if len(ret_records) != int(ret_data["summary"]["contact_list_size"]):
        raise AssertionError("retention records != contact_list_size")
    if len(inv_records) != int(inv_data["summary"]["categories_total"]):
        raise AssertionError("inventory records != categories_total")
    if len(cam_records) != int(cam_data["summary"]["objectives"]):
        raise AssertionError("campaign records != objectives count")
    if not ret_records or not inv_records or not cam_records:
        raise AssertionError("every source engine must contribute records")

    unified: list[dict[str, Any]] = []
    unified.extend(_retention_unified(r, len(ret_records)) for r in ret_records)
    unified.extend(_inventory_unified(r, len(inv_records)) for r in inv_records)
    unified.extend(
        _campaign_unified(r, i) for i, r in enumerate(cam_records, start=1)
    )

    unified.sort(key=global_sort_key)
    for position, record in enumerate(unified, start=1):
        record["global_rank"] = position

    integrity = {
        "schema_violations": check_schema(unified),
        "duplicate_violations": check_duplicates(unified),
        "contradiction_violations": check_contradictions(unified),
        "banned_language_violations": check_banned_language(unified),
    }
    all_violations = [v for vs in integrity.values() for v in vs]
    if all_violations:
        raise AssertionError(
            f"unified merge rejected {len(all_violations)} violation(s): "
            + "; ".join(all_violations[:5])
        )

    by_source: dict[str, int] = {}
    by_type: dict[str, int] = {}
    for r in unified:
        by_source[r["source_engine"]] = by_source.get(r["source_engine"], 0) + 1
        by_type[r["recommendation_type"]] = by_type.get(r["recommendation_type"], 0) + 1

    payload: dict[str, Any] = {
        "task": "6.6_unified_recommendation_engine",
        "business_problem": (
            "one consistent, prioritised, filterable recommendation stream across "
            "retention, inventory and marketing - advice only; a human decides"
        ),
        "inputs": {
            "sources": {
                name: {
                    "file": meta["path"].name,
                    "sha256": meta["sha256"],
                    "records_used": len(
                        meta["data"].get(
                            "recommendations",
                            meta["data"].get("categories", meta["data"].get("campaign_objectives")),
                        )
                    ),
                }
                for name, meta in sources.items()
            },
            "role": "outputs of P1-P3 read strictly (NaN/Infinity refused) — no re-scoring",
            "cross_engine_scope_rule": (
                "engines target disjoint entity types (customer / product_category / "
                "campaign_objective); an individual record and a population strategy "
                "can coexist for the same customer without conflict — the individual "
                "record supersedes the population strategy when both apply"
            ),
        },
        "rules": {
            "schema": list(SCHEMA_FIELDS),
            "ranking": (
                "within-engine rank + percentile kept with its declared basis; "
                "global order = ranked first (percentile desc), source_engine asc, "
                "recommendation_id asc; unranked campaign objectives last"
            ),
            "percentile_meaning": PERCENTILE_NOTE,
            "dedupe": "exactly one record per (entity_type, entity_id)",
            "contradiction_rules": [
                "engine scope: retention->customer, inventory->product_category, "
                "campaign->campaign_objective",
                "retention: discount_10pct only in segment 1 (ADR-031)",
                "retention: paid intervention only if expected_benefit >= cost "
                "(cost gate)",
                "inventory: no_replenishment <=> no_recent_demand flag",
                "inventory: stockout_risk implies reorder_point_plan",
                "campaign: recommendation_type equals its objective id",
            ],
            "filtering": (
                "filter_recommendations(source_engine=, recommendation_type=, "
                "entity_type=, min_priority_percentile=, limit=); a percentile "
                "threshold excludes unranked records (they have no percentile)"
            ),
        },
        "declared_assumptions": list(_ASSUMPTIONS),
        "uncertainty_statement": _UNCERTAINTY,
        "limitations": list(_LIMITATIONS),
        "integrity": {
            **{k: len(v) for k, v in integrity.items()},
            "violations": all_violations,
            "banned_language_scan": "passed",
            "duplicate_entities": 0,
        },
        "summary": {
            "total_recommendations": len(unified),
            "by_source": dict(sorted(by_source.items())),
            "by_type": dict(sorted(by_type.items())),
            "ranked": sum(
                1 for r in unified if r["priority"]["priority_percentile"] is not None
            ),
            "unranked_population_strategies": sum(
                1 for r in unified if r["priority"]["priority_percentile"] is None
            ),
        },
        "recommendations": unified,
    }

    after = {name: sha256_file(meta["path"]) for name, meta in sources.items()}
    if before != after:
        raise AssertionError("unified task modified a source artefact (Rule 14)")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUTPUT_NAME
    out_path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )
    summary = payload["summary"]
    logger.info(
        "unified: total=%d retention=%d inventory=%d campaign=%d -> %s",
        summary["total_recommendations"],
        summary["by_source"].get("retention", 0),
        summary["by_source"].get("inventory", 0),
        summary["by_source"].get("campaign", 0),
        out_path,
    )
    return payload


def main() -> None:
    """CLI entry point: uv run python -m nexus.prescriptive.unified"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    payload = run_unified_task()
    summary = payload["summary"]
    print()
    print(
        f"total {summary['total_recommendations']:,} · ranked "
        f"{summary['ranked']:,} · unranked strategies "
        f"{summary['unranked_population_strategies']}"
    )
    print("by source:", summary["by_source"])
    print(
        f"integrity: duplicates {payload['integrity']['duplicate_entities']} · "
        f"schema {payload['integrity']['schema_violations']} · "
        f"contradictions {payload['integrity']['contradiction_violations']} · "
        f"banned {payload['integrity']['banned_language_violations']}"
    )
    top = payload["recommendations"][:3]
    for r in top:
        pct = r["priority"]["priority_percentile"]
        print(
            f"  #{r['global_rank']} [{r['source_engine']}] "
            f"{r['recommendation_type']} pct={pct if pct is None else round(pct, 6)}"
        )


if __name__ == "__main__":
    main()
