"""Task 6.9 — Phase-6 usefulness evaluation against the decision framework's
prospective success criteria (S1-S9), plus consolidated limitations.

Strictly reads the five committed ``decisions/*.json`` artefacts (``_load``
refuses missing files and non-finite literals), recomputes every quoted number
from them at generation time, and renders a deterministic
``docs/phase6_evaluation.md``:

* no timestamps, fixed section order, display rounding ``%.6g``
  (money at cent precision, matching the engines' own CLI output);
* no causal-impact claims (the honesty gate's banned-phrase scan is
  enforced by ``tests/unit/test_phase6_evaluation.py``).

Run:

    uv run python -m nexus.prescriptive.phase6_evaluation

Doc-rot guards live in ``tests/unit/test_phase6_evaluation.py`` (sections,
S1-S9 completeness, cited test names, key numbers vs the artefacts,
byte-determinism, freshness, banned language).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from nexus.evaluation.model_reports import _f, _load, _table
from nexus.prescriptive.retention import DECISIONS_DIR, REPO_ROOT, sha256_file

OUTPUT_NAME = "phase6_evaluation.md"
DOCS_DIR = REPO_ROOT / "docs"

ARTEFACTS: dict[str, str] = {
    "retention": "retention_recommendations.json",
    "evaluation": "retention_strategy_evaluation.json",
    "inventory": "inventory_recommendations.json",
    "campaign": "campaign_recommendations.json",
    "unified": "unified_recommendations.json",
}

# every criterion cites the tests that actually verify it (the guard test
# proves each name exists in tests/)
VERIFIED_BY: dict[str, list[str]] = {
    "S1": [
        "test_priority_score_is_documented_formula",
        "test_safety_stock_matches_hand_computation",
        "test_wilson_intervals_recomputed_from_counts",
        "test_percentile_formula_recomputed_for_every_ranked_record",
        "test_benefit_cost_ratio_recomputed_and_hand_anchored",
    ],
    "S2": [
        "test_output_is_byte_deterministic",
        "test_determinism_and_artifact_roundtrip",
        "test_determinism_and_strict_json",
        "test_two_builds_are_byte_identical",
        "test_export_is_deterministic",
    ],
    "S3": [
        "test_source_shas_recorded_and_sources_not_modified",
        "test_evidence_sources_stay_byte_identical",
    ],
    "S4": ["test_every_record_carries_the_full_p4_schema"],
    "S5": ["test_no_banned_language_in_merged_stream"],
    "S6": ["test_integrity_block_proves_zero_violations"],
    "S7": ["test_s7_ratio_recomputed_independently"],
    "S8": ["test_s8_coverage_denominators_counted_not_imputed"],
    "S9": [
        "test_committed_artifact_is_current",
        "test_evidence_sources_stay_byte_identical",
    ],
}

EXPLANATION_FIELDS = ("reasoning", "assumptions", "uncertainty", "limitations")
MONEY = "display: money at cent precision (2dp), other floats %.6g"


def _money(value: float) -> str:
    """Cent-precision display for BRL amounts (matches engine CLI output)."""
    return f"{value:.2f}"


def load_artefacts(source_dir: Path = DECISIONS_DIR) -> dict[str, dict[str, Any]]:
    """Strict-load all five Phase-6 artefacts; fail loudly when missing."""
    missing = [name for name in ARTEFACTS.values() if not (source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing Phase-6 artefacts in {source_dir}: {', '.join(missing)} — "
            "run the engine CLIs first (uv run python -m nexus.prescriptive."
            "retention / .inventory / .campaign / .unified, then "
            ".strategy_evaluation)"
        )
    return {key: _load(source_dir / name) for key, name in ARTEFACTS.items()}


# ------------------------------------------------------------- criteria S1-S9


def _criteria(
    a: dict[str, dict[str, Any]], source_dir: Path
) -> list[list[str]]:
    uni, ev, ret, inv, cam = (
        a["unified"],
        a["evaluation"],
        a["retention"],
        a["inventory"],
        a["campaign"],
    )
    records = uni["recommendations"]
    total = uni["summary"]["total_recommendations"]
    ranked = uni["summary"]["ranked"]
    integrity = uni["integrity"]

    explained = sum(
        1
        for r in records
        if all(r.get(field) for field in EXPLANATION_FIELDS)
    )

    sources = uni["inputs"]["sources"]
    sha_ok = sum(
        1
        for meta in sources.values()
        if sha256_file(source_dir / meta["file"]) == meta["sha256"]
    )

    pop = ev["population_outcomes_60d"]
    c_n, c_rate = pop["contact_list"]["n"], pop["contact_list"]["observed_reorder_rate_60d"]
    e_n, e_rate = pop["eligible"]["n"], pop["eligible"]["observed_reorder_rate_60d"]
    ratio = pop["S7_preliminary"]["contact_list_vs_eligible_base_rate_ratio"]
    c_hits = pop["contact_list"]["observed_reorders_60d"]
    e_hits = pop["eligible"]["observed_reorders_60d"]

    eligible = sum(ret["summary"]["intervention_counts_all_eligible"].values())
    by_type = uni["summary"]["by_type"]
    inv_total = inv["summary"]["categories_total"]
    inv_with_rec = by_type["reorder_point_plan"] + by_type["no_replenishment"]
    cam_total = cam["summary"]["objectives"]
    cam_with_rec = sum(
        by_type[t]
        for t in ("first_to_second_purchase", "grow_repeat_value", "reactivate_dormant")
    )

    return [
        [
            "S1",
            "Calculation correctness",
            "Met",
            (
                "every headline formula has an independent hand-computed test: "
                "composite priority (75.0 / 65.0 fixture), safety stock, "
                f"Wilson score intervals (all {cam_total} objectives), "
                f"percentile 1-(rank-1)/n on all {ranked} ranked records, "
                "b/c ratios and the S7 ratio recomputed from the artefacts"
            ),
            ", ".join(VERIFIED_BY["S1"]),
        ],
        [
            "S2",
            "Determinism",
            "Met",
            (
                "byte-identical reruns asserted for all five engines, the API "
                "responses, the dashboard export, and the PBIP generator "
                "(63-file tree rebuilt in place)"
            ),
            ", ".join(VERIFIED_BY["S2"]),
        ],
        [
            "S3",
            "Evidence integrity",
            "Met",
            (
                f"{sha_ok}/{len(sources)} recorded source shas match the "
                "current files; evidence files sha256-guarded before/after "
                "every run (Rule 14)"
            ),
            ", ".join(VERIFIED_BY["S3"]),
        ],
        [
            "S4",
            "Explanation coverage",
            "Met",
            (
                f"{explained}/{total} records carry reasoning + assumptions + "
                f"uncertainty + limitations ({_f(100.0 * explained / total)}%)"
            ),
            ", ".join(VERIFIED_BY["S4"]),
        ],
        [
            "S5",
            "Honesty",
            "Met",
            (
                f"{integrity['banned_language_violations']} banned-language "
                "violations in the unified integrity block; the scan is "
                "re-run by tests and by this document's guard"
            ),
            ", ".join(VERIFIED_BY["S5"]),
        ],
        [
            "S6",
            "Conflict-freedom",
            "Met",
            (
                f"{integrity['duplicate_violations']} duplicates and "
                f"{integrity['contradiction_violations']} contradictions across "
                f"{total} records (structural rules, re-checked by tests)"
            ),
            ", ".join(VERIFIED_BY["S6"]),
        ],
        [
            "S7",
            "Ranking usefulness",
            "Measured — association-level",
            (
                f"contact list {c_hits}/{c_n} = {_f(c_rate)} observed reorders "
                f"vs eligible {e_hits}/{e_n} = {_f(e_rate)} → ratio "
                f"{_f(ratio)}; observational labels only (no treatment/control "
                "groups), so this is concentration of observed outcomes, not "
                "a treatment effect"
            ),
            ", ".join(VERIFIED_BY["S7"]),
        ],
        [
            "S8",
            "Coverage",
            "Measured",
            (
                f"retention {eligible}/{eligible} eligible received exactly "
                f"one decision rule (stream exposes "
                f"{ret['summary']['contact_list_size']} under the budget cap); "
                f"inventory {inv_with_rec}/{inv_total} categories; campaign "
                f"{cam_with_rec}/{cam_total} objectives — denominators differ "
                "by engine, counted not imputed"
            ),
            ", ".join(VERIFIED_BY["S8"]),
        ],
        [
            "S9",
            "Reproducibility",
            "Met",
            (
                "committed artefacts equal fresh reruns; registry-pinned "
                "bundle bytes resolve from the frozen run artefacts "
                "(Tasks 5.5 / 6.6)"
            ),
            ", ".join(VERIFIED_BY["S9"]),
        ],
    ]


# ------------------------------------------------------------- usefulness §2


def _strategy_rows(ev: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for r in ev["strategy_comparison"]:
        ratio = r["benefit_cost_ratio"]
        rows.append(
            [
                r["intervention"],
                str(r["eligible_count"]),
                str(r["contact_list_count"]),
                _money(r["contact_list_cost_brl"]),
                _money(r["contact_list_declared_benefit_brl"]),
                _f(ratio) if ratio else "n/a",
                _f(r["observed_reorder_rate_60d"]),
            ]
        )
    return rows


def _sensitivity_rows(ev: dict[str, Any]) -> list[list[str]]:
    return [
        [
            f"{_f(100.0 * r['recovery_rate'])}%",
            str(r["actioned"]),
            str(r["contact_list_size"]),
            _money(r["total_cost_brl"]),
            _money(r["total_declared_benefit_brl"]),
            _f(r["actioned_observed_reorder_rate_60d"]),
        ]
        for r in ev["sensitivity_recovery_rate"]
    ]


def _ranking_rows(ev: dict[str, Any]) -> list[list[str]]:
    return [
        [
            r["criterion"],
            str(r["top_k"]),
            _money(r["top_k_revenue_at_risk_brl"]),
            _f(r["share_of_at_risk_revenue"]),
            str(r["top_k_observed_reorders_60d"]),
            _f(r["top_k_observed_reorder_rate_60d"]),
        ]
        for r in ev["ranking_criteria_comparison"]
    ]


def _inventory_rows(inv: dict[str, Any]) -> list[list[str]]:
    s = inv["summary"]
    pairs = [
        ("categories (total)", s["categories_total"]),
        ("with observed demand", s["categories_with_demand"]),
        ("stockout-risk flag", s["stockout_risk"]),
        ("excess-risk flag", s["excess_risk"]),
        ("zero recent demand (counted)", s["no_recent_demand"]),
        ("units, observed 90d window", s["total_units_90d"]),
        ("total safety stock (units)", _f(s["total_safety_stock_units"])),
        ("total reorder point (units)", _f(s["total_reorder_point_units"])),
    ]
    return [[name, str(value)] for name, value in pairs]


def _campaign_rows(cam: dict[str, Any]) -> list[list[str]]:
    rows = []
    for o in cam["campaign_objectives"]:
        b = o["observed_baseline"]
        ci = b["conversion_ci95"]
        rows.append(
            [
                o["objective_id"],
                str(o["list_size"]),
                str(b["conversion_n"]),
                _f(b["conversion_rate_60d"]),
                f"[{_f(ci['low'])}, {_f(ci['high'])}]",
            ]
        )
    return rows


def _coverage_rows(
    a: dict[str, dict[str, Any]]
) -> list[list[str]]:
    uni, ev, ret, inv, cam = (
        a["unified"],
        a["evaluation"],
        a["retention"],
        a["inventory"],
        a["campaign"],
    )
    eligible = sum(ret["summary"]["intervention_counts_all_eligible"].values())
    by_type = uni["summary"]["by_type"]
    inv_total = inv["summary"]["categories_total"]
    inv_rec = by_type["reorder_point_plan"] + by_type["no_replenishment"]
    cam_total = cam["summary"]["objectives"]
    cam_rec = sum(
        by_type[t]
        for t in ("first_to_second_purchase", "grow_repeat_value", "reactivate_dormant")
    )
    assert eligible == ev["population_outcomes_60d"]["eligible"]["n"]
    return [
        [
            "retention",
            str(eligible),
            str(eligible),
            "eligible customers (window revenue > 0)",
            str(ret["summary"]["contact_list_size"]),
        ],
        [
            "inventory",
            str(inv_total),
            str(inv_rec),
            "product categories (incl. zero-sales, counted)",
            str(inv_rec),
        ],
        [
            "campaign",
            str(cam_total),
            str(cam_rec),
            "population objectives (not contact lists)",
            str(cam_rec),
        ],
    ]


# ----------------------------------------------------------------- sections


def _inputs_section(a: dict[str, dict[str, Any]], source_dir: Path) -> list[str]:
    record_counts = {
        "retention": str(a["retention"]["summary"]["contact_list_size"]),
        "evaluation": "—",
        "inventory": str(a["inventory"]["summary"]["categories_total"]),
        "campaign": str(a["campaign"]["summary"]["objectives"]),
        "unified": str(a["unified"]["summary"]["total_recommendations"]),
    }
    rows = []
    for key, name in ARTEFACTS.items():
        path = source_dir / name
        rows.append(
            [name, str(path.stat().st_size), sha256_file(path), record_counts[key]]
        )
    return [
        "## Inputs (committed artefacts, observed)",
        "",
        *_table(["file", "bytes", "sha256", "records"], rows),
        "",
    ]


def _honesty_section(a: dict[str, dict[str, Any]]) -> list[str]:
    ev, cam, uni = a["evaluation"], a["campaign"], a["unified"]
    integrity = uni["integrity"]
    strategy_null = sum(
        1 for r in ev["strategy_comparison"] if r["incremental_effect"] is None
    )
    cam_null = sum(
        1 for o in cam["campaign_objectives"] if o["incremental_impact"] is None
    )
    return [
        "## 4. Honesty and integrity",
        "",
        f"- `causal_evidence_available` in the evaluation artefact: "
        f"**{ev['honesty']['causal_evidence_available']}** — "
        f"{ev['honesty']['causal_evidence_reason']}",
        f"- structurally-null effect fields: {strategy_null}/"
        f"{len(ev['strategy_comparison'])} strategy rows carry "
        "`incremental_effect: null` + reason; "
        f"{cam_null}/{len(cam['campaign_objectives'])} campaign objectives "
        "carry `incremental_impact: null` + reason",
        f"- campaign A/B experiment data available: "
        f"**{cam['summary']['experiment_data_available']}** "
        "(runtime probe; the A/B module is fixture-validated only)",
        f"- unified integrity block: {integrity['schema_violations']} schema / "
        f"{integrity['duplicate_violations']} duplicate / "
        f"{integrity['contradiction_violations']} contradiction / "
        f"{integrity['banned_language_violations']} banned-language "
        f"violations (scan: {integrity['banned_language_scan']})",
        "",
    ]


def _limitations_section(a: dict[str, dict[str, Any]]) -> list[str]:
    inv, uni = a["inventory"], a["unified"]
    percentile_note = uni["recommendations"][0]["priority"]["percentile_note"]
    lines = [
        "## 5. Limitations and unresolved issues",
        "",
        "**Methodological (declared in the artefacts):**",
        "",
        "- no experimental or causal evidence exists anywhere in this dataset: "
        "S7 is association-level concentration on observational labels, and "
        "every effect field is structurally null with a reason",
        "- campaign experiment data is absent (runtime probe, 0 campaign "
        "tables); the A/B module is analysis-ready but fixture-validated only",
        "- inventory inputs are absent by evidence, not by omission:",
        *[f"  - {item}" for item in inv["limitations"]],
        "- ranking is within-engine only; the percentile note is quoted, not "
        f"assumed: {percentile_note}",
        "- coverage denominators differ per engine (S8): the retention stream "
        "exposes a budget-capped contact list, inventory covers categories, "
        "campaign covers population objectives — shares are never pooled",
        "- weak model discrimination carries through: ranks inherit the "
        "Phase-4 finding that inactive-targeting discrimination is "
        "undiscriminating (see `docs/model_evaluation_report.md`)",
        "- display: " + MONEY + " (no timestamps); artefacts are regenerated "
        "after full-suite runs (ULP-level provenance drift; business numbers "
        "byte-stable)",
        "",
        "**Unresolved (process/tooling):**",
        "",
        "- Gate B (TabularEditor) was unavailable in the Task-6.8/6.9 "
        "environment: the two CSV-partition tables are Gate-A-validated only",
        "- Gate C (Power BI Desktop smoke of the Decision Center page) is "
        "pending a human session",
        "- the Power BI model has no relationship between `recommendations` "
        "and `recommendation_metrics` (deliberate — see ADR-037)",
        "- generated CSV partitions use absolute paths (re-run the generator "
        "after moving the repository)",
        "- the React Decision Center is deferred to Phase 7 (user decision, "
        "ADR-037); the static page ships now",
        "- open question: whether `decisions/*.json` is tracked as evidence "
        "or gitignored",
        "",
    ]
    return lines


def _verification_section() -> list[str]:
    return [
        "## 6. Verification",
        "",
        "```powershell",
        "uv run python -m nexus.prescriptive.phase6_evaluation",
        "uv run pytest tests/unit/test_phase6_validation.py "
        "tests/unit/test_phase6_evaluation.py -q",
        "uv run pytest -q",
        'powerbi-report-author validate "<repo>\\powerbi" --pretty',
        "```",
        "",
        "Guard: `tests/unit/test_phase6_evaluation.py` re-derives every "
        "headline number in this document from the artefacts, proves the "
        "cited tests exist, and requires this file to be byte-identical to a "
        "fresh run.",
        "",
    ]


# ------------------------------------------------------------------- render


def render(
    a: dict[str, dict[str, Any]] | None = None, source_dir: Path = DECISIONS_DIR
) -> str:
    """Build the evaluation markdown (deterministic for given inputs)."""
    if a is None:
        a = load_artefacts(source_dir)
    ev = a["evaluation"]

    lines: list[str] = [
        "# NEXUS — Phase 6 Evaluation: Success Criteria, Usefulness, Limitations",
        "",
        "> Generated by `uv run python -m nexus.prescriptive.phase6_evaluation` "
        "from the committed `decisions/*.json` artefacts — do not hand-edit. "
        "Every number is recomputed at generation time; no timestamps. "
        f"{MONEY}. Criteria S1–S9 are defined in "
        "`docs/decision_framework.md` §5 as **prospective** targets.",
        "",
        *_inputs_section(a, source_dir),
        "## 1. Success criteria status (S1–S9)",
        "",
        *_table(
            ["ID", "criterion", "status", "observed evidence", "verified by"],
            _criteria(a, source_dir),
        ),
        "",
        "## 2. Usefulness against business criteria",
        "",
        "### 2.1 Retention strategy comparison (contact-list money, BRL)",
        "",
        *_table(
            [
                "intervention",
                "eligible",
                "contacted",
                "cost",
                "declared benefit",
                "b/c",
                "observed 60d rate",
            ],
            _strategy_rows(ev),
        ),
        "",
        "Declared benefits are assumption-based projections at the declared "
        "recovery rate, not measured effects; observed rates are "
        "association-level.",
        "",
        "### 2.2 Sensitivity to the declared recovery rate",
        "",
        *_table(
            [
                "recovery rate",
                "actioned",
                "contacted",
                "cost (BRL)",
                "declared benefit (BRL)",
                "actioned observed 60d rate",
            ],
            _sensitivity_rows(ev),
        ),
        "",
        "### 2.3 Ranking criteria comparison (top-2,000, association-level)",
        "",
        *_table(
            [
                "criterion",
                "top-k",
                "at-risk revenue (BRL)",
                "share of at-risk",
                "observed reorders",
                "observed rate",
            ],
            _ranking_rows(ev),
        ),
        "",
        "Few-event differences between criteria — no significance is claimed.",
        "",
        "### 2.4 Inventory decision summary",
        "",
        *_table(["quantity", "value"], _inventory_rows(a["inventory"])),
        "",
        "Lead time is a declared weak proxy from observed delivery durations; "
        "flags describe the plan's exposure to observed variability.",
        "",
        "### 2.5 Campaign objective baselines (observed, Wilson 95% CI)",
        "",
        *_table(
            ["objective", "n", "conversions", "rate", "CI95"],
            _campaign_rows(a["campaign"]),
        ),
        "",
        "Baselines are observed outcomes without any campaign; incremental "
        "impact is structurally null (see §4).",
        "",
        "## 3. Coverage (S8) — denominators counted, not imputed",
        "",
        *_table(
            [
                "engine",
                "targets",
                "with ≥1 decision",
                "denominator basis",
                "exposed in P4 stream",
            ],
            _coverage_rows(a),
        ),
        "",
        *_honesty_section(a),
        *_limitations_section(a),
        *_verification_section(),
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


def run_evaluation(
    out_path: Path | None = None, source_dir: Path = DECISIONS_DIR
) -> str:
    """Render and write the evaluation doc; returns the written text."""
    text = render(source_dir=source_dir)
    target = out_path or (DOCS_DIR / OUTPUT_NAME)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DOCS_DIR / OUTPUT_NAME,
        help=f"output path (default: docs/{OUTPUT_NAME})",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DECISIONS_DIR,
        help="directory holding the five decisions artefacts",
    )
    args = parser.parse_args()
    text = run_evaluation(out_path=args.out, source_dir=args.source_dir)
    print(f"phase6 evaluation written: {args.out} ({len(text.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()
