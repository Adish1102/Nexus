"""Doc-rot guards for the Task-6.10 documentation (ADR-010 pattern).

`docs/decision_engine_architecture.md` (hand-written) and
`docs/interview_technical_explanation.md` (hand-written) cite paths, modules,
ADRs, formulas and observed numbers. These tests enforce that the citations
stay real:

  1. required sections present in both documents;
  2. every `python -m` command resolves to a runnable module (AST);
  3. every cited repo path/glob exists (brace-globs expanded);
  4. every cited ADR exists in docs/ARCHITECTURE_DECISIONS.md;
  5. headline numbers re-derived from the committed decisions/*.json
     artefacts (and the two Phase-4 evidence JSONs) appear verbatim;
  6. the three worked examples are byte-verbatim reasonings from the
     artefacts (whitespace-normalised for markdown wrapping);
  7. the engine CLI coverage: every module in the module map is documented;
  8. no causal banned phrases, no clock timestamps.
"""

from __future__ import annotations

import ast
import glob
import importlib.util
import json
import re
from pathlib import Path

from nexus.prescriptive.retention import CAUSAL_BANNED

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCH_DOC = REPO_ROOT / "docs" / "decision_engine_architecture.md"
INTERVIEW_DOC = REPO_ROOT / "docs" / "interview_technical_explanation.md"
ADR_DOC = REPO_ROOT / "docs" / "ARCHITECTURE_DECISIONS.md"
README = REPO_ROOT / "README.md"
PROJECT_STATUS = REPO_ROOT / "docs" / "PROJECT_STATUS.md"
DECISIONS = REPO_ROOT / "decisions"
MODELS = REPO_ROOT / "models"

ARCH_SECTIONS = [
    "# NEXUS — Decision Engine Architecture",
    "## 1. Purpose and scope",
    "## 2. Architecture at a glance",
    "## 3. Business rules",
    "## 4. Formulas",
    "## 5. Assumptions (declared, never silent)",
    "## 6. Evaluation methods",
    "## 7. Worked examples (actual project data)",
    "## 8. Verification and regeneration",
    "## 9. Limitations and outstanding work",
]

INTERVIEW_SECTIONS = [
    "# NEXUS — Technical Explanation (Interview Brief)",
    "## The 60-second answer",
    "## Architecture in four layers",
    "## Numbers I can defend (all recomputed by tests)",
    "## Trade-offs I would discuss",
    "## Honest limitations (expected follow-up questions)",
]

PATH_TOKEN = re.compile(
    r"`((?:docs|models|tests|src|sql|powerbi|dashboards|decisions)/[^`\s]+)`"
)
MODULE_TOKEN = re.compile(r"python -m ([A-Za-z_][A-Za-z0-9_.]*)")
ADR_TOKEN = re.compile(r"ADR-\d{3}")
CLOCK_TOKEN = re.compile(r"\b\d{2}:\d{2}:\d{2}\b")

# every engine CLI documented in the architecture doc's module map / §8
ENGINE_MODULES = [
    "nexus.prescriptive.retention",
    "nexus.prescriptive.strategy_evaluation",
    "nexus.prescriptive.inventory",
    "nexus.prescriptive.campaign",
    "nexus.prescriptive.unified",
    "nexus.prescriptive.phase6_evaluation",
    "nexus.prescriptive.dashboard_export",
    "nexus.api",
]


def _load(name: str) -> dict:
    with open(DECISIONS / name, encoding="utf-8") as f:
        return json.load(f)


def _arch() -> str:
    assert ARCH_DOC.is_file(), f"missing {ARCH_DOC}"
    return ARCH_DOC.read_text(encoding="utf-8")


def _interview() -> str:
    assert INTERVIEW_DOC.is_file(), f"missing {INTERVIEW_DOC}"
    return INTERVIEW_DOC.read_text(encoding="utf-8")


def _normalise(text: str) -> str:
    """Strip markdown blockquote markers and collapse whitespace runs."""
    lines = []
    for line in text.splitlines():
        if line.startswith("> "):
            line = line[2:]
        elif line == ">":
            line = ""
        lines.append(line)
    return re.sub(r"\s+", " ", " ".join(lines))


def _expand_braces(token: str) -> list[str]:
    match = re.search(r"\{([^}]+)\}", token)
    if not match:
        return [token]
    return [
        expanded
        for alt in match.group(1).split(",")
        for expanded in _expand_braces(
            token[: match.start()] + alt + token[match.end() :]
        )
    ]


def _expected_numbers() -> dict[str, list[str]]:
    """Strings that must appear in each document, derived from artefacts."""
    ret = _load("retention_recommendations.json")
    ev = _load("retention_strategy_evaluation.json")
    inv = _load("inventory_recommendations.json")
    cam = _load("campaign_recommendations.json")
    uni = _load("unified_recommendations.json")

    pop, summ = ret["population"], ret["summary"]
    counts = summ["intervention_counts_all_eligible"]
    arch: list[str] = [
        f"{pop['scored']:,}",
        f"{pop['eligible']:,}",
        f"{pop['excluded_no_recent_revenue']:,}",
        f"automated_reengagement {counts['automated_reengagement']:,}",
        f"discount_10pct {counts['discount_10pct']}",
        f"loyalty_recognition {counts['loyalty_recognition']}",
        f"no_action {counts['no_action']}",
        f"service_recovery {counts['service_recovery']}",
        f"sums to {pop['eligible']:,}",
        f"{summ['total_cost_brl']:,.2f} BRL",
        f"{summ['total_expected_benefit_brl']:,.2f} BRL",
        f"top {ret['parameters']['max_contacts']:,}",
        f"{summ['actioned']:,} are actioned",
        f"{summ['beyond_budget']:,} fall beyond",
        f"recovery rate {ret['parameters']['recovery_rate']:.0%}",
    ]

    isum, inputs = inv["summary"], inv["inputs"]
    lt = inputs["lead_time_proxy"]
    z = inputs["service_level"]["z"]
    arch += [
        f"{isum['categories_total']} categories",
        f"{isum['stockout_risk']} stockout risk",
        f"{isum['excess_risk']} excess risk",
        f"{isum['no_recent_demand']} zero-sales",
        f"total safety stock {isum['total_safety_stock_units']:,.2f} u",
        f"total reorder point {isum['total_reorder_point_units']:,.2f} u",
        f"{lt['mean_days']:.6g} d",
        f"{lt['std_days']:.6g} d",
        f"{lt['p90_days']}",
        f"{lt['n_delivered_orders']:,}",
        f"z = {z:.6f}",
        f"z = {z:.6g}",
    ]
    cine = next(c for c in inv["categories"] if c["category"] == "cine_photo")
    arch += [
        f"{cine['units_90d']} units / 90d over {cine['active_days']} active days",
        f"mean {cine['daily_demand_mean']:.6g}/day",
        f"sd {cine['daily_demand_std']:.6g}",
        f"lead-time demand {cine['lead_time_demand_units']:.6g}",
        f"safety stock {cine['safety_stock_units']:.6g}",
        f"reorder point {cine['reorder_point_units']:.6g} units",
        f"(ceil {cine['reorder_point_units_ceil']})",
        f"empirical p90 {cine['empirical_lt_demand_p90_units']}",
        f"the plan {cine['reorder_point_units']:.2f}",
    ]

    obj = cam["campaign_objectives"][0]
    obs = obj["observed_baseline"]
    ci = obs["conversion_ci95"]
    arch += [
        f"{obj['list_size']:,}",
        f"{obs['conversion_n']} conversions",
        f"{obs['conversion_rate_60d'] * 100:.6g}%",
        f"[{ci['low'] * 100:.6g}%, {ci['high'] * 100:.6g}%]",
        f"{obs['revenue_60d_total_brl']:,.2f} BRL",
        f"({obs['revenue_per_customer_60d_brl']:.4g} BRL/customer)",
        "1.959963984540054",
    ]

    by = uni["summary"]["by_source"]
    iv = uni["integrity"]
    arch += [
        f"{uni['summary']['total_recommendations']:,} records = "
        f"{by['retention']:,} retention + {by['inventory']} inventory "
        f"+ {by['campaign']} campaign",
        f"{uni['summary']['ranked']:,} ranked",
        f"{uni['summary']['unranked_population_strategies']} unranked",
        f"{iv['schema_violations']} schema violations",
        f"{iv['duplicate_violations']} duplicates",
        f"{iv['contradiction_violations']} contradictions",
        f"{iv['banned_language_violations']} banned-language violations",
    ]
    for rec_id, rank in (
        ("retention:customer:7b0eaf68a16e4808e5388c67345033c9", 2),
        ("inventory:category:cine_photo", 1),
        ("campaign:objective:first_to_second_purchase", 2074),
    ):
        rec = next(r for r in uni["recommendations"] if r["recommendation_id"] == rec_id)
        assert rec["global_rank"] == rank, f"{rec_id} rank changed: {rec['global_rank']}"
        arch.append(f"`global_rank` {rank},")

    bcr = {r["intervention"]: r["benefit_cost_ratio"] for r in ev["strategy_comparison"]}
    for name in ("automated_reengagement", "loyalty_recognition", "discount_10pct",
                 "service_recovery"):
        arch.append(f"{name} {bcr[name]:.2f}")
    ratio = ev["population_outcomes_60d"]["S7_preliminary"][
        "contact_list_vs_eligible_base_rate_ratio"
    ]
    arch += [f"ratio {ratio:.6g}"]

    # shared model-performance claims (Phase-4 evidence JSONs)
    churn = json.loads((MODELS / "churn_metrics.json").read_text(encoding="utf-8"))
    logreg = churn["candidates"]["logistic_regression"]
    arch += [
        f"{logreg['validation']['roc_auc']:.3f}",
        f"{logreg['test']['roc_auc']:.3f}",
    ]
    clv = json.loads((MODELS / "clv_metrics.json").read_text(encoding="utf-8"))
    arch += [f"{abs(clv['combined']['spearman']):.4f}"]

    # interview doc: its own phrasings of the same artefacts
    s8 = (
        f"{pop['eligible']:,}/{pop['eligible']:,}"
        f" · {isum['categories_total']}/{isum['categories_total']}"
        f" · {cam['summary']['objectives']}/{cam['summary']['objectives']}"
    )
    interview = [
        f"{pop['scored']:,} scored → {pop['eligible']:,} eligible → "
        f"{ret['parameters']['max_contacts']:,}-contact list",
        f"{summ['total_cost_brl']:,.2f} BRL vs "
        f"{summ['total_expected_benefit_brl']:,.2f} BRL",
        f"{isum['categories_total']} categories: {isum['stockout_risk']} stockout "
        f"risk, {isum['excess_risk']} excess, {isum['no_recent_demand']} zero-sales; "
        f"safety stock {isum['total_safety_stock_units']:,.2f} u",
        f"{obs['conversion_n']}/{obj['list_size']:,} = "
        f"{obs['conversion_rate_60d'] * 100:.6g}%, Wilson 95% CI "
        f"[{ci['low'] * 100:.6g}%, {ci['high'] * 100:.6g}%]",
        f"{uni['summary']['total_recommendations']:,} records, "
        f"{uni['summary']['ranked']:,} ranked + "
        f"{uni['summary']['unranked_population_strategies']} unranked "
        f"population strategies",
        f"S7 association-level only (ratio {ratio:.6g})",
        f"S8 coverage {s8}",
        f"{logreg['test']['roc_auc']:.3f}–{logreg['validation']['roc_auc']:.3f}",
        f"{abs(clv['combined']['spearman']):.4f}",
    ]
    return {"arch": arch, "interview": interview}


# --------------------------------------------------------------- shape


def test_required_sections_present() -> None:
    arch, interview = _arch(), _interview()
    for section in ARCH_SECTIONS:
        assert section in arch, f"missing architecture section: {section}"
    for section in INTERVIEW_SECTIONS:
        assert section in interview, f"missing interview section: {section}"


# ------------------------------------------------------- citations resolve


def test_python_m_commands_are_runnable_modules() -> None:
    modules = sorted(set(MODULE_TOKEN.findall(_arch())))
    assert modules, "no `python -m` commands in the architecture doc"
    for module in modules:
        spec = importlib.util.find_spec(module)
        assert spec is not None, f"unknown module cited: {module}"
        if spec.submodule_search_locations:  # package → guard lives in __main__.py
            source = Path(list(spec.submodule_search_locations)[0]) / "__main__.py"
        else:
            assert spec.origin, f"{module} has no source file"
            source = Path(spec.origin)
        assert source.is_file(), f"{module}: no source ({source})"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        has_main_guard = any(
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            for node in ast.walk(tree)
        )
        assert has_main_guard, f"{module} is not runnable via python -m"


def test_every_cited_repo_path_exists() -> None:
    tokens: set[str] = set()
    for text in (_arch(), _interview()):
        tokens.update(PATH_TOKEN.findall(text))
    assert tokens, "no repo paths cited"
    for token in sorted(tokens):
        for expanded in _expand_braces(token):
            if "*" in expanded:
                matches = glob.glob(str(REPO_ROOT / expanded))
                assert matches, f"glob matches nothing: {expanded}"
            elif expanded.endswith("/"):
                assert (REPO_ROOT / expanded).is_dir(), f"missing dir: {expanded}"
            else:
                assert (REPO_ROOT / expanded).is_file(), f"missing file: {expanded}"


def test_every_cited_adr_exists() -> None:
    adr_text = ADR_DOC.read_text(encoding="utf-8")
    cited = sorted(set(ADR_TOKEN.findall(_arch())))
    assert cited, "no ADRs cited in the architecture doc"
    for adr in cited:
        assert adr in adr_text, f"{adr} missing from ARCHITECTURE_DECISIONS.md"


def test_engine_cli_coverage() -> None:
    """Every engine in the module map must be documented as a command."""
    arch = _arch()
    for module in ENGINE_MODULES:
        assert f"python -m {module}" in arch, f"undocumented engine CLI: {module}"


# ------------------------------------------------------------- the numbers


def test_architecture_numbers_match_artefacts() -> None:
    doc = _normalise(_arch())
    missing = [s for s in _expected_numbers()["arch"] if s not in doc]
    assert not missing, f"architecture doc missing observed values: {missing}"


def test_interview_numbers_match_artefacts() -> None:
    doc = _normalise(_interview())
    missing = [s for s in _expected_numbers()["interview"] if s not in doc]
    assert not missing, f"interview doc missing observed values: {missing}"


def test_worked_examples_are_verbatim_from_artefacts() -> None:
    """The three quoted reasonings must be byte-verbatim (modulo wrapping)."""
    arch_normalised = _normalise(_arch())
    sources = [
        _load("retention_recommendations.json"),
        _load("inventory_recommendations.json"),
        _load("campaign_recommendations.json"),
    ]
    reasonings = [
        min(sources[0]["recommendations"], key=lambda r: r["rank"])["reasoning"],
        next(
            c["reasoning"]
            for c in sources[1]["categories"]
            if c["category"] == "cine_photo"
        ),
        sources[2]["campaign_objectives"][0]["reasoning"],
    ]
    for reasoning in reasonings:
        assert _normalise(reasoning) in arch_normalised, (
            "worked example is not verbatim from the artefact: "
            f"{reasoning[:80]}..."
        )


# ------------------------------------------------------------ honesty gate


def test_no_banned_causal_language() -> None:
    for name, text in (("architecture", _arch()), ("interview", _interview())):
        low = text.lower()
        for phrase in CAUSAL_BANNED:
            assert phrase not in low, f"banned phrase {phrase!r} in {name} doc"


def test_no_clock_timestamps() -> None:
    for name, text in (("architecture", _arch()), ("interview", _interview())):
        assert not CLOCK_TOKEN.search(text), f"clock time found in {name} doc"


# ------------------------------------------------------------------ README


def test_readme_phase_status_is_current() -> None:
    """The README phase list must not advertise stale phase state.

    Rewritten at Task 7.13 to be **self-maintaining**: the old version
    hardcoded "Phase <= 6 complete / Phase 7 is next", so it went stale the
    moment Phase 7 finished and had to be edited by hand every task. Now no
    phase number appears in the test — every phase must be either
    ``**complete**`` or the single ``*(next)*``, the ``*(next)*`` marker must
    sit on the first incomplete phase, and phase numbers must run contiguously
    from 0.
    """
    assert README.is_file(), "missing README.md"
    text = README.read_text(encoding="utf-8")
    rows: dict[int, str] = {}
    for line in text.splitlines():
        match = re.match(r"- \*\*Phase (\d+):\*\*", line)
        if match:
            rows[int(match.group(1))] = line
    assert rows, "README phase list missing"
    assert sorted(rows) == list(range(max(rows) + 1)), (
        f"phase numbers not contiguous from 0: {sorted(rows)}"
    )
    assert len(rows) >= 12, f"phase list shrank to {len(rows)} entries"
    next_number: int | None = None
    for number in sorted(rows):
        line = rows[number]
        complete = "**complete**" in line
        is_next = "*(next)*" in line
        assert not (complete and is_next), f"Phase {number} is both complete and next: {line}"
        if is_next:
            assert next_number is None, f"more than one *(next)* phase: {line}"
            next_number = number
        if next_number is None:
            assert complete, (
                f"Phase {number} precedes the *(next)* marker but is not complete: {line}"
            )
        else:
            assert not complete, (
                f"Phase {number} follows the *(next)* marker but is already complete: {line}"
            )
    assert next_number is not None, "README marks no phase as *(next)*"
    assert "*(current)*" not in text, "README still marks a phase as current"

    # the suite-size claim must agree with the tracker (both are rewritten at
    # task end, so a lone edit is a stale claim) and must not fall below the
    # Phase-7 closure baseline — the suite only grows, so a smaller number
    # means tests were lost.
    readme_count = re.search(r"\*\*(\d+) passing tests\*\*", text)
    assert readme_count, "README no longer states a suite size"
    tracker = PROJECT_STATUS.read_text(encoding="utf-8")
    tracker_count = re.search(r"suite \*\*(\d+) passed\*\*", tracker)
    assert tracker_count, "PROJECT_STATUS no longer states a suite size"
    assert readme_count.group(1) == tracker_count.group(1), (
        f"README claims {readme_count.group(1)} tests "
        f"but PROJECT_STATUS claims {tracker_count.group(1)}"
    )
    assert int(readme_count.group(1)) >= 794, (
        f"suite-size claim {readme_count.group(1)} fell below the Phase-7 baseline (794)"
    )


# ------------------------------------------------- phase / ADR claim freshness (7.13)

# "Phases 7–11 not started" wraps over a line break in the architecture doc,
# so claims are matched against whitespace-normalised text. `**…**` may wrap
# the range ("**Phases 8–11** not started").
PHASE_CLAIM = re.compile(
    r"Phases (\d+)[–-](\d+)\**\s*(are\s+)?(complete|planned|not started)",
    re.IGNORECASE,
)
ADR_RANGE = re.compile(r"ADR-001\s*…\s*ADR-(\d{3})")
ADR_NUMBER = re.compile(r"ADR-(\d{3})")
IN_PROGRESS = re.compile(r"Phase (\d+)[^.;\n]{0,60}?in progress", re.IGNORECASE)


def _readme_phase_rows() -> dict[int, str]:
    rows: dict[int, str] = {}
    for line in README.read_text(encoding="utf-8").splitlines():
        match = re.match(r"- \*\*Phase (\d+):\*\*", line)
        if match:
            rows[int(match.group(1))] = line
    return rows


def _prose(path: Path) -> str:
    """Document text with table rows stripped, whitespace normalised.

    Table rows are *historical* records of what a task did at the time (the
    Task Log still says "README targeted update: phases 0–6 complete / 7
    next", which was true on 2026-12-18); only prose makes present-tense
    claims about the current state, so only prose is checked.
    """
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("|")
    ]
    return re.sub(r"\s+", " ", " ".join(lines))


def test_phase_range_claims_are_current() -> None:
    """Prose that summarises phase state must agree with the README list.

    Task 7.13: the phase list is the source of truth, so `Phases X–Y …`
    sentences in the README, the architecture doc and the tracker are checked
    against it instead of being hand-edited (which is how "Phases 7–11 not
    started" survived a completed Phase 7).
    """
    rows = _readme_phase_rows()
    complete = [n for n, line in rows.items() if "**complete**" in line]
    assert complete, "README marks no phase complete"
    last_complete = max(complete)

    claims = 0
    for doc in (README, ARCH_DOC, PROJECT_STATUS):
        for match in PHASE_CLAIM.finditer(_prose(doc)):
            claims += 1
            start, end = int(match.group(1)), int(match.group(2))
            claim = match.group(0)
            if match.group(4).lower() == "complete":
                assert end == last_complete, (
                    f"{doc.name}: {claim!r} but the README marks phases 0-{last_complete} complete"
                )
            else:  # "planned" / "not started"
                assert start > last_complete, (
                    f"{doc.name}: {claim!r} but Phase {start} is already complete"
                )
    assert claims >= 2, f"only {claims} phase-range claim(s) found; the status summary vanished"

    # the tracker must not still call an already-completed phase "in progress"
    for match in IN_PROGRESS.finditer(_prose(PROJECT_STATUS)):
        number = int(match.group(1))
        assert number > last_complete, (
            f"PROJECT_STATUS calls Phase {number} 'in progress' "
            f"but it is complete: {match.group(0)!r}"
        )


def test_tracker_phase_table_matches_the_readme_list() -> None:
    """The tracker's Completed Phases table must agree with the README list.

    Task 7.13: the Phase 7 row still read **In progress** after Phase 7
    finished. Both documents are checked against each other rather than
    against a hardcoded phase number, so the row has to be updated whenever
    the README list changes.
    """
    rows = _readme_phase_rows()
    complete = {n for n, line in rows.items() if "**complete**" in line}
    table: dict[int, str] = {}
    for line in PROJECT_STATUS.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\| Phase (\d+):[^|]*\|([^|]*)\|", line)
        if match:
            table[int(match.group(1))] = match.group(2)
    assert table, "PROJECT_STATUS Completed Phases table missing"
    assert sorted(table) == sorted(rows), (
        f"phase numbers differ: tracker {sorted(table)} vs README {sorted(rows)}"
    )
    for number in sorted(table):
        marked_complete = "**Complete**" in table[number]
        assert marked_complete == (number in complete), (
            f"Phase {number}: tracker says {table[number].strip()!r} "
            f"but the README says {'complete' if number in complete else 'not complete'}"
        )


def test_adr_range_pointers_match_the_adr_table() -> None:
    """Present-tense `ADR-001 … ADR-NNN` pointers must cite the current table.

    Task 7.13: README and PROJECT_STATUS both summarised the ADR table with a
    hand-typed final number (they said 037 and 027 while the table ended at
    039). Historical rows that record "what the table held at the time" are
    deliberately out of scope — only the full `ADR-001 … ADR-NNN` pointers
    that describe the table as it stands now are checked.
    """
    numbers = [int(n) for n in ADR_NUMBER.findall(ADR_DOC.read_text(encoding="utf-8"))]
    assert numbers, "no ADRs found in ARCHITECTURE_DECISIONS.md"
    highest = max(numbers)
    for doc in (README, PROJECT_STATUS):
        cited = ADR_RANGE.findall(doc.read_text(encoding="utf-8"))
        assert cited, f"{doc.name} no longer points at the ADR table"
        for value in cited:
            assert int(value) == highest, (
                f"{doc.name} cites ADR-{value} as the last ADR, table ends at ADR-{highest:03d}"
            )


def test_readme_links_and_paths_resolve() -> None:
    text = README.read_text(encoding="utf-8")
    for target in sorted(set(re.findall(r"\]\(([^)]+)\)", text))):
        assert (REPO_ROOT / target).exists(), f"README link missing: {target}"
    tokens = sorted(set(PATH_TOKEN.findall(text)))
    assert tokens, "no backticked repo paths in README"
    for token in tokens:
        for expanded in _expand_braces(token):
            if "*" in expanded:
                assert glob.glob(str(REPO_ROOT / expanded)), f"glob empty: {expanded}"
            elif expanded.endswith("/"):
                assert (REPO_ROOT / expanded).is_dir(), f"missing dir: {expanded}"
            else:
                assert (REPO_ROOT / expanded).is_file(), f"missing file: {expanded}"
