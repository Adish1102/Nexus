"""Statistical analysis of business questions (Module C, Task 4.2).

Answers six pre-registered business questions with the nexus.stats
library and renders docs/statistical_analysis.md from live warehouse
data.

Deterministic: seeded bootstraps + no generation timestamp, so
regenerating produces a byte-identical document unless the DATA
changed — git diffs then show real data changes only.

Interpretation contract enforced by every finding:
- results are ASSOCIATIONS, not causal effects;
- p-values appear only next to effect sizes;
- missing values are dropped and counted, never imputed;
- the dataset is historical (2016-2018) and cannot describe current
  market conditions.

CLI:  uv run python -m nexus.stats.report
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.stats.correlation import pairwise_correlations
from nexus.stats.descriptive import describe, iqr_outlier_mask, modified_z_scores
from nexus.stats.hypothesis import (
    benjamini_hochberg,
    chi_square_independence,
    mann_whitney_u,
    normality_check,
    welch_ttest,
)
from nexus.stats.intervals import bootstrap_ci, mean_ci, mean_difference_ci, proportion_ci

DOCS_PATH = Path(__file__).resolve().parents[3] / "docs" / "statistical_analysis.md"

_HEADER = """# NEXUS — Statistical Analysis Report

**Module C, Task 4.2** — generated from the live PostgreSQL warehouse by
`uv run python -m nexus.stats.report`.

**Data:** Olist Brazilian e-commerce public dataset, orders 2016-09 to 2018-10.
Historical data from a single marketplace: results describe that period only
and must not be extrapolated to current market conditions.

**How to read this report:**

- Every result is an **association**, not a causal effect.
- p-values always appear **next to an effect size** — with n in the tens of
  thousands, trivial differences become "statistically significant".
- Missing values are dropped and counted, never imputed.
- Each test lists its assumptions; violating them invalidates the verdict.
"""

_FOOTER = (
    "Regenerate with `uv run python -m nexus.stats.report`. "
    "Tests: `uv run pytest tests/unit/test_stats_report.py "
    "tests/integration/test_stats_report.py`."
)


# --------------------------------------------------------------------- data

def load_frames(engine: Engine) -> dict[str, pd.DataFrame]:
    """Load the two analysis frames from the warehouse.

    orders: one row per order (fact_orders) with the person key
    (customer_unique_id) and customer state — never customer_id, which is
    order-scoped and would fragment repeat-purchase analysis.
    items: one row per order line (price, freight).
    """
    orders_sql = text(
        """
        SELECT fo.order_id,
               fo.revenue,
               fo.delivery_days,
               fo.late_flag,
               fo.review_score,
               fo.n_items,
               dc.customer_unique_id,
               dc.customer_state
        FROM analytics.fact_orders fo
        JOIN analytics.dim_customer dc ON dc.customer_key = fo.customer_key
        """
    )
    items_sql = text(
        "SELECT price, freight_value FROM analytics.fact_order_items"
    )
    with engine.connect() as conn:
        orders = pd.read_sql(orders_sql, conn)
        items = pd.read_sql(items_sql, conn)
    return {"orders": orders, "items": items}


# ---------------------------------------------------------------- questions

def question_late_vs_review(orders: pd.DataFrame) -> dict[str, object]:
    """Q1 — satisfaction association with lateness."""
    d = orders.dropna(subset=["review_score", "late_flag"])
    is_late = d["late_flag"].astype(bool)
    late = d.loc[is_late, "review_score"].astype(float)
    on_time = d.loc[~is_late, "review_score"].astype(float)

    welch = welch_ttest(late, on_time)
    mw = mann_whitney_u(late, on_time)
    diff = mean_difference_ci(late.to_numpy(), on_time.to_numpy())

    return {
        "id": "Q1",
        "question": "Are late deliveries associated with lower review scores?",
        "method": "Welch t-test + Mann-Whitney U + two-sample bootstrap CI "
                  "for the mean difference",
        "why": "Review scores are 1-5 ordinal with unequal group sizes and "
               "variances. Welch avoids the equal-variance assumption, "
               "Mann-Whitney makes no distributional assumption at all, and "
               "the bootstrap CI quantifies the difference directly. "
               "Agreement between the two tests strengthens the conclusion; "
               "disagreement would flag skew or outliers as the driver.",
        "assumptions": list(welch.assumptions) + [
            "reviews exist only for reviewed orders (selection into "
            "reviewing is not controlled)",
        ],
        "numbers": [
            ("late orders with a score", f"{int(late.size):,}"),
            ("on-time orders with a score", f"{int(on_time.size):,}"),
            ("mean score, late", f"{late.mean():.3f}"),
            ("mean score, on-time", f"{on_time.mean():.3f}"),
            ("mean difference (late - on-time), 95% CI",
             f"{diff.estimate:+.3f} [{diff.low:+.3f}, {diff.high:+.3f}]"),
        ],
        "tests": [welch, mw],
        "interpretation": (
            f"Late orders scored {abs(diff.estimate):.3f} points "
            f"{'below' if diff.estimate < 0 else 'above'} on-time orders on "
            "average (95% bootstrap CI above). Read the effect size next to "
            "the p-value: with this sample size the p-value is guaranteed to "
            "be small — the CI width tells the business how large the "
            "association actually is."
        ),
        "limitations": (
            "Observational: late orders concentrate in certain regions and "
            "carriers, and customers who bother reviewing may differ from "
            "those who do not. This quantifies an ASSOCIATION — it is not an "
            "estimate of the causal effect of lateness on satisfaction."
        ),
        "summary": {
            "method": "Welch + Mann-Whitney",
            "key": f"diff {diff.estimate:+.3f} [{diff.low:+.3f}, {diff.high:+.3f}]",
            "effect": f"cohen_d = {welch.effect_size:.3f}",
            "verdict": welch.verdict,
        },
    }


def question_state_late_rates(orders: pd.DataFrame) -> dict[str, object]:
    """Q2 — where do late rates deviate from the national rate?"""
    d = orders.dropna(subset=["late_flag", "customer_state"]).copy()
    d["late_int"] = d["late_flag"].astype(bool).astype(int)
    table = pd.crosstab(d["customer_state"], d["late_int"])
    if 1 not in table.columns:
        table[1] = 0
    overall = chi_square_independence(table.to_numpy())

    rows: list[dict[str, object]] = []
    for state in table.index:
        state_row = table.loc[[state]]
        rest = table.drop(index=state)
        table_2x2 = pd.concat([state_row, rest.sum().to_frame().T])
        try:
            p = float(chi_square_independence(table_2x2.to_numpy()).pvalue)
        except ValueError:
            p = float("nan")  # degenerate margins (no late or all late)
        n = int(table.loc[state].sum())
        late_n = int(table.loc[state, 1])
        rows.append({"state": state, "n": n, "late_n": late_n,
                     "rate": late_n / n, "pvalue": p})

    # FDR correction over the finite per-state p-values only
    adjusted = np.full(len(rows), np.nan)
    finite_idx = [i for i, r in enumerate(rows) if np.isfinite(r["pvalue"])]
    if finite_idx:
        corrected = benjamini_hochberg([rows[i]["pvalue"] for i in finite_idx])
        for i, v in zip(finite_idx, corrected, strict=True):
            adjusted[i] = float(v)
    for row, adj in zip(rows, adjusted, strict=True):
        row["adjusted_pvalue"] = adj

    late_total = int(table[1].sum())
    n_total = int(table.to_numpy().sum())
    national = proportion_ci(late_total, n_total)
    sig_high = sorted(
        (r for r in rows
         if np.isfinite(r["adjusted_pvalue"]) and r["adjusted_pvalue"] < 0.05
         and r["rate"] > national.estimate),
        key=lambda r: -r["rate"],
    )
    sig_low = sorted(
        (r for r in rows
         if np.isfinite(r["adjusted_pvalue"]) and r["adjusted_pvalue"] < 0.05
         and r["rate"] < national.estimate),
        key=lambda r: r["rate"],
    )

    def _fmt_group(group: list[dict[str, object]]) -> str:
        if not group:
            return "none"
        return ", ".join(
            f"{r['state']} ({r['rate']:.1%}, adj p = {r['adjusted_pvalue']:.2g})"
            for r in group
        )

    worst = max(rows, key=lambda r: r["rate"])
    return {
        "id": "Q2",
        "question": "Which states deviate from the national late-delivery rate?",
        "method": "Overall chi-square test of independence + 27 per-state 2x2 "
                  "tests with Benjamini-Hochberg FDR correction",
        "why": "Late rates are proportions over 27 states with very unequal "
               "order volumes. The overall chi-square first answers WHETHER "
               "rates differ anywhere; the per-state tests then localise it. "
               "BH controls the false discovery rate across those 27 tests — "
               "Bonferroni would be needlessly conservative at this n.",
        "assumptions": list(overall.assumptions) + [
            "per-state 2x2 tests assume expected counts >= 5 (checked per table)",
            "FDR correction assumes the tests are independent or positively "
            "dependent (reasonable across geographic regions)",
        ],
        "numbers": [
            ("national late rate, 95% Wilson CI", national.as_text()),
            ("states analysed", str(len(rows))),
            ("worst state", f"{worst['state']} ({worst['rate']:.1%}, n = {worst['n']})"),
            ("FDR-significant, HIGHER than national", _fmt_group(sig_high)),
            ("FDR-significant, LOWER than national", _fmt_group(sig_low)),
        ],
        "tests": [overall],
        "interpretation": (
            "The chi-square rejects the hypothesis that all states share one "
            "late rate, and BH correction identifies which states deviate "
            "after paying for 27 comparisons. Those states are candidates for "
            "operational investigation (carrier coverage, distance from "
            "distribution centres)."
        ),
        "limitations": (
            "The test localises WHERE rates differ, not WHY: distance, "
            "carrier mix, urban/rural split and warehouse locations are "
            "uncontrolled confounders. Association only — no causal claim "
            "about any state characteristic."
        ),
        "summary": {
            "method": "chi-square + BH (27 tests)",
            "key": f"chi2 = {overall.statistic:.1f}, p {_p_str(overall.pvalue)}",
            "effect": f"cramers_v = {overall.effect_size:.3f}",
            "verdict": overall.verdict,
        },
    }


def question_price_freight(items: pd.DataFrame) -> dict[str, object]:
    """Q3 — price/freight association."""
    table = pairwise_correlations(
        items, columns=["price", "freight_value"], methods=("pearson", "spearman")
    )
    pearson = table[table["method"] == "pearson"].iloc[0]
    spearman = table[table["method"] == "spearman"].iloc[0]
    desc_price = describe(items["price"])

    return {
        "id": "Q3",
        "question": "How are item price and freight value associated?",
        "method": "Pearson AND Spearman correlation with p-values",
        "why": "Pearson measures linear association and is sensitive to the "
               "strong right-skew of price; Spearman is rank-based and robust "
               "to skew and outliers. Reporting both turns their divergence "
               "into a diagnostic: if Spearman exceeds Pearson, the "
               "relationship is monotone but non-linear or outlier-driven.",
        "assumptions": [
            "independent observations (items within one order share freight "
            "patterns — treat n with caution)",
            "Pearson additionally assumes roughly linear association and "
            "no dominant outliers",
        ],
        "numbers": [
            ("pairs (complete observations)", f"{int(pearson['n']):,}"),
            ("Pearson r", f"{pearson['coefficient']:.4f} "
                          f"(p {_p_str(float(pearson['pvalue']))})"),
            ("Spearman rho", f"{spearman['coefficient']:.4f} "
                             f"(p {_p_str(float(spearman['pvalue']))})"),
            ("Pearson strength band", str(pearson["strength"])),
            ("price distribution",
             f"median {desc_price.median:.2f}, mean {desc_price.mean:.2f} BRL, "
             f"skewness {desc_price.skewness:.2f}"),
        ],
        "tests": [],
        "interpretation": (
            "Freight rises with price — but price is a proxy for product "
            "size and weight, which is the actual driver of shipping cost. "
            "The strength bands give the non-technical reader a magnitude; "
            "the p-values add little at this sample size."
        ),
        "limitations": (
            "Classic confounding: product weight and dimensions cause both "
            "price and freight. Correlation CANNOT say that raising prices "
            "would raise freight, or vice versa. Association only."
        ),
        "summary": {
            "method": "Pearson + Spearman",
            "key": f"r = {pearson['coefficient']:.3f}, rho = {spearman['coefficient']:.3f}",
            "effect": str(pearson["strength"]),
            "verdict": "descriptive association",
        },
    }


def question_revenue_outliers(orders: pd.DataFrame) -> dict[str, object]:
    """Q4 — extreme orders by revenue."""
    revenue = orders["revenue"].astype(float)
    desc = describe(revenue)
    mask = iqr_outlier_mask(revenue)
    z = modified_z_scores(revenue)
    robust_n = int((z.abs() > 3.5).sum())
    outlier_revenue = float(revenue[mask].sum())
    top = orders.nlargest(5, "revenue")

    return {
        "id": "Q4",
        "question": "How extreme are outlier orders by revenue, and do they matter?",
        "method": "Tukey IQR fences + MAD-based modified z-scores",
        "why": "Revenue is right-skewed: mean and standard deviation are "
               "themselves pulled by extreme values, so a robust scale (IQR, "
               "median/MAD) is required to define 'extreme' without circular "
               "reasoning. Two independent detectors that agree increase "
               "confidence in the flag count.",
        "assumptions": [
            "quartile-based fences describe the bulk of the distribution "
            "(true by construction: the middle 50% is never flagged)",
            "modified z uses the 3.5 cutoff (Iglewicz-Hoaglin) for a "
            "breakdown point of ~50%",
        ],
        "numbers": [
            ("total revenue", f"{float(revenue.sum()):,.2f} BRL"),
            ("orders", f"{desc.n:,}"),
            ("revenue distribution",
             f"mean {desc.mean:,.2f}, median {desc.median:,.2f}, "
             f"skewness {desc.skewness:.2f}"),
            ("IQR-flagged outlier orders",
             f"{int(mask.sum())} ({100 * mask.mean():.2f}% of orders, "
             f"{100 * outlier_revenue / revenue.sum():.2f}% of revenue)"),
            ("modified-z flagged (|z| > 3.5)", str(robust_n)),
            ("top 5 orders by revenue",
             "; ".join(f"{v:,.2f}" for v in top["revenue"])),
        ],
        "tests": [],
        "interpretation": (
            f"The two detectors flag {int(mask.sum()):,} orders (IQR) vs "
            f"{robust_n:,} (modified z): quartile-based and median/MAD-based "
            "scales cut the tail differently, so treat the exact count as "
            "approximate — both agree a small share of orders carries a "
            f"disproportionate share of revenue "
            f"({100 * outlier_revenue / revenue.sum():.1f}% of revenue in "
            f"{100 * mask.mean():.1f}% of orders). That matters for KPI "
            "design: the MEAN order value is sensitive to these rows, so "
            "dashboards and models should prefer median/quantiles or "
            "explicitly segment them."
        ),
        "limitations": (
            "Extreme is not the same as wrong: these orders may be "
            "legitimate wholesale buyers or data artefacts. Flagging is not "
            "a judgement — investigate before excluding, and never drop rows "
            "silently."
        ),
        "summary": {
            "method": "IQR + modified z",
            "key": f"{int(mask.sum())} outlier orders "
                   f"({100 * mask.mean():.2f}% of orders)",
            "effect": f"share of revenue {100 * outlier_revenue / revenue.sum():.2f}%",
            "verdict": "descriptive",
        },
    }


def question_repeat_vs_one_time(orders: pd.DataFrame) -> dict[str, object]:
    """Q5 — order value of repeat vs one-time buyers (person = unique id)."""
    d = orders.dropna(subset=["customer_unique_id"]).copy()
    n_orders_per_person = d.groupby("customer_unique_id")["order_id"].nunique()
    is_repeat_person = d["customer_unique_id"].map(n_orders_per_person) > 1

    repeat = d.loc[is_repeat_person, "revenue"].astype(float)
    one_time = d.loc[~is_repeat_person, "revenue"].astype(float)

    welch = welch_ttest(repeat, one_time)
    mw = mann_whitney_u(repeat, one_time)
    diff = mean_difference_ci(repeat.to_numpy(), one_time.to_numpy())

    return {
        "id": "Q5",
        "question": "Do repeat customers place higher-value orders than one-time buyers?",
        "method": "Welch t-test + Mann-Whitney U + two-sample bootstrap CI "
                  "on per-order revenue, grouped by customer_unique_id",
        "why": "Person-level grouping REQUIRES customer_unique_id — "
               "customer_id is order-scoped and would treat every order as a "
               "different buyer. Revenue is heavily skewed, so the "
               "rank-based Mann-Whitney and the bootstrap CI keep the "
               "conclusion honest alongside Welch.",
        "assumptions": list(welch.assumptions) + [
            "repeat status is measured over the whole 2016-2018 window "
            "(a customer is 'repeat' only after their second order)",
        ],
        "numbers": [
            ("orders from repeat persons", f"{int(repeat.size):,}"),
            ("orders from one-time persons", f"{int(one_time.size):,}"),
            ("mean revenue, repeat orders", f"{repeat.mean():,.2f} BRL"),
            ("mean revenue, one-time orders", f"{one_time.mean():,.2f} BRL"),
            ("mean difference (repeat - one-time), 95% CI",
             f"{diff.estimate:+.2f} [{diff.low:+.2f}, {diff.high:+.2f}] BRL"),
        ],
        "tests": [welch, mw],
        "interpretation": (
            "The direction and size of the AOV gap between the two groups, "
            "with both a parametric and a rank-based test. Business use: "
            "retention programmes target the one-time group whose order "
            "value distribution is compared here."
        ),
        "limitations": (
            "Survivorship and self-selection: customers are labelled "
            "'repeat' only if they came back WITHIN the observation window, "
            "so early-period behaviour is misclassified, and loyal customers "
            "differ from one-time buyers in many uncontrolled ways. "
            "Association only — not the causal value of a retention campaign."
        ),
        "summary": {
            "method": "Welch + Mann-Whitney",
            "key": f"diff {diff.estimate:+.2f} [{diff.low:+.2f}, {diff.high:+.2f}] BRL",
            "effect": f"cohen_d = {welch.effect_size:.3f}",
            "verdict": welch.verdict,
        },
    }


def question_delivery_distribution(orders: pd.DataFrame) -> dict[str, object]:
    """Q6 — shape of the delivery-time distribution."""
    days = orders["delivery_days"].dropna().astype(float)
    desc = describe(days)
    median_ci = bootstrap_ci(days, statistic=np.median, seed=42)
    mean_interval = mean_ci(days)

    # D'Agostino K^2 is undefined below 20 observations: report the
    # limitation instead of crashing (warehouse n is always far larger).
    if days.size >= 20:
        normality = normality_check(days)
        tests: list[object] = [normality]
        normality_verdict = normality.verdict + " (H0: normal)"
        normality_assumptions = list(normality.assumptions)
    else:
        tests = []
        normality_verdict = f"not tested (n = {days.size} < 20)"
        normality_assumptions = ["D'Agostino-Pearson normality test requires n >= 20"]

    return {
        "id": "Q6",
        "question": "What does the delivery-time distribution look like — "
                    "and which statistic should KPIs use?",
        "method": "Descriptive summary + D'Agostino-Pearson normality test + "
                  "bootstrap CI for the median + Student-t CI for the mean",
        "why": "Delivery times are typically right-skewed. Formal normality "
               "testing plus skew/kurtosis quantifies the departure; "
               "comparing a bootstrap median CI with the t-based mean CI "
               "shows directly how much the mean is dragged by the tail — "
               "evidence for which number belongs on the executive dashboard.",
        "assumptions": normality_assumptions + [
            "bootstrap assumes the sample represents the delivery process "
            "of 2016-2018 only",
        ],
        "numbers": [
            ("delivered orders", f"{desc.n:,}"),
            ("missing delivery days (kept out, ADR-011)", str(desc.n_missing)),
            ("mean", f"{desc.mean:.2f} days (95% t CI "
                     f"[{mean_interval.low:.2f}, {mean_interval.high:.2f}])"),
            ("median", f"{desc.median:.2f} days (95% bootstrap CI "
                       f"[{median_ci.low:.2f}, {median_ci.high:.2f}])"),
            ("p90", f"{np.percentile(days, 90):.2f} days"),
            ("shape", f"skewness {desc.skewness:.2f}, "
                      f"excess kurtosis {desc.excess_kurtosis:.2f}"),
        ],
        "tests": tests,
        "interpretation": (
            "Right-skewed with a long tail: the median with its bootstrap CI "
            "describes the typical order, p90 describes the bad days, and "
            "the mean sits above the median because extreme delays pull it "
            "up. KPI design should lead with median/p90, not mean."
        ),
        "limitations": (
            "Delivered orders only — cancelled, unshipped and other "
            "structural-null orders are excluded by construction, so this "
            "distribution describes successful deliveries and cannot speak "
            "to fulfilment failures."
        ),
        "summary": {
            "method": "D'Agostino + bootstrap median CI",
            "key": f"median {desc.median:.2f} "
                   f"[{median_ci.low:.2f}, {median_ci.high:.2f}] days",
            "effect": f"skewness {desc.skewness:.2f}",
            "verdict": normality_verdict,
        },
    }


# ------------------------------------------------------------------ render

def _p_str(p: float) -> str:
    """Format a p-value for markdown; never emit a literal 'nan'."""
    if not np.isfinite(p):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.4g}"


def analyse(frames: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    """Run all six pre-registered questions in fixed order."""
    orders, items = frames["orders"], frames["items"]
    return [
        question_late_vs_review(orders),
        question_state_late_rates(orders),
        question_price_freight(items),
        question_revenue_outliers(orders),
        question_repeat_vs_one_time(orders),
        question_delivery_distribution(orders),
    ]


def render_markdown(findings: list[dict[str, object]]) -> str:
    """Render findings to the report markdown (deterministic order)."""
    lines: list[str] = [
        _HEADER,
        "",
        "## Summary",
        "",
        "| # | Business question | Method | Key result | Effect size | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for f in findings:
        s = f["summary"]
        lines.append(
            f"| {f['id']} | {f['question']} | {s['method']} | {s['key']} "
            f"| {s['effect']} | {s['verdict']} |"
        )

    for f in findings:
        lines += [
            "",
            f"## {f['id']} — {f['question']}",
            "",
            f"**Method:** {f['method']}",
            "",
            f"**Why this method:** {f['why']}",
            "",
            "**Assumptions:**",
            "",
        ]
        lines += [f"- {a}" for a in f["assumptions"]]
        lines += ["", "**Observed results:**", ""]
        lines += [f"- **{k}:** {v}" for k, v in f["numbers"]]
        lines += [""]
        for t in f["tests"]:
            lines.append(f"- {t.summary()}")
        lines += [
            "",
            f"**Interpretation:** {f['interpretation']}",
            "",
            f"**Limitations:** {f['limitations']}",
        ]

    lines += ["", "---", "", _FOOTER]
    return "\n".join(lines)


def run_report(engine: Engine, out_path: Path = DOCS_PATH) -> Path:
    """Load warehouse data, analyse, render and write the report."""
    findings = analyse(load_frames(engine))
    markdown = render_markdown(findings)
    if "\nnan" in markdown or " nan " in markdown or "(nan" in markdown:
        raise ValueError("report contains a literal 'nan' — format guard tripped")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    return out_path


def main() -> None:
    """CLI entry point: uv run python -m nexus.stats.report"""
    from nexus.db.connection import get_engine  # deferred: unit tests need no DB

    path = run_report(get_engine())
    print(f"wrote {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
