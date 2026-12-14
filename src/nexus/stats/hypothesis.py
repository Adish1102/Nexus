"""Hypothesis tests, effect sizes and assumption checks (Module C).

Design rule: every test returns a TestResult that carries the
statistic, p-value, an EFFECT SIZE, the ASSUMPTIONS the test relies
on, and interpretation notes. Business users read summary(); the API
(Phase 7) and AI analyst (Phase 8) can serialise the fields directly,
so caveats can never be lost in prose.

Interpretation rules encoded here:
- p-values alone are never sufficient — effect size travels with them.
- Large n makes trivial differences significant — read effect sizes.
- All group comparisons are ASSOCIATIONS, not causal effects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from nexus.stats.descriptive import ArrayLike, clean_numeric


@dataclass(frozen=True)
class TestResult:
    """Uniform container for every statistical test in this module."""

    test: str
    alternative: str
    statistic: float
    pvalue: float
    alpha: float
    effect_size: float | None
    effect_size_name: str
    sample_sizes: tuple[int, ...]
    assumptions: tuple[str, ...]
    notes: tuple[str, ...] = ()

    # Not a dataclass field (no annotation): tells pytest this is a
    # result container, not a test class, so it is never collected.
    __test__ = False

    @property
    def significant(self) -> bool:
        """Decision at the test's alpha: reject H0 when p < alpha."""
        return bool(self.pvalue < self.alpha)

    @property
    def verdict(self) -> str:
        return "reject H0" if self.significant else "fail to reject H0"

    def summary(self) -> str:
        """One-paragraph plain-language summary for business users."""
        eff = (
            f", {self.effect_size_name} = {self.effect_size:.3f}"
            if self.effect_size is not None
            else ""
        )
        sizes = " / ".join(str(s) for s in self.sample_sizes)
        # p == 0.0 means float underflow (true p below ~1e-308), never an
        # exact zero — printing "p = 0" would be statistically wrong.
        if self.pvalue == 0:
            p_txt = "< 1e-300 (underflow)"
        else:
            p_txt = f"= {self.pvalue:.4g}"
        return (
            f"{self.test} [{self.alternative}]: statistic = {self.statistic:.4f}, "
            f"p {p_txt} -> {self.verdict} at alpha = {self.alpha}{eff} "
            f"(n = {sizes}). Assumptions: {'; '.join(self.assumptions)}."
        )


# --------------------------------------------------------------------- Welch

_WELCH_ASSUMPTIONS = (
    "independent observations within and between groups",
    "no extreme outliers in either group (check iqr_outlier_mask)",
    "approximate normality of group means — satisfied via CLT when each n "
    "is large; for small or strongly skewed samples use mann_whitney_u",
    "unequal variances allowed (this is Welch, not Student)",
)


def welch_ttest(a: ArrayLike, b: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Welch two-sample t-test with Cohen's d.

    Welch is the default over Student's t-test: it does not assume equal
    variances, has equal or better power under equality of variances,
    and real business groups (late vs on-time, states, categories)
    almost never have equal variance or equal size.

    Cohen's d uses the pooled within-group SD; at n in the thousands the
    Hedges small-sample correction is negligible and is not applied.
    """
    x, y = clean_numeric(a, "group_a"), clean_numeric(b, "group_b")
    if x.size < 2 or y.size < 2:
        raise ValueError("welch_ttest needs >= 2 observations per group")
    res = sps.ttest_ind(x, y, equal_var=False)

    nx, ny = int(x.size), int(y.size)
    pooled = np.sqrt(
        ((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2)
    )
    d = float((x.mean() - y.mean()) / pooled) if pooled > 0 else float("nan")

    notes = (
        f"group means: {x.mean():.4f} vs {y.mean():.4f}",
        "difference in means is an ASSOCIATION — no causal claim without "
        "experimental or quasi-experimental identification",
    )
    return TestResult(
        test="Welch two-sample t-test",
        alternative="two-sided",
        statistic=float(res.statistic),
        pvalue=float(res.pvalue),
        alpha=alpha,
        effect_size=d,
        effect_size_name="cohen_d",
        sample_sizes=(nx, ny),
        assumptions=_WELCH_ASSUMPTIONS,
        notes=notes,
    )


# ----------------------------------------------------------- Mann-Whitney U

def mann_whitney_u(a: ArrayLike, b: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Mann-Whitney U (Wilcoxon rank-sum) with rank-biserial correlation.

    Non-parametric alternative to welch_ttest: no normality assumption,
    works on ordinal outcomes (e.g. 1-5 review scores).

    Important: it tests whether one distribution tends to produce larger
    values than the other (P(X > Y) = 0.5), NOT strictly a difference of
    medians — medians are only implied when the group distributions have
    similar shapes.
    """
    x, y = clean_numeric(a, "group_a"), clean_numeric(b, "group_b")
    if x.size < 1 or y.size < 1:
        raise ValueError("mann_whitney_u needs >= 1 observation per group")
    res = sps.mannwhitneyu(x, y, alternative="two-sided")

    nx, ny = int(x.size), int(y.size)
    # Rank-biserial r: 2*U/(n1*n2) - 1, using U for the first sample.
    # r = +1 when every x exceeds every y, -1 the reverse, 0 no tendency.
    r = float(2 * res.statistic / (nx * ny) - 1)

    notes = (
        "non-parametric: no normality assumption; interprets as stochastic "
        "ordering, not strictly a difference of medians",
        "association only — not a causal effect",
    )
    return TestResult(
        test="Mann-Whitney U",
        alternative="two-sided",
        statistic=float(res.statistic),
        pvalue=float(res.pvalue),
        alpha=alpha,
        effect_size=r,
        effect_size_name="rank_biserial_r",
        sample_sizes=(nx, ny),
        assumptions=(
            "independent observations",
            "outcome at least ordinal",
            "shapes of the two distributions are similar if interpreting "
            "the result as a median difference",
        ),
        notes=notes,
    )


# ------------------------------------------------------------------- Chi-square

def chi_square_independence(table: pd.DataFrame | np.ndarray, alpha: float = 0.05) -> TestResult:
    """Chi-square test of independence with Cramér's V.

    `table` is a contingency table (rows x categories of one variable,
    columns = categories of the other). Cramér's V scales chi-square by
    sample size and table dimensions so the effect size is comparable
    across tables.
    """
    arr = np.asarray(table, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError("table must be 2-D with >= 2 rows and >= 2 columns")
    if np.any(arr < 0):
        raise ValueError("table counts must be non-negative")

    chi2, p, dof, expected = sps.chi2_contingency(arr)
    n = float(arr.sum())
    if n == 0:
        raise ValueError("table is empty")
    v = float(np.sqrt(chi2 / (n * (min(arr.shape) - 1))))

    low_cells = int((expected < 5).sum())
    notes = (
        "2x2 tables use Yates' continuity correction (scipy default) — "
        "slightly conservative; larger tables are uncorrected",
        f"dof = {dof}",
        f"cells with expected count < 5: {low_cells}/{expected.size} — if more "
        "than 20% of cells are below 5, consider collapsing sparse categories",
        "Cramér's V is the effect size: with large n a tiny V can still be "
        "significant — report both",
        "association only — no causal claim",
    )
    return TestResult(
        test="Chi-square test of independence",
        alternative="two-sided",
        statistic=float(chi2),
        pvalue=float(p),
        alpha=alpha,
        effect_size=v,
        effect_size_name="cramers_v",
        sample_sizes=(int(n),),
        assumptions=(
            "independent observations",
            "both variables categorical",
            "expected count >= 5 in at least 80% of cells",
        ),
        notes=notes,
    )


# ------------------------------------------------------ Kruskal-Wallis / ANOVA

def kruskal_wallis(*groups: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Kruskal-Wallis H test with epsilon-squared effect size.

    Non-parametric alternative to one_way_anova: tests whether at least
    one group distribution differs, without normality or homogeneity
    assumptions. epsilon-squared = H / (n - 1) is the standard
    rank-based variance-explained analogue.
    """
    cleaned = [clean_numeric(g, f"group_{i}") for i, g in enumerate(groups)]
    if len(cleaned) < 2:
        raise ValueError("kruskal_wallis needs >= 2 groups")
    if any(g.size < 1 for g in cleaned):
        raise ValueError("kruskal_wallis needs >= 1 observation per group")

    res = sps.kruskal(*cleaned)
    n = int(sum(g.size for g in cleaned))
    k = len(cleaned)
    epsilon = float(res.statistic / (n - 1)) if n > 1 else float("nan")

    notes = (
        f"k = {k} groups, n = {n}",
        "non-parametric: no normality/homogeneity assumptions; significant "
        "result says at least one group differs — follow up with pairwise "
        "mann_whitney_u + benjamini_hochberg",
        "association only — no causal claim",
    )
    return TestResult(
        test="Kruskal-Wallis H",
        alternative="two-sided",
        statistic=float(res.statistic),
        pvalue=float(res.pvalue),
        alpha=alpha,
        effect_size=epsilon,
        effect_size_name="epsilon_squared",
        sample_sizes=tuple(int(g.size) for g in cleaned),
        assumptions=(
            "independent observations",
            "outcome at least ordinal",
            "groups differ in at least one distribution (location/shape)",
        ),
        notes=notes,
    )


def one_way_anova(*groups: ArrayLike, alpha: float = 0.05) -> TestResult:
    """One-way ANOVA F test with eta-squared effect size.

    eta-squared = SS_between / SS_total (share of total variance
    explained by group membership). Requires normality within groups and
    homogeneity of variances — verify with normality_check and
    levene_test first; otherwise use kruskal_wallis.
    """
    cleaned = [clean_numeric(g, f"group_{i}") for i, g in enumerate(groups)]
    if len(cleaned) < 2:
        raise ValueError("one_way_anova needs >= 2 groups")

    res = sps.f_oneway(*cleaned)
    all_values = np.concatenate(cleaned)
    grand = float(all_values.mean())
    ss_between = float(sum(g.size * (float(g.mean()) - grand) ** 2 for g in cleaned))
    ss_total = float(((all_values - grand) ** 2).sum())
    eta = ss_between / ss_total if ss_total > 0 else float("nan")

    notes = (
        f"k = {len(cleaned)} groups, n = {int(all_values.size)}",
        "parametric: check normality_check + levene_test first; if either "
        "fails, use kruskal_wallis",
        "association only — no causal claim",
    )
    return TestResult(
        test="One-way ANOVA",
        alternative="two-sided",
        statistic=float(res.statistic),
        pvalue=float(res.pvalue),
        alpha=alpha,
        effect_size=eta,
        effect_size_name="eta_squared",
        sample_sizes=tuple(int(g.size) for g in cleaned),
        assumptions=(
            "independent observations",
            "approximately normal residuals within each group",
            "homogeneity of variances across groups (check levene_test)",
        ),
        notes=notes,
    )


# ------------------------------------------------------- assumption diagnostics

def levene_test(*groups: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Levene test of equal variances (Brown-Forsythe variant).

    center='median' makes it robust to non-normality. A significant
    result means variances differ — prefer welch_ttest / kruskal_wallis
    over their equal-variance counterparts.
    """
    cleaned = [clean_numeric(g, f"group_{i}") for i, g in enumerate(groups)]
    if len(cleaned) < 2:
        raise ValueError("levene_test needs >= 2 groups")
    res = sps.levene(*cleaned, center="median")

    notes = (
        "Brown-Forsythe (median-centred) Levene: robust to non-normality",
        "p < alpha -> variances differ -> use Welch/Kruskal-Wallis",
    )
    return TestResult(
        test="Levene test (Brown-Forsythe)",
        alternative="two-sided",
        statistic=float(res.statistic),
        pvalue=float(res.pvalue),
        alpha=alpha,
        effect_size=None,
        effect_size_name="none",
        sample_sizes=tuple(int(g.size) for g in cleaned),
        assumptions=(
            "independent observations",
            "continuous outcome",
        ),
        notes=notes,
    )


def normality_check(values: ArrayLike, alpha: float = 0.05) -> TestResult:
    """D'Agostino-Pearson K^2 normality test.

    Chosen over Shapiro-Wilk because Shapiro is capped at n = 5000.
    WARNING carried in notes: at warehouse-scale n (tens of thousands)
    any normality test rejects for negligible departures — judge
    practical importance with describe() skewness/kurtosis, and remember
    that t-tests/ANOVA need normality of the SAMPLING DISTRIBUTION of
    the mean (CLT), not of the raw data.
    """
    a = clean_numeric(values)
    if a.size < 20:
        raise ValueError("normality_check needs >= 20 observations (K^2 is undefined below 20)")
    res = sps.normaltest(a)

    notes = (
        "D'Agostino-Pearson K^2 tests H0: the sample comes from a normal "
        "distribution",
        "with large n this rejects even tiny departures — read skewness and "
        "excess kurtosis from describe() for practical importance",
        "downstream t-tests/ANOVA need normality of the mean's sampling "
        "distribution (CLT), not of the raw values",
    )
    return TestResult(
        test="D'Agostino-Pearson normality test",
        alternative="two-sided",
        statistic=float(res.statistic),
        pvalue=float(res.pvalue),
        alpha=alpha,
        effect_size=None,
        effect_size_name="none",
        sample_sizes=(int(a.size),),
        assumptions=(
            "independent observations",
            "n >= 20 for the K^2 approximation",
        ),
        notes=notes,
    )


# --------------------------------------------------------- multiple comparisons

def benjamini_hochberg(pvalues: ArrayLike, alpha: float = 0.05) -> np.ndarray:
    """FDR-adjusted p-values (Benjamini-Hochberg), aligned to the input.

    Use whenever many hypotheses are tested (e.g. late rate across 27
    states, or pairwise group comparisons): without correction, at
    alpha = 0.05 roughly 5% of truly-null tests are expected to be
    flagged by chance alone. BH controls the false discovery rate and is
    less conservative than Bonferroni, which is overly harsh at this
    sample size. Implemented by statsmodels (not hand-rolled).
    """
    p = np.asarray(pvalues, dtype=float)
    if p.size == 0:
        return p
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be finite and within [0, 1]")
    _, adjusted, _, _ = multipletests(p, alpha=alpha, method="fdr_bh")
    return adjusted
