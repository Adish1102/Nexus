"""Unit tests for nexus.stats.hypothesis (no database required).

Directions asserted here are mathematically guaranteed by construction
(identical groups -> no difference; perfectly separated groups -> maximum
effect), so no test depends on an unknown empirical outcome.
"""

from dataclasses import replace

import numpy as np
import pytest

from nexus.stats.hypothesis import (
    TestResult,
    benjamini_hochberg,
    chi_square_independence,
    kruskal_wallis,
    levene_test,
    mann_whitney_u,
    normality_check,
    one_way_anova,
    welch_ttest,
)

# ------------------------------------------------------------------ Welch


def test_welch_identical_groups_finds_no_difference() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(50, 10, 500)
    res = welch_ttest(a, a.copy())
    assert res.pvalue == pytest.approx(1.0)
    assert res.effect_size == pytest.approx(0.0)
    assert not res.significant
    assert res.verdict == "fail to reject H0"
    assert res.sample_sizes == (500, 500)


def test_welch_detects_known_shift_with_effect_size() -> None:
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, 1_000)
    b = a + 0.5  # exact shift, identical spread
    res = welch_ttest(a, b)
    assert res.significant
    assert res.pvalue < 1e-10
    # d = (mean_a - mean_b) / pooled_sd ~ -0.5 / 1
    assert res.effect_size == pytest.approx(-0.5, abs=0.06)
    assert res.effect_size_name == "cohen_d"
    assert any("ASSOCIATION" in n for n in res.notes)


def test_welch_carries_assumptions_and_summary() -> None:
    res = welch_ttest([1, 2, 3, 4], [2, 3, 4, 5])
    assert len(res.assumptions) >= 3
    assert any("unequal variances" in a for a in res.assumptions)
    text = res.summary()
    assert "Welch" in text
    assert "Assumptions:" in text
    assert "cohen_d" in text


def test_welch_rejects_tiny_group() -> None:
    with pytest.raises(ValueError):
        welch_ttest([1.0], [1.0, 2.0])


def test_summary_reports_pvalue_underflow_as_not_zero() -> None:
    """p == 0.0 is float underflow — summary must say '< 1e-300', not '0'.

    Constructed directly instead of relying on scipy producing an
    underflow: the formatting branch is what we are testing.
    """
    res = TestResult(
        test="demo test",
        alternative="two-sided",
        statistic=-100.0,
        pvalue=0.0,
        alpha=0.05,
        effect_size=0.5,
        effect_size_name="cohen_d",
        sample_sizes=(10, 10),
        assumptions=("demo assumption",),
    )
    assert res.significant
    summary = res.summary()
    assert "p < 1e-300 (underflow)" in summary
    assert "p = 0 " not in summary  # never a bare zero p-value
    # non-zero p-values keep ordinary formatting
    ordinary = replace(res, pvalue=0.0314)
    assert "p = 0.0314" in ordinary.summary()


# ----------------------------------------------------------- Mann-Whitney


def test_mann_whitney_perfect_separation() -> None:
    """Every x exceeds every y -> U = n1*n2 -> rank-biserial r = +1."""
    res = mann_whitney_u(list(range(21, 41)), list(range(1, 21)))
    assert res.effect_size == pytest.approx(1.0)
    assert res.significant
    assert res.sample_sizes == (20, 20)


def test_mann_whitney_identical_groups_no_tendency() -> None:
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 300)
    res = mann_whitney_u(a, a.copy())
    assert abs(res.effect_size) < 1e-9
    assert not res.significant


# -------------------------------------------------------------- Chi-square


def test_chi_square_independence_null_table() -> None:
    """Perfectly balanced table -> chi2 = 0, V = 0, p = 1."""
    res = chi_square_independence([[50, 50], [50, 50]])
    assert res.statistic == pytest.approx(0.0)
    assert res.pvalue == pytest.approx(1.0)
    assert res.effect_size == pytest.approx(0.0)
    assert not res.significant


def test_chi_square_strong_association_effect_size() -> None:
    """Hand-computed with Yates' correction (scipy default for 2x2):
    chi2 = 200 * (8000 - 100)^2 / 10^8 = 124.82, n = 200
    -> V = sqrt(124.82 / 200) = 0.79 exactly.
    """
    res = chi_square_independence([[90, 10], [10, 90]])
    assert res.statistic == pytest.approx(124.82, abs=1e-6)
    assert res.effect_size == pytest.approx(0.79, abs=1e-6)
    assert any("Yates" in n for n in res.notes)  # correction is documented
    assert res.pvalue < 1e-25
    assert res.significant
    assert any("dof = 1" in n for n in res.notes)


def test_chi_square_rejects_malformed_table() -> None:
    with pytest.raises(ValueError):
        chi_square_independence([1, 2, 3])  # 1-D
    with pytest.raises(ValueError):
        chi_square_independence([[5, -1], [3, 4]])  # negative count
    with pytest.raises(ValueError):
        chi_square_independence([[1, 2]])  # single row


# ------------------------------------------------------ Kruskal-Wallis / ANOVA


def test_kruskal_wallis_detects_shifted_groups() -> None:
    rng = np.random.default_rng(4)
    groups = [rng.normal(mu, 1, 200) for mu in (0.0, 1.0, 2.0)]
    res = kruskal_wallis(*groups)
    assert res.significant
    assert res.pvalue < 1e-10
    assert 0 < res.effect_size <= 1  # epsilon^2 = H/(n-1), H <= n-1
    assert res.sample_sizes == (200, 200, 200)


def test_anova_effect_size_matches_variance_explained() -> None:
    """Three groups at 0/1/2 with sd 1: eta^2 ~ 0.4 by construction."""
    rng = np.random.default_rng(5)
    groups = [rng.normal(mu, 1, 500) for mu in (0.0, 1.0, 2.0)]
    res = one_way_anova(*groups)
    assert res.significant
    assert res.effect_size_name == "eta_squared"
    assert 0.3 < res.effect_size < 0.5
    assert any("kruskal_wallis" in n for n in res.notes)  # fallback advice


def test_group_tests_reject_bad_group_count() -> None:
    with pytest.raises(ValueError):
        kruskal_wallis([1.0, 2.0])
    with pytest.raises(ValueError):
        one_way_anova([1.0, 2.0])


# --------------------------------------------------- assumption diagnostics


def test_levene_flags_unequal_variances() -> None:
    rng = np.random.default_rng(6)
    equal_a, equal_b = rng.normal(0, 1, 500), rng.normal(0, 1, 500)
    unequal_b = rng.normal(0, 5, 500)
    same = levene_test(equal_a, equal_b)
    assert 0.0 <= same.pvalue <= 1.0  # structure only: false-positive rate is 5%
    assert any("Welch" in n for n in same.notes)
    diff = levene_test(equal_a, unequal_b)
    assert diff.significant
    assert diff.pvalue < 1e-10


def test_normality_check_rejects_skewed_sample() -> None:
    rng = np.random.default_rng(7)
    res = normality_check(rng.lognormal(0, 1, 5_000))
    assert res.significant
    assert res.pvalue < 1e-10
    assert any("CLT" in n for n in res.notes)  # power caveat is mandatory


def test_normality_check_structure_on_normal_sample() -> None:
    rng = np.random.default_rng(8)
    res = normality_check(rng.normal(0, 1, 1_000))
    assert 0.0 <= res.pvalue <= 1.0
    assert res.sample_sizes == (1_000,)
    assert "D'Agostino" in res.test


def test_normality_check_needs_20_rows() -> None:
    with pytest.raises(ValueError):
        normality_check(list(range(19)))


# ----------------------------------------------------- multiple comparisons


def test_bh_adjusted_pvalues_are_monotone_and_bounded() -> None:
    raw = np.array([0.001, 0.01, 0.04, 0.5])
    adj = benjamini_hochberg(raw)
    assert adj.shape == raw.shape
    assert np.all(adj >= raw)  # adjustment can only increase
    assert np.all(adj <= 1.0)
    # order preserved: smaller raw p -> smaller adjusted p
    assert np.all(np.diff(adj) >= 0)


def test_bh_keeps_strong_signals_significant() -> None:
    adj = benjamini_hochberg([1e-8, 1e-7])
    assert np.all(adj < 0.05)


def test_bh_rejects_invalid_pvalues_and_handles_empty() -> None:
    with pytest.raises(ValueError):
        benjamini_hochberg([0.01, 1.5])
    with pytest.raises(ValueError):
        benjamini_hochberg([0.01, np.nan])
    assert benjamini_hochberg([]).size == 0


# ------------------------------------------------------------------ result


def test_testresult_is_immutable_value_object() -> None:
    res = welch_ttest([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    assert isinstance(res, TestResult)
    with pytest.raises(AttributeError):
        res.pvalue = 0.99  # frozen dataclass
