"""Unit tests for nexus.stats.correlation (no database required)."""

import numpy as np
import pandas as pd
import pytest

from nexus.stats.correlation import (
    CorrelationResult,
    correlation_matrix,
    pairwise_correlations,
)


def test_perfect_linear_correlation() -> None:
    df = pd.DataFrame({"a": range(1, 101), "b": [2 * x for x in range(1, 101)]})
    out = pairwise_correlations(df, columns=["a", "b"], methods=("pearson",))
    assert len(out) == 1
    row = out.iloc[0]
    assert row["coefficient"] == pytest.approx(1.0)
    assert row["pvalue"] < 1e-10
    assert row["n"] == 100
    assert row["strength"] == "strong"


def test_spearman_catches_monotone_nonlinear_relation() -> None:
    """y = x^3 is monotone: Spearman = 1, Pearson strictly lower."""
    x = np.arange(1, 21, dtype=float)
    df = pd.DataFrame({"x": x, "y": x**3})
    out = pairwise_correlations(df, columns=["x", "y"], methods=("pearson", "spearman"))
    by_method = dict(zip(out["method"], out["coefficient"], strict=True))
    assert by_method["spearman"] == pytest.approx(1.0)
    assert by_method["pearson"] < by_method["spearman"]


def test_pairwise_drops_missing_per_pair_and_reports_n() -> None:
    df = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, np.nan], "b": [2.0, 4.0, 6.0, 8.0]}
    )
    out = pairwise_correlations(df, columns=["a", "b"], methods=("pearson",))
    assert out.iloc[0]["n"] == 3  # pairwise-complete, not listwise


def test_constant_column_is_undefined_not_an_error() -> None:
    df = pd.DataFrame({"a": [1.0] * 10, "b": range(10)})
    out = pairwise_correlations(df, columns=["a", "b"], methods=("pearson",))
    assert np.isnan(out.iloc[0]["coefficient"])
    assert out.iloc[0]["strength"] == "undefined"


def test_correlation_matrix_is_symmetric_with_unit_diagonal() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("xyz"))
    m = correlation_matrix(df, columns=list("xyz"), method="spearman")
    assert m.shape == (3, 3)
    assert np.allclose(np.diag(m), 1.0)
    assert np.allclose(m.to_numpy(), m.to_numpy().T)


def test_unknown_method_raises() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 3.0, 4.0]})
    with pytest.raises(ValueError):
        pairwise_correlations(df, methods=("kendall",))
    with pytest.raises(ValueError):
        correlation_matrix(df, columns=["a", "b"], method="kendall")


def test_needs_two_columns() -> None:
    with pytest.raises(ValueError):
        pairwise_correlations(pd.DataFrame({"a": [1, 2, 3]}))


def test_strength_bands() -> None:
    def band(r: float) -> str:
        return CorrelationResult("x", "y", "pearson", r, 0.0, 100).strength

    assert band(0.05) == "negligible"
    assert band(-0.2) == "weak"  # bands use |r|
    assert band(0.4) == "moderate"
    assert band(0.8) == "strong"
    assert band(float("nan")) == "undefined"
