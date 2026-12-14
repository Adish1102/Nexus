"""Correlation analysis with significance (Module C, Task 4.1).

Correlation is ASSOCIATION only. price <-> freight, for example, is
mediated by product weight/size — no result here supports a causal
claim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

VALID_METHODS = ("pearson", "spearman")


@dataclass(frozen=True)
class CorrelationResult:
    """One pairwise correlation with its significance and sample size."""

    x: str
    y: str
    method: str
    coefficient: float
    pvalue: float
    n: int

    @property
    def strength(self) -> str:
        """Cohen-inspired bands (|r|: .1 small, .3 medium, .5 large).

        A communication heuristic, not a law — always read it next to n:
        with n in the tens of thousands even |r| = 0.05 is significant.
        """
        r = abs(self.coefficient)
        if not np.isfinite(r):
            return "undefined"
        if r < 0.1:
            return "negligible"
        if r < 0.3:
            return "weak"
        if r < 0.5:
            return "moderate"
        return "strong"


def _pair(x: pd.Series, y: pd.Series, method: str, x_name: str, y_name: str) -> CorrelationResult:
    df = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"),
                       "y": pd.to_numeric(y, errors="coerce")}).dropna()
    n = len(df)
    if n < 3 or df["x"].nunique() < 2 or df["y"].nunique() < 2:
        # Too few rows, or a constant input — correlation is undefined.
        return CorrelationResult(x_name, y_name, method, float("nan"), float("nan"), n)
    if method == "pearson":
        res = sps.pearsonr(df["x"], df["y"])
    elif method == "spearman":
        res = sps.spearmanr(df["x"], df["y"])
    else:
        raise ValueError(f"unknown method {method!r}; expected one of {VALID_METHODS}")
    return CorrelationResult(
        x=x_name,
        y=y_name,
        method=method,
        coefficient=float(res.statistic),
        pvalue=float(res.pvalue),
        n=n,
    )


def pairwise_correlations(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    methods: tuple[str, ...] = VALID_METHODS,
) -> pd.DataFrame:
    """Long-format table of all unique column pairs x requested methods.

    Pairs are formed with pairwise-complete observations (each pair
    drops its own NaNs) — n therefore varies per row and must be read
    alongside the coefficient.
    """
    cols = columns or list(df.select_dtypes(include="number").columns)
    if len(cols) < 2:
        raise ValueError("need at least 2 numeric columns")
    rows: list[dict[str, object]] = []
    for i, x_name in enumerate(cols):
        for y_name in cols[i + 1 :]:
            for method in methods:
                r = _pair(df[x_name], df[y_name], method, x_name, y_name)
                rows.append(
                    {
                        "x": r.x,
                        "y": r.y,
                        "method": r.method,
                        "coefficient": r.coefficient,
                        "pvalue": r.pvalue,
                        "n": r.n,
                        "strength": r.strength,
                    }
                )
    return pd.DataFrame(rows)


def correlation_matrix(df: pd.DataFrame, columns: list[str] | None = None,
                       method: str = "pearson") -> pd.DataFrame:
    """Square coefficient matrix for the requested columns.

    NaN where the correlation is undefined (constant column, < 3 rows).
    """
    if method not in VALID_METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {VALID_METHODS}")
    cols = columns or list(df.select_dtypes(include="number").columns)
    out = pd.DataFrame(np.nan, index=cols, columns=cols, dtype=float)
    for i, x_name in enumerate(cols):
        out.loc[x_name, x_name] = 1.0
        for y_name in cols[i + 1 :]:
            r = _pair(df[x_name], df[y_name], method, x_name, y_name)
            out.loc[x_name, y_name] = r.coefficient
            out.loc[y_name, x_name] = r.coefficient
    return out.round(4)
