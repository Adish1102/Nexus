"""NEXUS statistics module (Module C — Phase 4, Task 4.1).

Statistical foundation for the ML phases: descriptive statistics,
confidence intervals, correlation with significance, hypothesis tests
with effect sizes and explicit assumptions.

Interpretation contract for every function here:
- results are ASSOCIATIONS unless a design supports causation;
- p-values are never reported without an effect size;
- missing values are dropped and counted, never imputed.
"""

from nexus.stats.correlation import (
    VALID_METHODS,
    CorrelationResult,
    correlation_matrix,
    pairwise_correlations,
)
from nexus.stats.descriptive import (
    ArrayLike,
    DescriptiveSummary,
    EmptySampleError,
    clean_numeric,
    describe,
    iqr_outlier_mask,
    modified_z_scores,
)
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
from nexus.stats.intervals import (
    ConfidenceInterval,
    bootstrap_ci,
    mean_ci,
    mean_difference_ci,
    proportion_ci,
)

__all__ = [
    "VALID_METHODS",
    "ArrayLike",
    "ConfidenceInterval",
    "CorrelationResult",
    "DescriptiveSummary",
    "EmptySampleError",
    "TestResult",
    "benjamini_hochberg",
    "bootstrap_ci",
    "chi_square_independence",
    "clean_numeric",
    "correlation_matrix",
    "describe",
    "iqr_outlier_mask",
    "kruskal_wallis",
    "levene_test",
    "mann_whitney_u",
    "mean_ci",
    "mean_difference_ci",
    "modified_z_scores",
    "normality_check",
    "one_way_anova",
    "pairwise_correlations",
    "proportion_ci",
    "welch_ttest",
]
