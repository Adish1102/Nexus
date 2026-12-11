"""Integration tests: SQL analytics queries against live PostgreSQL.

Executes every sql/analytics/*.sql through the SQL runner and asserts
facts observed in Phase 1 (data quality report / EDA) plus invariants
that must hold by construction (cohort month 0 = 100%, ROLLUP total
equals the sum of states, Pareto ends at 100%).

Skips when the database is unreachable. Loads data only if the
warehouse is empty so a standalone run still works; a full suite run
reuses the data loaded by test_etl_pipeline.
"""

import math

import pytest
from pandas import DataFrame
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.analytics.deploy_views import deploy_views, view_name
from nexus.analytics.sql_runner import ANALYTICS_DIR, run_all
from nexus.db.connection import get_engine
from nexus.ingestion.etl import run_pipeline

ANALYTICS_QUERIES = [
    "01_revenue_trends.sql",
    "02_customer_retention_cohorts.sql",
    "03_delivery_kpis_by_state.sql",
    "04_seller_scorecard.sql",
    "05_category_performance.sql",
    "06_monthly_csat.sql",
]


def _reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - skip on any connection failure
        return False


@pytest.fixture(scope="module")
def engine() -> Engine:
    eng = get_engine()
    if not _reachable(eng):
        pytest.skip("PostgreSQL not reachable")
    return eng


@pytest.fixture(scope="module")
def results(engine: Engine) -> dict[str, DataFrame]:
    with engine.connect() as conn:
        n_orders = conn.execute(text("SELECT count(*) FROM analytics.fact_orders")).scalar()
    if not n_orders:
        run_pipeline(engine)
    return run_all(engine)


# ---------------------------------------------------------------- 01 revenue


def test_all_queries_return_rows(results: dict[str, DataFrame]) -> None:
    assert sorted(results) == sorted(ANALYTICS_QUERIES)
    for name, df in results.items():
        assert len(df) > 0, f"{name} returned no rows"


def test_revenue_trend_is_contiguous_and_naive(results: dict) -> None:
    """28 months Sep-2016..Dec-2017 zero-filled, labels are plain dates.

    The ::date cast keeps month labels timezone-free even though the
    session timezone is Asia/Calcutta (PostgreSQL would otherwise
    return timestamptz labels shifted by 5h30).
    """
    df = results["01_revenue_trends.sql"]
    assert len(df) == 28
    months = list(df["month"])
    assert str(months[0]) == "2016-09-01"
    assert str(months[-1]) == "2018-12-01"
    assert all(getattr(m, "tzinfo", None) is None for m in months)
    ym = [m.year * 12 + m.month for m in months]
    assert all(b - a == 1 for a, b in zip(ym, ym[1:], strict=False))


def test_revenue_trend_2016_11_gap_and_peak(results: dict) -> None:
    df = results["01_revenue_trends.sql"].copy()
    df.index = df["month"].map(str)
    gap = df.loc["2016-11-01"]
    assert gap["n_orders"] == 0
    assert gap["revenue"] == 0.0
    assert gap["mom_growth_pct"] == -100.0

    peak = df.loc[df["revenue"].idxmax()]
    assert str(df["revenue"].idxmax()) == "2017-11-01"
    assert peak["revenue"] == pytest.approx(1_179_143.77, abs=0.01)
    assert peak["n_orders"] == 7_544


def test_revenue_trend_total_reconciles(results: dict) -> None:
    """Cumulative revenue must end at the observed grand total."""
    df = results["01_revenue_trends.sql"]
    assert df.iloc[-1]["cumulative_revenue"] == pytest.approx(15_843_553.24, abs=0.01)
    assert df["revenue"].sum() == pytest.approx(15_843_553.24, abs=0.01)
    assert math.isnan(df.iloc[0]["mom_growth_pct"])  # no prior month


# -------------------------------------------------------------- 02 cohorts


def test_cohort_month_zero_invariant(results: dict) -> None:
    """Every cohort's month-0 retention must be exactly 100%."""
    df = results["02_customer_retention_cohorts.sql"]
    month0 = df[df["months_since"] == 0]
    assert len(month0) == 25  # cohorts Sep-2016..Oct-2016 minus 2016-11
    assert (month0["retention_pct"] == 100).all()
    assert str(df["cohort_month"].min()) == "2016-09-01"
    assert str(df["cohort_month"].max()) == "2018-10-01"


def test_cohort_retention_decays(results: dict) -> None:
    """Repeat purchase rate is low: month-1 mean retention ~5%."""
    df = results["02_customer_retention_cohorts.sql"]
    m1 = df[df["months_since"] == 1]["retention_pct"].mean()
    assert m1 == pytest.approx(5.22, abs=0.05)


# ------------------------------------------------------------- 03 delivery


def test_delivery_kpi_national_total(results: dict) -> None:
    df = results["03_delivery_kpis_by_state.sql"]
    all_row = df[df["customer_state"] == "ALL"].iloc[0]
    assert all_row["delivered_orders"] == 96_476
    assert all_row["late_orders"] == 7_827
    assert all_row["late_pct"] == pytest.approx(8.11, abs=0.01)
    assert all_row["median_days"] == pytest.approx(10.22, abs=0.01)


def test_delivery_kpi_state_rollup_consistency(results: dict) -> None:
    """ROLLUP total must equal the sum over the 27 states."""
    df = results["03_delivery_kpis_by_state.sql"]
    states = df[df["customer_state"] != "ALL"]
    assert len(states) == 27
    assert states["delivered_orders"].sum() == 96_476
    assert states["late_orders"].sum() == 7_827
    # worst hotspot first (ORDER BY late_pct DESC): Alagoas
    assert states.iloc[0]["customer_state"] == "AL"
    assert states.iloc[0]["late_pct"] == pytest.approx(23.93, abs=0.01)


# --------------------------------------------------------------- 04 sellers


def test_seller_scorecard_coverage_and_total(results: dict) -> None:
    df = results["04_seller_scorecard.sql"]
    assert len(df) == 3_095  # every seller has >= 1 item
    assert df["revenue"].sum() == pytest.approx(15_843_553.24, abs=0.01)
    assert (df["revenue_rank"] == 1).sum() == 1
    top = df[df["revenue_rank"] == 1].iloc[0]
    assert top["revenue"] == df["revenue"].max()
    assert set(df["revenue_quintile"]) == {1, 2, 3, 4, 5}
    # 5 sellers have no scored order -> LEFT JOIN keeps them with NULL
    assert df["avg_review_score"].isna().sum() == 5


# ------------------------------------------------------------- 05 categories


def test_category_pareto(results: dict) -> None:
    df = results["05_category_performance.sql"]
    assert len(df) == 73  # 71 mapped + other_unmapped + unknown
    assert df.iloc[0]["category"] == "health_beauty"
    assert df.iloc[0]["revenue"] == pytest.approx(1_441_248.07, abs=0.01)
    assert df.iloc[0]["revenue_rank"] == 1
    assert df.iloc[-1]["cumulative_pct"] == pytest.approx(100.0, abs=0.01)
    assert df["pct_of_total"].sum() == pytest.approx(100.0, abs=0.05)
    assert df["category"].isna().sum() == 0  # NULLs never dropped


# ------------------------------------------------------------------ 06 csat


def test_monthly_csat(results: dict) -> None:
    df = results["06_monthly_csat.sql"]
    assert len(df) == 25  # no scored orders in 2016-11
    assert df["avg_score"].between(1.0, 5.0).all()
    assert df["detractor_pct"].between(0, 100).all()
    first = df[(df["year"] == 2016) & (df["month"] == 9)].iloc[0]
    assert first["n_scored_orders"] == 4
    assert first["avg_score"] == pytest.approx(1.0, abs=0.001)
    nov2016 = df[(df["year"] == 2016) & (df["month"] == 11)]
    assert nov2016.empty


# --------------------------------------------------------- reporting views


@pytest.fixture(scope="module")
def view_counts(engine: Engine) -> dict[str, int]:
    return deploy_views(engine)


def test_reporting_views_match_query_files(
    results: dict[str, DataFrame], view_counts: dict[str, int]
) -> None:
    """reporting.v_* views must return exactly what the .sql files return.

    Guarantees the Power BI semantic layer cannot drift from the
    documented Task 3.1 queries.
    """
    files = sorted(ANALYTICS_DIR.glob("*.sql"))
    assert len(view_counts) == len(files) == 6
    for f in files:
        assert view_counts[view_name(f)] == len(results[f.name])
