"""Integration tests: statistical report against the live warehouse.

Asserts OBSERVED Phase 1-3 facts (99,441 orders, 96,476 delivered,
7,827 late, median 10.22 days, 27 states, revenue 15,843,553.24) and
that the generated document honours the interpretation contract.
Skips when PostgreSQL is unreachable.
"""

import re

import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.db.connection import get_engine
from nexus.ingestion.etl import run_pipeline
from nexus.stats.report import analyse, load_frames, render_markdown, run_report

ORDERS_N = 99_441
DELIVERED_N = 96_476
LATE_N = 7_827
MEDIAN_DAYS = 10.22
N_STATES = 27
TOTAL_REVENUE = 15_843_553.24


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
def frames(engine: Engine) -> dict[str, pd.DataFrame]:
    with engine.connect() as conn:
        n_orders = conn.execute(text("SELECT count(*) FROM analytics.fact_orders")).scalar()
    if not n_orders:
        run_pipeline(engine)
    return load_frames(engine)


@pytest.fixture(scope="module")
def findings(frames: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    return analyse(frames)


def test_frames_have_expected_grains(frames: dict[str, pd.DataFrame]) -> None:
    assert len(frames["orders"]) == ORDERS_N  # one row per order
    assert list(frames["items"].columns) == ["price", "freight_value"]
    assert len(frames["items"]) == 112_650  # one row per order line


def test_q1_scored_order_counts_consistent_with_sql(
    engine: Engine, findings: list[dict[str, object]]
) -> None:
    with engine.connect() as conn:
        expected = conn.execute(
            text(
                "SELECT count(*) FROM analytics.fact_orders "
                "WHERE review_score IS NOT NULL AND late_flag IS NOT NULL"
            )
        ).scalar()
    numbers = dict(findings[0]["numbers"])
    n_late = int(numbers["late orders with a score"].replace(",", ""))
    n_ontime = int(numbers["on-time orders with a score"].replace(",", ""))
    assert n_late + n_ontime == expected


def test_q2_twenty_seven_states_and_national_rate(
    findings: list[dict[str, object]]
) -> None:
    numbers = dict(findings[1]["numbers"])
    assert numbers["states analysed"] == str(N_STATES)
    assert numbers["national late rate, 95% Wilson CI"].startswith("0.0811")


def test_q3_price_freight_positive_association(findings: list[dict[str, object]]) -> None:
    numbers = dict(findings[2]["numbers"])
    assert numbers["pairs (complete observations)"] == "112,650"
    pearson = float(numbers["Pearson r"].split()[0])
    spearman = float(numbers["Spearman rho"].split()[0])
    assert 0 < pearson < 1  # positive but not perfect (observed)
    assert 0 < spearman <= 1


def test_q4_revenue_total_reconciles(findings: list[dict[str, object]]) -> None:
    numbers = dict(findings[3]["numbers"])
    assert numbers["total revenue"] == f"{TOTAL_REVENUE:,.2f} BRL"
    assert numbers["orders"] == f"{ORDERS_N:,}"


def test_q5_person_level_split_covers_all_orders(findings: list[dict[str, object]]) -> None:
    numbers = dict(findings[4]["numbers"])
    repeat = int(numbers["orders from repeat persons"].replace(",", ""))
    one_time = int(numbers["orders from one-time persons"].replace(",", ""))
    assert repeat + one_time == ORDERS_N
    assert repeat > 0  # dataset contains repeat buyers (observed in EDA)


def test_q6_delivery_anchors(findings: list[dict[str, object]]) -> None:
    numbers = dict(findings[5]["numbers"])
    assert numbers["delivered orders"] == f"{DELIVERED_N:,}"
    assert numbers["median"].startswith(f"{MEDIAN_DAYS:.2f}")


def test_rendered_report_honours_contract(findings: list[dict[str, object]]) -> None:
    md = render_markdown(findings)
    assert re.search(r"\bnan\b", md) is None  # never a literal nan
    assert "2016-09 to 2018-10" in md  # data period stated
    assert md.count("## Q") == 6
    assert md.count("**Limitations:**") == 6


def test_run_report_writes_file(tmp_path, engine: Engine) -> None:
    out = run_report(engine, out_path=tmp_path / "report.md")
    content = out.read_text(encoding="utf-8")
    assert out.stat().st_size > 3_000
    assert content.startswith("# NEXUS — Statistical Analysis Report")
