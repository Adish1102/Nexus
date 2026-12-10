"""Data validation: key/grain facts observed in Phase 1 Task 1.1.

Proves the data-dictionary claims against the real raw dataset.
Skips when raw data is absent (CI on fresh clone).
"""

from pathlib import Path

import pytest

from nexus.ingestion.profile_dataset import profile_all

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


@pytest.fixture(scope="module")
def profiles():
    if not list(RAW_DIR.glob("*.csv")):
        pytest.skip("raw dataset not present — download to data/raw/ first")
    return {p.table: p for p in profile_all(RAW_DIR)}


def test_orders_pk_is_unique(profiles) -> None:
    pk = profiles["olist_orders_dataset.csv"].pk
    assert pk.is_unique and pk.n_rows == 99_441


def test_customer_id_unique_but_unique_id_is_not(profiles) -> None:
    # THE critical distinction: customer_id is per-order; unique_id is the person
    p = profiles["olist_customers_dataset.csv"]
    assert p.pk.is_unique and p.pk.n_rows == 99_441
    alt = p.alt_keys[0]
    assert alt.is_unique is False
    assert alt.n_distinct == 96_096


def test_orders_to_customers_fk_has_no_orphans(profiles) -> None:
    fk = profiles["olist_orders_dataset.csv"].fks[0]
    assert fk.n_orphans == 0


def test_order_items_composite_pk_unique(profiles) -> None:
    pk = profiles["olist_order_items_dataset.csv"].pk
    assert pk.columns == ["order_id", "order_item_id"]
    assert pk.is_unique and pk.n_rows == 112_650


def test_all_item_fks_clean(profiles) -> None:
    for fk in profiles["olist_order_items_dataset.csv"].fks:
        assert fk.n_orphans == 0, f"{fk.column} has orphans"


def test_reviews_pk_not_unique_observed(profiles) -> None:
    # Documented data-quality issue: review_id repeats
    p = profiles["olist_order_reviews_dataset.csv"]
    assert p.pk.is_unique is False
    assert p.pk.n_distinct == 98_410


def test_geolocation_has_no_usable_unique_key(profiles) -> None:
    p = profiles["olist_geolocation_dataset.csv"]
    assert p.pk.is_unique is False  # even zip+lat+lng repeats
    assert p.alt_keys[0].n_distinct == 19_015  # ZIP count
