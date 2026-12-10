"""Data validation tests against the real raw Olist dataset.

These encode OBSERVED facts from Task 0.3 verification (2026-12-10).
If the dataset is ever re-downloaded from Kaggle, these must still pass —
they validate dataset identity, not model results.
"""

from pathlib import Path

import pytest

from nexus.ingestion.dataset_check import run

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

EXPECTED_FILES = {
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
}

EXPECTED_ORDERS = 99_441
EXPECTED_CUSTOMERS = 99_441


@pytest.fixture(scope="module")
def reports():
    if not RAW_DIR.exists() or not list(RAW_DIR.glob("*.csv")):
        pytest.skip("raw dataset not present — download to data/raw/ first")
    return {r.name: r for r in run(RAW_DIR)}


def test_all_expected_files_present(reports) -> None:
    assert set(reports) == EXPECTED_FILES


def test_every_file_parses(reports) -> None:
    failures = {n: r.parse_error for n, r in reports.items() if r.parse_error}
    assert failures == {}


def test_orders_and_customers_row_counts_match(reports) -> None:
    # Observed: orders and customers are 1:1 at customer_id grain
    assert reports["olist_orders_dataset.csv"].rows == EXPECTED_ORDERS
    assert reports["olist_customers_dataset.csv"].rows == EXPECTED_CUSTOMERS


def test_key_columns_exist(reports) -> None:
    assert "order_id" in reports["olist_orders_dataset.csv"].columns
    assert "customer_unique_id" in reports["olist_customers_dataset.csv"].columns
    assert "product_id" in reports["olist_products_dataset.csv"].columns
    assert "seller_id" in reports["olist_sellers_dataset.csv"].columns


def test_geolocation_has_known_duplicates(reports) -> None:
    # Observed quality issue: 261,831 duplicate rows (documented, not fixed here)
    geo = reports["olist_geolocation_dataset.csv"]
    assert geo.duplicate_rows > 0
