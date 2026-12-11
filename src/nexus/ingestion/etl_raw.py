"""Load raw CSVs into the raw schema (immutable typed landing zone).

Uses psycopg3 COPY for bulk speed (geolocation = 1M rows).
Every load is asserted against Phase 1 observed row counts.
"""

from __future__ import annotations

import logging
from io import StringIO
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, text

logger = logging.getLogger("nexus.etl.raw")

RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"

CSV_TO_TABLE: dict[str, str] = {
    "olist_customers_dataset.csv": "olist_customers",
    "olist_orders_dataset.csv": "olist_orders",
    "olist_order_items_dataset.csv": "olist_order_items",
    "olist_order_payments_dataset.csv": "olist_order_payments",
    "olist_order_reviews_dataset.csv": "olist_order_reviews",
    "olist_products_dataset.csv": "olist_products",
    "olist_sellers_dataset.csv": "olist_sellers",
    "olist_geolocation_dataset.csv": "olist_geolocation",
    "product_category_name_translation.csv": "product_category_name_translation",
}

# Observed 2026-12-10 (docs/data_dictionary.md) — identity checks, not guesses
EXPECTED_RAW_ROWS: dict[str, int] = {
    "olist_customers_dataset.csv": 99_441,
    "olist_orders_dataset.csv": 99_441,
    "olist_order_items_dataset.csv": 112_650,
    "olist_order_payments_dataset.csv": 103_886,
    "olist_order_reviews_dataset.csv": 99_224,
    "olist_products_dataset.csv": 32_951,
    "olist_sellers_dataset.csv": 3_095,
    "olist_geolocation_dataset.csv": 1_000_163,
    "product_category_name_translation.csv": 71,
}


def normalize_for_copy(df: pd.DataFrame) -> pd.DataFrame:
    """Cast float columns that hold only whole numbers to nullable Int64.

    pandas promotes integer columns with missing values to float64, which
    serializes as '40.0' — invalid for PostgreSQL integer columns in COPY.
    Integer-formatted text is valid for both integer and numeric targets.
    """
    for col in df.columns:
        s = df[col]
        if s.dtype.kind != "f":
            continue
        non_null = s.dropna()
        if len(non_null) == 0:
            continue
        if bool((non_null % 1 == 0).all()) and float(non_null.abs().max()) < 2**62:
            df[col] = s.astype("Int64")
    return df


def copy_frame(engine: Engine, df: pd.DataFrame, schema: str, table: str) -> None:
    """Bulk-load a DataFrame via PostgreSQL COPY (CSV format)."""
    df = normalize_for_copy(df)
    cols = ", ".join(f'"{c}"' for c in df.columns)
    buf = StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="")
    payload = buf.getvalue().encode("utf-8")
    with engine.raw_connection() as conn:
        with conn.cursor() as cur:
            copy_sql = f"COPY {schema}.{table} ({cols}) FROM STDIN WITH (FORMAT csv)"
            with cur.copy(copy_sql) as copy:
                copy.write(payload)
        conn.commit()


def load_raw(engine: Engine, raw_dir: Path = RAW_DIR) -> dict[str, int]:
    """Truncate raw, COPY every CSV, assert observed row counts."""
    tables = ", ".join(f"raw.{t}" for t in CSV_TO_TABLE.values())
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {tables}"))

    counts: dict[str, int] = {}
    for csv_name, table in CSV_TO_TABLE.items():
        path = raw_dir / csv_name
        if not path.exists():
            raise FileNotFoundError(f"Missing raw CSV: {path}")
        df = pd.read_csv(path)
        copy_frame(engine, df, "raw", table)
        with engine.connect() as conn:
            n = int(conn.execute(text(f"SELECT count(*) FROM raw.{table}")).scalar())
        expected = EXPECTED_RAW_ROWS[csv_name]
        if n != expected:
            raise RuntimeError(f"raw.{table}: loaded {n:,} rows, expected {expected:,}")
        counts[table] = n
        logger.info("raw.%s: %s rows (expected %s) OK", table, f"{n:,}", f"{expected:,}")
    return counts
