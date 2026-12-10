"""Empirical key and relationship profiling for raw Olist tables.

Answers three questions per table, with observed numbers only:
  1. Is the candidate primary key unique? (grain evidence)
  2. Which columns are foreign keys, and how many orphans do they have?
  3. What is the row-level grain?

Run: uv run python -m nexus.ingestion.profile_dataset
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"

# Candidate keys and relationships — HYPOTHESES to be proven by the profiler.
TABLE_SPECS: dict[str, dict] = {
    "olist_customers_dataset.csv": {
        "pk": ["customer_id"],
        "alt_keys": [["customer_unique_id"]],
        "fk": {},
    },
    "olist_orders_dataset.csv": {
        "pk": ["order_id"],
        "alt_keys": [],
        "fk": {"customer_id": ("olist_customers_dataset.csv", "customer_id")},
    },
    "olist_order_items_dataset.csv": {
        "pk": ["order_id", "order_item_id"],
        "alt_keys": [],
        "fk": {
            "order_id": ("olist_orders_dataset.csv", "order_id"),
            "product_id": ("olist_products_dataset.csv", "product_id"),
            "seller_id": ("olist_sellers_dataset.csv", "seller_id"),
        },
    },
    "olist_order_payments_dataset.csv": {
        "pk": ["order_id", "payment_sequential"],
        "alt_keys": [],
        "fk": {"order_id": ("olist_orders_dataset.csv", "order_id")},
    },
    "olist_order_reviews_dataset.csv": {
        "pk": ["review_id"],
        "alt_keys": [["order_id"]],
        "fk": {"order_id": ("olist_orders_dataset.csv", "order_id")},
    },
    "olist_products_dataset.csv": {
        "pk": ["product_id"],
        "alt_keys": [],
        "fk": {},
    },
    "olist_sellers_dataset.csv": {
        "pk": ["seller_id"],
        "alt_keys": [],
        "fk": {},
    },
    "olist_geolocation_dataset.csv": {
        "pk": ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"],
        "alt_keys": [["geolocation_zip_code_prefix"]],
        "fk": {},
    },
    "product_category_name_translation.csv": {
        "pk": ["product_category_name"],
        "alt_keys": [],
        "fk": {},
    },
}


@dataclass
class KeyCheck:
    """Result of a uniqueness check on one candidate key."""

    columns: list[str]
    n_rows: int
    n_distinct: int
    is_unique: bool
    n_null_rows: int = 0


@dataclass
class FkCheck:
    """Result of a referential integrity check on one foreign key."""

    column: str
    parent_table: str
    parent_column: str
    n_child_values: int
    n_orphans: int
    orphan_pct: float


@dataclass
class TableProfile:
    """Full empirical profile for one table."""

    table: str
    n_rows: int
    pk: KeyCheck
    alt_keys: list[KeyCheck] = field(default_factory=list)
    fks: list[FkCheck] = field(default_factory=list)


def check_unique(df: pd.DataFrame, columns: list[str]) -> KeyCheck:
    """Test whether columns form a unique, non-null key."""
    if isinstance(columns, str):  # defensive: normalize accidental scalar
        columns = [columns]
    subset = df[columns]
    n_rows = len(subset)
    n_null_rows = int(subset.isna().any(axis=1).sum())
    n_distinct = int(subset.dropna().drop_duplicates().shape[0])
    return KeyCheck(
        columns=columns,
        n_rows=n_rows,
        n_distinct=n_distinct,
        is_unique=(n_distinct == n_rows - n_null_rows) and n_null_rows == 0,
        n_null_rows=n_null_rows,
    )


def check_fk(
    child: pd.DataFrame,
    child_col: str,
    parent: pd.DataFrame,
    parent_col: str,
    parent_table: str,
) -> FkCheck:
    """Count child values missing from the parent key (orphans)."""
    child_vals = child[child_col].dropna().unique()
    parent_vals = set(parent[parent_col].dropna().unique())
    orphans = [v for v in child_vals if v not in parent_vals]
    n = len(child_vals)
    return FkCheck(
        column=child_col,
        parent_table=parent_table,
        parent_column=parent_col,
        n_child_values=int(n),
        n_orphans=len(orphans),
        orphan_pct=round(100 * len(orphans) / n, 4) if n else 0.0,
    )


def profile_all(raw_dir: Path = RAW_DIR) -> list[TableProfile]:
    """Load every specified CSV and run all key/FK checks."""
    frames: dict[str, pd.DataFrame] = {}
    for name in TABLE_SPECS:
        path = raw_dir / name
        if not path.exists():
            raise FileNotFoundError(path)
        frames[name] = pd.read_csv(path)

    profiles: list[TableProfile] = []
    for name, spec in TABLE_SPECS.items():
        df = frames[name]
        pk = check_unique(df, spec["pk"])
        alts = [check_unique(df, cols) for cols in spec["alt_keys"]]
        fks = [
            check_fk(df, col, frames[parent], parent_col, parent)
            for col, (parent, parent_col) in spec["fk"].items()
        ]
        profiles.append(
            TableProfile(table=name, n_rows=len(df), pk=pk, alt_keys=alts, fks=fks)
        )
    return profiles


def render_report(profiles: list[TableProfile]) -> str:
    """Format profiles as a plain-text report."""
    lines: list[str] = []
    for p in profiles:
        status = "UNIQUE" if p.pk.is_unique else "NOT UNIQUE"
        lines.append(f"## {p.table}  (rows={p.n_rows})")
        lines.append(
            f"  PK {p.pk.columns}: {status}"
            f"  distinct={p.pk.n_distinct} null_rows={p.pk.n_null_rows}"
        )
        for a in p.alt_keys:
            a_status = "UNIQUE" if a.is_unique else "NOT UNIQUE"
            lines.append(
                f"  ALT {a.columns}: {a_status}"
                f"  distinct={a.n_distinct} null_rows={a.n_null_rows}"
            )
        for fk in p.fks:
            lines.append(
                f"  FK {fk.column} -> {fk.parent_table}.{fk.parent_column}: "
                f"orphans={fk.n_orphans} ({fk.orphan_pct}%)"
                f" of {fk.n_child_values} distinct values"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    profiles = profile_all()
    print(f"Raw directory: {RAW_DIR}\n")
    print(render_report(profiles))
    return 0


if __name__ == "__main__":
    sys.exit(main())
