"""Deep data-quality profiling for raw Olist tables.

Measures the STRUCTURE of quality problems:
  - missingness grouped by order_status (structural vs unexplained)
  - product category coverage against the translation table
  - date-logic invariant violations
  - items vs payments money reconciliation
  - IQR outlier prevalence for key numeric columns

Run: uv run python -m nexus.ingestion.quality_profile
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"

DATE_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


@dataclass(frozen=True)
class MissingByStatus:
    """Missing count for one timestamp column, grouped by order_status."""

    column: str
    by_status: dict[str, int]  # status -> missing count
    total_missing: int


@dataclass(frozen=True)
class CategoryCoverage:
    """How well product categories map to the translation table."""

    n_products: int
    n_null_category: int
    n_distinct_category: int
    n_matched: int  # products whose category exists in translation
    unmatched_categories: list[str]


@dataclass(frozen=True)
class DateViolations:
    """Counts of orders violating chronological invariants."""

    n_delivered: int
    delivered_before_purchase: int
    delivered_before_approved: int
    approved_before_purchase: int
    carrier_before_approved: int
    delivered_after_estimated: int  # late delivery (business fact, not error)


@dataclass(frozen=True)
class MoneyReconciliation:
    """Per-order difference between item sums and payment sums."""

    n_orders_compared: int
    n_exact_match: int
    n_within_1_brl: int
    mean_abs_diff: float
    max_abs_diff: float


@dataclass(frozen=True)
class OutlierScan:
    """IQR-based outlier counts for one numeric column."""

    column: str
    n: int
    n_missing: int
    n_outliers: int
    outlier_pct: float
    p50: float
    p99: float
    max_value: float


def missing_by_status(orders: pd.DataFrame) -> list[MissingByStatus]:
    """Group missing timestamps by order_status."""
    results: list[MissingByStatus] = []
    for col in DATE_COLS:
        missing = orders[col].isna()
        by_status = (
            orders.loc[missing, "order_status"].value_counts().sort_index().to_dict()
        )
        results.append(
            MissingByStatus(
                column=col,
                by_status={str(k): int(v) for k, v in by_status.items()},
                total_missing=int(missing.sum()),
            )
        )
    return results


def category_coverage(
    products: pd.DataFrame, translation: pd.DataFrame
) -> CategoryCoverage:
    """Check product categories against the translation table."""
    known = set(translation["product_category_name"].dropna())
    cats = products["product_category_name"]
    non_null = cats.dropna()
    matched_mask = non_null.isin(known)
    unmatched = sorted(non_null[~matched_mask].unique().tolist())
    return CategoryCoverage(
        n_products=len(products),
        n_null_category=int(cats.isna().sum()),
        n_distinct_category=int(non_null.nunique()),
        n_matched=int(matched_mask.sum()),
        unmatched_categories=unmatched,
    )


def date_violations(orders: pd.DataFrame) -> DateViolations:
    """Count orders violating chronological invariants (delivered subset)."""
    d = orders.copy()
    for col in DATE_COLS:
        d[col] = pd.to_datetime(d[col], errors="coerce")

    delivered = d[d["order_delivered_customer_date"].notna()]
    approved = d[d["order_approved_at"].notna()]
    carrier = d[d["order_delivered_carrier_date"].notna()]

    return DateViolations(
        n_delivered=len(delivered),
        delivered_before_purchase=int(
            (delivered["order_delivered_customer_date"]
             < delivered["order_purchase_timestamp"]).sum()
        ),
        delivered_before_approved=int(
            (delivered["order_delivered_customer_date"]
             < delivered["order_approved_at"]).sum()
        ),
        approved_before_purchase=int(
            (approved["order_approved_at"]
             < approved["order_purchase_timestamp"]).sum()
        ),
        carrier_before_approved=int(
            (carrier["order_delivered_carrier_date"]
             < carrier["order_approved_at"]).sum()
        ),
        delivered_after_estimated=int(
            (delivered["order_delivered_customer_date"]
             > delivered["order_estimated_delivery_date"]).sum()
        ),
    )


def money_reconciliation(
    items: pd.DataFrame, payments: pd.DataFrame, tolerance: float = 1.0
) -> MoneyReconciliation:
    """Compare SUM(items.price+freight) vs SUM(payments.payment_value) per order."""
    item_sum = items.groupby("order_id")[["price", "freight_value"]].sum().sum(axis=1)
    pay_sum = payments.groupby("order_id")["payment_value"].sum()
    joined = pd.DataFrame({"items": item_sum, "payments": pay_sum}).dropna()
    diff = (joined["items"] - joined["payments"]).abs()
    return MoneyReconciliation(
        n_orders_compared=len(joined),
        n_exact_match=int((diff < 0.005).sum()),
        n_within_1_brl=int((diff <= tolerance).sum()),
        mean_abs_diff=round(float(diff.mean()), 4),
        max_abs_diff=round(float(diff.max()), 4),
    )


def iqr_outliers(series: pd.Series, column: str) -> OutlierScan:
    """Count values outside [Q1-1.5*IQR, Q3+1.5*IQR]."""
    s = pd.to_numeric(series, errors="coerce")
    n_missing = int(s.isna().sum())
    clean = s.dropna()
    q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((clean < lower) | (clean > upper)).sum())
    return OutlierScan(
        column=column,
        n=len(clean),
        n_missing=n_missing,
        n_outliers=n_out,
        outlier_pct=round(100 * n_out / len(clean), 2) if len(clean) else 0.0,
        p50=round(float(clean.quantile(0.50)), 2),
        p99=round(float(clean.quantile(0.99)), 2),
        max_value=round(float(clean.max()), 2),
    )


def profile(raw_dir: Path = RAW_DIR) -> str:
    """Run all checks and render the text report."""
    orders = pd.read_csv(raw_dir / "olist_orders_dataset.csv")
    items = pd.read_csv(raw_dir / "olist_order_items_dataset.csv")
    payments = pd.read_csv(raw_dir / "olist_order_payments_dataset.csv")
    products = pd.read_csv(raw_dir / "olist_products_dataset.csv")
    translation = pd.read_csv(raw_dir / "product_category_name_translation.csv")

    lines: list[str] = []

    lines.append("== 1. Missing timestamps by order_status ==")
    for m in missing_by_status(orders):
        lines.append(f"  {m.column}: total_missing={m.total_missing}")
        for status, count in m.by_status.items():
            lines.append(f"      {status}: {count}")

    lines.append("\n== 2. Category coverage vs translation ==")
    cov = category_coverage(products, translation)
    lines.append(f"  products={cov.n_products} null_category={cov.n_null_category} "
                 f"distinct={cov.n_distinct_category} matched_rows={cov.n_matched}")
    lines.append(f"  unmatched categories ({len(cov.unmatched_categories)}): "
                 f"{cov.unmatched_categories}")

    lines.append("\n== 3. Date-logic violations ==")
    dv = date_violations(orders)
    lines.append(f"  delivered_orders={dv.n_delivered}")
    lines.append(f"  delivered_before_purchase={dv.delivered_before_purchase}")
    lines.append(f"  delivered_before_approved={dv.delivered_before_approved}")
    lines.append(f"  approved_before_purchase={dv.approved_before_purchase}")
    lines.append(f"  carrier_before_approved={dv.carrier_before_approved}")
    lines.append(f"  delivered_after_estimated(late)={dv.delivered_after_estimated}")

    lines.append("\n== 4. Money reconciliation (items+freight vs payments) ==")
    mr = money_reconciliation(items, payments)
    lines.append(f"  orders_compared={mr.n_orders_compared} "
                 f"exact_match={mr.n_exact_match} within_1_brl={mr.n_within_1_brl}")
    lines.append(f"  mean_abs_diff={mr.mean_abs_diff} max_abs_diff={mr.max_abs_diff}")

    lines.append("\n== 5. IQR outlier scan ==")
    scans = [
        iqr_outliers(items["price"], "items.price"),
        iqr_outliers(items["freight_value"], "items.freight_value"),
        iqr_outliers(payments["payment_value"], "payments.payment_value"),
        iqr_outliers(payments["payment_installments"], "payments.payment_installments"),
        iqr_outliers(products["product_weight_g"], "products.product_weight_g"),
    ]
    for s in scans:
        lines.append(
            f"  {s.column}: n={s.n} missing={s.n_missing} outliers={s.n_outliers}"
            f" ({s.outlier_pct}%) p50={s.p50} p99={s.p99} max={s.max_value}"
        )

    return "\n".join(lines)


def main() -> int:
    print(f"Raw directory: {RAW_DIR}\n")
    print(profile())
    return 0


if __name__ == "__main__":
    sys.exit(main())
