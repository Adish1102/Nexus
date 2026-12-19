"""Inventory & demand-based decision engine — Phase 6, Task 6.4.

Business problem: at the scoring snapshot, produce a replenishment plan
(reorder point + safety stock) per product category, with explicit
stockout/excess risk flags — knowing that this dataset has NO inventory
reality to plan against.

Design contract (tested; framework docs/decision_framework.md P2):

1. MISSING DATA IS DOCUMENTED, NEVER INVENTED (ADR-011): no stock
   levels, supplier lead times, holding/stockout costs or purchase
   orders exist — verified at runtime against information_schema and
   embedded in the artefact. What exists is used for what it is:
   * demand  = observed category sales in the trailing window;
   * lead time = observed purchase->delivery durations as a DECLARED,
     weak proxy for supplier lead time (labelled everywhere);
   * forecast = the single aggregate series from Task 4.5, quoted as
     aggregate context ONLY (no per-category forecast exists).
2. Snapshot world (ADR-023): instant window (snapshot - N days,
   snapshot]; the instant window touches 91 calendar dates for N=90
   because its first date is partially included — reported, not hidden.
   Zero-sales calendar dates are OBSERVED zeros, not imputation.
3. Plan quantities, not orders: with no stock on hand, outputs are
   service-level plan quantities (reorder point, safety stock) plus
   risk flags computed against observed variability — never "buy now".
4. Every category record carries reasoning, assumptions, uncertainty
   and limitations (framework S4); no causal language (S5).
5. Deterministic: same warehouse => byte-identical JSON (priority-sorted
   by stockout risk, then lead-time demand, then category name; no
   timestamps; allow_nan=False).

Artefact: decisions/inventory_recommendations.json
CLI:     uv run python -m nexus.prescriptive.inventory
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.evaluation.model_reports import _load
from nexus.ml.churn import MODELS_DIR
from nexus.prescriptive.retention import _json_default, sha256_file

logger = logging.getLogger(__name__)

REPO_ROOT = MODELS_DIR.parent
DECISIONS_DIR = REPO_ROOT / "decisions"
OUTPUT_NAME = "inventory_recommendations.json"
FORECAST_EVIDENCE = MODELS_DIR / "forecast_metrics.json"

# Observed during the Task-6.4 read-only inspection (information_schema):
# no table in any schema matches stock|inventory|supplier|lead_time|
# warehouse|purchase_order|reorder. Re-verified at runtime and embedded.
INVENTORY_TABLE_PROBE = """
SELECT table_schema, table_name
FROM information_schema.tables
WHERE table_type = 'BASE TABLE'
  AND (table_name ~ 'stock|inventory|supplier|lead_time|warehouse|purchase_order|reorder')
"""

_ABSENT_INPUTS = [
    "stock levels / current inventory positions (no stock table exists in any schema)",
    "supplier lead times (no supplier or purchase-order data exists)",
    "holding costs, stockout costs and order costs (no cost tables exist)",
    "supplier identities and delivery commitments (absent from the 9 CSVs)",
    "per-product or per-category demand forecasts (Task 4.5 is a single aggregate series)",
]

_ASSUMPTIONS = [
    "demand is stationary over the planning window (trailing window stands in for the future)",
    "observed purchase->delivery durations approximate supplier lead time — a WEAK proxy: "
    "customer shipping is not supplier replenishment",
    "daily demand is treated as normally distributed around its observed mean for the "
    "safety-stock formula; the empirical rolling p90 checks the plan against real tails",
    "service level and thresholds are declared parameters, not derived from cost data "
    "(no cost data exists)",
]

_UNCERTAINTY = (
    "demand and lead-time variability are estimated from one 90-day window of one "
    "2016-2018 marketplace snapshot; no stock levels exist, so these are plan "
    "quantities whose real-world adequacy cannot be checked against inventory data"
)

_LIMITATIONS = [
    "no inventory data of any kind exists in this dataset (verified at runtime)",
    "the demand forecast is aggregate-only; category demand below is observed history, "
    "not a forecast",
    "risk flags describe the PLAN's exposure to observed variability, not warehouse "
    "stockout events (which cannot be observed)",
    "recommendations are not cost-optimised: no holding, stockout or ordering costs exist",
]


@dataclass(frozen=True)
class InventoryConfig:
    """Declared planning parameters — assumptions, not measurements."""

    demand_window_days: int = 90
    service_level: float = 0.95
    min_lead_time_demand_units: float = 1.0


# ------------------------------------------------------------------- formulas

def safety_stock(
    daily_mean: float, daily_std: float, lt_mean: float, lt_std: float, z: float
) -> float:
    """z * sqrt(L * sigma_d^2 + d^2 * sigma_L^2) — demand + lead-time variance."""
    variance = lt_mean * daily_std**2 + daily_mean**2 * lt_std**2
    return float(z * math.sqrt(max(variance, 0.0)))


def reorder_point(daily_mean: float, lt_mean: float, ss: float) -> float:
    """Expected lead-time demand + safety stock."""
    return float(daily_mean * lt_mean + ss)


def rolling_lead_time_p90(daily: np.ndarray, lt_days: float) -> float | None:
    """p90 of observed rolling `round(lt_days)`-day demand totals.

    The empirical counterpart of the normal-approximation plan: if this
    exceeds the reorder point, the plan covers less than its target
    share of historically observed lead-time windows.
    """
    w = max(1, int(round(lt_days)))
    if daily.size < w:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(daily, w)
    return float(np.percentile(windows.sum(axis=1), 90))


@dataclass(frozen=True)
class Flags:
    no_recent_demand: bool
    excess_risk: bool
    stockout_risk: bool


def classify_flags(
    units: int, lt_demand: float, rop: float, emp_p90: float | None, config: InventoryConfig
) -> Flags:
    """Declared risk rules (documented in the artefact's `rules` block)."""
    no_recent = units == 0
    excess = no_recent or lt_demand < config.min_lead_time_demand_units
    stockout = (
        not no_recent and emp_p90 is not None and emp_p90 > rop
    )
    return Flags(no_recent_demand=no_recent, excess_risk=excess, stockout_risk=stockout)


# ------------------------------------------------------------------ loaders

def load_universe(engine: Engine, snapshot: pd.Timestamp) -> list[str]:
    """Every category ever sold up to the snapshot (counted, never dropped)."""
    sql = text(
        """
        SELECT DISTINCT dp.category_name_en
        FROM analytics.fact_order_items foi
        JOIN analytics.fact_orders fo ON fo.order_id = foi.order_id
        JOIN analytics.dim_product dp ON dp.product_key = foi.product_key
        WHERE fo.order_purchase_timestamp <= :snapshot
        ORDER BY 1
        """
    )
    with engine.connect() as conn:
        rows = [r[0] for r in conn.execute(sql, {"snapshot": snapshot})]
    return [str(c) for c in rows if c is not None]


def load_window_frames(
    engine: Engine, config: InventoryConfig, snapshot: pd.Timestamp
) -> dict[str, pd.DataFrame]:
    """Daily units, category context and product weights for the window."""
    start = snapshot - pd.Timedelta(days=config.demand_window_days)
    params = {"start": start, "snapshot": snapshot}

    daily_sql = text(
        """
        SELECT dp.category_name_en AS category,
               fo.order_purchase_timestamp::date AS day,
               count(*) AS units
        FROM analytics.fact_order_items foi
        JOIN analytics.fact_orders fo ON fo.order_id = foi.order_id
        JOIN analytics.dim_product dp ON dp.product_key = foi.product_key
        WHERE fo.order_purchase_timestamp > :start
          AND fo.order_purchase_timestamp <= :snapshot
        GROUP BY 1, 2
        """
    )
    context_sql = text(
        """
        SELECT dp.category_name_en AS category,
               count(*) AS units,
               count(DISTINCT foi.order_id) AS orders,
               count(DISTINCT foi.seller_key) AS sellers,
               count(DISTINCT foi.product_key) AS products,
               sum(foi.price + foi.freight_value) AS revenue_brl
        FROM analytics.fact_order_items foi
        JOIN analytics.fact_orders fo ON fo.order_id = foi.order_id
        JOIN analytics.dim_product dp ON dp.product_key = foi.product_key
        WHERE fo.order_purchase_timestamp > :start
          AND fo.order_purchase_timestamp <= :snapshot
        GROUP BY 1
        """
    )
    weights_sql = text(
        """
        SELECT DISTINCT dp.product_key, dp.category_name_en AS category,
               dp.product_weight_g
        FROM analytics.fact_order_items foi
        JOIN analytics.fact_orders fo ON fo.order_id = foi.order_id
        JOIN analytics.dim_product dp ON dp.product_key = foi.product_key
        WHERE fo.order_purchase_timestamp > :start
          AND fo.order_purchase_timestamp <= :snapshot
        """
    )
    with engine.connect() as conn:
        daily = pd.read_sql(daily_sql, conn, params=params)
        context = pd.read_sql(context_sql, conn, params=params)
        weights = pd.read_sql(weights_sql, conn, params=params)
    return {"daily": daily, "context": context, "weights": weights}


def load_lead_time(engine: Engine, snapshot: pd.Timestamp) -> dict[str, float]:
    """Observed purchase->delivery durations <= snapshot (declared proxy)."""
    sql = text(
        """
        SELECT delivery_days
        FROM analytics.fact_orders
        WHERE order_purchase_timestamp <= :snapshot
          AND order_delivered_customer_date IS NOT NULL
        """
    )
    with engine.connect() as conn:
        values = pd.read_sql(sql, conn, params={"snapshot": snapshot})["delivery_days"]
    # Canonical order before ANY reduction: Postgres row order varies run to run
    # (parallel scans) and float summation/quantiles are order-dependent — observed
    # ULP noise (…868 vs …872) broke byte-comparisons until the values were sorted.
    days = np.sort(values.to_numpy(dtype=float))
    if days.size == 0:
        raise AssertionError("no delivered orders <= snapshot — lead-time proxy undefined")
    return {
        "n_delivered_orders": int(days.size),
        "mean_days": float(np.mean(days)),
        "std_days": float(np.std(days, ddof=1)),
        "p50_days": float(np.percentile(days, 50)),
        "p90_days": float(np.percentile(days, 90)),
        "max_days": float(days.max()),
        "canonical_order": (
            "values sorted ascending before reduction — Postgres row order varies "
            "and float arithmetic is order-dependent (byte-determinism guard)"
        ),
    }


def verify_no_inventory_tables(engine: Engine) -> list[str]:
    """Runtime proof of the missing-data claim (ADR-011 documentation)."""
    with engine.connect() as conn:
        rows = conn.execute(text(INVENTORY_TABLE_PROBE)).fetchall()
    return [f"{schema}.{table}" for schema, table in rows]


# ----------------------------------------------------------------- structure

def demand_matrix(
    daily: pd.DataFrame, categories: list[str], dates: pd.DateOffset | pd.DatetimeIndex
) -> pd.DataFrame:
    """category x calendar-date units, zero-filled (zeros are OBSERVED)."""
    pivoted = daily.pivot_table(
        index="category", columns="day", values="units", aggfunc="sum", fill_value=0
    )
    pivoted.columns = pd.to_datetime(pivoted.columns)  # SQL returns date objects
    matrix = pivoted.reindex(index=categories, columns=dates, fill_value=0)
    return matrix.astype(float)


def _reasoning(row: dict[str, Any], lt: dict[str, float], config: InventoryConfig) -> str:
    if row["flags"]["no_recent_demand"]:
        return (
            f"Observed 0 sales in the {config.demand_window_days}-day window "
            f"(category sold {row['units_history']} units up to the snapshot) -> "
            "no demand evidence to plan against; recommending no replenishment "
            "rather than inventing demand (ADR-011)."
        )
    flag_txt = []
    if row["flags"]["stockout_risk"]:
        flag_txt.append(
            f"stockout risk: empirical p90 lead-time demand "
            f"{row['empirical_lt_demand_p90_units']:.2f} exceeds the plan "
            f"{row['reorder_point_units']:.2f} — the normal approximation "
            "under-covers observed tails"
        )
    if row["flags"]["excess_risk"]:
        flag_txt.append(
            f"excess risk: expected lead-time demand "
            f"{row['lead_time_demand_units']:.2f} units < "
            f"{config.min_lead_time_demand_units} — replenishing to this plan "
            "would outpace observed demand"
        )
    if not flag_txt:
        flag_txt.append("no risk flag: plan sits within observed variability bounds")
    return (
        f"Observed demand {row['units_90d']} units over {row['active_days']} active "
        f"days (mean {row['daily_demand_mean']:.4f}/day, sd "
        f"{row['daily_demand_std']:.4f}); declared lead-time proxy "
        f"{lt['mean_days']:.4f} d (sd {lt['std_days']:.4f} d, p90 "
        f"{lt['p90_days']:.4f} d, n={lt['n_delivered_orders']} delivered orders); "
        f"at declared service level {config.service_level:.0%} (z="
        f"{norm.ppf(config.service_level):.6f}): lead-time demand "
        f"{row['lead_time_demand_units']:.2f} + safety stock "
        f"{row['safety_stock_units']:.2f} = reorder point "
        f"{row['reorder_point_units']:.2f} units. " + "; ".join(flag_txt) + "."
    )


def build_record(
    category: str,
    stats: dict[str, Any],
    context: dict[str, Any],
    lt: dict[str, float],
    config: InventoryConfig,
) -> dict[str, Any]:
    """One category plan with the four explanation fields (framework S4)."""
    z = float(norm.ppf(config.service_level))
    ss = safety_stock(
        stats["daily_mean"], stats["daily_std"], lt["mean_days"], lt["std_days"], z
    )
    lt_demand = float(stats["daily_mean"] * lt["mean_days"])
    rop = reorder_point(stats["daily_mean"], lt["mean_days"], ss)
    flags = classify_flags(int(stats["units"]), lt_demand, rop, stats["lt_p90"], config)
    record: dict[str, Any] = {
        "category": category,
        "recommendation": "no_replenishment" if flags.no_recent_demand else "reorder_point_plan",
        "units_90d": int(stats["units"]),
        "units_history": int(context["units_history"]),
        "orders_90d": int(context["orders"]),
        "revenue_90d_brl": float(context["revenue_brl"]),
        "sellers_90d": int(context["sellers"]),
        "products_90d": int(context["products"]),
        "median_product_weight_g": context["median_weight"],
        "weight_null_products": int(context["weight_nulls"]),
        "active_days": int(stats["active_days"]),
        "daily_demand_mean": float(stats["daily_mean"]),
        "daily_demand_std": float(stats["daily_std"]),
        "cv_daily": (float(stats["daily_std"] / stats["daily_mean"])
                     if stats["daily_mean"] > 0 else None),
        "lead_time_demand_units": lt_demand,
        "safety_stock_units": ss,
        "reorder_point_units": rop,
        "reorder_point_units_ceil": int(math.ceil(rop)),
        "empirical_lt_demand_p90_units": stats["lt_p90"],
        "flags": {
            "no_recent_demand": flags.no_recent_demand,
            "excess_risk": flags.excess_risk,
            "stockout_risk": flags.stockout_risk,
        },
        "assumptions": list(_ASSUMPTIONS),
        "uncertainty": _UNCERTAINTY,
        "limitations": list(_LIMITATIONS),
    }
    record["reasoning"] = _reasoning(record, lt, config)
    return record


def sort_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Priority: stockout risk first, then lead-time demand, then name."""
    ordered = sorted(
        records,
        key=lambda r: (
            not r["flags"]["stockout_risk"],
            -r["lead_time_demand_units"],
            r["category"],
        ),
    )
    for rank, record in enumerate(ordered, start=1):
        record["priority_rank"] = rank
    return ordered


# --------------------------------------------------------------- orchestrator

def run_inventory_task(
    engine: Engine,
    out_dir: Path = DECISIONS_DIR,
    config: InventoryConfig | None = None,
) -> dict[str, Any]:
    """Score -> plan -> flag -> explain -> persist (read-only inputs)."""
    config = config or InventoryConfig()
    snapshot = pd.Timestamp("2018-06-01")  # ADR-023: same world as every engine
    start = snapshot - pd.Timedelta(days=config.demand_window_days)

    before = sha256_file(FORECAST_EVIDENCE)

    universe = load_universe(engine, snapshot)
    frames = load_window_frames(engine, config, snapshot)
    lt = load_lead_time(engine, snapshot)
    inventory_tables = verify_no_inventory_tables(engine)
    forecast = _load(FORECAST_EVIDENCE)

    daily = frames["daily"]
    context = frames["context"]
    # internal consistency: units from the two queries must agree
    daily_totals = daily.groupby("category")["units"].sum()
    for row in context.itertuples(index=False):
        if int(daily_totals.get(row.category, 0)) != int(row.units):
            raise AssertionError(f"unit counts disagree between queries: {row.category}")

    dates = pd.date_range(start.date(), snapshot.date(), freq="D")
    matrix = demand_matrix(daily, universe, dates)
    weights = frames["weights"]
    weight_stats = weights.groupby("category")["product_weight_g"].agg(
        median="median", nulls=lambda s: int(s.isna().sum())
    )
    context_by_cat = context.set_index("category")

    history_sql = text(
        """
        SELECT dp.category_name_en AS category, count(*) AS units
        FROM analytics.fact_order_items foi
        JOIN analytics.fact_orders fo ON fo.order_id = foi.order_id
        JOIN analytics.dim_product dp ON dp.product_key = foi.product_key
        WHERE fo.order_purchase_timestamp <= :snapshot
        GROUP BY 1
        """
    )
    with engine.connect() as conn:
        history = pd.read_sql(history_sql, conn, params={"snapshot": snapshot})
    history_by_cat = history.set_index("category")["units"]

    z = float(norm.ppf(config.service_level))
    records: list[dict[str, Any]] = []
    for category in universe:
        series = matrix.loc[category].to_numpy(dtype=float)
        stats = {
            "units": int(series.sum()),
            "active_days": int((series > 0).sum()),
            "daily_mean": float(series.mean()),
            "daily_std": float(series.std(ddof=1)) if series.size > 1 else 0.0,
            "lt_p90": rolling_lead_time_p90(series, lt["mean_days"]),
        }
        if category in context_by_cat.index:
            crow = context_by_cat.loc[category]
            ctx = {
                "orders": int(crow["orders"]),
                "sellers": int(crow["sellers"]),
                "products": int(crow["products"]),
                "revenue_brl": float(crow["revenue_brl"]),
            }
        else:
            ctx = {"orders": 0, "sellers": 0, "products": 0, "revenue_brl": 0.0}
        ctx["units_history"] = int(history_by_cat.get(category, 0))
        if category in weight_stats.index:
            wrow = weight_stats.loc[category]
            ctx["median_weight"] = (
                None if pd.isna(wrow["median"]) else float(wrow["median"])
            )
            ctx["weight_nulls"] = int(wrow["nulls"])
        else:
            ctx["median_weight"] = None
            ctx["weight_nulls"] = 0
        records.append(build_record(category, stats, ctx, lt, config))

    records = sort_records(records)

    forecast_series = forecast["series"]
    forecast_ridge_test = forecast["candidates"]["test"]["ridge"]
    payload: dict[str, Any] = {
        "task": "6.4_inventory_and_demand_decision_engine",
        "business_problem": (
            "per-category replenishment plan (reorder point + safety stock) with "
            "stockout/excess risk flags under declared assumptions - advice only; "
            "a human decides"
        ),
        "inputs": {
            "snapshot": str(snapshot),
            "demand_window": {
                "start_exclusive": str(start),
                "end_inclusive": str(snapshot),
                "window_days": config.demand_window_days,
                "calendar_dates_included": int(len(dates)),
                "note": (
                    "the instant window touches one extra calendar date because its "
                    "first date is partially included (purchases strictly after "
                    "midnight) — reported, not adjusted"
                ),
            },
            "lead_time_proxy": {
                "source": "observed purchase->delivery durations <= snapshot (order grain)",
                "role": "DECLARED weak proxy for supplier lead time — not supplier data",
                **lt,
            },
            "service_level": {
                "target": config.service_level,
                "z": z,
                "source": "scipy.stats.norm.ppf(service_level)",
            },
            "parameters": asdict(config),
            "forecast_reuse": {
                "source": "models/forecast_metrics.json (Task 4.5, read-only)",
                "best_model": forecast["best_model"],
                "series_days": int(forecast_series["days"]),
                "series_start": forecast_series["start"],
                "series_end": forecast_series["end"],
                "aggregate_mean_daily_orders": float(forecast_series["mean_daily"]),
                "test_mae_orders": float(forecast_ridge_test["mae"]),
                "test_mase": float(forecast_ridge_test["mase"]),
                "role": (
                    "aggregate demand context only — no per-category forecast exists, "
                    "so category demand below is observed history, not a forecast"
                ),
            },
            "absent_inputs": list(_ABSENT_INPUTS),
            "inventory_like_tables_found": len(inventory_tables),
            "inventory_like_tables": inventory_tables,
        },
        "rules": {
            "reorder_point": "expected lead-time demand + safety stock "
            "= daily_mean * lt_mean + z * sqrt(lt_mean*sd_d^2 + daily_mean^2*sd_L^2)",
            "stockout_risk": (
                "empirical p90 of rolling round(lt_mean)-day demand totals exceeds the "
                "reorder point — the normal approximation under-covers observed tails"
            ),
            "excess_risk": (
                f"no recent demand, or expected lead-time demand < "
                f"{config.min_lead_time_demand_units} unit — replenishing would "
                "outpace observed demand"
            ),
            "no_recent_demand": "zero observed sales in the window -> no_replenishment",
            "flag_independence": (
                "flags are independent rules — a low-volume category can carry both "
                "stockout_risk (tails above the plan) and excess_risk (expected "
                "lead-time demand below one unit)"
            ),
            "ranking": "stockout_risk first, then lead-time demand desc, then category asc",
        },
        "declared_assumptions": list(_ASSUMPTIONS),
        "uncertainty_statement": _UNCERTAINTY,
        "limitations": list(_LIMITATIONS),
        "evidence": {"forecast_metrics.json_sha256": sha256_file(FORECAST_EVIDENCE)},
        "summary": {
            "categories_total": len(records),
            "categories_with_demand": sum(
                1 for r in records if not r["flags"]["no_recent_demand"]
            ),
            "no_recent_demand": sum(
                1 for r in records if r["flags"]["no_recent_demand"]
            ),
            "stockout_risk": sum(1 for r in records if r["flags"]["stockout_risk"]),
            "excess_risk": sum(1 for r in records if r["flags"]["excess_risk"]),
            "total_units_90d": int(sum(r["units_90d"] for r in records)),
            "total_orders_90d": int(sum(r["orders_90d"] for r in records)),
            "total_orders_90d_note": (
                "sum of category-level distinct orders: an order containing several "
                "categories counts once per category (global distinct orders in the "
                "window is lower) — category sums are for plan sizing, not reporting "
                "order volume"
            ),
            "total_safety_stock_units": float(sum(r["safety_stock_units"] for r in records)),
            "total_reorder_point_units": float(sum(r["reorder_point_units"] for r in records)),
            "no_recent_demand_categories": [
                r["category"] for r in records if r["flags"]["no_recent_demand"]
            ],
        },
        "categories": records,
    }

    after = sha256_file(FORECAST_EVIDENCE)
    if before != after:
        raise AssertionError("evaluation modified the forecast evidence (Rule 14)")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUTPUT_NAME
    out_path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )
    summary = payload["summary"]
    logger.info(
        "inventory: categories=%d with_demand=%d stockout_risk=%d excess_risk=%d -> %s",
        summary["categories_total"],
        summary["categories_with_demand"],
        summary["stockout_risk"],
        summary["excess_risk"],
        out_path,
    )
    return payload


def main() -> None:
    """CLI entry point: uv run python -m nexus.prescriptive.inventory"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from nexus.db.connection import get_engine  # deferred: unit tests need no DB

    payload = run_inventory_task(get_engine())
    summary = payload["summary"]
    lt = payload["inputs"]["lead_time_proxy"]
    print()
    print(
        f"categories {summary['categories_total']} · with demand "
        f"{summary['categories_with_demand']} · no recent demand "
        f"{summary['no_recent_demand']} · stockout risk {summary['stockout_risk']} "
        f"· excess risk {summary['excess_risk']}"
    )
    print(
        f"lead-time proxy (declared): mean {lt['mean_days']:.4f} d, p90 "
        f"{lt['p90_days']:.4f} d, n={lt['n_delivered_orders']}"
    )
    print(
        f"units 90d {summary['total_units_90d']:,} · total safety stock "
        f"{summary['total_safety_stock_units']:.2f} u · total reorder point "
        f"{summary['total_reorder_point_units']:.2f} u"
    )
    if summary["no_recent_demand_categories"]:
        print(f"no recent demand: {summary['no_recent_demand_categories']}")


if __name__ == "__main__":
    main()
