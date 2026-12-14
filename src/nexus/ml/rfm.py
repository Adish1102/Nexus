"""RFM customer segmentation — Module E, Task 4.4.

Business problem: split the customer base into actionable groups for
differentiated retention/marketing activity, using only purchase history
available at a scoring instant.

Temporal contract (shared with Task 4.3, ADR-023): segments are computed
at the SAME snapshot (2018-06-01, midnight instant) from orders
purchased at or before it, and validated against Task 4.3's 60-day
reorder outcome. Reusing ChurnConfig/build_labels is deliberate: one
temporal contract across ML tasks, and the anchors of both tasks must
agree by construction.

Design decisions:

1. Classic RFM from ORDERS ONLY: recency (days since last purchase),
   frequency (order count), monetary (revenue sum).
2. Scores are tie-safe rank-percentile quintiles with FIXED percentile
   bins (0-20-40-60-80-100). Data-derived quantile edges (qcut) crash on
   duplicated values; fixed bins give identical values identical scores
   and can never produce duplicate edges.
3. Frequency degeneracy is a property of the DATA, not a bug: ~97% of
   customers have exactly one pre-snapshot order (96.6% of all orders in
   the dataset are first orders), so the F score collapses to two values.
   Documented, tested, reported — never hidden.
4. Clustering features: R as-is, F and M log1p (heavy tails), then
   StandardScaler. In an UNSUPERVISED descriptive task there is no
   held-out split: the scaler is fitted on the whole eligible population
   by design — the only future information (the validation outcome) is
   never a feature.
5. K is chosen by mean silhouette over k_min..k_max on a SEEDED
   subsample (full silhouette on ~78k rows is O(n^2) memory; the same
   rows score every k, so the comparison is fair), with
   Calinski-Harabasz and Davies-Bouldin as supporting evidence.
   Ties resolve toward the smaller k. KMeans is seeded (n_init=10).
6. Cluster names are rule-derived from population medians
   (Recent/Lapsed x High/Low-value x Repeat-heavy) — deterministic,
   nothing hand-tuned after seeing results.
7. Validation reuses nexus.stats: per-segment Wilson CIs and a
   segment x reorder chi-square with Cramer's V. ASSOCIATION ONLY —
   segments do not cause reordering.

Artefacts (Task 4.4):
    models/rfm_model.joblib    k-means + scaler + selection metadata
    models/rfm_segments.json   k table, profiles, validation (evidence)
    docs/rfm_segmentation.md   deterministic generated report

CLI:  uv run python -m nexus.ml.rfm
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from sqlalchemy.engine import Engine

from nexus.ml.churn import MODELS_DIR, ChurnConfig, build_labels, load_churn_data
from nexus.stats import chi_square_independence, proportion_ci

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_PATH = PROJECT_ROOT / "docs" / "rfm_segmentation.md"

RFM_COLUMNS = ["recency_days", "frequency_orders", "monetary_total"]
CLUSTER_FEATURES = ["recency_days", "log1p_frequency", "log1p_monetary"]


@dataclass(frozen=True)
class RFMConfig:
    """Clustering knobs. Temporal knobs live in ChurnConfig (shared)."""

    k_min: int = 2
    k_max: int = 10
    silhouette_sample: int = 5_000
    random_state: int = 42
    n_init: int = 10


# --------------------------------------------------------------- features

def build_rfm(orders: pd.DataFrame, config: ChurnConfig) -> pd.DataFrame:
    """Per-customer RFM from orders purchased at or before the snapshot.

    Row order is normalised (sort_index) so KMeans' seeded initialisation
    sees the same layout regardless of SQL return order.
    """
    snap = pd.Timestamp(config.snapshot)
    past = orders[orders["order_purchase_timestamp"] <= snap]
    if past.empty:
        raise ValueError("no orders at or before the snapshot")
    grouped = past.groupby("customer_unique_id")
    rfm = pd.DataFrame(
        {
            "recency_days": (
                snap - grouped["order_purchase_timestamp"].max()
            ).dt.days.astype("int64"),
            "frequency_orders": grouped.size().astype("int64"),
            "monetary_total": grouped["revenue"].sum().astype(float),
        }
    ).sort_index()
    if (rfm["recency_days"] < 0).any():
        raise AssertionError("negative recency — an order after the snapshot leaked in")
    return rfm


def quintile_scores(values: pd.Series, *, higher_is_better: bool = True) -> pd.Series:
    """Tie-safe 1..5 scores from rank percentiles with FIXED bins.

    np.digitize(right=True): x <= 0.2 -> 1 ... 0.8 < x <= 1.0 -> 5.
    Tied values always receive the same score (average rank), and a
    near-constant dimension cannot produce duplicate bin edges — the
    failure mode of qcut on the degenerate frequency dimension.
    """
    pct = values.rank(method="average", pct=True)
    score = np.digitize(pct.to_numpy(), bins=[0.2, 0.4, 0.6, 0.8], right=True) + 1
    out = pd.Series(score, index=values.index, dtype="int64")
    return out if higher_is_better else 6 - out


def rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    """Classic quintile scores: high R score = bought recently.

    Frequency scores are EXPECTED to collapse to a couple of values
    (module docstring item 3) — this function never raises on that.
    """
    return pd.DataFrame(
        {
            "r_score": quintile_scores(rfm["recency_days"], higher_is_better=False),
            "f_score": quintile_scores(rfm["frequency_orders"]),
            "m_score": quintile_scores(rfm["monetary_total"]),
        },
        index=rfm.index,
    )


def rfm_matrix(rfm: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """Clustering matrix: R raw, F/M log1p (heavy tails), then standardised.

    The scaler is fitted on the FULL eligible population deliberately:
    descriptive clustering has no train/test split, and the only future
    information (the 60-day outcome) is used solely for validation.
    """
    features = pd.DataFrame(
        {
            "recency_days": rfm["recency_days"].astype(float),
            "log1p_frequency": np.log1p(rfm["frequency_orders"].astype(float)),
            "log1p_monetary": np.log1p(rfm["monetary_total"].astype(float)),
        },
        index=rfm.index,
    )
    scaler = StandardScaler()
    values = scaler.fit_transform(features)
    matrix = pd.DataFrame(values, index=features.index, columns=features.columns)
    return matrix, scaler


# ------------------------------------------------------------- clustering

def select_k(X: pd.DataFrame, config: RFMConfig) -> pd.DataFrame:
    """Silhouette (seeded subsample) + CH + DB + inertia for every k.

    The SAME seeded subsample scores every k, so the comparison is fair
    and reproducible; the full silhouette would be O(n^2) memory on ~78k
    rows (5,000 rows -> 200MB of pairwise distances per k).
    """
    sample_size = min(config.silhouette_sample, len(X))
    rows: list[dict[str, Any]] = []
    for k in range(config.k_min, config.k_max + 1):
        model = KMeans(
            n_clusters=k,
            random_state=config.random_state,
            n_init=config.n_init,
        )
        labels = model.fit_predict(X)
        rows.append(
            {
                "k": k,
                "silhouette": float(
                    silhouette_score(
                        X,
                        labels,
                        sample_size=sample_size,
                        random_state=config.random_state,
                    )
                ),
                "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
                "davies_bouldin": float(davies_bouldin_score(X, labels)),
                "inertia": float(model.inertia_),
            }
        )
    return pd.DataFrame(rows)


def best_k(selection: pd.DataFrame) -> int:
    """Highest mean silhouette; idxmax returns the FIRST maximum, and the
    frame is ordered by ascending k, so ties resolve to the smaller k."""
    return int(selection.loc[selection["silhouette"].idxmax(), "k"])


def fit_segments(
    X: pd.DataFrame, n_clusters: int, config: RFMConfig
) -> tuple[KMeans, np.ndarray]:
    model = KMeans(
        n_clusters=n_clusters,
        random_state=config.random_state,
        n_init=config.n_init,
    )
    labels = model.fit_predict(X)
    return model, labels


def profile_segments(rfm: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Per-cluster profile with a deterministic rule-derived name.

    Names come from population medians: cluster median recency <=
    population median -> "Recent"; cluster median monetary >= population
    median -> "High-value"; share of repeat buyers (F >= 2) above the
    population share -> "Repeat-heavy".
    """
    df = rfm.assign(segment=labels)
    pop_median_recency = rfm["recency_days"].median()
    pop_median_monetary = rfm["monetary_total"].median()
    pop_repeat_share = float((rfm["frequency_orders"] >= 2).mean())
    rows: list[dict[str, Any]] = []
    for segment, group in df.groupby("segment", sort=True):
        recent = group["recency_days"].median() <= pop_median_recency
        valuable = group["monetary_total"].median() >= pop_median_monetary
        repeat_heavy = (
            float((group["frequency_orders"] >= 2).mean()) > pop_repeat_share
        )
        name = (
            f"{'Recent' if recent else 'Lapsed'} · "
            f"{'High-value' if valuable else 'Low-value'}"
        )
        if repeat_heavy:
            name += " · Repeat-heavy"
        total_revenue = float(group["monetary_total"].sum())
        rows.append(
            {
                "segment": int(segment),
                "name": name,
                "n": int(len(group)),
                "share": float(len(group) / len(rfm)),
                "median_recency_days": float(group["recency_days"].median()),
                "median_frequency": float(group["frequency_orders"].median()),
                "median_monetary_brl": float(group["monetary_total"].median()),
                "total_revenue_brl": total_revenue,
                "revenue_share": float(total_revenue / rfm["monetary_total"].sum()),
                "repeat_share": float((group["frequency_orders"] >= 2).mean()),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------- validation

def validate_against_churn(
    rfm: pd.DataFrame,
    labels: np.ndarray,
    orders: pd.DataFrame,
    config: ChurnConfig,
) -> dict[str, Any]:
    """External validation: do segments differ in 60-day reorder rate?

    Reuses Task 4.3's label (same snapshot/horizon contract) and
    nexus.stats for the Wilson CIs and the chi-square with Cramer's V.
    Association only — segments do not cause reordering.
    """
    reorder = 1 - build_labels(orders, rfm.index, config)
    frame = pd.DataFrame({"segment": labels}, index=rfm.index)
    frame["reorder"] = reorder  # aligned on the customer index

    rows: list[dict[str, Any]] = []
    for segment, group in frame.groupby("segment", sort=True):
        n = int(len(group))
        positives = int(group["reorder"].sum())
        ci = proportion_ci(positives, n)
        rows.append(
            {
                "segment": int(segment),
                "n": n,
                "reorder_n": positives,
                "reorder_rate": float(positives / n),
                "ci_low": float(ci.low),
                "ci_high": float(ci.high),
            }
        )

    contingency = pd.crosstab(frame["segment"], frame["reorder"])
    test = chi_square_independence(contingency)
    # verdict/significant are properties, not dataclass fields — asdict
    # would silently drop them, and the report needs them. Tuples must
    # become lists or the JSON round-trip (list) would not equal payload.
    test_payload = asdict(test)
    test_payload["verdict"] = test.verdict
    test_payload["significant"] = test.significant
    test_payload["sample_sizes"] = list(test.sample_sizes)
    test_payload["assumptions"] = list(test.assumptions)
    test_payload["notes"] = list(test.notes)
    return {
        "per_segment": rows,
        "overall_rate": float(frame["reorder"].mean()),
        "overall_n": int(len(frame)),
        "overall_reorder_n": int(frame["reorder"].sum()),
        "test": test_payload,
    }


# ----------------------------------------------------------- orchestration

def run_rfm_task(
    engine: Engine,
    out_dir: Path = MODELS_DIR,
    report_path: Path | None = REPORT_PATH,
) -> dict[str, Any]:
    """Full pipeline: RFM -> scores -> matrix -> K selection -> fit ->
    profile -> validate against the Task 4.3 outcome -> persist.

    load_churn_data is shared with Task 4.3 on purpose: identical order
    population (the anchors of both tasks must agree by construction).
    """
    temporal = ChurnConfig()
    config = RFMConfig()
    data = load_churn_data(engine, temporal)
    orders = data["orders"]

    rfm = build_rfm(orders, temporal)
    scores = rfm_scores(rfm)
    matrix, scaler = rfm_matrix(rfm)
    selection = select_k(matrix, config)
    k = best_k(selection)
    model, labels = fit_segments(matrix, k, config)
    profile = profile_segments(rfm, labels)
    validation = validate_against_churn(rfm, labels, orders, temporal)

    f_counts = scores["f_score"].value_counts().sort_index()
    payload: dict[str, Any] = {
        "task": "rfm_segmentation",
        "snapshot": str(temporal.snapshot),
        "population": {
            "customers": int(len(rfm)),
            "orders_used": int(
                (orders["order_purchase_timestamp"] <= pd.Timestamp(temporal.snapshot))
                .sum()
            ),
            "note": "orders purchased at or before the snapshot (midnight instant)",
        },
        "config": asdict(config),
        "temporal_config": {key: str(value) for key, value in asdict(temporal).items()},
        "frequency_degeneracy": {
            "share_single_order": float((rfm["frequency_orders"] == 1).mean()),
            "customers_with_orders_ge_2": int((rfm["frequency_orders"] >= 2).sum()),
            "f_score_distribution": [
                {"score": int(score), "n": int(count)}
                for score, count in f_counts.items()
            ],
        },
        "selection_rule": (
            "highest mean silhouette on the seeded subsample; ties -> smaller k"
        ),
        "selection": selection.to_dict(orient="records"),
        "chosen_k": k,
        "segments": profile.to_dict(orient="records"),
        "validation": validation,
        "limitations": [
            "descriptive segmentation: associations only, no causal claim",
            "frequency dimension is degenerate (~97% single-order customers) — "
            "clusters are driven by recency and monetary value",
            "history truncated at the snapshot; segments describe that "
            "population only, not later customers",
            "scaler fitted on the full population by design (unsupervised, "
            "no held-out split); the validation outcome never enters features",
            "validation window is 60 days (Task 4.3's horizon); long-term "
            "segment stability is not assessed",
            "single marketplace, 2016-2018 — not current market conditions",
        ],
        "artifacts": {},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "rfm_model.joblib"
    metrics_path = out_dir / "rfm_segments.json"

    joblib.dump(
        {
            "kmeans": model,
            "scaler": scaler,
            "chosen_k": k,
            "feature_names": list(matrix.columns),
            "rfm_columns": RFM_COLUMNS,
            "config": asdict(config),
            "temporal_config": {key: str(value) for key, value in asdict(temporal).items()},
            "selection_rule": payload["selection_rule"],
        },
        model_path,
    )
    payload["artifacts"] = {
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "report_path": str(report_path) if report_path else None,
        "n_features": int(matrix.shape[1]),
        "feature_names": list(matrix.columns),
    }
    metrics_path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_markdown(payload), encoding="utf-8")
        logger.info("wrote %s", report_path)
    logger.info(
        "rfm: customers=%d chosen_k=%d segments=%d",
        len(rfm), k, len(profile),
    )
    return payload


def _json_default(obj: Any) -> Any:
    """numpy scalars -> python scalars; anything else fails loudly."""
    if isinstance(obj, np.integer | np.floating | np.bool_):
        return obj.item()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


# ---------------------------------------------------------------- report

def render_markdown(payload: dict[str, Any]) -> str:
    """Deterministic business-facing report (seeded inputs, no timestamp)."""
    population = payload["population"]
    degeneracy = payload["frequency_degeneracy"]
    k = payload["chosen_k"]
    chosen = next(row for row in payload["selection"] if row["k"] == k)

    lines: list[str] = [
        "# NEXUS — RFM Customer Segmentation",
        "",
        "**Module E, Task 4.4** — generated from the live PostgreSQL "
        "warehouse by `uv run python -m nexus.ml.rfm`.",
        "",
        f"**Snapshot:** {payload['snapshot']} (midnight instant; features "
        "use only orders purchased at or before it — same contract as "
        "the churn model, Task 4.3).",
        "",
        f"**Population:** {population['customers']:,} customers, "
        f"{population['orders_used']:,} orders.",
        "",
        "**How to read this report:**",
        "",
        "- Segments are **descriptive groups**, not causes — belonging to "
        "a segment does not cause the observed behaviour.",
        "- The validation below is an **association** between segment "
        "membership and a later 60-day outcome.",
        "- Cluster names are rule-derived from population medians "
        "(Recent/Lapsed × High/Low-value), never hand-tuned.",
        "",
        "## Frequency degeneracy (property of the data)",
        "",
        f"- {degeneracy['share_single_order']:.1%} of customers have "
        f"exactly ONE order before the snapshot "
        f"({degeneracy['customers_with_orders_ge_2']:,} have ≥ 2).",
        "- Quintile scores therefore collapse on F — fixed percentile "
        "bins keep ties identical instead of crashing:",
        "",
        "| F score | customers |",
        "|---|---|",
    ]
    for row in degeneracy["f_score_distribution"]:
        lines.append(f"| {row['score']} | {row['n']:,} |")
    lines += [
        "",
        "Consequence: **clusters are driven by recency and monetary "
        "value**; frequency contributes only the one-time/repeat split.",
        "",
        "## Choosing k",
        "",
        f"Seeded silhouette on a {payload['config']['silhouette_sample']:,}-row "
        f"subsample (the same rows score every k); ties resolve to the "
        "smaller k.",
        "",
        "| k | silhouette | Calinski-Harabasz | Davies-Bouldin | inertia |",
        "|---|---|---|---|---|",
    ]
    for row in payload["selection"]:
        marker = " ← chosen" if row["k"] == k else ""
        lines.append(
            f"| {row['k']} | {row['silhouette']:.4f} | "
            f"{row['calinski_harabasz']:.1f} | {row['davies_bouldin']:.4f} | "
            f"{row['inertia']:.1f} |{marker}"
        )
    lines += [
        "",
        f"**Chosen: k = {k}** — highest mean silhouette "
        f"({chosen['silhouette']:.4f}) under `{payload['selection_rule']}`.",
        "",
        "## Segments",
        "",
        "| # | Name | customers | share | median R (days) | median F | "
        "median M (BRL) | revenue share | repeat share |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for seg in payload["segments"]:
        lines.append(
            f"| {seg['segment']} | {seg['name']} | {seg['n']:,} | "
            f"{seg['share']:.1%} | {seg['median_recency_days']:.0f} | "
            f"{seg['median_frequency']:.0f} | "
            f"{seg['median_monetary_brl']:,.2f} | "
            f"{seg['revenue_share']:.1%} | {seg['repeat_share']:.1%} |"
        )

    validation = payload["validation"]
    test = validation["test"]
    # p == 0.0 means float underflow, never an exact zero (Task 4.2 fix)
    p_txt = "< 1e-300 (underflow)" if test["pvalue"] == 0 else f"{test['pvalue']:.4g}"
    lines += [
        "",
        "## Validation against the 60-day reorder outcome",
        "",
        "Task 4.3's label (same snapshot, same horizon) is used as an "
        "**external** check: do segments differ in who reorders?",
        "",
        "| # | customers | reorders | rate | 95% Wilson CI |",
        "|---|---|---|---|---|",
    ]
    for row in validation["per_segment"]:
        lines.append(
            f"| {row['segment']} | {row['n']:,} | {row['reorder_n']} | "
            f"{row['reorder_rate']:.2%} | [{row['ci_low']:.2%}, "
            f"{row['ci_high']:.2%}] |"
        )
    lines += [
        "",
        f"Overall: {validation['overall_reorder_n']} / "
        f"{validation['overall_n']:,} reorders "
        f"({validation['overall_rate']:.2%}).",
        "",
        f"- {test['test']} [{test['alternative']}]: statistic = "
        f"{test['statistic']:.4f}, p = {p_txt} → "
        f"{test['verdict']} at alpha = {test['alpha']}, "
        f"{test['effect_size_name']} = {test['effect_size']:.3f}",
        f"- Assumptions: {'; '.join(test['assumptions'])}",
        "- **Association, not a causal effect** — segments describe who "
        "reordered, they do not make anyone reorder.",
        "",
        "## Limitations",
        "",
    ]
    lines += [f"- {item}" for item in payload["limitations"]]
    lines.append("")

    md = "\n".join(lines)
    if re.search(r"\bnan\b", md, flags=re.IGNORECASE) or "None" in md:
        raise ValueError("report contains a literal nan/None — refusing to write")
    return md


# ------------------------------------------------------------------- CLI

def format_comparison(payload: dict[str, Any]) -> str:
    """Plain-text summary for the terminal / review evidence."""
    chosen = next(
        row for row in payload["selection"] if row["k"] == payload["chosen_k"]
    )
    lines = [
        f"RFM segmentation — snapshot {payload['snapshot']}, "
        f"n={payload['population']['customers']:,}, "
        f"chosen k={payload['chosen_k']} "
        f"(silhouette {chosen['silhouette']:.4f})",
        "",
        f"{'seg':>3}  {'name':<34} {'n':>7} {'share':>7} {'medR':>6} "
        f"{'medF':>5} {'medM':>10} {'rev%':>7} {'reorder%':>9}",
        "-" * 96,
    ]
    validation = {row["segment"]: row for row in payload["validation"]["per_segment"]}
    for seg in payload["segments"]:
        val = validation[seg["segment"]]
        lines.append(
            f"{seg['segment']:>3}  {seg['name']:<34} {seg['n']:>7,} "
            f"{seg['share']:>7.1%} {seg['median_recency_days']:>6.0f} "
            f"{seg['median_frequency']:>5.0f} "
            f"{seg['median_monetary_brl']:>10,.2f} "
            f"{seg['revenue_share']:>7.1%} {val['reorder_rate']:>9.2%}"
        )
    test = payload["validation"]["test"]
    p_txt = "< 1e-300 (underflow)" if test["pvalue"] == 0 else f"{test['pvalue']:.4g}"
    lines += [
        "",
        f"validation: {test['test']} p = {p_txt}, "
        f"{test['effect_size_name']} = {test['effect_size']:.3f} "
        f"-> {test['verdict']}; overall reorder "
        f"{payload['validation']['overall_rate']:.2%}",
    ]
    return "\n".join(lines)


def main() -> None:
    """CLI entry point: uv run python -m nexus.ml.rfm"""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    from nexus.db.connection import get_engine  # deferred: unit tests need no DB

    payload = run_rfm_task(get_engine())
    print()
    print(format_comparison(payload))


if __name__ == "__main__":
    main()
