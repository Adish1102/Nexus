"""Generate the NEXUS Power BI Project (pbip) as plain text.

The pbip folder (TMDL semantic model + PBIR report) is fully generated so it
stays diffable and testable. Regenerate with:

    uv run python powerbi/build_pbip.py

Task 6.8: the generator also flattens decisions/unified_recommendations.json
into powerbi/data/recommendations.csv + recommendation_metrics.csv, which the
`recommendations` / `recommendation_metrics` tables read through CSV
partitions (no database involved). The CSV paths baked into the generated M
are absolute - re-run this generator after moving the repository.

Validation (see powerbi/README.md): Gate A = powerbi-report-author validate,
Gate B = Tabular Editor 2 + tools/te-check.cs (mandatory before opening
Desktop after model edits), Gate C = Desktop open + screenshot.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import uuid
from pathlib import Path

from nexus.evaluation.model_reports import _load
from nexus.prescriptive.unified import (
    CAMPAIGN_FILE,
    INVENTORY_FILE,
    OUTPUT_NAME,
    RETENTION_FILE,
    classify_metrics,
    priority_band,
)

HERE = Path(__file__).resolve().parent
THEME_SRC = HERE / "assets" / "CY24SU10.json"

_NS = uuid.uuid5(uuid.NAMESPACE_URL, "https://nexus.local/powerbi")

PBIP = {
    "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
    "version": "1.0",
    "artifacts": [{"report": {"path": "nexus.Report"}}],
    "settings": {"enableAutoRecovery": True},
}

PBIR = {
    "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definitionProperties/2.0.0/schema.json",
    "version": "4.0",
    "datasetReference": {"byPath": {"path": "../nexus.SemanticModel"}},
}

PBISM = {
    "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/semanticModel/definitionProperties/1.0.0/schema.json",
    "version": "4.2",
}

VERSION_JSON = {
    "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/versionMetadata/1.0.0/schema.json",
    "version": "2.0.0",
}

REPORT_JSON = {
    "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/report/3.3.0/schema.json",
    "themeCollection": {
        "baseTheme": {
            "name": "CY24SU10",
            "reportVersionAtImport": {
                "visual": "1.8.97",
                "report": "2.0.97",
                "page": "1.3.97",
            },
            "type": "SharedResources",
        }
    },
    "resourcePackages": [
        {
            "name": "SharedResources",
            "type": "SharedResources",
            "items": [
                {
                    "name": "CY24SU10",
                    "path": "BaseThemes/CY24SU10.json",
                    "type": "BaseTheme",
                }
            ],
        }
    ],
    "settings": {
        "useStylableVisualContainerHeader": True,
        "defaultDrillFilterOtherVisuals": True,
        "allowChangeFilterTypes": True,
        "useEnhancedTooltips": True,
    },
}


def _guid(*parts: str) -> str:
    return str(uuid.uuid5(_NS, "/".join(parts)))


def _platform(kind: str, display: str) -> dict:
    return {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": kind, "displayName": display},
        "config": {
            "version": "2.0",
            "logicalId": _guid("platform", kind),
        },
    }


# ---------------------------------------------------------------------------
# Semantic model spec (columns mirror reporting.v_* views exactly)
# ---------------------------------------------------------------------------

TABLES: list[dict] = [
    {
        "name": "revenue_trends",
        "view": "v_revenue_trends",
        "summary": "Monthly revenue trends (reporting.v_revenue_trends)",
        "measures": [
            ("Total Revenue", "SUM('revenue_trends'[revenue])", "#,##0.00"),
            ("Total Orders", "SUM('revenue_trends'[n_orders])", "#,##0"),
            (
                "Average Order Value",
                "DIVIDE([Total Revenue], [Total Orders])",
                "#,##0.00",
            ),
            (
                "Revenue to Date",
                "MAX('revenue_trends'[cumulative_revenue])",
                "#,##0.00",
            ),
        ],
        "columns": [
            ("month", "dateTime", "yyyy-mm"),
            ("n_orders", "int64", "#,##0"),
            ("revenue", "decimal", "#,##0.00"),
            ("aov", "decimal", "#,##0.00"),
            ("mom_growth_pct", "decimal", "#,##0.00"),
            ("cumulative_revenue", "decimal", "#,##0.00"),
        ],
    },
    {
        "name": "customer_retention_cohorts",
        "view": "v_customer_retention_cohorts",
        "summary": "Monthly cohort retention (reporting.v_customer_retention_cohorts)",
        "measures": [
            (
                "Cohort Customers",
                "CALCULATE(SUM('customer_retention_cohorts'[cohort_size]), "
                "'customer_retention_cohorts'[months_since] = 0)",
                "#,##0",
            ),
        ],
        "columns": [
            ("cohort_month", "dateTime", "yyyy-mm"),
            ("cohort_size", "int64", "#,##0"),
            ("months_since", "int64", "0"),
            ("active_customers", "int64", "#,##0"),
            ("retention_pct", "decimal", "#,##0.00"),
        ],
    },
    {
        "name": "delivery_kpis_by_state",
        "view": "v_delivery_kpis_by_state",
        "summary": "Delivery KPIs by state incl. ALL row (reporting.v_delivery_kpis_by_state)",
        "measures": [
            (
                "Delivered Orders",
                'CALCULATE(SUM(\'delivery_kpis_by_state\'[delivered_orders]), '
                '\'delivery_kpis_by_state\'[customer_state] <> "ALL")',
                "#,##0",
            ),
            (
                "Late Orders",
                'CALCULATE(SUM(\'delivery_kpis_by_state\'[late_orders]), '
                '\'delivery_kpis_by_state\'[customer_state] <> "ALL")',
                "#,##0",
            ),
            (
                "Late Rate %",
                "DIVIDE([Late Orders], [Delivered Orders]) * 100",
                "0.00",
            ),
            (
                "Avg Delivery Days",
                'CALCULATE(AVERAGE(\'delivery_kpis_by_state\'[avg_days]), '
                '\'delivery_kpis_by_state\'[customer_state] = "ALL")',
                "0.00",
            ),
            (
                "Median Delivery Days",
                'CALCULATE(AVERAGE(\'delivery_kpis_by_state\'[median_days]), '
                '\'delivery_kpis_by_state\'[customer_state] = "ALL")',
                "0.00",
            ),
        ],
        "columns": [
            ("customer_state", "string", None),
            ("delivered_orders", "int64", "#,##0"),
            ("late_orders", "int64", "#,##0"),
            ("late_pct", "decimal", "0.00"),
            ("avg_days", "decimal", "0.00"),
            ("median_days", "decimal", "0.00"),
            ("p90_days", "decimal", "0.00"),
        ],
    },
    {
        "name": "monthly_csat",
        "view": "v_monthly_csat",
        "summary": "Monthly CSAT from reviews (reporting.v_monthly_csat)",
        "measures": [
            ("Average CSAT", "AVERAGE('monthly_csat'[avg_score])", "0.00"),
            ("Scored Orders", "SUM('monthly_csat'[n_scored_orders])", "#,##0"),
        ],
        "columns": [
            ("year", "int64", "0"),
            ("month", "int64", "0"),
            ("month_start", "dateTime", "yyyy-mm"),
            ("n_scored_orders", "int64", "#,##0"),
            ("avg_score", "decimal", "0.000"),
            ("detractor_pct", "decimal", "0.00"),
            ("promoter_pct", "decimal", "0.00"),
        ],
    },
    {
        "name": "seller_scorecard",
        "view": "v_seller_scorecard",
        "summary": "Per-seller scorecard (reporting.v_seller_scorecard)",
        "measures": [
            ("Seller Count", "COUNTROWS('seller_scorecard')", "#,##0"),
            (
                "Avg Seller Rating",
                "AVERAGE('seller_scorecard'[avg_review_score])",
                "0.00",
            ),
        ],
        "columns": [
            ("seller_id", "string", None),
            ("seller_state", "string", None),
            ("n_orders", "int64", "#,##0"),
            ("n_items", "int64", "#,##0"),
            ("revenue", "decimal", "#,##0.00"),
            ("avg_review_score", "decimal", "0.00"),
            ("revenue_rank", "int64", "0"),
            ("revenue_quintile", "int64", "0"),
        ],
    },
    {
        "name": "category_performance",
        "view": "v_category_performance",
        "summary": "Category performance + Pareto (reporting.v_category_performance)",
        "measures": [
            ("Category Count", "COUNTROWS('category_performance')", "#,##0"),
            (
                "Top Category Share %",
                "CALCULATE(MAX('category_performance'[pct_of_total]), "
                "'category_performance'[revenue_rank] = 1)",
                "0.00",
            ),
        ],
        "columns": [
            ("category", "string", None),
            ("revenue", "decimal", "#,##0.00"),
            ("n_items", "int64", "#,##0"),
            ("n_orders", "int64", "#,##0"),
            ("pct_of_total", "decimal", "0.00"),
            ("cumulative_pct", "decimal", "0.00"),
            ("revenue_rank", "int64", "0"),
        ],
    },
    # --- Task 6.8 Decision Center (CSV partitions, no database) ---
    {
        "name": "recommendations",
        "csv": True,
        "summary": (
            "Decision Center recommendations flattened from "
            "decisions/unified_recommendations.json (Task 6.8, CSV partition)"
        ),
        "measures": [
            ("Recommendation Count", "COUNTROWS('recommendations')", "#,##0"),
            (
                "High Priority Count",
                'CALCULATE([Recommendation Count], '
                "'recommendations'[priority_band] = \"high\")",
                "#,##0",
            ),
            (
                "Est. Benefit (BRL)",
                "SUM('recommendations'[expected_benefit_brl])",
                "#,##0.00",
            ),
        ],
        "columns": [
            ("recommendation_id", "string", None),
            ("source_engine", "string", None),
            ("recommendation_type", "string", None),
            ("entity_type", "string", None),
            ("entity_id", "string", None),
            ("source_rank", "int64", "#,##0"),
            ("priority_percentile", "decimal", "0.0000"),
            ("priority_band", "string", None),
            ("priority_basis", "string", None),
            ("segment_id", "int64", "0"),
            ("segment_name", "string", None),
            ("product_category", "string", None),
            ("expected_benefit_brl", "decimal", "#,##0.00"),
            ("cost_brl", "decimal", "#,##0.00"),
            ("revenue_at_risk_brl", "decimal", "#,##0.00"),
            ("list_size", "int64", "#,##0"),
            ("flags", "string", None),
            ("source_artefact", "string", None),
        ],
    },
    {
        "name": "recommendation_metrics",
        "csv": True,
        "summary": (
            "Long-format supporting metrics with declared provenance class "
            "(actual / model_prediction / estimated_outcome), Task 6.8"
        ),
        "measures": [
            ("Evidence Rows", "COUNTROWS('recommendation_metrics')", "#,##0"),
        ],
        "columns": [
            ("recommendation_id", "string", None),
            ("metric_name", "string", None),
            ("metric_class", "string", None),
            ("metric_value", "decimal", "0.######"),
            ("provenance", "string", None),
        ],
    },
]


# ---------------------------------------------------------------------------
# Recommendation CSV export (Task 6.8)
#
# build_pbip() flattens the unified artefact into two CSVs consumed by the
# tables above through CSV partitions: one wide row per recommendation
# (priority, business impact, target, filter dimensions) and one long row per
# numeric supporting metric carrying its declared provenance class. The class
# mapping itself lives in nexus.prescriptive.unified (single source shared
# with the static Decision Center export).
# ---------------------------------------------------------------------------

DECISIONS_DIR = HERE.parent / "decisions"

REC_COLUMNS = (
    "recommendation_id",
    "source_engine",
    "recommendation_type",
    "entity_type",
    "entity_id",
    "source_rank",
    "priority_percentile",
    "priority_band",
    "priority_basis",
    "segment_id",
    "segment_name",
    "product_category",
    "expected_benefit_brl",
    "cost_brl",
    "revenue_at_risk_brl",
    "list_size",
    "flags",
    "source_artefact",
)

ARTIFACT_BY_ENGINE = {
    "retention": RETENTION_FILE,
    "inventory": INVENTORY_FILE,
    "campaign": CAMPAIGN_FILE,
}


def _flat_row(rec: dict) -> list:
    """One CSV row per recommendation; empty string = null in Power Query."""
    prio = rec["priority"]
    metrics = rec["supporting_metrics"]
    target = rec["target_entity"]
    pct = prio["priority_percentile"]
    segment_id = metrics.get("segment_id")
    flags = metrics.get("flags") or {}
    return [
        rec["recommendation_id"],
        rec["source_engine"],
        rec["recommendation_type"],
        target["entity_type"],
        target["entity_id"],
        prio["source_rank"],
        "" if pct is None else pct,
        priority_band(pct),
        prio["source_basis"],
        "" if segment_id is None else segment_id,
        metrics.get("segment_name") or "",
        target["entity_id"] if target["entity_type"] == "product_category" else "",
        metrics.get("expected_benefit_brl", ""),
        metrics.get("cost_brl", ""),
        metrics.get("revenue_at_risk_brl", ""),
        metrics.get("list_size", ""),
        ";".join(sorted(k for k, v in flags.items() if v)),
        f"decisions/{ARTIFACT_BY_ENGINE[rec['source_engine']]}",
    ]


def export_recommendations_csv(data_dir: Path) -> dict:
    """Write recommendations.csv (wide) + recommendation_metrics.csv (long).

    Deterministic: source order, \n line endings, no timestamps. Refuses
    non-finite JSON constants (evidence rule). Returns row counts.
    """
    path = DECISIONS_DIR / OUTPUT_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing - run: uv run python -m nexus.prescriptive.unified"
        )
    records = _load(path)["recommendations"]

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    with (data_dir / "recommendations.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(REC_COLUMNS)
        for rec in records:
            writer.writerow(_flat_row(rec))

    metric_rows = 0
    with (data_dir / "recommendation_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "recommendation_id",
                "metric_name",
                "metric_class",
                "metric_value",
                "provenance",
            ]
        )
        for rec in records:
            for metric in classify_metrics(rec["supporting_metrics"]):
                writer.writerow(
                    [
                        rec["recommendation_id"],
                        metric["metric_name"],
                        metric["metric_class"],
                        metric["metric_value"],
                        metric["provenance"],
                    ]
                )
                metric_rows += 1

    return {
        "recommendation_rows": len(records),
        "metric_rows": metric_rows,
    }


# ---------------------------------------------------------------------------
# TMDL writers (tabs only, single-line measures, no // comments)
# ---------------------------------------------------------------------------


def _m_partition(view: str) -> list[str]:
    return [
        "\t\tsource =",
        "\t\t\t\tlet",
        '\t\t\t\t\t\tSource = PostgreSQL.Database("localhost", "nexus"),',
        f'\t\t\t\t\t\tv = Source{{[Schema="reporting",Item="{view}"]}}[Data]',
        "\t\t\t\tin",
        "\t\t\t\t\t\tv",
    ]


_M_TYPES = {
    "string": "type text",
    "int64": "Int64.Type",
    "decimal": "type number",
    "dateTime": "type datetime",
}


def _csv_partition(path: Path, columns: tuple) -> list[str]:
    """CSV partition M for data/<table>.csv (Task 6.8, no database).

    Csv.Document yields null for empty fields, so blank CSV cells become
    nulls before the type transform. Encoding 65001 = UTF-8 (segment names
    and provenance text are non-ASCII).
    """
    typed = ", ".join(
        f'{{"{name}", {_M_TYPES[dtype]}}}' for name, dtype, _fmt in columns
    )
    return [
        "\t\tsource =",
        "\t\t\t\tlet",
        (
            f'\t\t\t\t\t\tSource = Csv.Document(File.Contents("{path.as_posix()}"),'
            f'[Delimiter=",", Columns={len(columns)}, Encoding=65001, '
            "QuoteStyle=QuoteStyle.Csv]),"
        ),
        "\t\t\t\t\t\tPromoted = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),",
        f"\t\t\t\t\t\tTyped = Table.TransformColumnTypes(Promoted, {{{typed}}})",
        "\t\t\t\tin",
        "\t\t\t\t\t\tTyped",
    ]


def _table_tmdl(t: dict, data_dir: Path) -> str:
    lines = [
        f"/// {t['summary']}",
        f"table {t['name']}",
        f"\tlineageTag: {_guid('table', t['name'])}",
        "",
    ]
    for name, expr, fmt in t["measures"]:
        lines += [
            f"\tmeasure '{name}' = {expr}",
            f"\t\tformatString: {fmt}",
            f"\t\tlineageTag: {_guid('measure', t['name'], name)}",
            "",
        ]
    for name, dtype, fmt in t["columns"]:
        lines += [f"\tcolumn {name}", f"\t\tdataType: {dtype}"]
        if fmt:
            lines.append(f"\t\tformatString: {fmt}")
        lines += [
            f"\t\tlineageTag: {_guid('column', t['name'], name)}",
            "\t\tsummarizeBy: none",
            f"\t\tsourceColumn: {name}",
            "",
        ]
    lines += [f"\tpartition {t['name']} = m", "\t\tmode: import"]
    if t.get("csv"):
        lines += _csv_partition(data_dir / f"{t['name']}.csv", t["columns"])
    else:
        lines += _m_partition(t["view"])
    return "\n".join(lines) + "\n"


def _database_tmdl() -> str:
    return "database\n\tcompatibilityLevel: 1567\n"


def _model_tmdl() -> str:
    lines = [
        "model Model",
        "\tculture: en-US",
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
        "\tsourceQueryCulture: en-US",
        "",
    ]
    for t in sorted(TABLES, key=lambda x: x["name"]):
        lines.append(f"ref table {t['name']}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# PBIR visual builders
# ---------------------------------------------------------------------------


def _lit(value: str) -> dict:
    return {"expr": {"Literal": {"Value": value}}}


def _col(entity: str, prop: str) -> dict:
    return {
        "Column": {
            "Expression": {"SourceRef": {"Entity": entity}},
            "Property": prop,
        }
    }


def _measure(entity: str, prop: str) -> dict:
    return {
        "Measure": {
            "Expression": {"SourceRef": {"Entity": entity}},
            "Property": prop,
        }
    }


def _agg(entity: str, prop: str, fn: int = 0) -> dict:
    return {
        "Aggregation": {
            "Expression": _col(entity, prop),
            "Function": fn,
        }
    }


def _proj(
    field: dict,
    query_ref: str,
    native: str | None = None,
    active: bool | None = None,
) -> dict:
    p: dict = {"field": field, "queryRef": query_ref}
    if native is not None:
        p["nativeQueryRef"] = native
        p["displayName"] = native
    if active is not None:
        p["active"] = active
    return p


def _sort(field: dict, direction: str) -> dict:
    return {
        "sort": [{"field": field, "direction": direction}],
        "isDefaultSort": True,
    }


def _title(text: str) -> dict:
    return {
        "visualContainerObjects": {
            "title": [
                {
                    "properties": {
                        "show": _lit("true"),
                        "text": _lit(f"'{text}'"),
                    }
                }
            ]
        }
    }


def _visual(
    name: str,
    visual_type: str,
    x: float,
    y: float,
    w: float,
    h: float,
    tab: int,
    query_state: dict,
    query_extra: dict | None = None,
    title: str | None = None,
    objects: dict | None = None,
) -> dict:
    query: dict = {"queryState": query_state}
    if query_extra:
        query.update(query_extra)
    visual: dict = {
        "visualType": visual_type,
        "query": query,
        "drillFilterOtherVisuals": True,
    }
    if title:
        visual.update(_title(title))
    if objects:
        visual["objects"] = objects
    return {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.0.0/schema.json",
        "name": name,
        "position": {
            "x": x,
            "y": y,
            "z": tab,
            "height": h,
            "width": w,
            "tabOrder": tab,
        },
        "visual": visual,
    }


def _card(
    name: str,
    x: float,
    y: float,
    entity: str,
    measure: str,
    label: str,
    tab: int,
    w: float = 296,
    h: float = 96,
) -> dict:
    return _visual(
        name,
        "card",
        x,
        y,
        w,
        h,
        tab,
        {
            "Values": {
                "projections": [
                    _proj(
                        _measure(entity, measure),
                        f"{entity}.{measure}",
                        native=label,
                    )
                ]
            }
        },
    )


def _line_chart(
    name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    tab: int,
    entity: str,
    category: str,
    cat_label: str,
    y_entity: str,
    y_measure: str,
    title: str,
) -> dict:
    return _visual(
        name,
        "lineChart",
        x,
        y,
        w,
        h,
        tab,
        {
            "Category": {
                "projections": [
                    _proj(
                        _col(entity, category),
                        f"{entity}.{category}",
                        native=cat_label,
                        active=True,
                    )
                ]
            },
            "Y": {
                "projections": [
                    _proj(
                        _measure(y_entity, y_measure),
                        f"{y_entity}.{y_measure}",
                        native=y_measure,
                    )
                ]
            },
        },
        query_extra={"sortDefinition": _sort(_col(entity, category), "Ascending")},
        title=title,
    )


def _bar_chart(
    name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    tab: int,
    entity: str,
    category: str,
    cat_label: str,
    y_entity: str,
    y_measure: str,
    title: str,
    sort_by: str,
) -> dict:
    if sort_by == "measure":
        sort = _sort(_measure(y_entity, y_measure), "Descending")
    else:
        sort = _sort(_col(entity, category), "Ascending")
    return _visual(
        name,
        "barChart",
        x,
        y,
        w,
        h,
        tab,
        {
            "Category": {
                "projections": [
                    _proj(
                        _col(entity, category),
                        f"{entity}.{category}",
                        native=cat_label,
                        active=True,
                    )
                ]
            },
            "Y": {
                "projections": [
                    _proj(
                        _measure(y_entity, y_measure),
                        f"{y_entity}.{y_measure}",
                        native=y_measure,
                    )
                ]
            },
        },
        query_extra={"sortDefinition": sort},
        title=title,
    )


def _table(
    name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    tab: int,
    entity: str,
    cols: list[tuple[str, str]],
    title: str,
    sort_prop: str,
    sort_dir: str,
) -> dict:
    return _visual(
        name,
        "tableEx",
        x,
        y,
        w,
        h,
        tab,
        {
            "Values": {
                "projections": [
                    _proj(_col(entity, p), f"{entity}.{p}", native=hdr)
                    for p, hdr in cols
                ]
            }
        },
        query_extra={
            "sortDefinition": _sort(_col(entity, sort_prop), sort_dir)
        },
        title=title,
    )


def _slicer(
    name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    tab: int,
    entity: str,
    column: str,
    label: str,
) -> dict:
    """Single-field dropdown slicer (Task 6.8).

    Role is `Values` (the only role the slicer visual accepts), the slicer
    draws its own field header from nativeQueryRef, and mode is an explicit
    Dropdown so Gate A's slicer sizing rules apply: h >= 48 selector floor,
    h >= 76 with the default header shown.
    """
    return _visual(
        name,
        "slicer",
        x,
        y,
        w,
        h,
        tab,
        {
            "Values": {
                "projections": [
                    _proj(
                        _col(entity, column),
                        f"{entity}.{column}",
                        native=label,
                        active=True,
                    )
                ]
            }
        },
        query_extra=None,
        title=None,
        objects={
            "data": [{"properties": {"mode": _lit("'Dropdown'")}}],
        },
    )


def _matrix(
    name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    tab: int,
    entity: str,
    row: tuple[str, str],
    col: tuple[str, str],
    value: tuple[str, str],
    title: str,
) -> dict:
    row_prop, row_hdr = row
    col_prop, col_hdr = col
    val_prop, val_hdr = value
    return _visual(
        name,
        "pivotTable",
        x,
        y,
        w,
        h,
        tab,
        {
            "Rows": {
                "projections": [
                    _proj(
                        _col(entity, row_prop),
                        f"{entity}.{row_prop}",
                        native=row_hdr,
                        active=True,
                    )
                ]
            },
            "Columns": {
                "projections": [
                    _proj(
                        _col(entity, col_prop),
                        f"{entity}.{col_prop}",
                        native=col_hdr,
                    )
                ]
            },
            "Values": {
                "projections": [
                    _proj(
                        _agg(entity, val_prop),
                        f"Sum({entity}.{val_prop})",
                        native=val_hdr,
                    )
                ]
            },
        },
        title=title,
    )


# ---------------------------------------------------------------------------
# Report pages
# ---------------------------------------------------------------------------

PAGES: list[dict] = [
    {
        "name": "executive_overview",
        "displayName": "Executive Overview",
        "visuals": [
            _card(
                "card_total_revenue", 24, 24, "revenue_trends", "Total Revenue",
                "Total Revenue (BRL)", 1000,
            ),
            _card(
                "card_total_orders", 336, 24, "revenue_trends", "Total Orders",
                "Total Orders", 2000,
            ),
            _card(
                "card_aov", 648, 24, "revenue_trends", "Average Order Value",
                "Avg Order Value (BRL)", 3000,
            ),
            _card(
                "card_rev_to_date", 960, 24, "revenue_trends", "Revenue to Date",
                "Revenue to Date (BRL)", 4000,
            ),
            _line_chart(
                "line_revenue", 24, 144, 856, 552, 5000,
                entity="revenue_trends", category="month", cat_label="Month",
                y_entity="revenue_trends", y_measure="Total Revenue",
                title="Monthly Revenue (BRL)",
            ),
            _table(
                "table_monthly", 904, 144, 352, 552, 6000,
                entity="revenue_trends",
                cols=[
                    ("month", "Month"),
                    ("n_orders", "Orders"),
                    ("revenue", "Revenue"),
                    ("mom_growth_pct", "MoM %"),
                    ("cumulative_revenue", "Cumulative"),
                ],
                title="Monthly Detail",
                sort_prop="month",
                sort_dir="Ascending",
            ),
        ],
    },
    {
        "name": "customers_retention",
        "displayName": "Customers & Retention",
        "visuals": [
            _matrix(
                "matrix_cohorts", 24, 24, 856, 672, 1000,
                entity="customer_retention_cohorts",
                row=("cohort_month", "Cohort"),
                col=("months_since", "Months Since"),
                value=("retention_pct", "Retention %"),
                title="Cohort Retention %",
            ),
            _card(
                "card_avg_csat", 904, 24, "monthly_csat", "Average CSAT",
                "Avg CSAT (1-5)", 2000, w=352,
            ),
            _card(
                "card_scored_orders", 904, 136, "monthly_csat", "Scored Orders",
                "Scored Orders", 3000, w=352,
            ),
            _card(
                "card_cohort_customers", 904, 248,
                "customer_retention_cohorts", "Cohort Customers",
                "Cohort Customers", 4000, w=352,
            ),
            _line_chart(
                "line_csat", 904, 360, 352, 336, 5000,
                entity="monthly_csat", category="month_start", cat_label="Month",
                y_entity="monthly_csat", y_measure="Average CSAT",
                title="Monthly Avg Score",
            ),
        ],
    },
    {
        "name": "delivery_logistics",
        "displayName": "Delivery & Logistics",
        "visuals": [
            _card(
                "card_late_rate", 24, 24, "delivery_kpis_by_state",
                "Late Rate %", "Late Rate %", 1000,
            ),
            _card(
                "card_delivered", 336, 24, "delivery_kpis_by_state",
                "Delivered Orders", "Delivered Orders", 2000,
            ),
            _card(
                "card_avg_days", 648, 24, "delivery_kpis_by_state",
                "Avg Delivery Days", "Avg Delivery Days", 3000,
            ),
            _card(
                "card_median_days", 960, 24, "delivery_kpis_by_state",
                "Median Delivery Days", "Median Delivery Days", 4000,
            ),
            _bar_chart(
                "bar_late_state", 24, 144, 616, 552, 5000,
                entity="delivery_kpis_by_state", category="customer_state",
                cat_label="State", y_entity="delivery_kpis_by_state",
                y_measure="Late Rate %", title="Late Rate % by State",
                sort_by="measure",
            ),
            _table(
                "table_state_kpis", 664, 144, 592, 552, 6000,
                entity="delivery_kpis_by_state",
                cols=[
                    ("customer_state", "State"),
                    ("delivered_orders", "Delivered"),
                    ("late_orders", "Late"),
                    ("late_pct", "Late %"),
                    ("avg_days", "Avg Days"),
                    ("median_days", "Median"),
                    ("p90_days", "P90"),
                ],
                title="Delivery KPIs by State",
                sort_prop="late_pct",
                sort_dir="Descending",
            ),
        ],
    },
    {
        "name": "sellers_categories",
        "displayName": "Sellers & Categories",
        "visuals": [
            _card(
                "card_sellers", 24, 24, "seller_scorecard", "Seller Count",
                "Sellers", 1000,
            ),
            _card(
                "card_categories", 336, 24, "category_performance",
                "Category Count", "Categories", 2000,
            ),
            _card(
                "card_top_share", 648, 24, "category_performance",
                "Top Category Share %", "Top Category Share %", 3000,
            ),
            _card(
                "card_seller_rating", 960, 24, "seller_scorecard",
                "Avg Seller Rating", "Avg Seller Rating", 4000,
            ),
            _bar_chart(
                "bar_quintile", 24, 144, 400, 552, 5000,
                entity="seller_scorecard", category="revenue_quintile",
                cat_label="Quintile", y_entity="seller_scorecard",
                y_measure="Seller Count", title="Sellers per Revenue Quintile",
                sort_by="category",
            ),
            _table(
                "table_top_categories", 448, 144, 392, 552, 6000,
                entity="category_performance",
                cols=[
                    ("revenue_rank", "Rank"),
                    ("category", "Category"),
                    ("revenue", "Revenue"),
                    ("pct_of_total", "Share %"),
                    ("cumulative_pct", "Cum %"),
                ],
                title="Top Categories by Revenue",
                sort_prop="revenue_rank",
                sort_dir="Ascending",
            ),
            _table(
                "table_top_sellers", 864, 144, 392, 552, 7000,
                entity="seller_scorecard",
                cols=[
                    ("revenue_rank", "Rank"),
                    ("seller_id", "Seller"),
                    ("seller_state", "State"),
                    ("n_orders", "Orders"),
                    ("revenue", "Revenue"),
                    ("avg_review_score", "Rating"),
                ],
                title="Top Sellers by Revenue",
                sort_prop="revenue_rank",
                sort_dir="Ascending",
            ),
        ],
    },
    {
        "name": "decision_center",
        "displayName": "Decision Center",
        "visuals": [
            _card(
                "dc_card_total", 24, 24, "recommendations",
                "Recommendation Count", "Recommendations", 1000,
            ),
            _card(
                "dc_card_high", 336, 24, "recommendations",
                "High Priority Count", "High Priority", 2000,
            ),
            _card(
                "dc_card_benefit", 648, 24, "recommendations",
                "Est. Benefit (BRL)", "Est. Benefit (BRL)", 3000,
            ),
            _card(
                "dc_card_evidence", 960, 24, "recommendation_metrics",
                "Evidence Rows", "Evidence Rows", 4000,
            ),
            # filter row: five dropdown slicers, h=76 = Gate A full-height
            # floor for a default-shown header (28 + 32 + 8 + 8)
            _slicer(
                "dc_sl_engine", 24, 144, 240, 76, 5000,
                "recommendations", "source_engine", "Engine",
            ),
            _slicer(
                "dc_sl_type", 272, 144, 240, 76, 5001,
                "recommendations", "recommendation_type", "Action",
            ),
            _slicer(
                "dc_sl_segment", 520, 144, 240, 76, 5002,
                "recommendations", "segment_name", "Segment",
            ),
            _slicer(
                "dc_sl_product", 768, 144, 240, 76, 5003,
                "recommendations", "product_category", "Product",
            ),
            _slicer(
                "dc_sl_priority", 1016, 144, 240, 76, 5004,
                "recommendations", "priority_band", "Priority",
            ),
            _bar_chart(
                "dc_bar_engine", 24, 248, 392, 200, 6000,
                entity="recommendations", category="source_engine",
                cat_label="Engine", y_entity="recommendations",
                y_measure="Recommendation Count",
                title="Recommendations by Engine", sort_by="category",
            ),
            _bar_chart(
                "dc_bar_type", 440, 248, 392, 200, 6001,
                entity="recommendations", category="recommendation_type",
                cat_label="Action", y_entity="recommendations",
                y_measure="Recommendation Count",
                title="Recommendations by Action", sort_by="measure",
            ),
            _bar_chart(
                "dc_bar_class", 856, 248, 400, 200, 6002,
                entity="recommendation_metrics", category="metric_class",
                cat_label="Metric Class", y_entity="recommendation_metrics",
                y_measure="Evidence Rows",
                title="Evidence Rows by Class (actual / model / estimated)",
                sort_by="category",
            ),
            _table(
                "dc_table_recs", 24, 472, 1232, 224, 7000,
                entity="recommendations",
                cols=[
                    ("priority_band", "Priority"),
                    ("source_engine", "Engine"),
                    ("recommendation_type", "Action"),
                    ("entity_id", "Target"),
                    ("source_rank", "Rank"),
                    ("expected_benefit_brl", "Est. Benefit"),
                    ("revenue_at_risk_brl", "Rev. at Risk"),
                ],
                title="Recommendations (slicers filter this page)",
                sort_prop="source_rank",
                sort_dir="Ascending",
            ),
        ],
    },
]


# ---------------------------------------------------------------------------
# Writers / self-check
# ---------------------------------------------------------------------------


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def build_pbip(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("nexus.SemanticModel", "nexus.Report"):
        target = out_dir / sub
        if target.exists():
            shutil.rmtree(target)

    written = 0

    _write_json(out_dir / "nexus.pbip", PBIP)
    written += 1

    # --- semantic model ---
    sm = out_dir / "nexus.SemanticModel"
    _write_json(sm / "definition.pbism", PBISM)
    _write_json(sm / ".platform", _platform("SemanticModel", "NEXUS Semantic Model"))
    _write_text(sm / "definition" / "database.tmdl", _database_tmdl())
    _write_text(sm / "definition" / "model.tmdl", _model_tmdl())
    data_dir = out_dir / "data"
    csv_stats = export_recommendations_csv(data_dir)
    for t in TABLES:
        _write_text(
            sm / "definition" / "tables" / f"{t['name']}.tmdl",
            _table_tmdl(t, data_dir),
        )
    written += 3 + len(TABLES) + 2

    # --- report ---
    rp = out_dir / "nexus.Report"
    _write_json(rp / "definition.pbir", PBIR)
    _write_json(rp / ".platform", _platform("Report", "NEXUS"))
    theme_dst = (
        rp / "StaticResources" / "SharedResources" / "BaseThemes" / "CY24SU10.json"
    )
    theme_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(THEME_SRC, theme_dst)
    written += 3

    _write_json(rp / "definition" / "version.json", VERSION_JSON)
    _write_json(rp / "definition" / "report.json", REPORT_JSON)
    _write_json(
        rp / "definition" / "pages" / "pages.json",
        {
            "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/pagesMetadata/1.0.0/schema.json",
            "pageOrder": [p["name"] for p in PAGES],
            "activePageName": PAGES[0]["name"],
        },
    )
    written += 3

    visual_count = 0
    for page in PAGES:
        page_dir = rp / "definition" / "pages" / page["name"]
        _write_json(
            page_dir / "page.json",
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/1.4.0/schema.json",
                "name": page["name"],
                "displayName": page["displayName"],
                "displayOption": "FitToPage",
                "height": 720,
                "width": 1280,
            },
        )
        written += 1
        for vis in page["visuals"]:
            _write_json(
                page_dir / "visuals" / vis["name"] / "visual.json",
                vis,
            )
            written += 1
            visual_count += 1

    stats = _self_check(out_dir)
    stats["files"] = written
    stats["visuals"] = visual_count
    stats.update(csv_stats)
    return stats


def _self_check(root: Path) -> dict:
    json_files = list(root.rglob("*.json"))
    for p in json_files:
        json.loads(p.read_text(encoding="utf-8"))

    measure_names: list[str] = []
    tmdl_files = list((root / "nexus.SemanticModel").rglob("*.tmdl"))
    for p in tmdl_files:
        text = p.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            if line.startswith(" "):
                raise AssertionError(f"space indent {p}:{i}: {line!r}")
            body = line.lstrip("\t")
            if body.startswith("//") and not body.startswith("///"):
                raise AssertionError(f"comment {p}:{i}: {line!r}")
        measure_names += re.findall(r"^\tmeasure '([^']+)' = ", text, re.M)
        measure_names += re.findall(r"^\tmeasure ([^ '=\n]+) = ", text, re.M)

    lowered = [m.lower() for m in measure_names]
    if len(set(lowered)) != len(lowered):
        dupes = sorted({m for m in lowered if lowered.count(m) > 1})
        raise AssertionError(f"duplicate measure names: {dupes}")

    return {
        "json_files": len(json_files),
        "tmdl_files": len(tmdl_files),
        "measures": len(measure_names),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE,
        help="output directory (default: powerbi/ next to this script)",
    )
    args = parser.parse_args()
    stats = build_pbip(args.out)
    print(
        "pbip built: {files} files, {json_files} json, {tmdl_files} tmdl, "
        "{measures} measures, {visuals} visuals, "
        "{recommendation_rows} recommendation rows, {metric_rows} metric rows"
        .format(**stats)
    )


if __name__ == "__main__":
    main()
