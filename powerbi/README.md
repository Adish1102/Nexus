# NEXUS — Power BI Dashboards (PBIP)

Text-based Power BI Project: 4 dashboard pages over the NEXUS `reporting.*`
views. Everything except the theme file is **generated** by `build_pbip.py` —
do not hand-edit `nexus.pbip`, `nexus.SemanticModel/`, or `nexus.Report/`;
edit the generator and re-run it.

## Prerequisites

- PostgreSQL running with the reporting views deployed:

  ```powershell
  uv run python -m nexus.analytics.deploy_views
  ```

- Power BI Desktop (Microsoft Store install is fine)

## Open

Double-click `nexus.pbip` (or Power BI Desktop → File → Open → select the
`nexus.pbip` file).

## First refresh (once per machine)

PBIP ships **without data** — visuals are blank until you refresh once:

1. When Power BI asks for the PostgreSQL `localhost` / `nexus` credentials,
   use the login from the repo `.env` file (see `.env.example` for the
   variable names). Nothing is stored inside this project.
2. **Home → Refresh**.
3. Verify the four pages:

   | Page | What you should see |
   |---|---|
   | Executive Overview | 4 KPI cards, monthly revenue line, monthly detail table |
   | Customers & Retention | cohort retention matrix, 3 CSAT cards, monthly CSAT line |
   | Delivery & Logistics | 4 delivery cards, late-rate bar by state, state KPI table |
   | Sellers & Categories | 4 seller/category cards, quintile bar, top categories + sellers tables |

4. **Ctrl+S** to save — this persists the local data cache
   (`nexus.SemanticModel/.pbi/`) so the next open is instant.

Expected spot checks: Total Revenue ≈ 15,843,553.24 BRL · Total Orders
96,476 · Late Rate % ≈ 8.11 · Seller Count 3,095 · Category Count 73 ·
peak month 2017-11.

## Troubleshooting

- **Blank visuals / banner "Some of the tables have incomplete or no data"**
  — no cache yet: run *First refresh* above. Credentials are entered once and
  stored by Power BI Desktop, never by this project.
- **Bridge error "Host is not ready to accept operations" after an external
  refresh attempt** (Tabular Editor / XMLA-triggered refresh hangs because no
  UI is available to prompt for database credentials): close Power BI Desktop
  and reopen `nexus.pbip`, then refresh from the Desktop UI
  (Home → Refresh). The bridge recovers on reopen.

## Regenerate

```powershell
uv run python powerbi/build_pbip.py
```

Rewrites the project from `build_pbip.py` (deterministic output). This
discards the local data cache — refresh again afterwards.

## Validation gates (development)

Run these after changing `build_pbip.py`, before handing off:

| Gate | Command | Pass means |
|---|---|---|
| A — PBIR schema | `powerbi-report-author validate <repo>\powerbi --pretty` | `"result": "succeeded"` |
| B — model/TMDL (**mandatory before opening Desktop after model edits**) | `TabularEditor.exe <repo>\powerbi\nexus.SemanticModel\definition -S <repo>\powerbi\tools\te-check.cs -A` | script prints `PASSED`, BPA clean |
| C — Desktop smoke | open `nexus.pbip`, screenshot pages | no error dialog, layout renders |

`tools/te-check.cs` checks: TMDL loads, non-empty measures, unique measure
names (case-insensitive), measure dependency cycles.

## Layout

```
powerbi/
├── nexus.pbip                    # project entry point
├── nexus.SemanticModel/          # TMDL: 6 tables, 16 DAX measures,
│   └── definition/               #   PostgreSQL M partitions (no credentials)
├── nexus.Report/                 # PBIR: 4 pages, 24 visuals, CY24SU10 theme
├── build_pbip.py                 # generator (single source of truth)
├── assets/CY24SU10.json          # base theme source
└── tools/te-check.cs             # Gate B script
```

Model shape: one table per reporting view (`v_revenue_trends`,
`v_customer_retention_cohorts`, `v_delivery_kpis_by_state`, `v_monthly_csat`,
`v_seller_scorecard`, `v_category_performance`) — pre-aggregated star-free
views, so the model has **no relationships**; every visual binds to a single
table.
