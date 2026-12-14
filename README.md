# NEXUS — Enterprise Decision Intelligence Platform

An integrated business intelligence and decision-support platform for an e-commerce business, built on the Brazilian E-Commerce Public Dataset by Olist.

## Purpose

NEXUS transforms raw business data into actionable insights across four fundamental business questions:

1. **What happened?** — Descriptive analytics, SQL analytics, Power BI dashboards
2. **Why did it happen?** — Statistical analysis, diagnostic SQL, knowledge graphs
3. **What is likely to happen?** — Predictive ML (churn, forecasting, CLV)
4. **What should the business do next?** — Prescriptive analytics, decision engine, AI business analyst

## Technology Stack

| Layer | Technologies |
|---|---|
| Languages | Python 3.11, SQL, TypeScript |
| Data Engineering | Pandas, NumPy, SQLAlchemy, PostgreSQL, Apache Airflow |
| Data Science | SciPy, Statsmodels, Scikit-learn, XGBoost, LightGBM, SHAP |
| Business Intelligence | Microsoft Power BI, DAX, Excel |
| Backend | FastAPI, Pydantic |
| Frontend | React, TypeScript |
| AI | LangGraph, LLM API, RAG, Text-to-SQL, pgvector |
| Graph Database | Neo4j |
| MLOps | MLflow, Evidently |
| Infrastructure | Docker, Docker Compose, Git, GitHub, AWS |
| Testing | Pytest, API integration tests, data validation tests |

## Project Phases

- **Phase 0:** Project planning and environment setup *(current)*
- **Phase 1:** Dataset understanding and EDA
- **Phase 2:** PostgreSQL schema and ETL pipelines
- **Phase 3:** SQL analytics and Power BI dashboards
- **Phase 4:** Machine learning and statistical analysis
- **Phase 5:** Explainability and model tracking
- **Phase 6:** Prescriptive analytics and optimization
- **Phase 7:** FastAPI backend and React frontend
- **Phase 8:** RAG, Text-to-SQL and LangGraph
- **Phase 9:** Neo4j knowledge graph
- **Phase 10:** Testing, deployment and monitoring
- **Phase 11:** Documentation and final demonstration

## Quick Start

```bash
# Prerequisites: uv, Git, PostgreSQL 18, Docker (optional for now)

uv python install 3.11
uv sync
cp .env.example .env   # then edit with your local settings
```

Detailed setup instructions will be expanded in later phases.

## Project Status

See [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for the live development tracker, and [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) for ADRs.

## Important Limitations

- The Olist dataset is historical (2016–2018). All findings are retrospective.
- The M5 Walmart forecasting dataset (if used) is a **separate extension** and is never merged with Olist data.
- No analytical findings, model metrics, or business impacts are fabricated — all results come from actual experiments.

## License

Dataset: Brazilian E-Commerce Public Dataset by Olist (Kaggle). Platform code: to be determined.
