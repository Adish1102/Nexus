"""NEXUS ETL orchestrator: raw -> staging -> analytics.

Run:  uv run python -m nexus.ingestion.etl
Rerunnable: each layer truncates its own targets before loading.
Fails fast on any row-count mismatch against observed Phase 1 facts.
"""

from __future__ import annotations

import logging
import os
import sys

from sqlalchemy import Engine

from nexus.db.connection import get_engine
from nexus.ingestion.etl_analytics import load_analytics
from nexus.ingestion.etl_raw import load_raw
from nexus.ingestion.etl_staging import load_staging

logger = logging.getLogger("nexus.etl")


def run_pipeline(engine: Engine | None = None) -> dict[str, dict[str, int]]:
    """Execute all three layers; return per-layer row counts."""
    eng = engine if engine is not None else get_engine()
    logger.info("ETL starting (database: %s)", eng.url.database)

    raw_counts = load_raw(eng)
    logger.info("layer raw complete: %s tables", len(raw_counts))

    staging_counts = load_staging(eng)
    logger.info("layer staging complete: %s tables", len(staging_counts))

    analytics_counts = load_analytics(eng)
    logger.info("layer analytics complete: %s tables", len(analytics_counts))

    logger.info("ETL complete — all row-count assertions passed")
    return {
        "raw": raw_counts,
        "staging": staging_counts,
        "analytics": analytics_counts,
    }


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("NEXUS_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    try:
        counts = run_pipeline()
    except Exception:
        logger.exception("ETL FAILED")
        return 1
    print("\n=== ETL summary (rows loaded) ===")
    for layer, tables in counts.items():
        total = sum(tables.values())
        print(f"  {layer:9s} {len(tables)} tables  {total:,} rows total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
