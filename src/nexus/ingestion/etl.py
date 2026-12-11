"""NEXUS ETL orchestrator: raw -> staging -> analytics.

Run:       uv run python -m nexus.ingestion.etl
One layer: uv run python -m nexus.ingestion.etl --layer staging
           (upstream layers must already be loaded)

Rerunnable: each layer truncates its own targets before loading.
Fails fast on any row-count mismatch against observed Phase 1 facts.
Every run is audited in ops.etl_runs (running -> success | failed).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any

from sqlalchemy import Engine, text

from nexus.db.connection import get_engine
from nexus.ingestion.etl_analytics import load_analytics
from nexus.ingestion.etl_raw import load_raw
from nexus.ingestion.etl_staging import load_staging

logger = logging.getLogger("nexus.etl")

LAYER_ORDER: tuple[str, ...] = ("raw", "staging", "analytics")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI parsing (kept pure for unit tests)."""
    parser = argparse.ArgumentParser(
        prog="nexus.etl",
        description="NEXUS ETL: raw -> staging -> analytics (row-count asserted)",
    )
    parser.add_argument(
        "--layer",
        choices=[*LAYER_ORDER, "all"],
        default="all",
        help="run one layer only (default: all, in order)",
    )
    return parser.parse_args(argv)


def _start_run(engine: Engine, layers: list[str]) -> int:
    with engine.begin() as conn:
        run_id = conn.execute(
            text(
                "INSERT INTO ops.etl_runs (status, layers) "
                "VALUES ('running', :layers) RETURNING run_id"
            ),
            {"layers": layers},
        ).scalar()
    return int(run_id)


def _finish_run(
    engine: Engine,
    run_id: int,
    status: str,
    counts: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    """Best-effort finish: never mask the original pipeline exception."""
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE ops.etl_runs
                    SET status = :status,
                        finished_at = now(),
                        counts = CAST(:counts AS jsonb),
                        error = :error
                    WHERE run_id = :run_id
                    """
                ),
                {
                    "status": status,
                    "counts": json.dumps(counts) if counts else None,
                    "error": error,
                    "run_id": run_id,
                },
            )
    except Exception:  # noqa: BLE001 - audit failure must not hide root cause
        logger.exception("failed to write run log for run_id=%s", run_id)


def run_pipeline(
    engine: Engine | None = None, layers: list[str] | None = None
) -> dict[str, dict[str, int]]:
    """Execute requested layers (default: all, in order); audit to ops.etl_runs."""
    eng = engine if engine is not None else get_engine()
    requested = list(layers) if layers else list(LAYER_ORDER)
    unknown = [ly for ly in requested if ly not in LAYER_ORDER]
    if unknown:
        raise ValueError(f"unknown layers: {unknown}")

    run_id = _start_run(eng, requested)
    logger.info(
        "ETL run %s starting (layers=%s, database=%s)",
        run_id, requested, eng.url.database,
    )

    counts: dict[str, dict[str, int]] = {}
    try:
        for layer in requested:
            # runtime lookup so tests can monkeypatch individual loaders
            loader = {
                "raw": load_raw,
                "staging": load_staging,
                "analytics": load_analytics,
            }[layer]
            counts[layer] = loader(eng)
            logger.info("layer %s complete: %s tables", layer, len(counts[layer]))
    except Exception as exc:
        _finish_run(
            eng, run_id, "failed", counts, f"{type(exc).__name__}: {exc}"
        )
        logger.error("ETL run %s FAILED: %s", run_id, exc)
        raise

    _finish_run(eng, run_id, "success", counts, None)
    logger.info("ETL run %s complete — all row-count assertions passed", run_id)
    return counts


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=os.environ.get("NEXUS_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    layers = None if args.layer == "all" else [args.layer]
    try:
        counts = run_pipeline(layers=layers)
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
