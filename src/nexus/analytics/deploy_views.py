"""Create reporting.* views from the documented sql/analytics/*.sql files.

The views are the stable semantic layer Power BI (and later the API)
connect to, so the .pbip model references reporting.v_* instead of
embedding query text. Views are regenerated from the files on every
deploy -- file and view can never drift apart.

CLI: uv run python -m nexus.analytics.deploy_views
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Engine, text

from nexus.analytics.sql_runner import ANALYTICS_DIR

VIEW_SCHEMA = "reporting"


def view_name(sql_file: Path) -> str:
    """01_revenue_trends.sql -> v_revenue_trends (numeric prefix dropped)."""
    stem = sql_file.stem
    if stem[:2].isdigit() and stem[2] == "_":
        stem = stem[3:]
    return f"v_{stem}"


def view_body(sql_file: Path) -> str:
    """File contents minus trailing semicolons (comments stay -- valid SQL)."""
    sql = sql_file.read_text(encoding="utf-8").strip()
    return sql.rstrip(";").strip()


def deploy_views(engine: Engine, directory: Path = ANALYTICS_DIR) -> dict[str, int]:
    """(Re)create every analytics query as a reporting view; return row counts."""
    files = sorted(directory.glob("*.sql"))
    if not files:
        raise FileNotFoundError(f"No SQL files in {directory}")
    with engine.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {VIEW_SCHEMA}"))
        for f in files:
            name = view_name(f)
            conn.execute(text(f"DROP VIEW IF EXISTS {VIEW_SCHEMA}.{name} CASCADE"))
            conn.execute(text(f"CREATE VIEW {VIEW_SCHEMA}.{name} AS\n{view_body(f)}"))
    return {view_name(f): _count(engine, view_name(f)) for f in files}


def _count(engine: Engine, name: str) -> int:
    with engine.connect() as conn:
        return conn.execute(text(f"SELECT count(*) FROM {VIEW_SCHEMA}.{name}")).scalar()


def main() -> None:
    from nexus.db.connection import get_engine

    counts = deploy_views(get_engine())
    for name, n in counts.items():
        print(f"{VIEW_SCHEMA}.{name}: {n} rows")
    print(f"{len(counts)} views deployed")


if __name__ == "__main__":
    main()
