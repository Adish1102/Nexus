"""Execute documented .sql analytics files and return pandas DataFrames.

Each file in sql/analytics/ is one business question = one result set.
Used by verification scripts, tests, and later the FastAPI layer.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, text

ANALYTICS_DIR = Path(__file__).resolve().parents[3] / "sql" / "analytics"


def load_query(path: Path) -> str:
    """Read a SQL file and strip nothing (comments are valid SQL)."""
    if not path.exists():
        raise FileNotFoundError(path)
    return path.read_text(encoding="utf-8")


def run_query(engine: Engine, path: Path) -> pd.DataFrame:
    """Execute one analytics SQL file; return its single result set."""
    sql = load_query(path)
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)


def run_all(engine: Engine, directory: Path = ANALYTICS_DIR) -> dict[str, pd.DataFrame]:
    """Execute every *.sql file in name order; keyed by filename."""
    files = sorted(directory.glob("*.sql"))
    if not files:
        raise FileNotFoundError(f"No SQL files in {directory}")
    return {f.name: run_query(engine, f) for f in files}
