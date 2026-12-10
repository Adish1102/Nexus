"""Mechanical verification of raw Olist CSV files.

Observed output only — no assumptions about columns or content.
Run: uv run python -m nexus.ingestion.dataset_check
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"


@dataclass(frozen=True)
class FileReport:
    name: str
    rows: int
    cols: int
    columns: list[str]
    duplicate_rows: int
    total_missing: int
    parse_error: str | None


def check_file(path: Path) -> FileReport:
    """Parse one CSV and collect mechanical facts about it."""
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 - report any parse failure
        return FileReport(
            name=path.name,
            rows=-1,
            cols=-1,
            columns=[],
            duplicate_rows=-1,
            total_missing=-1,
            parse_error=f"{type(exc).__name__}: {exc}",
        )
    return FileReport(
        name=path.name,
        rows=len(df),
        cols=len(df.columns),
        columns=list(df.columns),
        duplicate_rows=int(df.duplicated().sum()),
        total_missing=int(df.isna().sum().sum()),
        parse_error=None,
    )


def run(raw_dir: Path = RAW_DIR) -> list[FileReport]:
    """Verify every CSV under raw_dir."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")
    csvs = sorted(raw_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")
    return [check_file(p) for p in csvs]


def main() -> int:
    reports = run()
    print(f"Raw directory: {RAW_DIR}")
    print(f"CSV files found: {len(reports)}\n")
    failed = 0
    for r in reports:
        if r.parse_error:
            failed += 1
            print(f"[PARSE FAIL] {r.name}: {r.parse_error}")
            continue
        print(f"[OK] {r.name}")
        print(f"     rows={r.rows}  cols={r.cols}  "
              f"duplicate_rows={r.duplicate_rows}  total_missing={r.total_missing}")
        print(f"     columns={r.columns}")
        print()
    print(f"Summary: {len(reports) - failed}/{len(reports)} parsed successfully")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
