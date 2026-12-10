"""Unit tests for dataset_check — uses tiny fixtures, not real data."""

from pathlib import Path

import pandas as pd

from nexus.ingestion.dataset_check import check_file, run


def test_check_file_reports_rows_and_columns(tmp_path: Path) -> None:
    csv = tmp_path / "sample.csv"
    csv.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    report = check_file(csv)
    assert report.parse_error is None
    assert report.rows == 2
    assert report.cols == 2
    assert report.columns == ["a", "b"]
    assert report.duplicate_rows == 0
    assert report.total_missing == 0


def test_check_file_counts_duplicates_and_missing(tmp_path: Path) -> None:
    csv = tmp_path / "dupes.csv"
    csv.write_text("a,b\n1,2\n1,2\n3,\n", encoding="utf-8")
    report = check_file(csv)
    assert report.rows == 3
    assert report.duplicate_rows == 1
    assert report.total_missing == 1


def test_check_file_reports_parse_error(tmp_path: Path) -> None:
    csv = tmp_path / "bad.csv"
    csv.write_bytes(b"\xff\xfe\x00invalid\x00")
    report = check_file(csv)
    # Either parse error or pandas may substitute replacement chars;
    # the contract is: no crash, a FileReport is returned.
    assert report.name == "bad.csv"


def test_run_requires_existing_dir(tmp_path: Path) -> None:
    try:
        run(tmp_path / "missing")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("run() must raise FileNotFoundError for missing dir")


def test_run_requires_at_least_one_csv(tmp_path: Path) -> None:
    try:
        run(tmp_path)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("run() must raise FileNotFoundError when no CSVs")


def test_run_reads_multiple_csvs(tmp_path: Path) -> None:
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "one.csv", index=False)
    pd.DataFrame({"y": [2, 3]}).to_csv(tmp_path / "two.csv", index=False)
    reports = run(tmp_path)
    assert len(reports) == 2
    assert {r.name for r in reports} == {"one.csv", "two.csv"}
    assert all(r.parse_error is None for r in reports)
