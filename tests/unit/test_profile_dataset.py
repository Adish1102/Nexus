"""Unit tests for profile_dataset key/FK checks — fixture-based."""

import pandas as pd

from nexus.ingestion.profile_dataset import (
    KeyCheck,
    TableProfile,
    check_fk,
    check_unique,
    render_report,
)


def test_check_unique_passes_for_unique_key() -> None:
    df = pd.DataFrame({"id": [1, 2, 3], "v": ["a", "b", "c"]})
    result = check_unique(df, ["id"])
    assert result.is_unique is True
    assert result.n_distinct == 3
    assert result.n_null_rows == 0


def test_check_unique_fails_for_duplicates() -> None:
    df = pd.DataFrame({"id": [1, 1, 2]})
    result = check_unique(df, ["id"])
    assert result.is_unique is False
    assert result.n_distinct == 2


def test_check_unique_fails_for_nulls() -> None:
    df = pd.DataFrame({"id": [1, None, 3]})
    result = check_unique(df, ["id"])
    assert result.is_unique is False
    assert result.n_null_rows == 1


def test_check_unique_composite_key() -> None:
    df = pd.DataFrame({"a": [1, 1, 2], "b": [1, 2, 1]})
    assert check_unique(df, ["a", "b"]).is_unique is True
    assert check_unique(df, ["a"]).is_unique is False


def test_check_fk_counts_orphans() -> None:
    child = pd.DataFrame({"order_id": ["o1", "o2", "o3", None]})
    parent = pd.DataFrame({"order_id": ["o1", "o2"]})
    result = check_fk(child, "order_id", parent, "order_id", "orders")
    # distinct child values: o1, o2, o3 -> one orphan (o3); None ignored
    assert result.n_child_values == 3
    assert result.n_orphans == 1
    assert result.orphan_pct == round(100 / 3, 4)


def test_check_fk_zero_orphans() -> None:
    child = pd.DataFrame({"k": ["x", "y"]})
    parent = pd.DataFrame({"k": ["x", "y", "z"]})
    result = check_fk(child, "k", parent, "k", "parent")
    assert result.n_orphans == 0
    assert result.orphan_pct == 0.0


def test_render_report_contains_statuses() -> None:
    profile = TableProfile(
        table="t.csv",
        n_rows=2,
        pk=KeyCheck(columns=["id"], n_rows=2, n_distinct=2, is_unique=True),
    )
    report = render_report([profile])
    assert "t.csv" in report
    assert "UNIQUE" in report
    assert "rows=2" in report
