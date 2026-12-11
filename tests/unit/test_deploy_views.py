"""Unit tests for reporting view deployment (pure functions, no DB)."""

from pathlib import Path

import pytest

from nexus.analytics.deploy_views import view_body, view_name


def test_view_name_strips_numeric_prefix() -> None:
    assert view_name(Path("01_revenue_trends.sql")) == "v_revenue_trends"
    assert view_name(Path("06_monthly_csat.sql")) == "v_monthly_csat"


def test_view_name_no_prefix_untouched() -> None:
    assert view_name(Path("revenue.sql")) == "v_revenue"


def test_view_body_strips_trailing_semicolon(tmp_path: Path) -> None:
    f = tmp_path / "q.sql"
    f.write_text("-- comment\nSELECT 1;\n", encoding="utf-8")
    body = view_body(f)
    assert body.endswith("SELECT 1")
    assert ";" not in body
    assert body.startswith("-- comment")


def test_view_body_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        view_body(tmp_path / "nope.sql")
