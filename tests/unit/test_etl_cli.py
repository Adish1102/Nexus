"""Unit tests for ETL CLI parsing — no database required."""

import pytest

from nexus.ingestion.etl import LAYER_ORDER, parse_args


def test_default_runs_all_layers() -> None:
    assert parse_args([]).layer == "all"


def test_single_layer_flag() -> None:
    assert parse_args(["--layer", "raw"]).layer == "raw"
    assert parse_args(["--layer", "analytics"]).layer == "analytics"


def test_invalid_layer_rejected() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--layer", "bogus"])


def test_layer_order_is_upstream_first() -> None:
    assert LAYER_ORDER == ("raw", "staging", "analytics")
