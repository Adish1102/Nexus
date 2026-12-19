"""Tests for the pbip generator (powerbi/build_pbip.py).

Builds the project into a temp directory and asserts structural invariants:
JSON validity, TMDL hygiene (tabs, no comments, single-line unique measures),
page/visual name consistency, and no embedded credentials.
"""

from __future__ import annotations

import collections
import csv
import importlib.util
import json
import re
from pathlib import Path

import pytest

from nexus.prescriptive.unified import METRIC_CLASSES

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "powerbi" / "build_pbip.py"

_SPEC = importlib.util.spec_from_file_location("build_pbip", GENERATOR)
assert _SPEC and _SPEC.loader
build_pbip = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build_pbip)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("pbip")
    build_pbip.build_pbip(out)
    return out


def test_key_files_exist(built: Path) -> None:
    expected = [
        "nexus.pbip",
        "nexus.SemanticModel/definition.pbism",
        "nexus.SemanticModel/.platform",
        "nexus.SemanticModel/definition/database.tmdl",
        "nexus.SemanticModel/definition/model.tmdl",
        "nexus.Report/definition.pbir",
        "nexus.Report/.platform",
        "nexus.Report/definition/version.json",
        "nexus.Report/definition/report.json",
        "nexus.Report/definition/pages/pages.json",
        "nexus.Report/StaticResources/SharedResources/BaseThemes/CY24SU10.json",
        "data/recommendations.csv",
        "data/recommendation_metrics.csv",
    ]
    for rel in expected:
        assert (built / rel).exists(), f"missing {rel}"

    tables_dir = built / "nexus.SemanticModel/definition/tables"
    tables = sorted(p.name for p in tables_dir.glob("*.tmdl"))
    assert len(tables) == 8
    pages = sorted(
        p.name
        for p in (built / "nexus.Report/definition/pages").iterdir()
        if p.is_dir()
    )
    assert pages == [
        "customers_retention",
        "decision_center",
        "delivery_logistics",
        "executive_overview",
        "sellers_categories",
    ]


def test_all_json_parses(built: Path) -> None:
    json_files = list(built.rglob("*.json"))
    assert len(json_files) >= 30
    for p in json_files:
        json.loads(p.read_text(encoding="utf-8"))


def test_tmdl_hygiene(built: Path) -> None:
    measure_names: list[str] = []
    for p in (built / "nexus.SemanticModel").rglob("*.tmdl"):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            assert not line.startswith(" "), f"space indent {p.name}:{i}"
            body = line.lstrip("\t")
            if body.startswith("//") and not body.startswith("///"):
                raise AssertionError(f"comment {p.name}:{i}: {line!r}")
        text = p.read_text(encoding="utf-8")
        for m in re.finditer(r"^\tmeasure '([^']+)' = (\S.*)$", text, re.M):
            assert m.group(2).strip(), f"empty expression in {p.name}"
            measure_names.append(m.group(1))
    assert len(measure_names) == 20
    lowered = [m.lower() for m in measure_names]
    assert len(set(lowered)) == len(lowered), "duplicate measure names"


def test_page_and_visual_names_match_folders(built: Path) -> None:
    pages_dir = built / "nexus.Report/definition/pages"
    pages_json = json.loads((pages_dir / "pages.json").read_text(encoding="utf-8"))
    folder_names = sorted(p.name for p in pages_dir.iterdir() if p.is_dir())
    assert sorted(pages_json["pageOrder"]) == folder_names
    assert pages_json["activePageName"] in folder_names

    visual_count = 0
    for page in folder_names:
        page_json = json.loads((pages_dir / page / "page.json").read_text(encoding="utf-8"))
        assert page_json["name"] == page
        visuals_dir = pages_dir / page / "visuals"
        for vis_dir in visuals_dir.iterdir():
            vis = json.loads((vis_dir / "visual.json").read_text(encoding="utf-8"))
            assert vis["name"] == vis_dir.name
            visual_count += 1
    assert visual_count == 37


def test_no_credentials_embedded(built: Path) -> None:
    for p in built.rglob("*"):
        if not p.is_file() or p.suffix == ".png":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        assert "nexus_dev_pass" not in text, f"password leaked in {p}"
        assert "nexus_ro_pass" not in text, f"password leaked in {p}"


def test_pbip_artifacts_point_to_report(built: Path) -> None:
    pbip = json.loads((built / "nexus.pbip").read_text(encoding="utf-8"))
    report_path = pbip["artifacts"][0]["report"]["path"]
    assert (built / report_path).is_dir()
    pbir = json.loads((built / report_path / "definition.pbir").read_text(encoding="utf-8"))
    dataset = (built / report_path / pbir["datasetReference"]["byPath"]["path"]).resolve()
    assert dataset == (built / "nexus.SemanticModel").resolve()


# -------------------------------------- Task 6.8: CSV export & Decision Center


def _artefact_records() -> list[dict]:
    path = ROOT / "decisions" / "unified_recommendations.json"
    return json.loads(path.read_text(encoding="utf-8"))["recommendations"]


def test_recommendation_csv_matches_artefact(built: Path) -> None:
    records = _artefact_records()
    path = built / "data/recommendations.csv"
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]

    assert header == list(build_pbip.REC_COLUMNS)
    assert len(body) == 2076 == len(records)
    assert all(len(r) == len(header) for r in body)
    # row order follows the artefact's declared global priority order
    assert [r[0] for r in body] == [rec["recommendation_id"] for rec in records]

    engines = collections.Counter(r[1] for r in body)
    assert dict(engines) == {"retention": 2000, "inventory": 73, "campaign": 3}

    bands = collections.Counter(r[7] for r in body)
    assert set(bands) <= {"high", "medium", "low", "unranked"}
    assert dict(bands) == {"high": 520, "medium": 1036, "low": 517, "unranked": 3}

    text = path.read_text(encoding="utf-8")
    for token in ("NaN", "Infinity", "-Infinity"):
        assert token not in text, f"{token} leaked into the CSV"


def test_metrics_csv_carries_declared_classes(built: Path) -> None:
    records = _artefact_records()
    path = built / "data/recommendation_metrics.csv"
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]

    assert header == [
        "recommendation_id",
        "metric_name",
        "metric_class",
        "metric_value",
        "provenance",
    ]
    # observed anchors: 5 classified metrics per record (segment_id and the
    # CI level are declared dimensions/parameters, not metrics)
    assert len(body) == 10380
    classes = collections.Counter(r[2] for r in body)
    assert dict(classes) == {
        "actual": 2155,
        "model_prediction": 4000,
        "estimated_outcome": 4225,
    }

    ids = {rec["recommendation_id"] for rec in records}
    for rid, name, cls, _value, prov in body:
        assert rid in ids
        assert name in METRIC_CLASSES, f"undeclared metric {name}"
        declared_cls, declared_prov = METRIC_CLASSES[name]
        assert cls == declared_cls
        assert prov == declared_prov


def test_csv_partitions_and_pg_partitions(built: Path) -> None:
    tables = built / "nexus.SemanticModel/definition/tables"
    for name in ("recommendations", "recommendation_metrics"):
        text = (tables / f"{name}.tmdl").read_text(encoding="utf-8")
        assert "Csv.Document(File.Contents(" in text, name
        assert f"data/{name}.csv" in text, name
        assert "PostgreSQL.Database" not in text, name
    pg_text = (tables / "revenue_trends.tmdl").read_text(encoding="utf-8")
    assert "PostgreSQL.Database" in pg_text
    assert "Csv.Document" not in pg_text


def test_decision_center_page_visuals(built: Path) -> None:
    page_dir = built / "nexus.Report/definition/pages/decision_center"
    types: collections.Counter = collections.Counter()
    slicer_fields: set[str] = set()
    for vis_dir in (page_dir / "visuals").iterdir():
        vis = json.loads((vis_dir / "visual.json").read_text(encoding="utf-8"))
        vtype = vis["visual"]["visualType"]
        types[vtype] += 1
        if vtype == "slicer":
            # role must be `Values` (the slicer's only accepted role), the
            # mode is an explicit Dropdown and the height clears Gate A's
            # 76px full-height floor for a default-shown header
            for proj in vis["visual"]["query"]["queryState"]["Values"]["projections"]:
                slicer_fields.add(proj["field"]["Column"]["Property"])
            mode = vis["visual"]["objects"]["data"][0]["properties"]["mode"]
            assert mode["expr"]["Literal"]["Value"] == "'Dropdown'"
            assert vis["position"]["height"] >= 76, vis["name"]

    assert dict(types) == {"card": 4, "barChart": 3, "tableEx": 1, "slicer": 5}
    assert slicer_fields == {
        "source_engine",
        "recommendation_type",
        "segment_name",
        "product_category",
        "priority_band",
    }

    rec_tmdl = (
        built / "nexus.SemanticModel/definition/tables/recommendations.tmdl"
    ).read_text(encoding="utf-8")
    for measure in (
        "Recommendation Count",
        "High Priority Count",
        "Est. Benefit (BRL)",
    ):
        assert f"measure '{measure}' =" in rec_tmdl
    met_tmdl = (
        built / "nexus.SemanticModel/definition/tables/recommendation_metrics.tmdl"
    ).read_text(encoding="utf-8")
    assert "measure 'Evidence Rows' =" in met_tmdl


def test_two_builds_are_byte_identical(tmp_path: Path) -> None:
    """S2/S9 reproducibility: rebuilding into the same location must
    reproduce byte-identical output (no timestamps, no randomness).

    The CSV partitions bake in the absolute output path (documented 6.8
    trade-off), so determinism is asserted for a fixed location; that
    path behaviour is pinned below instead.
    """
    out = tmp_path / "a"
    build_pbip.build_pbip(out)

    def _files(root: Path) -> list[Path]:
        return sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())

    files = _files(out)
    # observed on-disk tree: 46 json + 10 tmdl + 2 csv + 2 .platform +
    # nexus.pbip/definition.pbir/definition.pbism. (The CLI's printed
    # "62 files" is the generator's internal write counter, which excludes
    # the two CSVs — different bookkeeping, same tree both runs.)
    assert len(files) == 63
    first = {rel: (out / rel).read_bytes() for rel in files}

    build_pbip.build_pbip(out)
    assert _files(out) == files
    for rel in files:
        assert (out / rel).read_bytes() == first[rel], str(rel)

    # documented behaviour: the generated M reads this very output directory
    tmdl = first[
        Path("nexus.SemanticModel/definition/tables/recommendations.tmdl")
    ].decode("utf-8")
    expected = (out / "data" / "recommendations.csv").as_posix()
    assert f'File.Contents("{expected}")' in tmdl
