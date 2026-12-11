"""Tests for the pbip generator (powerbi/build_pbip.py).

Builds the project into a temp directory and asserts structural invariants:
JSON validity, TMDL hygiene (tabs, no comments, single-line unique measures),
page/visual name consistency, and no embedded credentials.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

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
    ]
    for rel in expected:
        assert (built / rel).exists(), f"missing {rel}"

    tables_dir = built / "nexus.SemanticModel/definition/tables"
    tables = sorted(p.name for p in tables_dir.glob("*.tmdl"))
    assert len(tables) == 6
    pages = sorted(
        p.name
        for p in (built / "nexus.Report/definition/pages").iterdir()
        if p.is_dir()
    )
    assert pages == [
        "customers_retention",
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
    assert len(measure_names) == 16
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
    assert visual_count == 24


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
