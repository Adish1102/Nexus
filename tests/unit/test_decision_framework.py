"""Unit tests for docs/decision_framework.md (Task 6.1 doc-rot guard).

The decision framework is the contract every Phase-6 engine builds against.
These tests enforce that its citations stay real (ADR-010 pattern):

  1. required sections present;
  2. every cited repo path/glob exists;
  3. every cited ADR exists in docs/ARCHITECTURE_DECISIONS.md;
  4. observed metric claims still match the evidence JSONs exactly;
  5. every Power BI measure named in the document exists in the semantic
     model's .tmdl definitions, and the stated measure count is correct.
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC = REPO_ROOT / "docs" / "decision_framework.md"
ADR_DOC = REPO_ROOT / "docs" / "ARCHITECTURE_DECISIONS.md"
MODELS = REPO_ROOT / "models"
TMDL_DIR = REPO_ROOT / "powerbi" / "nexus.SemanticModel" / "definition" / "tables"

REQUIRED_SECTIONS = [
    "## 1. Purpose and scope",
    "## 2. Existing outputs that can support decisions",
    "## 3. Business problems for the decision engine",
    "## 4. Decision framework (shared by all engines)",
    "## 5. Measurable success criteria (prospective targets)",
    "## 6. Global assumptions and limitations",
    "## 7. Governance and references",
]

PATH_TOKEN = re.compile(r"`((?:docs|models|tests|src|sql|powerbi)/[^`\s]+)`")
ADR_TOKEN = re.compile(r"ADR-\d{3}")

# (json file, dotted key path, expected value) — every value is quoted in the
# document from observed output; drift in evidence must fail this suite.
EVIDENCE_CLAIMS = [
    ("churn_metrics.json", "best_model", "logistic_regression"),
    ("churn_metrics.json", "cohorts.train.n", 26666),
    ("churn_metrics.json", "cohorts.val.n", 17295),
    ("churn_metrics.json", "cohorts.test.n", 33847),
    ("churn_metrics.json", "candidates.logistic_regression.validation.threshold", 0.791),
    ("clv_metrics.json", "population.customers", 77808),
    ("clv_metrics.json", "value.best", "lightgbm_value"),
    ("forecast_metrics.json", "best_model", "ridge"),
    ("forecast_metrics.json", "series.days", 480),
    ("rfm_segments.json", "chosen_k", 2),
    ("rfm_segments.json", "segments.0.n", 75435),
    ("rfm_segments.json", "segments.1.n", 2373),
]

# The 16 measures listed in the framework's KPI table (observed in .tmdl).
POWER_BI_MEASURES = [
    "Total Revenue",
    "Total Orders",
    "Average Order Value",
    "Revenue to Date",
    "Average CSAT",
    "Scored Orders",
    "Delivered Orders",
    "Late Orders",
    "Late Rate %",
    "Avg Delivery Days",
    "Median Delivery Days",
    "Cohort Customers",
    "Category Count",
    "Top Category Share %",
    "Seller Count",
    "Avg Seller Rating",
]


def _text() -> str:
    assert DOC.is_file(), f"missing document: {DOC}"
    return DOC.read_text(encoding="utf-8")


def test_document_has_all_required_sections() -> None:
    text = _text()
    for section in REQUIRED_SECTIONS:
        assert section in text, f"missing section: {section}"


def test_every_cited_repo_path_exists() -> None:
    text = _text()
    tokens = sorted(set(PATH_TOKEN.findall(text)))
    assert tokens, "no repo paths found in the document"
    for token in tokens:
        if "*" in token:
            matches = glob.glob(str(REPO_ROOT / token))
            assert matches, f"glob matches nothing: {token}"
        elif token.endswith("/"):
            assert (REPO_ROOT / token).is_dir(), f"missing directory: {token}"
        else:
            assert (REPO_ROOT / token).is_file(), f"missing file: {token}"


def test_every_cited_adr_exists() -> None:
    text = _text()
    adr_text = ADR_DOC.read_text(encoding="utf-8")
    cited = sorted(set(ADR_TOKEN.findall(text)))
    assert cited, "no ADRs cited in the document"
    for adr in cited:
        assert adr in adr_text, f"cited {adr} not present in {ADR_DOC.name}"


def test_observed_metric_claims_match_evidence_jsons() -> None:
    text = _text()
    for filename, dotted, expected in EVIDENCE_CLAIMS:
        data = json.loads((MODELS / filename).read_text(encoding="utf-8"))
        node: object = data
        for part in dotted.split("."):
            if isinstance(node, list):
                idx = int(part)
                assert 0 <= idx < len(node), (
                    f"{filename}: index {part} out of range in {dotted}"
                )
                node = node[idx]
                continue
            assert isinstance(node, dict) and part in node, (
                f"{filename}: key path {dotted} missing at {part}"
            )
            node = node[part]
        assert node == expected, (
            f"{filename}:{dotted} = {node!r}, document claims {expected!r}"
        )
        # the claim must actually be stated in the document, not just true
        claim = f"{expected:,}" if isinstance(expected, int) and expected >= 1000 else str(expected)
        assert claim in text, f"document does not state {filename}:{dotted} = {claim}"


def test_power_bi_measures_exist_in_semantic_model() -> None:
    text = _text()
    tmdl_files = sorted(TMDL_DIR.glob("*.tmdl"))
    assert tmdl_files, "no .tmdl table definitions found"
    tmdl_blob = "\n".join(p.read_text(encoding="utf-8") for p in tmdl_files)
    for measure in POWER_BI_MEASURES:
        assert f"measure '{measure}'" in tmdl_blob, (
            f"measure not found in semantic model: {measure}"
        )
        assert measure in text, f"document does not list measure: {measure}"
    assert "16 measures" in text, "document must state the observed measure count"


def test_success_criteria_are_labelled_prospective() -> None:
    """Criteria are targets, not claimed results — the header must say so."""
    text = _text()
    assert "prospective targets" in text, "success criteria must be labelled prospective"
    assert "not claimed results" in text
