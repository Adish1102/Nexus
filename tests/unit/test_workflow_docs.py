"""Unit tests for docs/training_inference_workflow.md (doc-rot guard).

The workflow document promises that every command, path and ADR it names is
real. These tests enforce that promise (ADR-010 pattern — docs cannot
silently rot):

  1. the document exists with its required sections;
  2. every `python -m <module>` it lists resolves to an importable module
     that carries an `if __name__ == "__main__"` guard (AST-checked);
  3. every repo path it names (docs/, models/, tests/, src/, sql/,
     powerbi/) exists — globs must match something;
  4. every ADR it cites exists in docs/ARCHITECTURE_DECISIONS.md;
  5. the four training entry points and the four Phase-5 commands are
     all present (coverage, not just resolvability).
"""

from __future__ import annotations

import ast
import glob
import importlib.util
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC = REPO_ROOT / "docs" / "training_inference_workflow.md"
ADR_DOC = REPO_ROOT / "docs" / "ARCHITECTURE_DECISIONS.md"

REQUIRED_SECTIONS = [
    "## 1. Prerequisites",
    "## 2. Stage 1 — data layer",
    "## 3. Stage 2 — training (Phase 4)",
    "## 4. Stage 3 — inference (as of Phase 5)",
    "## 5. Stage 4 — post-training analysis (Phase 5)",
    "## 6. Verification",
    "## 7. Contracts & failure modes",
]

TRAINING_COMMANDS = [
    "nexus.ml.churn",
    "nexus.ml.clv",
    "nexus.ml.forecast",
    "nexus.ml.rfm",
]
PHASE5_COMMANDS = [
    "nexus.explainability.shap_explain",
    "nexus.evaluation.model_reports",
    "nexus.tracking.mlflow_tracking",
    "nexus.tracking.model_registry",
]

# repo paths are cited in backticks with one of these top-level prefixes
PATH_TOKEN = re.compile(
    r"`((?:docs|models|tests|src|sql|powerbi)/[^`\s]+)`"
)
MODULE_TOKEN = re.compile(r"python -m ([A-Za-z_][A-Za-z0-9_.]*)")
ADR_TOKEN = re.compile(r"ADR-\d{3}")


def _text() -> str:
    assert DOC.is_file(), f"missing workflow document: {DOC}"
    return DOC.read_text(encoding="utf-8")


def test_document_has_all_required_sections() -> None:
    text = _text()
    for section in REQUIRED_SECTIONS:
        assert section in text, f"missing section: {section}"


def test_every_python_m_command_is_a_runnable_module() -> None:
    text = _text()
    modules = sorted(set(MODULE_TOKEN.findall(text)))
    assert modules, "no `python -m` commands found in the document"
    for module in modules:
        spec = importlib.util.find_spec(module)
        assert spec is not None, f"document references unknown module: {module}"
        assert spec.origin, f"{module} has no source file"
        tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
        has_main_guard = any(
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            for node in ast.walk(tree)
        )
        assert has_main_guard, f"{module} is not runnable via python -m"


def test_every_referenced_repo_path_exists() -> None:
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


def test_training_and_phase5_commands_are_covered() -> None:
    text = _text()
    for module in TRAINING_COMMANDS + PHASE5_COMMANDS:
        assert f"python -m {module}" in text, f"undocumented command: {module}"


def test_inference_section_documents_bundle_keys() -> None:
    """The scoring contract must stay spelled out, not just linked."""
    text = _text()
    for key in ("threshold", "platt_calibrator", "mase_scale", "kmeans"):
        assert f"`{key}`" in text, f"bundle key not documented: {key}"
    assert "positive_proba" in text
    assert "hurdle_scores" in text
    assert "assign_deciles" in text
