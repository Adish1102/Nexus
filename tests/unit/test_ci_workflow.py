"""Task 10.2 — the CI workflow runs the repo's own documented commands.

``.github/workflows/ci.yml`` cannot execute in this environment (no GitHub
runner), so the guard pins it from the outside: the commands it runs must be
the exact commands in README's Testing section, its Python must match
``requires-python``, the SPA must be built before pytest (or the
bundle-contract guards would skip), and no step may swallow a failure. If
either side changes alone, this fails loudly instead of CI silently drifting
away from what maintainers actually run.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
README = REPO_ROOT / "README.md"
PYPROJECT = REPO_ROOT / "pyproject.toml"

LINT_COMMAND = "uv run ruff check src tests"
TEST_COMMAND = "uv run pytest -q"


def _load() -> dict:
    assert WORKFLOW.is_file(), "missing .github/workflows/ci.yml (Task 10.2)"
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "workflow root must be a mapping"
    assert data.get("jobs"), "workflow declares no jobs"
    return data


def _runs(workflow: dict) -> list[str]:
    """Every ``run:`` value across all jobs, in file order."""
    out: list[str] = []
    for job in workflow["jobs"].values():
        for step in job.get("steps", []):
            if isinstance(step, dict) and step.get("run"):
                out.append(str(step["run"]))
    return out


def test_workflow_triggers_on_push_and_pull_request() -> None:
    """Both events must be declared (YAML 1.1 parses the `on` key as True)."""
    workflow = _load()
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict), "workflow has no `on:` block"
    assert "push" in triggers, "CI must run on push"
    assert "pull_request" in triggers, "CI must run on pull requests"


def test_workflow_runs_the_commands_documented_in_the_readme() -> None:
    """Parity: every command CI runs is the command README documents."""
    runs = _runs(_load())
    readme = README.read_text(encoding="utf-8")
    assert "## Testing" in readme, "README Testing section missing"
    for command in (LINT_COMMAND, TEST_COMMAND):
        assert command in readme, f"README does not document: {command}"
        assert command in runs, f"CI does not run: {command}"


def test_the_spa_is_built_before_the_test_step() -> None:
    """Bundle-contract guards read frontend/dist — build first, or the point
    of the workflow (guards running instead of skipping) is lost."""
    runs = _runs(_load())
    build_at = next((i for i, r in enumerate(runs) if "npm run build" in r), -1)
    test_at = next((i for i, r in enumerate(runs) if TEST_COMMAND in r), -1)
    assert build_at >= 0, "CI never builds the frontend (npm run build)"
    assert "npm ci" in runs[build_at], "install must be `npm ci` (lockfile-exact)"
    assert test_at >= 0, "CI never runs the test command"
    assert build_at < test_at, "frontend must be built before pytest runs"


def test_python_version_matches_pyproject() -> None:
    """The workflow's Python must satisfy the pinned requires-python."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    requires = str(pyproject["project"]["requires-python"])
    assert "3.11" in requires, f"requires-python changed: {requires}"
    text = WORKFLOW.read_text(encoding="utf-8")
    assert 'python-version: "3.11"' in text, "CI must pin the Python pyproject pins"


def test_no_step_may_swallow_a_failure() -> None:
    """Rule 11: a red lint or test run must fail the workflow — never
    continue-on-error, never `|| true`."""
    workflow = _load()
    for job_name, job in workflow["jobs"].items():
        for step in job.get("steps", []):
            if not isinstance(step, dict):
                continue
            assert not step.get("continue-on-error"), f"{job_name}: continue-on-error"
            assert "|| true" not in str(step.get("run", "")), (
                f"{job_name}: `|| true` masks failures"
            )
