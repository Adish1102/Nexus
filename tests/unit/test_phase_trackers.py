"""Task 10.5 — the phase-closure invariant (minimal closure + tracker guard).

The Task-10.5 read-only audit found one guard gap: nothing pinned *tracker
completeness*, so ``docs/PROJECT_STATUS.md`` could record a phase as
``**Complete**`` while a row in its ``docs/PHASE_*_TASK_BREAKDOWN.md`` still
read "Not started". This guard closes that gap without chicken-and-egg: a
tracker's rows must all say "Completed" **only once** PROJECT_STATUS marks
that phase Complete — so during a phase's execution unfinished rows are
allowed, and the moment the phase is closed every row must be too.

The parser itself is pinned against format drift: phases 6-9 are observed
Complete in the table today, so a table-format change that silently parsed
zero rows would fail here instead of making every check vacuous.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_STATUS = REPO_ROOT / "docs" / "PROJECT_STATUS.md"
TRACKER_GLOB = "PHASE_*_TASK_BREAKDOWN.md"

#: ``| Phase 9: Neo4j knowledge graph | **Complete** (Tasks 9.1–9.7 done) | …``
_PHASE_ROW = re.compile(r"^\| Phase (\d+):[^|]*\|([^|]*)\|", re.MULTILINE)
#: ``| 10.5 Phase 10 tests, guards and closure | Not started | |``
_TASK_ROW = re.compile(r"^\| (\d+\.\d+) [^|]*\|([^|]*)\|", re.MULTILINE)


def _completed_phases() -> set[int]:
    """Phase numbers PROJECT_STATUS's Completed-Phases table marks **Complete**."""
    text = PROJECT_STATUS.read_text(encoding="utf-8")
    return {int(n) for n, status in _PHASE_ROW.findall(text) if "**Complete**" in status}


def _unfinished_rows(path: Path) -> list[str]:
    """``["10.5 [Not started]"]`` for every tracker row not marked Completed."""
    open_rows: list[str] = []
    for match in _TASK_ROW.finditer(path.read_text(encoding="utf-8")):
        task, status = match.group(1), match.group(2).strip()
        if not status.startswith("Completed"):
            open_rows.append(f"{task} [{status[:30]}]")
    return open_rows


def test_a_phase_is_only_complete_when_every_tracker_row_is_completed() -> None:
    completed = _completed_phases()
    # Parser pin: these are observed **Complete** today (Rule 11). If the
    # table format ever drifts, this fails loudly instead of vacuously.
    assert {6, 7, 8, 9} <= completed, "Completed-Phases table parsed nothing for 6-9"

    trackers = sorted((REPO_ROOT / "docs").glob(TRACKER_GLOB))
    assert len(trackers) >= 5, "expected PHASE_6..10 trackers on disk"

    checked = 0
    for path in trackers:
        match = re.search(r"PHASE_(\d+)_", path.name)
        assert match, f"tracker name has no phase number: {path.name}"
        phase = int(match.group(1))
        assert _TASK_ROW.search(path.read_text(encoding="utf-8")), (
            f"{path.name} has no task rows"
        )
        if phase not in completed:
            continue  # phase still in progress: unfinished rows are legitimate
        checked += 1
        open_rows = _unfinished_rows(path)
        assert not open_rows, (
            f"phase {phase} is **Complete** in PROJECT_STATUS but {path.name} "
            f"still has unfinished rows: {', '.join(open_rows)}"
        )
    # Phases 6-9 have trackers and are Complete today; 10 joins at closure.
    assert checked >= 4, "no completed phase's tracker was actually checked"


def test_project_status_and_trackers_exist_with_the_expected_names() -> None:
    """The closure invariant's inputs must never be silently deleted/renamed."""
    assert PROJECT_STATUS.is_file(), "missing docs/PROJECT_STATUS.md"
    names = {p.name for p in (REPO_ROOT / "docs").glob(TRACKER_GLOB)}
    for phase in (6, 7, 8, 9, 10):
        assert f"PHASE_{phase}_TASK_BREAKDOWN.md" in names, (
            f"missing docs/PHASE_{phase}_TASK_BREAKDOWN.md"
        )
