"""Corpus loading and chunking for the Phase-8 retrieval layer (Task 8.3).

ADR-041: the RAG corpus is every ``docs/*.md`` file **except** the two
generated reports that the full test suite rewrites in place (see
``VOLATILE_DOCS`` — indexing those would make the freshness guard depend
on pytest collection order).

Chunks are **verbatim slices** of the file text: the chunker only ever
produces ``text[start:end]`` spans, so every chunk served to a caller can
be proven to exist in a real document (Rule 11). Reads use Python's
universal-newline text mode, so chunk text contains ``\\n`` regardless of
the file's line endings; the index fingerprints hash the raw bytes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS_GLOB = "docs/*.md"

#: Generated reports that the full test suite rewrites in place
#: (``tests/integration/test_explainability.py`` and ``test_evaluation.py``
#: call the tasks with their default ``REPORT_PATH``).
#: ``model_explainability.md`` changes bytes whenever retraining introduces
#: SHAP-level noise (observed git-modified after every full suite), so
#: indexing it would make the freshness guard collection-order dependent.
#: Excluded from the corpus, deliberately and loudly; a guard test pins
#: that both files still exist (an exclusion must not hide a rename).
VOLATILE_DOCS = frozenset(
    {
        "docs/model_explainability.md",
        "docs/model_evaluation_report.md",
    }
)

#: Greedy pack/window ceiling. Observed worst block in the corpus is the
#: 85,148-char PROJECT_STATUS task-log table, which gets windowed.
MAX_CHUNK_CHARS = 1500

_HEADING = re.compile(r"^#{1,6} .+$", re.MULTILINE)
_BLOCK_SEP = re.compile(r"\n[ \t]*\n")


@dataclass(frozen=True)
class Chunk:
    """One retrieval unit: a verbatim slice with citation metadata."""

    id: int
    source: str  # repo-relative POSIX path, e.g. "docs/API.md"
    heading: str  # nearest heading covering the slice ("" before the first)
    text: str  # verbatim (newline-normalised) slice of the source file


def corpus_files() -> list[Path]:
    """Sorted corpus files on disk, minus the documented exclusions.

    Sorted by repo-relative POSIX string (not by ``Path``) so the order —
    and therefore chunk ids and the artefact bytes — are identical on
    every platform (Windows ``Path`` ordering is case-insensitive).
    """
    return sorted(
        (
            path
            for path in REPO_ROOT.glob(CORPUS_GLOB)
            if path.relative_to(REPO_ROOT).as_posix() not in VOLATILE_DOCS
        ),
        key=lambda path: path.relative_to(REPO_ROOT).as_posix(),
    )


def load_corpus() -> list[tuple[str, str]]:
    """``[(repo-relative posix path, text)]`` for every corpus file."""
    documents = [
        (path.relative_to(REPO_ROOT).as_posix(), path.read_text(encoding="utf-8"))
        for path in corpus_files()
    ]
    if not documents:
        raise RuntimeError(f"no corpus files matched {CORPUS_GLOB} under {REPO_ROOT}")
    return documents


def _blocks(text: str) -> list[tuple[int, int]]:
    """Stripped ``(start, end)`` spans of blank-line-separated blocks."""
    raw: list[tuple[int, int]] = []
    previous = 0
    for separator in _BLOCK_SEP.finditer(text):
        raw.append((previous, separator.start()))
        previous = separator.end()
    raw.append((previous, len(text)))

    blocks: list[tuple[int, int]] = []
    for start, end in raw:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            blocks.append((start, end))
    return blocks


def _windows(start: int, end: int, text: str, max_chars: int) -> list[tuple[int, int]]:
    """Split an oversized block into ``<= max_chars`` slices.

    Cuts prefer a whitespace boundary in the back half of the window so
    words are not split mid-token when whitespace exists; every slice is
    still a plain ``text[start:end]`` span.
    """
    spans: list[tuple[int, int]] = []
    while end - start > max_chars:
        cut = start + max_chars
        window = text[start:cut]
        whitespace = max(window.rfind(" "), window.rfind("\t"), window.rfind("\n"))
        if whitespace > max_chars // 2:
            cut = start + whitespace
        spans.append((start, cut))
        start = cut
        while start < end and text[start].isspace():
            start += 1
    if start < end:
        spans.append((start, end))
    return spans


def _spans(text: str, max_chars: int) -> list[tuple[int, int]]:
    """Block spans with oversized blocks windowed, in document order."""
    spans: list[tuple[int, int]] = []
    for start, end in _blocks(text):
        if end - start > max_chars:
            spans.extend(_windows(start, end, text, max_chars))
        else:
            spans.append((start, end))
    return spans


def _heading_at(text: str, headings: list[tuple[int, str]], start: int, end: int) -> str:
    """Last heading that begins before the slice ends (empty if none)."""
    heading = ""
    for position, label in headings:
        if position < end:
            heading = label
        else:
            break
    return heading


def chunk_document(
    source: str, text: str, *, max_chars: int = MAX_CHUNK_CHARS, start_id: int = 0
) -> list[Chunk]:
    """Chunk one document into verbatim slices with heading attribution.

    Consecutive blocks are greedily packed while the combined slice fits
    ``max_chars``; blocks larger than the limit are windowed first. The
    heading of a slice is the last markdown heading that starts before
    the slice ends — for windowed tables that is the owning section.
    """
    headings = [(match.start(), match.group(0).strip()) for match in _HEADING.finditer(text)]
    chunks: list[Chunk] = []
    spans = _spans(text, max_chars)

    index = 0
    chunk_id = start_id
    while index < len(spans):
        start, end = spans[index]
        following = index + 1
        while following < len(spans) and spans[following][1] - start <= max_chars:
            end = spans[following][1]
            following += 1
        chunks.append(
            Chunk(
                id=chunk_id,
                source=source,
                heading=_heading_at(text, headings, start, end),
                text=text[start:end],
            )
        )
        chunk_id += 1
        index = following
    return chunks


def build_chunks(
    documents: list[tuple[str, str]], *, max_chars: int = MAX_CHUNK_CHARS
) -> list[Chunk]:
    """Chunk every document; ids are contiguous across the corpus."""
    chunks: list[Chunk] = []
    for source, text in documents:
        chunks.extend(chunk_document(source, text, max_chars=max_chars, start_id=len(chunks)))
    return chunks
