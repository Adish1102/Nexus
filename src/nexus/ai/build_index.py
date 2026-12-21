"""CLI: rebuild ``models/retrieval_index.json`` (Task 8.3, ADR-041).

Run after any corpus edit or dependency change:

    uv run python -m nexus.ai.build_index
"""

from __future__ import annotations

from nexus.ai.retrieval import build_index


def main() -> int:
    summary = build_index()
    print(
        f"retrieval index written: {summary['path']} "
        f"({summary['files']} files, {summary['chunks']} chunks, {summary['bytes']} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
