"""Package entry point: ``uv run python -m nexus.graph`` (Tasks 9.3–9.4).

No arguments runs the graph build (Task 9.3, unchanged); ``query`` runs
one read-only Cypher statement through the guarded query layer (Task
9.4). Dispatching here keeps both paths free of runpy's double-import
warning, because the facade already imports ``nexus.graph.build`` and
``nexus.graph.queries``.
"""

from __future__ import annotations

import sys

from nexus.graph.build import main as build_main
from nexus.graph.queries import main as query_main


def main(argv: list[str] | None = None) -> None:
    """Dispatch: no args = build, ``query <cypher>`` = guarded read."""
    args = sys.argv[1:] if argv is None else argv
    if not args:
        build_main()
    elif args[0] == "query":
        query_main(args[1:])
    else:
        print(
            'usage: python -m nexus.graph            (rebuild the graph)\n'
            '       python -m nexus.graph query "<cypher>" [--limit N]',
            file=sys.stderr,
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
