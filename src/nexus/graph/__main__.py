"""Package entry point: ``uv run python -m nexus.graph`` (Task 9.3).

Runs the graph build. Going through the package (rather than
``-m nexus.graph.build``) avoids runpy's double-import warning, because
the facade already imports ``nexus.graph.build``.
"""

from nexus.graph.build import main

if __name__ == "__main__":
    main()
