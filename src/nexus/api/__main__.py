"""CLI entry point: `uv run python -m nexus.api [--host 127.0.0.1] [--port 8000]`.

Binds to localhost by default (security posture: not externally reachable
without an explicit --host). The default port now honors NEXUS_API_PORT
(declared in .env.example since Phase 0 but unread until Task 7.2); an
explicit --port always wins. Token auth state is logged at startup.
"""

from __future__ import annotations

import argparse
import logging
import os

from nexus.api.app import TOKEN_ENV_VAR, create_app
from nexus.api.core.logging import configure_logging

logger = logging.getLogger(__name__)


def _default_port() -> int:
    """NEXUS_API_PORT if valid, else 8000 (also the .env.example value)."""
    raw = os.environ.get("NEXUS_API_PORT", "")
    try:
        port = int(raw)
    except ValueError:
        return 8000
    return port if 1 <= port <= 65535 else 8000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m nexus.api",
        description="Serve the NEXUS decision-engine recommendation API (read-only).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument(
        "--port",
        type=int,
        default=_default_port(),
        help="bind port (default: NEXUS_API_PORT or 8000)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    configure_logging()
    import uvicorn

    token_set = bool(os.environ.get(TOKEN_ENV_VAR, ""))
    logger.info(
        "serving on http://%s:%d (docs at /docs) — token auth %s",
        args.host,
        args.port,
        f"enabled ({TOKEN_ENV_VAR} set)" if token_set else "disabled (env unset)",
    )
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
