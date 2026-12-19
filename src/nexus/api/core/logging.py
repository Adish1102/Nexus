"""Central logging setup for the NEXUS API (Task 7.2).

Idempotent and capture-safe: handlers are installed only when the root logger
has none (so pytest's logging capture is never clobbered), while the level is
applied on every call. Level comes from NEXUS_LOG_LEVEL via
`core.config.AppSettings`, defaulting to INFO.
"""

from __future__ import annotations

import logging
import sys

from nexus.api.core.config import get_settings

FORMAT = "%(levelname)s %(name)s: %(message)s"


def configure_logging(level: str | None = None) -> None:
    """Configure root logging; `level` overrides NEXUS_LOG_LEVEL."""
    resolved = (level or get_settings().nexus_log_level).upper()
    numeric = getattr(logging, resolved, logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=numeric, format=FORMAT, stream=sys.stderr)
    root.setLevel(numeric)
