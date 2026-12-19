"""NEXUS API layer — minimal read-only FastAPI app (Task 6.7, ADR-036).

Phase 7 extends this package (auth hardening, DB-backed models, scoring
service); the recommendation endpoints below are the canonical P4 exposure.
"""

from nexus.api.app import create_app

__all__ = ["create_app"]
