"""Central exception handling for the NEXUS API (Task 7.2).

`register_exception_handlers` installs the catch-all handler that logs the
real exception server-side and returns the generic
`{"detail": "internal server error"}` body — no internals ever leak to
clients (behavior byte-identical to the Task-6.7 inline handler). Route-level
HTTPException handling stays with FastAPI's defaults.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach the app-wide unhandled-exception handler."""

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=500, content={"detail": "internal server error"}
        )
