"""Phase-8 AI routers (Task 8.6, ADR-044).

POST /api/v1/ai/ask        run the ask pipeline (RAG + Text-to-SQL +
                           LangGraph), role analyst+
GET  /api/v1/ai/schema     readable warehouse schema catalog, viewer+

`ask` is analyst+ because Task 8.7 serves it on the *analyst* page and it
mirrors the POST /predictions precedent; open mode (nothing configured)
passes, exactly like every other role guard (ADR-038). Error responses
carry the **ask state itself** as the body — `route`, evidence and
`error` travel together (one shape for the frontend), only the status
code differs. SQL failures answer 400, knowledge-base/provider failures
503.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from nexus.api.core.auth import require_auth, require_role
from nexus.api.schemas_ai import AskRequest, AskResponse, SchemaResponse
from nexus.api.services import ai as ai_service

auth = [Depends(require_auth)]

router = APIRouter(prefix="/api/v1", dependencies=auth, tags=["ai"])


@router.post(
    "/ai/ask",
    response_model=AskResponse,
    dependencies=[Depends(require_role("analyst"))],
)
def ask(request: AskRequest) -> Any:
    """Run the ask pipeline for one question (and optional explicit SQL).

    Routes to retrieval, guarded SQL execution or a deterministic refusal;
    the answer carries `provider`/`model` so an offline (never-generated)
    answer is always disclosed. 400 = SQL rejected by guardrails/DB,
    503 = knowledge base or provider unavailable — both with the full ask
    state as the body.
    """
    status, state = ai_service.run_ask(request.question, request.sql)
    if status != 200:
        # Response bypasses response_model on purpose: the error body is
        # the same state shape, encoded for date/decimal warehouse values.
        return JSONResponse(status_code=status, content=jsonable_encoder(state))
    return state


@router.get("/ai/schema", response_model=SchemaResponse)
def schema() -> dict[str, Any]:
    """Readable warehouse schema (tables, columns, FKs) the readonly role can see.

    Privilege-derived: `auth` and `reporting` are excluded and listed in
    `schemas` only as absent — the same catalog that feeds the ask
    pipeline's SQL context.
    """
    try:
        return ai_service.schema_info()
    except ai_service.AiUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
