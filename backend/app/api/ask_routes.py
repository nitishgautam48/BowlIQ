"""Ask your analysis: POST /api/v1/ask {question, history?, page?: {session_id?, analysis_id?}}."""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.core.security import limiter, require_user

router = APIRouter(prefix="/api/v1", tags=["ask"])


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(..., max_length=2000)


class Page(BaseModel):
    session_id: Optional[str] = Field(None, max_length=40)
    analysis_id: Optional[str] = Field(None, max_length=40)


class AskIn(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    history: list[Turn] = Field(default_factory=list, max_length=12)
    page: Optional[Page] = None


@router.post("/ask")
async def ask(body: AskIn, owner: str = Depends(require_user)) -> dict:
    from app.ask.answer import answer
    from app.ask.retrieval import build_context
    limiter.check(f"ask:{owner}", 20)
    docs = await run_in_threadpool(build_context, owner, body.question, body.page.model_dump() if body.page else None)
    out = await run_in_threadpool(answer, body.question, docs, [t.model_dump() for t in body.history])
    return {**out, "documents": len(docs)}
