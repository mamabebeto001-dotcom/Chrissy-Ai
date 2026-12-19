from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.code_review import analyze_code

router = APIRouter(prefix="/code", tags=["code intelligence"])


class CodeReviewRequest(BaseModel):
    code: str = Field(min_length=1, max_length=100_000)
    language: str = Field(default="auto", min_length=2, max_length=30)


@router.post("/analyze")
async def review_code(payload: CodeReviewRequest) -> dict[str, Any]:
    try:
        return analyze_code(payload.code, payload.language)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
