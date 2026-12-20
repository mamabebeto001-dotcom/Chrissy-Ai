from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.common import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health/ready", response_model=HealthResponse)
async def readiness(db: Annotated[Session, Depends(get_db)]) -> HealthResponse:
    """Report ready only when the configured database accepts a lightweight query."""
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not ready",
        ) from exc
    return HealthResponse(status="ready", service="chrissy-ai-api", version="0.2.0")
