from fastapi import APIRouter
from app.schemas.common import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health/ready", response_model=HealthResponse)
async def readiness() -> HealthResponse:
    return HealthResponse(status="ready", service="chrissy-ai-api", version="0.1.0")
