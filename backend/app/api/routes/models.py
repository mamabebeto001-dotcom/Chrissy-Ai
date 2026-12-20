from urllib.parse import urlparse

import httpx
from fastapi import APIRouter
from app.core.config import get_settings
from app.services.ai import _validate_provider_url

router = APIRouter(prefix="/models", tags=["models"])


@router.get("/status")
async def model_status() -> dict[str, object]:
    """Report configured local model-server availability without exposing credentials."""
    settings = get_settings()
    if not settings.ai_base_url or not settings.ai_model:
        return {
            "private_mode": settings.private_ai_mode,
            "configured": False,
            "reachable": False,
            "model": None,
            "message": "Configure AI_BASE_URL and AI_MODEL for a local model server.",
        }

    _validate_provider_url(settings.ai_base_url, settings.private_ai_mode)
    parsed = urlparse(settings.ai_base_url)
    tags_url = f"{parsed.scheme}://{parsed.netloc}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(tags_url)
            response.raise_for_status()
            payload = response.json()
            names = [
                item.get("name", "")
                for item in payload.get("models", [])
                if isinstance(item, dict)
            ]
        return {
            "private_mode": settings.private_ai_mode,
            "configured": True,
            "reachable": True,
            "model": settings.ai_model,
            "available_models": names,
            "message": "Local model server is reachable.",
        }
    except (httpx.HTTPError, ValueError):
        return {
            "private_mode": settings.private_ai_mode,
            "configured": True,
            "reachable": False,
            "model": settings.ai_model,
            "message": "The configured local model server is not reachable.",
        }
