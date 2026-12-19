from fastapi import APIRouter, HTTPException
from app.core.config import get_settings
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.ai import AIProviderError, generate_reply

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    settings = get_settings()
    try:
        answer, model, demo = await generate_reply(payload, settings)
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ChatResponse(
        message=answer,
        model=model,
        provider="local-demo" if demo else "openai-compatible",
        demo_mode=demo,
    )
