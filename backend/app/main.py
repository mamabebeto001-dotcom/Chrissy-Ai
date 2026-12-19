from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import get_settings
from app.api.routes.chat import router as chat_router

settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.1.0", description="Secure API foundation for Chrissy AI.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "chrissy-ai-api"}


app.include_router(chat_router, prefix=settings.api_prefix)
