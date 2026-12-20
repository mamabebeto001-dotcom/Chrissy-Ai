from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import get_settings
from app.api.routes.auth import router as auth_router
from app.api.routes.chat import router as chat_router
from app.api.routes.code import router as code_router
from app.api.routes.conversations import router as conversations_router
from app.api.routes.projects import router as projects_router
from app.api.routes.system import router as system_router
from app.api.routes.files import router as files_router
from app.api.routes.models import router as models_router
from app.api.routes.knowledge import router as knowledge_router

settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.2.0", description="Chrissy AI API with authenticated accounts and conversation storage.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "chrissy-ai-api"}


app.include_router(system_router)
app.include_router(auth_router, prefix=settings.api_prefix)
app.include_router(chat_router, prefix=settings.api_prefix)
app.include_router(code_router, prefix=settings.api_prefix)
app.include_router(conversations_router, prefix=settings.api_prefix)
app.include_router(projects_router, prefix=settings.api_prefix)
app.include_router(files_router, prefix=settings.api_prefix)
app.include_router(models_router, prefix=settings.api_prefix)
app.include_router(knowledge_router, prefix=settings.api_prefix)
