from typing import Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=30_000)


class ChatRequest(BaseModel):
    conversation_id: str | None = Field(default=None, min_length=1, max_length=36)
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)
    language: str = Field(default="auto", min_length=2, max_length=30)


class ChatResponse(BaseModel):
    message: str
    model: str
    provider: str
    demo_mode: bool
