from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=30_000)

    @field_validator("content")
    @classmethod
    def normalize_content(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message content cannot be blank.")
        return value


class ChatRequest(BaseModel):
    conversation_id: str | None = Field(default=None, min_length=1, max_length=36)
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)
    language: str = Field(default="auto", min_length=2, max_length=30)

    @field_validator("language")
    @classmethod
    def normalize_language(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("Language cannot be blank.")
        return value

    @model_validator(mode="after")
    def require_user_turn_at_end(self):
        if self.messages[-1].role != "user":
            raise ValueError("The final chat message must be from the user.")
        return self


class ChatResponse(BaseModel):
    message: str
    model: str
    provider: str
    demo_mode: bool
