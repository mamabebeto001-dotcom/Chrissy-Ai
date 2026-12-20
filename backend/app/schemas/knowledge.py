from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field

class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    filename: str
    character_count: int
    created_at: datetime
    chunk_count: int
    embedding_status: str = "not_configured"

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    limit: int = Field(default=5, ge=1, le=20)
    mode: str = Field(default="hybrid", pattern="^(hybrid|semantic|lexical)$")

class SearchHit(BaseModel):
    document_id: str
    filename: str
    chunk_id: str
    content: str
    score: float
    retrieval: str
