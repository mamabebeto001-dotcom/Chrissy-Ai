from datetime import datetime
from pydantic import BaseModel, ConfigDict

class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    filename: str
    character_count: int
    created_at: datetime
    chunk_count: int

class SearchRequest(BaseModel):
    query: str
    limit: int = 5

class SearchHit(BaseModel):
    document_id: str
    filename: str
    chunk_id: str
    content: str
    score: int
