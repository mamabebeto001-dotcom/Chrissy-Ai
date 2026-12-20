"""Local Ollama embeddings; never sends document text to a remote service in private mode."""
import math
from urllib.parse import urlparse
import httpx
from app.core.config import Settings

class EmbeddingError(RuntimeError):
    pass

def validate_embedding_url(url: str, private_mode: bool) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise EmbeddingError("EMBEDDING_BASE_URL must be a valid HTTP(S) URL.")
    if private_mode and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise EmbeddingError("Private AI mode only permits a local embeddings server.")

async def embed_texts(texts: list[str], settings: Settings) -> list[list[float]]:
    if not texts:
        return []
    validate_embedding_url(settings.embedding_base_url, settings.private_ai_mode)
    url = settings.embedding_base_url.rstrip("/") + "/api/embed"
    try:
        async with httpx.AsyncClient(timeout=settings.embedding_timeout_seconds) as client:
            response = await client.post(url, json={"model": settings.embedding_model, "input": texts})
            response.raise_for_status()
            data = response.json()
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ValueError("Embedding server returned an unexpected number of vectors")
        normalized = []
        for vector in vectors:
            if not isinstance(vector, list) or not vector or any(not isinstance(v, (int, float)) for v in vector):
                raise ValueError("Embedding server returned an invalid vector")
            normalized.append([float(v) for v in vector])
        dimensions = {len(v) for v in normalized}
        if len(dimensions) != 1:
            raise ValueError("Embedding dimensions do not match")
        return normalized
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise EmbeddingError("Local embedding model is unavailable or returned invalid data.") from exc

def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)
