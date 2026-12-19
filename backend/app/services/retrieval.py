"""Minimal in-memory retrieval baseline; replace with a persistent vector store for production."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class TextChunk:
    source: str
    text: str


def chunk_text(text: str, source: str = "uploaded-text", size: int = 900, overlap: int = 120) -> list[TextChunk]:
    if size < 100 or overlap < 0 or overlap >= size:
        raise ValueError("Require size >= 100 and 0 <= overlap < size")
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    chunks: list[TextChunk] = []
    step = size - overlap
    for start in range(0, len(clean), step):
        piece = clean[start:start + size]
        if piece:
            chunks.append(TextChunk(source=source, text=piece))
        if start + size >= len(clean):
            break
    return chunks


def lexical_search(query: str, chunks: list[TextChunk], limit: int = 5) -> list[TextChunk]:
    terms = set(re.findall(r"\w+", query.lower()))
    if not terms:
        return []
    ranked = []
    for chunk in chunks:
        words = re.findall(r"\w+", chunk.text.lower())
        score = sum(words.count(term) for term in terms)
        if score:
            ranked.append((score, chunk))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in ranked[:max(1, limit)]]
