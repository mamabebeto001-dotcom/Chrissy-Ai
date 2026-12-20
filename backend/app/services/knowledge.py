"""Chunking and hybrid lexical/vector ranking for private knowledge."""
import re
from app.services.retrieval import chunk_text
from app.services.embeddings import cosine_similarity

def split_document(text: str, filename: str) -> list[str]:
    return [item.text for item in chunk_text(text, source=filename, size=900, overlap=120)]

def search_chunks(query: str, rows: list[tuple[str, str, str]]) -> list[tuple[str, str, str, int]]:
    terms = set(re.findall(r"\w+", query.lower()))
    if not terms:
        return []
    scored = []
    for document_id, filename, content in rows:
        words = re.findall(r"\w+", content.lower())
        score = sum(words.count(term) for term in terms)
        if score:
            scored.append((document_id, filename, content, score))
    scored.sort(key=lambda item: item[3], reverse=True)
    return scored

def rank_vector_results(query_vector: list[float], rows: list[tuple[str, str, str, list[float] | None]], limit: int) -> list[tuple[str, str, str, float]]:
    ranked = []
    for document_id, filename, content, vector in rows:
        if vector is None or len(vector) != len(query_vector):
            continue
        score = cosine_similarity(query_vector, vector)
        ranked.append((document_id, filename, content, score))
    ranked.sort(key=lambda item: item[3], reverse=True)
    return ranked[:limit]
