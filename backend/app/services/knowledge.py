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
        if score > 0:
            ranked.append((document_id, filename, content, score))
    ranked.sort(key=lambda item: item[3], reverse=True)
    return ranked[:limit]


def rank_hybrid_results(query: str, query_vector: list[float] | None, rows: list[tuple[str, str, str, list[float] | None]], limit: int) -> list[tuple[str, str, str, float, str]]:
    """Fuse lexical and semantic ranks without mixing incompatible score scales."""
    lexical = search_chunks(query, [(doc, name, content) for doc, name, content, _ in rows])
    semantic = rank_vector_results(query_vector, rows, len(rows)) if query_vector else []
    fused: dict[tuple[str, str], dict[str, object]] = {}
    for method, ranked in (("lexical", lexical), ("semantic", semantic)):
        for position, (doc, name, content, _score) in enumerate(ranked, start=1):
            entry = fused.setdefault((doc, content), {"filename": name, "score": 0.0, "methods": []})
            entry["score"] = float(entry["score"]) + 1.0 / (60 + position)
            entry["methods"].append(method)
    results = [(doc, str(entry["filename"]), content, float(entry["score"]), "+".join(entry["methods"])) for (doc, content), entry in fused.items()]
    results.sort(key=lambda item: item[3], reverse=True)
    return results[:max(1, limit)]
