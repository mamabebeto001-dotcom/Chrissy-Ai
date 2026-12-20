"""Private document chunking and lexical retrieval baseline."""
import re
from app.services.retrieval import chunk_text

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
