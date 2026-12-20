from app.services.knowledge import search_chunks, split_document

def test_document_chunking_preserves_text():
    text = "Chrissy AI " * 250
    chunks = split_document(text, "notes.txt")
    assert len(chunks) > 1
    assert all(chunks)

def test_lexical_search_ranks_matching_content():
    rows = [
        ("1", "a.txt", "python fastapi backend service"),
        ("2", "b.txt", "gardening and soil preparation"),
    ]
    results = search_chunks("python backend", rows)
    assert results[0][0] == "1"
    assert results[0][3] >= 2

def test_empty_query_returns_no_results():
    assert search_chunks("   ", [("1", "a.txt", "some text")]) == []
