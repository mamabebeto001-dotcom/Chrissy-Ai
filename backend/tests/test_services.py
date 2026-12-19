import pytest
from app.services.language import normalize_language, language_instruction
from app.services.project_templates import create_static_web_project
from app.services.retrieval import TextChunk, chunk_text, lexical_search


def test_language_normalization_and_instruction():
    assert normalize_language("rw-RW") == "rw"
    assert "Kinyarwanda" in language_instruction("rw")


def test_project_template_is_complete_and_safe():
    files = create_static_web_project("Chrissy demo")
    assert {f["path"] for f in files} == {"index.html", "styles.css", "app.js", "README.md"}
    assert all(".." not in f["path"] for f in files)


def test_chunk_text_overlap_and_empty():
    chunks = chunk_text("a" * 1200, size=500, overlap=50)
    assert len(chunks) == 3
    assert chunk_text("   ") == []


def test_retrieval_ranks_matching_chunks():
    chunks = [TextChunk("a", "apple apple tree"), TextChunk("b", "river stone")]
    assert lexical_search("apple", chunks)[0].source == "a"


def test_reject_invalid_chunk_settings():
    with pytest.raises(ValueError):
        chunk_text("hello", size=80)
