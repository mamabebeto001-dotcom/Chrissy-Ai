from app.services.embeddings import cosine_similarity
from app.services.knowledge import rank_vector_results, rank_hybrid_results


def test_cosine_similarity():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_vector_search_ranks_semantic_matches():
    rows = [("1", "a.txt", "software development", [1.0, 0.0]), ("2", "b.txt", "farming", [0.0, 1.0])]
    results = rank_vector_results([0.9, 0.1], rows, 2)
    assert results[0][0] == "1"


def test_dimension_mismatch_is_ignored():
    assert rank_vector_results([1.0, 0.0], [("1", "a", "x", [1.0])], 5) == []


def test_hybrid_search_fuses_lexical_and_semantic_rankings():
    rows = [("1", "a.txt", "python backend development", [0.8, 0.2]), ("2", "b.txt", "react frontend interface", [0.7, 0.3]), ("3", "c.txt", "farm soil crops", [0.0, 1.0])]
    results = rank_hybrid_results("python development", [0.75, 0.25], rows, 3)
    assert results[0][0] == "1"
    assert "lexical" in results[0][4]
    assert "semantic" in results[0][4]


def test_hybrid_search_works_without_embeddings():
    results = rank_hybrid_results("python", None, [("1", "a.txt", "python backend development", None)], 3)
    assert results[0][0] == "1"
    assert results[0][4] == "lexical"
