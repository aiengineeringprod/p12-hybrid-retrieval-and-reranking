"""Unit tests: reciprocal rank fusion, tsquery construction and the fixture reranker. No database."""

import pytest

from app.rerankers.fixture import coverage_score
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.sparse import MAX_QUERY_TERMS, build_tsquery
from app.retrieval.types import Candidate


def cand(name: str, index: int = 0, score: float = 0.5) -> Candidate:
    return Candidate(
        document_id=name,
        filename=f"{name}.md",
        chunk_index=index,
        classification="internal",
        content=f"text of {name}",
        score=score,
    )


def test_rrf_uses_one_over_k_plus_rank_with_one_based_ranks():
    dense = [cand("a"), cand("b")]
    sparse = [cand("b"), cand("c")]
    fused = {f.key: f for f in reciprocal_rank_fusion({"dense": dense, "sparse": sparse}, k=60)}
    assert fused["b:0"].rrf_score == pytest.approx(1 / 62 + 1 / 61, abs=1e-9)
    assert fused["a:0"].rrf_score == pytest.approx(1 / 61, abs=1e-9)
    assert fused["c:0"].rrf_score == pytest.approx(1 / 62, abs=1e-9)


def test_document_found_by_both_retrievers_outranks_single_source_at_top_rank():
    fused = reciprocal_rank_fusion({"dense": [cand("a"), cand("b")], "sparse": [cand("b")]}, k=60)
    assert [f.candidate.document_id for f in fused] == ["b", "a"]


def test_fusion_keeps_per_retriever_ranks_and_native_scores_for_evidence():
    fused = reciprocal_rank_fusion(
        {"dense": [cand("a", score=0.91)], "sparse": [cand("x"), cand("a", score=3.2)]}, k=60
    )
    entry = next(f for f in fused if f.candidate.document_id == "a")
    assert entry.ranks == {"dense": 1, "sparse": 2}
    assert entry.scores == {"dense": 0.91, "sparse": 3.2}


def test_fusion_is_deterministic_and_breaks_ties_by_best_rank_then_key():
    first = reciprocal_rank_fusion({"dense": [cand("b"), cand("a")], "sparse": [cand("a"), cand("b")]}, k=60)
    second = reciprocal_rank_fusion({"dense": [cand("b"), cand("a")], "sparse": [cand("a"), cand("b")]}, k=60)
    assert [f.key for f in first] == [f.key for f in second] == ["a:0", "b:0"]


def test_single_ranking_preserves_order_and_empty_input_is_empty():
    fused = reciprocal_rank_fusion({"dense": [cand("c"), cand("a"), cand("b")]}, k=60)
    assert [f.candidate.document_id for f in fused] == ["c", "a", "b"]
    assert reciprocal_rank_fusion({"dense": [], "sparse": []}) == []


def test_rrf_constant_must_be_positive():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"dense": [cand("a")]}, k=0)


def test_tsquery_is_or_of_quoted_terms_without_stopwords_or_duplicates():
    assert build_tsquery("How is the annual leave accrued and leave?") == "'annual' | 'leave' | 'accrued'"


def test_tsquery_neutralises_operator_injection():
    query = build_tsquery("leave' | 'x & !(y) :* ")
    assert query == "'leave' | 'x' | 'y'"


def test_tsquery_is_none_for_stopword_only_queries_and_capped_in_length():
    assert build_tsquery("what is the") is None
    many = " ".join(f"term{i}" for i in range(40))
    assert build_tsquery(many).count("|") == MAX_QUERY_TERMS - 1


def test_fixture_reranker_scores_more_coverage_higher_and_stays_in_unit_range():
    strong = coverage_score("minimum passphrase length", "Passphrases must be at least 16 characters long.")
    weak = coverage_score("minimum passphrase length", "Expense receipts are required above 25 dollars.")
    assert strong > weak
    assert 0.0 <= weak <= strong <= 1.0
    assert coverage_score("the of and", "anything") == 0.0
