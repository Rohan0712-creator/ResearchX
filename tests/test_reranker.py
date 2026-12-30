
import numpy as np
import pytest

from researchx.retrieval.reranker import CrossEncoderReranker
from researchx.vector_store.store import SearchResult


class MockCrossEncoder:
    def predict(self, pairs):
        return np.array([0.2, 0.9, 0.5])


def create_result(chunk_id: str) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_name="transformer.pdf",
        section_name="Introduction",
        start_page=1,
        end_page=2,
        text=f"Research passage {chunk_id}",
        token_count=100,
        similarity=0.5,
    )


def test_reranker_sorts_by_relevance_score():
    reranker = CrossEncoderReranker()
    reranker._model = MockCrossEncoder()

    results = [
        create_result("chunk-1"),
        create_result("chunk-2"),
        create_result("chunk-3"),
    ]

    ranked = reranker.rerank("attention mechanism", results)

    assert [result.chunk_id for result in ranked] == [
        "chunk-2",
        "chunk-3",
        "chunk-1",
    ]


def test_reranker_respects_top_k():
    reranker = CrossEncoderReranker()
    reranker._model = MockCrossEncoder()

    results = [
        create_result("chunk-1"),
        create_result("chunk-2"),
        create_result("chunk-3"),
    ]

    ranked = reranker.rerank(
        "attention mechanism",
        results,
        top_k=2,
    )

    assert len(ranked) == 2


def test_reranker_returns_empty_for_empty_results():
    reranker = CrossEncoderReranker()

    assert reranker.rerank("research query", []) == []


def test_reranker_rejects_invalid_top_k():
    reranker = CrossEncoderReranker()

    with pytest.raises(ValueError):
        reranker.rerank("research query", [], top_k=0)
