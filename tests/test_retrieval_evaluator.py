
import pytest

from researchx.evaluation.evaluator import (
    EvaluationQuery,
    RetrievalEvaluator,
)
from researchx.vector_store.store import SearchResult


def make_search_result(chunk_id: str) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_name="research.pdf",
        section_name="Methodology",
        start_page=2,
        end_page=3,
        text=f"Research evidence {chunk_id}",
        token_count=100,
        similarity=0.9,
    )


def fake_search(query: str, top_k: int):
    results = ["chunk_1", "chunk_2", "chunk_3"]

    return [
        make_search_result(chunk_id)
        for chunk_id in results[:top_k]
    ]


def test_evaluator_generates_report():
    evaluator = RetrievalEvaluator(fake_search)

    queries = [
        EvaluationQuery(
            query="Which model was used?",
            relevant_chunk_ids=frozenset({"chunk_1", "chunk_3"}),
        ),
        EvaluationQuery(
            query="Which dataset was used?",
            relevant_chunk_ids=frozenset({"chunk_2"}),
        ),
    ]

    report = evaluator.evaluate(queries, k=3)

    assert report.total_queries == 2
    assert report.k == 3
    assert report.mean_precision == pytest.approx(0.5)
    assert report.mean_recall == pytest.approx(1.0)
    assert report.mrr == pytest.approx(0.75)
    assert report.mean_ndcg > 0.0
    assert len(report.results) == 2


def test_evaluator_rejects_empty_dataset():
    evaluator = RetrievalEvaluator(fake_search)

    with pytest.raises(ValueError, match="dataset"):
        evaluator.evaluate([], k=5)


def test_evaluation_query_rejects_empty_query():
    with pytest.raises(ValueError, match="query"):
        EvaluationQuery(
            query=" ",
            relevant_chunk_ids=frozenset({"chunk_1"}),
        )
