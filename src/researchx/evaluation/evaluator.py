
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from researchx.evaluation.metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from researchx.vector_store.store import SearchResult


@dataclass(frozen=True)
class EvaluationQuery:
    query: str
    relevant_chunk_ids: frozenset[str]

    def __post_init__(self):
        if not self.query.strip():
            raise ValueError("Evaluation query cannot be empty.")

        if not self.relevant_chunk_ids:
            raise ValueError("Relevant chunk IDs cannot be empty.")

        if any(not chunk_id.strip() for chunk_id in self.relevant_chunk_ids):
            raise ValueError("Relevant chunk IDs cannot contain empty values.")


@dataclass(frozen=True)
class QueryEvaluation:
    query: str
    retrieved_chunk_ids: tuple[str, ...]
    precision: float
    recall: float
    reciprocal_rank: float
    ndcg: float


@dataclass(frozen=True)
class EvaluationReport:
    k: int
    total_queries: int
    mean_precision: float
    mean_recall: float
    mrr: float
    mean_ndcg: float
    results: tuple[QueryEvaluation, ...]


class RetrievalEvaluator:
    """Evaluate retrieval quality against labelled evidence."""

    def __init__(
        self,
        search_fn: Callable[[str, int], Sequence[SearchResult]],
    ):
        self.search_fn = search_fn

    def evaluate(
        self,
        queries: Sequence[EvaluationQuery],
        k: int = 5,
    ) -> EvaluationReport:
        if k <= 0:
            raise ValueError("k must be positive.")

        if not queries:
            raise ValueError("Evaluation dataset cannot be empty.")

        results = []

        for item in queries:
            search_results = self.search_fn(item.query, k)

            retrieved_ids = [
                result.chunk_id for result in search_results
            ]

            relevant_ids = item.relevant_chunk_ids

            results.append(
                QueryEvaluation(
                    query=item.query,
                    retrieved_chunk_ids=tuple(retrieved_ids),
                    precision=precision_at_k(
                        retrieved_ids, relevant_ids, k
                    ),
                    recall=recall_at_k(
                        retrieved_ids, relevant_ids, k
                    ),
                    reciprocal_rank=mean_reciprocal_rank(
                        retrieved_ids, relevant_ids, k
                    ),
                    ndcg=ndcg_at_k(
                        retrieved_ids, relevant_ids, k
                    ),
                )
            )

        count = len(results)

        return EvaluationReport(
            k=k,
            total_queries=count,
            mean_precision=sum(
                result.precision for result in results
            ) / count,
            mean_recall=sum(
                result.recall for result in results
            ) / count,
            mrr=sum(
                result.reciprocal_rank for result in results
            ) / count,
            mean_ndcg=sum(
                result.ndcg for result in results
            ) / count,
            results=tuple(results),
        )
