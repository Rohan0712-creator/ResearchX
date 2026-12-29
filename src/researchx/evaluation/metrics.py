
import math
from collections.abc import Sequence


def _validate_inputs(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> list[str]:
    if k <= 0:
        raise ValueError("k must be positive.")

    if not relevant_ids:
        raise ValueError("Relevant IDs cannot be empty.")

    # Prevent duplicate results from inflating evaluation scores.
    return list(dict.fromkeys(retrieved_ids))[:k]


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    retrieved = _validate_inputs(retrieved_ids, relevant_ids, k)

    relevant_count = sum(
        chunk_id in relevant_ids for chunk_id in retrieved
    )

    return relevant_count / k


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    retrieved = _validate_inputs(retrieved_ids, relevant_ids, k)

    relevant_count = sum(
        chunk_id in relevant_ids for chunk_id in retrieved
    )

    return relevant_count / len(relevant_ids)


def mean_reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    retrieved = _validate_inputs(retrieved_ids, relevant_ids, k)

    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    retrieved = _validate_inputs(retrieved_ids, relevant_ids, k)

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved, start=1)
        if chunk_id in relevant_ids
    )

    ideal_relevant_count = min(len(relevant_ids), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / idcg if idcg else 0.0
