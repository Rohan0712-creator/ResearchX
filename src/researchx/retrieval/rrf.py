from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    top_k: int = 5,
    k: int = 60,
) -> list[str]:
    scores = defaultdict(float)

    for ranked_list in ranked_lists:
        for rank, document_id in enumerate(ranked_list, start=1):
            scores[document_id] += 1 / (k + rank)

    return sorted(
        scores,
        key=scores.get,
        reverse=True,
    )[:top_k]