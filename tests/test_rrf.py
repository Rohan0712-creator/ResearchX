from researchx.retrieval.rrf import reciprocal_rank_fusion


def test_rrf_combines_ranked_results():
    semantic = ["A", "B", "C"]
    keyword = ["B", "A", "D"]

    results = reciprocal_rank_fusion(
        [semantic, keyword],
        top_k=3,
    )

    assert results[0] == "A" or results[0] == "B"
    assert set(results[:2]) == {"A", "B"}


def test_rrf_returns_empty_for_empty_rankings():
    assert reciprocal_rank_fusion([]) == []