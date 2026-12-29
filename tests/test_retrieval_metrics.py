
import pytest

from researchx.evaluation.metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

RETRIEVED = ["A", "B", "C", "D", "E"]
RELEVANT = {"A", "C"}


def test_precision_at_k():
    assert precision_at_k(RETRIEVED, RELEVANT, 5) == 0.4


def test_recall_at_k():
    assert recall_at_k(RETRIEVED, RELEVANT, 5) == 1.0


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank(RETRIEVED, RELEVANT, 5) == 1.0


def test_ndcg_at_k():
    score = ndcg_at_k(RETRIEVED, RELEVANT, 5)

    assert 0.0 < score <= 1.0


def test_retrieval_metrics_reject_invalid_k():
    with pytest.raises(ValueError, match="positive"):
        precision_at_k(RETRIEVED, RELEVANT, 0)


def test_retrieval_metrics_reject_empty_relevant_ids():
    with pytest.raises(ValueError, match="Relevant IDs"):
        recall_at_k(RETRIEVED, set(), 5)
