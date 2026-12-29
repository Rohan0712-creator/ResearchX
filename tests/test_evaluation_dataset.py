
import json

import pytest

from researchx.evaluation.dataset import load_evaluation_dataset


def test_load_evaluation_dataset(tmp_path):
    dataset_path = tmp_path / "benchmark.jsonl"

    record = {
        "query": "Which architecture was used?",
        "relevant_chunk_ids": ["chunk_1", "chunk_2"],
    }

    dataset_path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    queries = load_evaluation_dataset(dataset_path)

    assert len(queries) == 1
    assert queries[0].query == "Which architecture was used?"
    assert queries[0].relevant_chunk_ids == frozenset(
        {"chunk_1", "chunk_2"}
    )


def test_reject_invalid_json(tmp_path):
    dataset_path = tmp_path / "benchmark.jsonl"
    dataset_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_evaluation_dataset(dataset_path)


def test_reject_empty_dataset(tmp_path):
    dataset_path = tmp_path / "benchmark.jsonl"
    dataset_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="cannot be empty"):
        load_evaluation_dataset(dataset_path)


def test_reject_duplicate_chunk_ids(tmp_path):
    dataset_path = tmp_path / "benchmark.jsonl"

    record = {
        "query": "Which model was used?",
        "relevant_chunk_ids": ["chunk_1", "chunk_1"],
    }

    dataset_path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_evaluation_dataset(dataset_path)
