
import json
from pathlib import Path

from researchx.evaluation.evaluator import EvaluationQuery


def load_evaluation_dataset(
    file_path: str | Path,
) -> list[EvaluationQuery]:
    """Load manually labelled retrieval questions from JSONL."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {path}"
        )

    queries = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}."
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} must contain a JSON object."
                )

            query = record.get("query")
            relevant_ids = record.get("relevant_chunk_ids")

            if not isinstance(query, str):
                raise ValueError(
                    f"Query on line {line_number} must be a string."
                )

            if not isinstance(relevant_ids, list):
                raise ValueError(
                    f"Relevant chunk IDs on line {line_number} "
                    "must be a list."
                )

            if any(
                not isinstance(chunk_id, str) or not chunk_id.strip()
                for chunk_id in relevant_ids
            ):
                raise ValueError(
                    f"Invalid chunk ID on line {line_number}."
                )

            if len(set(relevant_ids)) != len(relevant_ids):
                raise ValueError(
                    f"Duplicate chunk IDs on line {line_number}."
                )

            queries.append(
                EvaluationQuery(
                    query=query,
                    relevant_chunk_ids=frozenset(relevant_ids),
                )
            )

    if not queries:
        raise ValueError("Evaluation dataset cannot be empty.")

    return queries
