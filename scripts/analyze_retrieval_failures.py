
import json
from pathlib import Path

from researchx.evaluation.dataset import load_evaluation_dataset


def main():
    dataset_path = Path("data/evaluation/retrieval_benchmark.jsonl")
    report_path = Path("data/evaluation/retrieval_report.json")

    queries = load_evaluation_dataset(dataset_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    expected_by_query = {
        item.query: set(item.relevant_chunk_ids)
        for item in queries
    }

    failure_count = 0

    print("\n========== RETRIEVAL FAILURE ANALYSIS ==========")

    for result in report["results"]:
        expected = expected_by_query[result["query"]]
        retrieved = set(result["retrieved_chunk_ids"])

        found = expected.intersection(retrieved)
        missed = expected.difference(retrieved)

        if missed:
            failure_count += 1

            print(f"\nQuery: {result['query']}")
            print(f"Relevant chunks: {len(expected)}")
            print(f"Found chunks: {len(found)}")
            print(f"Missed chunks: {len(missed)}")
            print(f"Reciprocal rank: {result['reciprocal_rank']:.4f}")

            for chunk_id in sorted(missed):
                print(f"  Missing: {chunk_id}")

    print("\n==============================================")
    print(f"Queries with missed relevant chunks: {failure_count}")
    print(f"Total evaluation questions: {len(queries)}")


if __name__ == "__main__":
    main()
