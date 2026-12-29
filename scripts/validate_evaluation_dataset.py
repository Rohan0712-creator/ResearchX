
from researchx.evaluation.dataset import load_evaluation_dataset
from researchx.vector_store.store import VectorStore


def main():
    dataset_path = "data/evaluation/retrieval_benchmark.jsonl"

    queries = load_evaluation_dataset(dataset_path)

    store = VectorStore()
    stored_ids = set(store.collection.get(include=[])["ids"])

    missing_ids = set()

    for query in queries:
        for chunk_id in query.relevant_chunk_ids:
            if chunk_id not in stored_ids:
                missing_ids.add(chunk_id)

    print(f"Benchmark questions: {len(queries)}")
    print(f"Indexed chunks: {len(stored_ids)}")

    if missing_ids:
        print(f"\nMissing chunk IDs: {len(missing_ids)}")
        for chunk_id in sorted(missing_ids):
            print(chunk_id)

        raise SystemExit(
            "\nValidation failed. Some benchmark references are invalid."
        )

    print("\nAll benchmark chunk IDs exist in ChromaDB.")
    print("Ground-truth validation successful.")


if __name__ == "__main__":
    main()
