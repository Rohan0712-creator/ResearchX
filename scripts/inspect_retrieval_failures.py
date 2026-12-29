
import json
from pathlib import Path

from researchx.vector_store.store import VectorStore


def main():
    report_path = Path("data/evaluation/retrieval_report.json")
    benchmark_path = Path("data/evaluation/retrieval_benchmark.jsonl")

    report = json.loads(report_path.read_text(encoding="utf-8"))

    benchmark = [
        json.loads(line)
        for line in benchmark_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    expected_by_query = {
        item["query"]: set(item["relevant_chunk_ids"])
        for item in benchmark
    }

    store = VectorStore()

    print("\n========== CHUNK CONTENT INSPECTION ==========")

    for result in report["results"]:
        query = result["query"]
        expected = expected_by_query[query]
        retrieved = set(result["retrieved_chunk_ids"])

        missed = expected - retrieved

        if not missed:
            continue

        print(f"\n\nQUERY: {query}")

        # Display expected chunks that were missed.
        for chunk_id in sorted(missed):
            record = store.collection.get(
                ids=[chunk_id],
                include=["documents", "metadatas"],
            )

            if not record["ids"]:
                print(f"\nMISSING FROM DATABASE: {chunk_id}")
                continue

            print("\n--- EXPECTED BUT NOT RETRIEVED ---")
            print(f"Chunk ID: {chunk_id}")
            print(f"Metadata: {record['metadatas'][0]}")
            print(f"Text: {record['documents'][0][:1200]}")

        # Display chunks that were actually retrieved.
        retrieved_ids = list(result["retrieved_chunk_ids"])

        if retrieved_ids:
            records = store.collection.get(
                ids=retrieved_ids,
                include=["documents", "metadatas"],
            )

            print("\n--- ACTUALLY RETRIEVED CHUNKS ---")

            for chunk_id, document, metadata in zip(
                records["ids"],
                records["documents"],
                records["metadatas"],
            ):
                print(f"\nChunk ID: {chunk_id}")
                print(f"Metadata: {metadata}")
                print(f"Text: {document[:500]}")

    print("\n========== INSPECTION COMPLETE ==========")


if __name__ == "__main__":
    main()
