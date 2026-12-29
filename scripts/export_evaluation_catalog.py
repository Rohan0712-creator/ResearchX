
import csv
from pathlib import Path

from researchx.vector_store.store import VectorStore


def main():
    store = VectorStore()

    records = store.collection.get(
        include=["documents", "metadatas"]
    )

    if not records["ids"]:
        raise SystemExit(
            "No indexed chunks found. Ingest a research PDF first."
        )

    output_path = Path("data/evaluation/chunk_catalog.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "chunk_id",
                "document_name",
                "section_name",
                "start_page",
                "end_page",
                "text",
            ],
        )

        writer.writeheader()

        for chunk_id, text, metadata in zip(
            records["ids"],
            records["documents"],
            records["metadatas"],
        ):
            writer.writerow(
                {
                    "chunk_id": chunk_id,
                    "document_name": metadata["document_name"],
                    "section_name": metadata["section_name"],
                    "start_page": metadata["start_page"],
                    "end_page": metadata["end_page"],
                    "text": text,
                }
            )

    print(f"Exported {len(records['ids'])} chunks.")
    print(f"Catalog: {output_path.resolve()}")


if __name__ == "__main__":
    main()
