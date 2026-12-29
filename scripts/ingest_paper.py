
from pathlib import Path

from researchx.pipeline.research_pipeline import ResearchPipeline


def main():
    pdf_path = Path("data/raw/attention_is_all_you_need.pdf")

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"Research paper not found: {pdf_path.resolve()}"
        )

    pipeline = ResearchPipeline()

    result = pipeline.ingest_pdf(pdf_path)

    print("\nResearchX ingestion successful!")
    print("-" * 40)
    print(f"Document: {result.document_name}")
    print(f"Pages: {result.page_count}")
    print(f"Sections: {result.section_count}")
    print(f"Chunks: {result.chunk_count}")
    print(f"Embeddings: {result.embedding_count}")
    print("-" * 40)


if __name__ == "__main__":
    main()
