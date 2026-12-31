
import numpy as np
import pytest

from researchx.embeddings.config import EmbeddingConfig
from researchx.embeddings.embedding_service import EmbeddingService
from researchx.ingestion.document import (
    DocumentMetadata,
    DocumentSection,
    ResearchDocument,
)
from researchx.llm.citation_validator import CitationValidator
from researchx.llm.context_builder import EvidenceSource
from researchx.llm.rag_generator import RAGAnswer
from researchx.pipeline.research_pipeline import ResearchPipeline
from researchx.vector_store.config import VectorStoreConfig
from researchx.vector_store.store import VectorStore


class FakePDFLoader:
    def load(self, file_path):
        section_text = (
            "The researchers proposed a deep learning model "
            "for plant disease classification. The model uses "
            "convolutional neural networks to identify diseases "
            "from agricultural leaf images. The experiment "
            "evaluates classification performance using accuracy "
            "and other evaluation metrics. The research compares "
            "the proposed architecture with existing methods "
            "and discusses the experimental results."
        )

        return ResearchDocument(
            file_name="plant_research.pdf",
            source_path=str(file_path),
            page_count=5,
            metadata=DocumentMetadata(
                title="Plant Disease Classification"
            ),
            pages=[],
            sections=[
                DocumentSection(
                    name="Methodology",
                    start_page=2,
                    end_page=4,
                    text=section_text,
                )
            ],
        )


class FakeEmbeddingModel:
    def encode(
        self,
        sentences,
        batch_size,
        show_progress_bar,
        convert_to_numpy,
        normalize_embeddings,
    ):
        return np.ones(
            (len(sentences), 384),
            dtype=np.float32,
        )

    def get_embedding_dimension(self):
        return 384


class FakeRAGGenerator:
    def __init__(self):
        self.called = False
        self.received_results = []

    def generate(self, question, results):
        self.called = True
        self.received_results = results

        answer = (
            "The researchers used convolutional "
            "neural networks [S1]."
        )

        sources = (
            EvidenceSource(
                source_id="S1",
                document_name=results[0].document_name,
                section_name=results[0].section_name,
                start_page=results[0].start_page,
                end_page=results[0].end_page,
                similarity=results[0].similarity,
            ),
        )

        return RAGAnswer(
            question=question,
            answer=answer,
            sources=sources,
            provider="gemini",
            model="test-model",
            abstained=False,
            citation_validation=CitationValidator().validate(
                answer,
                sources,
            ),
        )


def make_pipeline(tmp_path):
    embedding_service = EmbeddingService(
        config=EmbeddingConfig(),
        model=FakeEmbeddingModel(),
    )

    vector_store = VectorStore(
        VectorStoreConfig(
            collection_name="pipeline_test",
            persist_directory=str(tmp_path / "vector_db"),
        )
    )

    return ResearchPipeline(
        pdf_loader=FakePDFLoader(),
        embedding_service=embedding_service,
        vector_store=vector_store,
    )


def test_pipeline_ingests_research_document(tmp_path):
    pipeline = make_pipeline(tmp_path)

    result = pipeline.ingest_pdf("plant_research.pdf")

    assert result.document_name == "plant_research.pdf"
    assert result.page_count == 5
    assert result.section_count == 1
    assert result.chunk_count > 0
    assert result.embedding_count == result.chunk_count


def test_pipeline_search_returns_research_evidence(tmp_path):
    pipeline = make_pipeline(tmp_path)

    pipeline.ingest_pdf("plant_research.pdf")

    results = pipeline.search(
        "Which deep learning model was used?",
        top_k=3,
    )

    assert len(results) > 0
    assert results[0].document_name == "plant_research.pdf"
    assert results[0].section_name == "Methodology"
    assert results[0].start_page == 2
    assert "convolutional neural networks" in results[0].text


def test_pipeline_rejects_empty_search_query(tmp_path):
    pipeline = make_pipeline(tmp_path)

    with pytest.raises(ValueError, match="Search query"):
        pipeline.search("   ")


def test_pipeline_generates_rag_answer(tmp_path):
    pipeline = make_pipeline(tmp_path)
    fake_generator = FakeRAGGenerator()
    pipeline.rag_generator = fake_generator

    pipeline.ingest_pdf("plant_research.pdf")

    result = pipeline.answer(
        "Which deep learning model was used?",
        top_k=3,
    )

    assert fake_generator.called is True
    assert len(fake_generator.received_results) > 0
    assert result.provider == "gemini"
    assert result.answer.endswith("[S1].")
    assert result.abstained is False
    assert result.citation_validation.is_valid


def test_pipeline_rejects_empty_rag_question(tmp_path):
    pipeline = make_pipeline(tmp_path)

    with pytest.raises(ValueError, match="[Qq]uestion"):
        pipeline.answer("   ")


def test_pipeline_uses_injected_rag_generator(tmp_path):
    pipeline = make_pipeline(tmp_path)
    fake_generator = FakeRAGGenerator()
    pipeline.rag_generator = fake_generator

    pipeline.ingest_pdf("plant_research.pdf")
    pipeline.answer("Explain the proposed model.")

    assert fake_generator.called is True
