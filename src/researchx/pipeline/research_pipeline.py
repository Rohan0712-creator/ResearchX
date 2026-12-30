
from dataclasses import dataclass
from pathlib import Path

from researchx.chunking.chunker import SemanticChunker
from researchx.embeddings.embedding_service import EmbeddingService
from researchx.ingestion.document import ResearchDocument
from researchx.ingestion.pdf_loader import PDFLoader
from researchx.llm.config import LLMConfig
from researchx.llm.rag_generator import RAGAnswer, RAGGenerator
from researchx.llm.service import LLMService
from researchx.retrieval.hybrid_retriever import HybridRetriever
from researchx.vector_store.store import SearchResult, VectorStore


@dataclass(frozen=True)
class IngestionResult:
    document_name: str
    page_count: int
    section_count: int
    chunk_count: int
    embedding_count: int


class ResearchPipeline:
    """Orchestrate ingestion, retrieval, and evidence-grounded RAG."""

    def __init__(
        self,
        pdf_loader: PDFLoader | None = None,
        chunker: SemanticChunker | None = None,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        hybrid_retriever: HybridRetriever | None = None,
        rag_generator: RAGGenerator | None = None,
    ):
        self.pdf_loader = pdf_loader or PDFLoader()
        self.chunker = chunker or SemanticChunker()
        self.embedding_service = (
            embedding_service or EmbeddingService()
        )
        self.vector_store = vector_store or VectorStore()
        self.hybrid_retriever = (
            hybrid_retriever
            or HybridRetriever(self.vector_store)
        )
        self.rag_generator = rag_generator

    def ingest_pdf(
        self,
        file_path: str | Path,
    ) -> IngestionResult:
        """Load, chunk, embed, and index a research PDF."""

        document: ResearchDocument = self.pdf_loader.load(
            file_path
        )

        chunks = self.chunker.chunk_document(
            sections=document.sections,
            document_name=document.file_name,
        )

        embeddings = self.embedding_service.embed_chunks(
            chunks
        )

        self.vector_store.upsert(
            chunks=chunks,
            embeddings=embeddings,
        )

        return IngestionResult(
            document_name=document.file_name,
            page_count=document.page_count,
            section_count=len(document.sections),
            chunk_count=len(chunks),
            embedding_count=len(embeddings),
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Retrieve and rerank relevant research passages."""

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query_vectors = self.embedding_service.embed_texts(
            [query.strip()]
        )

        return self.hybrid_retriever.retrieve(
            query=query.strip(),
            query_embedding=query_vectors[0],
            top_k=top_k,
        )

    def answer(
        self,
        question: str,
        top_k: int = 5,
    ) -> RAGAnswer:
        """Generate an answer grounded in retrieved research evidence."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        results = self.search(question, top_k=top_k)

        if self.rag_generator is None:
            config = LLMConfig.from_environment()
            llm_service = LLMService(config)
            self.rag_generator = RAGGenerator(llm_service)

        return self.rag_generator.generate(
            question=question,
            results=results,
        )
