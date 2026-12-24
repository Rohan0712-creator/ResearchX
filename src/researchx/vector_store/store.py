
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np

from researchx.chunking.chunk import TextChunk
from researchx.embeddings.embedding_service import EmbeddingVector
from researchx.vector_store.config import VectorStoreConfig


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    document_name: str
    section_name: str
    start_page: int
    end_page: int
    text: str
    token_count: int
    similarity: float


class VectorStore:
    """Persistent vector storage and semantic retrieval."""

    def __init__(
        self,
        config: VectorStoreConfig | None = None,
    ):
        self.config = config or VectorStoreConfig()

        self.client = chromadb.PersistentClient(
            path=str(Path(self.config.persist_directory))
        )

        collection_metadata = {
            "hnsw:space": "cosine",
            "embedding_model": self.config.embedding_model,
            "embedding_dimension": self.config.embedding_dimension,
        }

        self.collection = self.client.get_or_create_collection(
            name=self.config.collection_name,
            metadata=collection_metadata,
        )

        self._validate_collection()

    def _validate_collection(self):
        """Prevent incompatible embedding configurations."""

        metadata = self.collection.metadata or {}

        if metadata.get("embedding_model") != (
            self.config.embedding_model
        ):
            raise ValueError(
                "Embedding model mismatch with existing collection."
            )

        if metadata.get("embedding_dimension") != (
            self.config.embedding_dimension
        ):
            raise ValueError(
                "Embedding dimension mismatch with existing collection."
            )

        if metadata.get("hnsw:space") != "cosine":
            raise ValueError(
                "Collection must use cosine distance."
            )

    def upsert(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[EmbeddingVector],
    ) -> None:
        """Insert or update chunks and their embeddings."""

        if not chunks and not embeddings:
            return

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings must have equal lengths."
            )

        chunk_ids = [chunk.chunk_id for chunk in chunks]
        embedding_ids = [
            embedding.chunk_id for embedding in embeddings
        ]

        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Duplicate chunk IDs detected.")

        if len(set(embedding_ids)) != len(embedding_ids):
            raise ValueError("Duplicate embedding IDs detected.")

        if chunk_ids != embedding_ids:
            raise ValueError(
                "Chunk and embedding IDs must match in the same order."
            )

        for embedding in embeddings:
            if embedding.model_name != self.config.embedding_model:
                raise ValueError(
                    "Embedding model does not match vector store configuration."
                )

            if embedding.dimension != self.config.embedding_dimension:
                raise ValueError(
                    "Embedding dimension does not match vector store configuration."
                )

            if len(embedding.vector) != self.config.embedding_dimension:
                raise ValueError(
                    "Embedding vector has an invalid dimension."
                )

            if not np.isfinite(embedding.vector).all():
                raise ValueError(
                    "Embedding contains invalid numerical values."
                )

        self.collection.upsert(
            ids=chunk_ids,
            embeddings=[
                list(embedding.vector)
                for embedding in embeddings
            ],
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {
                    "document_name": chunk.document_name,
                    "section_name": chunk.section_name,
                    "chunk_index": chunk.chunk_index,
                    "start_page": chunk.start_page,
                    "end_page": chunk.end_page,
                    "token_count": chunk.token_count,
                }
                for chunk in chunks
            ],
        )

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Retrieve the most relevant research chunks."""

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query_vector = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if query_vector.ndim != 1:
            raise ValueError(
                "Query embedding must be a one-dimensional vector."
            )

        if len(query_vector) != self.config.embedding_dimension:
            raise ValueError(
                "Query embedding has an invalid dimension."
            )

        if not np.isfinite(query_vector).all():
            raise ValueError(
                "Query embedding contains invalid numerical values."
            )

        if not np.linalg.norm(query_vector):
            raise ValueError(
                "Query embedding cannot be a zero vector."
            )

        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=min(top_k, self.collection.count()),
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        search_results = []

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for chunk_id, document, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
        ):
            similarity = 1.0 - float(distance)

            search_results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    document_name=metadata["document_name"],
                    section_name=metadata["section_name"],
                    start_page=metadata["start_page"],
                    end_page=metadata["end_page"],
                    text=document,
                    token_count=metadata["token_count"],
                    similarity=similarity,
                )
            )

        return search_results
