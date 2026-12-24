
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from researchx.chunking.chunk import TextChunk
from researchx.embeddings.config import EmbeddingConfig


class EmbeddingModel(Protocol):
    """Interface expected from an embedding model."""

    def encode(
        self,
        sentences: list[str],
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
    ) -> np.ndarray:
        ...

    def get_embedding_dimension(self) -> int:
        ...


@dataclass(frozen=True)
class EmbeddingVector:
    """Embedding and identity metadata for a research chunk."""

    chunk_id: str
    model_name: str
    dimension: int
    vector: tuple[float, ...]


class EmbeddingService:
    """Generate validated embeddings for research text."""

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        model: EmbeddingModel | None = None,
    ):
        self.config = config or EmbeddingConfig()
        self._model = model

    def _load_model(self) -> EmbeddingModel:
        """Load the configured Sentence Transformer model."""

        if self._model is None:
            from sentence_transformers import SentenceTransformer

            model_args = {}

            if self.config.device is not None:
                model_args["device"] = self.config.device

            self._model = SentenceTransformer(
                self.config.model_name,
                **model_args,
            )

        actual_dimension = (
            self._model.get_embedding_dimension()
        )

        if actual_dimension != self.config.expected_dimension:
            raise ValueError(
                "Embedding dimension mismatch: "
                f"expected {self.config.expected_dimension}, "
                f"received {actual_dimension}."
            )

        return self._model

    def embed_texts(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """Convert text inputs into validated embedding vectors."""

        if not texts:
            return []

        normalized_texts = []

        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    "Every input text must be a non-empty string."
                )

            normalized_texts.append(text.strip())

        model = self._load_model()

        raw_vectors = model.encode(
            normalized_texts,
            batch_size=self.config.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.config.normalize_embeddings,
        )

        vectors = np.asarray(
            raw_vectors,
            dtype=np.float32,
        )

        expected_shape = (
            len(normalized_texts),
            self.config.expected_dimension,
        )

        if vectors.shape != expected_shape:
            raise ValueError(
                f"Invalid embedding shape: {vectors.shape}. "
                f"Expected: {expected_shape}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Embedding vectors contain invalid numerical values."
            )

        return vectors.tolist()

    def embed_chunks(
        self,
        chunks: Sequence[TextChunk],
    ) -> list[EmbeddingVector]:
        """Generate embeddings while preserving chunk identity."""

        if not chunks:
            return []

        vectors = self.embed_texts(
            [chunk.text for chunk in chunks]
        )

        return [
            EmbeddingVector(
                chunk_id=chunk.chunk_id,
                model_name=self.config.model_name,
                dimension=len(vector),
                vector=tuple(vector),
            )
            for chunk, vector in zip(chunks, vectors)
        ]
