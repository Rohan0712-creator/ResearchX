import numpy as np
import pytest

from researchx.chunking.chunk import TextChunk
from researchx.embeddings.config import EmbeddingConfig
from researchx.embeddings.embedding_service import EmbeddingService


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

    def get_sentence_embedding_dimension(self):
        return 384

def make_chunk(chunk_id, text):
    return TextChunk(
        chunk_id=chunk_id,
        document_name="research.pdf",
        section_name="Methodology",
        chunk_index=0,
        start_page=2,
        end_page=3,
        text=text,
        token_count=20,
    )

def make_service():
    return EmbeddingService(
        config=EmbeddingConfig(),
        model=FakeEmbeddingModel(),
    )

def test_embedding_generates_384_dimension_vectors():
    service = make_service()

    vectors = service.embed_texts(
        ["Deep learning for plant disease detection."]
    )

    assert len(vectors) == 1
    assert len(vectors[0]) == 384

def test_embedding_rejects_empty_text():
    service = make_service()

    with pytest.raises(ValueError):
        service.embed_texts(["   "])

def test_embedding_handles_empty_input():
    service = make_service()

    assert service.embed_texts([]) == []

def test_embedding_preserves_chunk_identity():
    service = make_service()
    chunk = make_chunk(
        "chunk-001",
        "The proposed model uses convolutional neural networks.",
    )

    results = service.embed_chunks([chunk])

    assert len(results) == 1
    assert results[0].chunk_id == "chunk-001"
    assert results[0].dimension == 384
    assert results[0].model_name == (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

def test_embedding_rejects_wrong_vector_dimension():
    service = EmbeddingService(
        config=EmbeddingConfig(expected_dimension=384),
        model=FakeEmbeddingModelWrongDimension(),
    )

    with pytest.raises(ValueError, match="dimension mismatch"):
        service.embed_texts(["Research paper content."])

class FakeEmbeddingModelWrongDimension(FakeEmbeddingModel):
    def get_sentence_embedding_dimension(self):
        return 768