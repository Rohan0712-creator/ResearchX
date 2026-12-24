
import pytest

from researchx.chunking.chunk import TextChunk
from researchx.embeddings.embedding_service import EmbeddingVector
from researchx.vector_store.config import VectorStoreConfig
from researchx.vector_store.store import VectorStore

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def make_chunk(chunk_id, text):
    return TextChunk(
        chunk_id=chunk_id,
        document_name="plant_research.pdf",
        section_name="Results",
        chunk_index=0,
        start_page=3,
        end_page=4,
        text=text,
        token_count=20,
    )


def make_embedding(chunk_id, vector):
    return EmbeddingVector(
        chunk_id=chunk_id,
        model_name=MODEL_NAME,
        dimension=3,
        vector=tuple(vector),
    )


def make_store(tmp_path):
    config = VectorStoreConfig(
        collection_name="test_research",
        persist_directory=str(tmp_path / "vector_db"),
        embedding_dimension=3,
    )
    return VectorStore(config)


def test_vector_store_upserts_and_searches_chunks(tmp_path):
    store = make_store(tmp_path)

    chunks = [
        make_chunk("chunk-001", "Plant disease detection."),
        make_chunk("chunk-002", "Automobile engine maintenance."),
    ]

    embeddings = [
        make_embedding("chunk-001", [1.0, 0.0, 0.0]),
        make_embedding("chunk-002", [0.0, 1.0, 0.0]),
    ]

    store.upsert(chunks, embeddings)

    results = store.search(
        [1.0, 0.0, 0.0],
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].chunk_id == "chunk-001"
    assert results[0].document_name == "plant_research.pdf"
    assert results[0].section_name == "Results"
    assert results[0].start_page == 3
    assert results[0].end_page == 4
    assert results[0].text == "Plant disease detection."
    assert results[0].similarity > results[1].similarity


def test_vector_store_returns_empty_for_empty_database(tmp_path):
    store = make_store(tmp_path)

    assert store.search([1.0, 0.0, 0.0]) == []


def test_vector_store_rejects_invalid_top_k(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="top_k"):
        store.search([1.0, 0.0, 0.0], top_k=0)


def test_vector_store_rejects_dimension_mismatch(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="dimension"):
        store.search([1.0, 0.0])


def test_vector_store_rejects_mismatched_chunk_ids(tmp_path):
    store = make_store(tmp_path)

    chunks = [
        make_chunk("chunk-001", "Plant disease detection.")
    ]

    embeddings = [
        make_embedding("chunk-002", [1.0, 0.0, 0.0])
    ]

    with pytest.raises(ValueError, match="IDs"):
        store.upsert(chunks, embeddings)


def test_vector_store_rejects_zero_query_vector(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="zero vector"):
        store.search([0.0, 0.0, 0.0])
