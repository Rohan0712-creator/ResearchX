
import pytest

from researchx.chunking.chunker import SemanticChunker
from researchx.chunking.config import ChunkingConfig
from researchx.ingestion.document import DocumentSection


def make_section(name, text):
    return DocumentSection(
        name=name,
        start_page=2,
        end_page=4,
        text=text,
    )

def test_chunker_respects_maximum_token_limit():
    config = ChunkingConfig(
        max_tokens=40,
        overlap_tokens=10,
        min_tokens=5,
    )

    chunker = SemanticChunker(config)

    section = make_section(
        "Methodology",
        " ".join(
    [
        (
            "The proposed model uses deep learning methods "
            "for agricultural image classification."
        )
    ] * 15
)
    )

    chunks = chunker.chunk_section(
        section,
        "research.pdf",
    )

    assert len(chunks) > 1
    assert all(
        chunk.token_count <= config.max_tokens
        for chunk in chunks
    )

def test_chunker_preserves_metadata():
    chunker = SemanticChunker(
        ChunkingConfig(
            max_tokens=100,
            overlap_tokens=10,
            min_tokens=5,
        )
    )

    section = make_section(
        "Results",
        "The model achieved strong classification performance.",
    )

    chunks = chunker.chunk_section(
        section,
        "plant_research.pdf",
    )

    assert len(chunks) == 1

    chunk = chunks[0]

    assert chunk.document_name == "plant_research.pdf"
    assert chunk.section_name == "Results"
    assert chunk.start_page == 2
    assert chunk.end_page == 4
    assert chunk.token_count > 0
    assert len(chunk.chunk_id) == 64

def test_chunker_does_not_mix_sections():
    chunker = SemanticChunker(
        ChunkingConfig(
            max_tokens=100,
            overlap_tokens=10,
            min_tokens=5,
        )
    )

    sections = [
        make_section(
            "Methodology",
            "The researchers used convolutional neural networks.",
        ),
        make_section(
            "Results",
            "The experiment achieved strong classification results.",
        ),
    ]

    chunks = chunker.chunk_document(
        sections,
        "research.pdf",
    )

    assert {chunk.section_name for chunk in chunks} == {
        "Methodology",
        "Results",
    }

def test_chunker_handles_empty_section():
    chunker = SemanticChunker()

    section = make_section("Abstract", "   ")

    assert chunker.chunk_section(
        section,
        "research.pdf",
    ) == []

def test_chunking_config_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        ChunkingConfig(
            max_tokens=100,
            overlap_tokens=100,
        )