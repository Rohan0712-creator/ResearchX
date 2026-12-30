
import pytest

from researchx.llm.context_builder import EvidenceContextBuilder
from researchx.vector_store.store import SearchResult


def make_result(text="Transformer architecture evidence."):
    return SearchResult(
        chunk_id="chunk-1",
        document_name="attention_is_all_you_need.pdf",
        section_name="Introduction",
        start_page=1,
        end_page=2,
        text=text,
        token_count=20,
        similarity=0.92,
    )


def test_build_context_with_citations():
    builder = EvidenceContextBuilder()

    context = builder.build([make_result()])

    assert "[S1]" in context.context
    assert "Introduction" in context.context
    assert "Pages: 1-2" in context.context
    assert "Transformer architecture evidence." in context.context
    assert len(context.sources) == 1
    assert context.sources[0].source_id == "S1"


def test_multiple_sources_get_unique_ids():
    builder = EvidenceContextBuilder()

    context = builder.build([
        make_result(),
        make_result("Attention mechanism evidence."),
    ])

    assert len(context.sources) == 2
    assert context.sources[0].source_id == "S1"
    assert context.sources[1].source_id == "S2"


def test_empty_results_return_empty_context():
    builder = EvidenceContextBuilder()

    context = builder.build([])

    assert context.context == ""
    assert context.sources == ()


def test_context_respects_character_limit():
    builder = EvidenceContextBuilder(max_context_chars=100)

    context = builder.build([make_result()])

    assert len(context.context) <= 100
    assert len(context.sources) == 0


def test_invalid_context_limit():
    with pytest.raises(ValueError):
        EvidenceContextBuilder(max_context_chars=0)
