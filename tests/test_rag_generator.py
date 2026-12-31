
import pytest

from researchx.llm.provider import LLMResponse
from researchx.llm.rag_generator import RAGGenerator
from researchx.vector_store.store import SearchResult


class FakeLLMService:
    def __init__(self):
        self.called = False

    def generate(self, prompt, system_instruction=None):
        self.called = True

        assert "Transformer architecture evidence." in prompt
        assert "[S1]" in prompt
        assert system_instruction is not None

        return LLMResponse(
            content="The authors propose a Transformer architecture [S1].",
            provider="gemini",
            model="test-model",
        )


def make_result():
    return SearchResult(
        chunk_id="chunk-1",
        document_name="attention_is_all_you_need.pdf",
        section_name="Introduction",
        start_page=1,
        end_page=2,
        text="Transformer architecture evidence.",
        token_count=20,
        similarity=0.92,
    )


def test_generate_grounded_answer():
    llm = FakeLLMService()
    generator = RAGGenerator(llm)

    result = generator.generate(
        "What architecture do the authors propose?",
        [make_result()],
    )

    assert result.provider == "gemini"
    assert result.model == "test-model"
    assert "[S1]" in result.answer
    assert len(result.sources) == 1
    assert result.abstained is False
    assert llm.called is True


def test_abstain_when_no_evidence():
    llm = FakeLLMService()
    generator = RAGGenerator(llm)

    result = generator.generate(
        "What architecture do the authors propose?",
        [],
    )

    assert result.abstained is True
    assert result.sources == ()
    assert result.provider is None
    assert llm.called is False


def test_reject_empty_question():
    generator = RAGGenerator(FakeLLMService())

    with pytest.raises(ValueError, match="Question cannot be empty"):
        generator.generate("   ", [make_result()])

def test_abstain_when_invalid_citation_is_generated():
    class InvalidCitationLLM:
        def generate(self, prompt, system_instruction=None):
            return LLMResponse(
                content="The authors propose a Transformer [S99].",
                provider="gemini",
                model="test-model",
            )

    generator = RAGGenerator(InvalidCitationLLM())

    result = generator.generate(
        "What architecture do the authors propose?",
        [make_result()],
    )

    assert result.abstained is True
    assert "invalid citations" in result.answer
    assert result.citation_validation.is_valid is False
    assert result.citation_validation.invalid_source_ids == ("S99",)