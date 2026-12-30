from researchx.llm.config import LLMConfig
from researchx.llm.provider import LLMResponse
from researchx.llm.service import LLMService


class FakeProvider:
    def __init__(self, provider, should_fail=False):
        self.provider = provider
        self.should_fail = should_fail

    def generate(self, prompt, system_instruction=None):
        if self.should_fail:
            raise RuntimeError("Provider unavailable")

        return LLMResponse(
            content="Test response",
            provider=self.provider,
            model="test-model",
        )


def test_gemini_primary_success(monkeypatch):
    from researchx.llm import service

    monkeypatch.setattr(service, "GeminiProvider", lambda config: FakeProvider("gemini"))
    monkeypatch.setattr(service, "GroqProvider", lambda config: FakeProvider("groq"))

    config = LLMConfig(
        gemini_api_key="test-key",
        groq_api_key="test-key",
    )
    llm = LLMService(config)

    response = llm.generate("Test prompt")

    assert response.provider == "gemini"
    assert response.content == "Test response"


def test_groq_fallback_when_gemini_fails(monkeypatch):
    from researchx.llm import service

    monkeypatch.setattr(
        service,
        "GeminiProvider",
        lambda config: FakeProvider("gemini", should_fail=True),
    )
    monkeypatch.setattr(
        service,
        "GroqProvider",
        lambda config: FakeProvider("groq"),
    )

    config = LLMConfig(
        gemini_api_key="test-key",
        groq_api_key="test-key",
    )
    llm = LLMService(config)

    response = llm.generate("Test prompt")

    assert response.provider == "groq"
    assert response.content == "Test response"


def test_primary_provider_can_be_groq(monkeypatch):
    from researchx.llm import service

    monkeypatch.setattr(service, "GeminiProvider", lambda config: FakeProvider("gemini"))
    monkeypatch.setattr(service, "GroqProvider", lambda config: FakeProvider("groq"))

    config = LLMConfig(
        primary_provider="groq",
        gemini_api_key="test-key",
        groq_api_key="test-key",
    )
    llm = LLMService(config)

    response = llm.generate("Test prompt")

    assert response.provider == "groq"


def test_both_providers_unavailable(monkeypatch):
    from researchx.llm import service

    monkeypatch.setattr(
        service,
        "GeminiProvider",
        lambda config: FakeProvider("gemini", should_fail=True),
    )
    monkeypatch.setattr(
        service,
        "GroqProvider",
        lambda config: FakeProvider("groq", should_fail=True),
    )

    config = LLMConfig(
        gemini_api_key="test-key",
        groq_api_key="test-key",
    )
    llm = LLMService(config)

    import pytest

    with pytest.raises(RuntimeError, match="Both primary and fallback"):
        llm.generate("Test prompt")