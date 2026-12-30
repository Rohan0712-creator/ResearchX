import pytest

from researchx.llm.config import LLMConfig


def test_default_configuration():
    config = LLMConfig()

    assert config.primary_provider == "gemini"
    assert config.gemini_model == "gemini-3.8-flash"
    assert config.temperature == 0.2
    assert config.max_output_tokens == 2048


def test_load_configuration_from_environment(monkeypatch):
    monkeypatch.setenv("RESEARCHX_LLM_PROVIDER", "groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.5")
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "1024")

    config = LLMConfig.from_environment()

    assert config.primary_provider == "groq"
    assert config.gemini_api_key == "test-gemini-key"
    assert config.groq_api_key == "test-groq-key"
    assert config.temperature == 0.5
    assert config.max_output_tokens == 1024


def test_invalid_provider():
    with pytest.raises(ValueError):
        LLMConfig(primary_provider="openai")


def test_invalid_temperature():
    with pytest.raises(ValueError):
        LLMConfig(temperature=3.0)


def test_invalid_max_output_tokens():
    with pytest.raises(ValueError):
        LLMConfig(max_output_tokens=0)