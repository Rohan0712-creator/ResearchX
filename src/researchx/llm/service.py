
from researchx.llm.config import LLMConfig
from researchx.llm.gemini_provider import GeminiProvider
from researchx.llm.groq_provider import GroqProvider
from researchx.llm.provider import LLMProvider, LLMResponse


class LLMService:
    """Manage primary and fallback LLM providers."""

    def __init__(self, config: LLMConfig):
        self.config = config

        providers = {
            "gemini": (
                GeminiProvider
                if config.gemini_api_key
                else None
            ),
            "groq": (
                GroqProvider
                if config.groq_api_key
                else None
            ),
        }

        primary_name = config.primary_provider
        fallback_name = (
            "groq" if primary_name == "gemini" else "gemini"
        )

        primary_class = providers[primary_name]
        fallback_class = providers[fallback_name]

        if primary_class is None and fallback_class is None:
            raise ValueError("No LLM API keys are configured.")

        if primary_class is None:
            primary_name, fallback_name = fallback_name, primary_name
            primary_class, fallback_class = (
                fallback_class,
                primary_class,
            )

        self.primary: LLMProvider = primary_class(config)
        self.fallback: LLMProvider | None = (
            fallback_class(config)
            if fallback_class is not None
            else None
        )

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> LLMResponse:
        try:
            return self.primary.generate(
                prompt,
                system_instruction,
            )
        except Exception as primary_error:
            if self.fallback is None:
                raise RuntimeError(
                    f"Primary LLM provider failed: {primary_error}"
                ) from primary_error

            try:
                return self.fallback.generate(
                    prompt,
                    system_instruction,
                )
            except Exception as fallback_error:
                raise RuntimeError(
                    "Both primary and fallback LLM providers failed. "
                    f"Primary: {primary_error}. "
                    f"Fallback: {fallback_error}."
                ) from fallback_error
