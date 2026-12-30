
import os
from dataclasses import dataclass

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(".env", usecwd=True), override=True)


@dataclass(frozen=True)
class LLMConfig:
    primary_provider: str = "gemini"
    gemini_model: str = "gemini-3.8-flash"
    groq_model: str = "openai/gpt-oss-120b"
    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    temperature: float = 0.2
    max_output_tokens: int = 2048

    @classmethod
    def from_environment(cls) -> "LLMConfig":
        return cls(
            primary_provider=os.getenv(
                "RESEARCHX_LLM_PROVIDER", "gemini"
            ),
            gemini_model=os.getenv(
                "GEMINI_MODEL", "gemini-2.5-flash"
            ),
            groq_model=os.getenv(
                "GROQ_MODEL", "llama-3.3-70b-versatile"
            ),
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            groq_api_key=os.getenv("GROQ_API_KEY"),
            temperature=float(
                os.getenv("LLM_TEMPERATURE", "0.2")
            ),
            max_output_tokens=int(
                os.getenv("LLM_MAX_OUTPUT_TOKENS", "2048")
            ),
        )

    def __post_init__(self):
        if self.primary_provider not in {"gemini", "groq"}:
            raise ValueError(
                "primary_provider must be 'gemini' or 'groq'."
            )

        if not self.gemini_model.strip():
            raise ValueError("gemini_model cannot be empty.")

        if not self.groq_model.strip():
            raise ValueError("groq_model cannot be empty.")

        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2.")

        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive.")
