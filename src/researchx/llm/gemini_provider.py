
from google import genai
from google.genai import types

from researchx.llm.config import LLMConfig
from researchx.llm.provider import LLMResponse


class GeminiProvider:
    def __init__(self, config: LLMConfig):
        if not config.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")

        self.config = config
        self.client = genai.Client(
            api_key=config.gemini_api_key
        )

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> LLMResponse:
        response = self.client.models.generate_content(
            model=self.config.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_output_tokens,
            ),
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return LLMResponse(
            content=response.text,
            provider="gemini",
            model=self.config.gemini_model,
        )
