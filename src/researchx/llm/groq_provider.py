
from groq import Groq

from researchx.llm.config import LLMConfig
from researchx.llm.provider import LLMResponse


class GroqProvider:
    def __init__(self, config: LLMConfig):
        if not config.groq_api_key:
            raise ValueError("GROQ_API_KEY is not configured.")

        self.config = config
        self.client = Groq(
            api_key=config.groq_api_key
        )

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> LLMResponse:
        messages = []

        if system_instruction:
            messages.append({
                "role": "system",
                "content": system_instruction,
            })

        messages.append({
            "role": "user",
            "content": prompt,
        })

        response = self.client.chat.completions.create(
            model=self.config.groq_model,
            messages=messages,
            temperature=self.config.temperature,
            max_completion_tokens=self.config.max_output_tokens,
        )

        content = response.choices[0].message.content

        if not content:
            raise RuntimeError("Groq returned an empty response.")

        return LLMResponse(
            content=content,
            provider="groq",
            model=self.config.groq_model,
        )
