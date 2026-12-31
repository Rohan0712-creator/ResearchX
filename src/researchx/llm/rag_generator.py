
from dataclasses import dataclass

from researchx.llm.citation_validator import (
    CitationValidation,
    CitationValidator,
)
from researchx.llm.context_builder import (
    EvidenceContextBuilder,
    EvidenceSource,
)
from researchx.llm.service import LLMService
from researchx.vector_store.store import SearchResult

SYSTEM_INSTRUCTION = """
You are ResearchX, an AI research analysis engine.

Answer questions using ONLY the supplied research evidence.

Rules:
1. Never invent facts or citations.
2. Cite supporting evidence using its source ID, such as [S1].
3. If multiple sources support a claim, cite each relevant source.
4. Clearly distinguish evidence from interpretation.
5. If the evidence is insufficient, explicitly say so.
6. Do not use external knowledge to fill evidence gaps.
7. Write clear, technically accurate answers.
"""


@dataclass(frozen=True)
class RAGAnswer:
    question: str
    answer: str
    sources: tuple[EvidenceSource, ...]
    provider: str | None
    model: str | None
    abstained: bool
    citation_validation: CitationValidation


class RAGGenerator:
    """Generate evidence-grounded answers with citation validation."""

    def __init__(
        self,
        llm_service: LLMService,
        context_builder: EvidenceContextBuilder | None = None,
    ):
        self.llm_service = llm_service
        self.context_builder = (
            context_builder or EvidenceContextBuilder()
        )
        self.citation_validator = CitationValidator()

    def generate(
        self,
        question: str,
        results: list[SearchResult],
    ) -> RAGAnswer:
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        evidence = self.context_builder.build(results)

        if not evidence.sources:
            answer = (
                "Insufficient research evidence was retrieved "
                "to answer this question."
            )

            return RAGAnswer(
                question=question,
                answer=answer,
                sources=(),
                provider=None,
                model=None,
                abstained=True,
                citation_validation=self.citation_validator.validate(
                    answer, ()
                ),
            )

        prompt = (
            f"Research question:\n{question.strip()}\n\n"
            f"Retrieved research evidence:\n"
            f"{evidence.context}\n\n"
            "Answer the research question using the evidence above. "
            "Include source citations in your answer."
        )

        response = self.llm_service.generate(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
        )

        citation_validation = self.citation_validator.validate(
            response.content,
            evidence.sources,
        )

        if not citation_validation.is_valid:
            return RAGAnswer(
                question=question,
                answer=(
                    "Unable to provide a reliable answer because "
                    "invalid citations were detected."
                ),
                sources=evidence.sources,
                provider=response.provider,
                model=response.model,
                abstained=True,
                citation_validation=citation_validation,
            )

        return RAGAnswer(
            question=question,
            answer=response.content,
            sources=evidence.sources,
            provider=response.provider,
            model=response.model,
            abstained=False,
            citation_validation=citation_validation,
        )
