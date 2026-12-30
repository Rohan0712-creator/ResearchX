
from dataclasses import dataclass

from researchx.vector_store.store import SearchResult


@dataclass(frozen=True)
class EvidenceSource:
    source_id: str
    document_name: str
    section_name: str
    start_page: int
    end_page: int
    similarity: float


@dataclass(frozen=True)
class EvidenceContext:
    context: str
    sources: tuple[EvidenceSource, ...]


class EvidenceContextBuilder:
    """Build citation-aware context from retrieved research passages."""

    def __init__(self, max_context_chars: int = 12000):
        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be positive.")

        self.max_context_chars = max_context_chars

    def build(
        self,
        results: list[SearchResult],
    ) -> EvidenceContext:
        evidence_blocks = []
        sources = []
        used_chars = 0

        for index, result in enumerate(results, start=1):
            source_id = f"S{index}"

            block = (
                f"[{source_id}]\n"
                f"Document: {result.document_name}\n"
                f"Section: {result.section_name}\n"
                f"Pages: {result.start_page}-{result.end_page}\n"
                f"Evidence:\n{result.text.strip()}\n"
            )

            remaining = self.max_context_chars - used_chars

            if remaining <= 0:
                break

            if len(block) > remaining:
                break

            evidence_blocks.append(block)
            used_chars += len(block)

            sources.append(
                EvidenceSource(
                    source_id=source_id,
                    document_name=result.document_name,
                    section_name=result.section_name,
                    start_page=result.start_page,
                    end_page=result.end_page,
                    similarity=result.similarity,
                )
            )

        return EvidenceContext(
            context="\n".join(evidence_blocks),
            sources=tuple(sources),
        )
