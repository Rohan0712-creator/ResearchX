import re
from dataclasses import dataclass

from researchx.llm.context_builder import EvidenceSource


@dataclass(frozen=True)
class CitationValidation:
    cited_source_ids: tuple[str, ...]
    invalid_source_ids: tuple[str, ...]
    uncited_source_ids: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return not self.invalid_source_ids


class CitationValidator:
    """Validate answer citations against retrieved evidence."""

    CITATION_PATTERN = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")

    def validate(
        self,
        answer: str,
        sources: tuple[EvidenceSource, ...],
    ) -> CitationValidation:
        valid_ids = {source.source_id for source in sources}

        cited_ids = tuple(
            dict.fromkeys(
                source_id
                for group in self.CITATION_PATTERN.findall(answer)
                for source_id in re.findall(r"S\d+", group)
            )
        )

        invalid_ids = tuple(
            source_id
            for source_id in cited_ids
            if source_id not in valid_ids
        )

        uncited_ids = tuple(
            source.source_id
            for source in sources
            if source.source_id not in cited_ids
        )

        return CitationValidation(
            cited_source_ids=cited_ids,
            invalid_source_ids=invalid_ids,
            uncited_source_ids=uncited_ids,
        )