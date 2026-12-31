from researchx.llm.citation_validator import CitationValidator
from researchx.llm.context_builder import EvidenceSource


def make_sources():
    return (
        EvidenceSource(
            source_id="S1",
            document_name="paper.pdf",
            section_name="Introduction",
            start_page=1,
            end_page=2,
            similarity=0.9,
        ),
        EvidenceSource(
            source_id="S2",
            document_name="paper.pdf",
            section_name="Methodology",
            start_page=3,
            end_page=4,
            similarity=0.85,
        ),
    )


def test_valid_citations():
    result = CitationValidator().validate(
        "The authors propose a Transformer [S1, S2].",
        make_sources(),
    )

    assert result.is_valid
    assert result.cited_source_ids == ("S1", "S2")
    assert result.invalid_source_ids == ()


def test_detects_invalid_citations():
    result = CitationValidator().validate(
        "The authors propose a Transformer [S1, S3].",
        make_sources(),
    )

    assert not result.is_valid
    assert result.invalid_source_ids == ("S3",)


def test_detects_uncited_sources():
    result = CitationValidator().validate(
        "The introduction explains the architecture [S1].",
        make_sources(),
    )

    assert result.uncited_source_ids == ("S2",)


def test_detects_answer_without_citations():
    result = CitationValidator().validate(
        "The authors propose a Transformer.",
        make_sources(),
    )

    assert result.is_valid
    assert result.cited_source_ids == ()
    assert result.uncited_source_ids == ("S1", "S2")


def test_removes_duplicate_citations():
    result = CitationValidator().validate(
        "The architecture is discussed [S1]. Further details appear [S1, S2].",
        make_sources(),
    )

    assert result.cited_source_ids == ("S1", "S2")