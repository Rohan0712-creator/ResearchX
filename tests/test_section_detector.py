
from researchx.ingestion.document import PageContent
from researchx.ingestion.section_detector import (
    detect_heading,
    detect_sections,
)


def test_detect_numbered_scientific_headings():
    assert detect_heading("1. INTRODUCTION") == "Introduction"
    assert detect_heading("2.1 Materials and Methods") == "Methodology"
    assert detect_heading("IV. CONCLUSION") == "Conclusion"

def test_detect_sections_across_multiple_pages():
    pages = [
        PageContent(
            page_number=1,
            text=(
                "ABSTRACT\n"
                "This paper studies plant diseases.\n"
                "1. INTRODUCTION\n"
                "Plant diseases affect agriculture."
            ),
        ),
        PageContent(
            page_number=2,
            text=(
                "2. METHODOLOGY\n"
                "We use deep learning models.\n"
                "3. RESULTS\n"
                "The model achieved strong performance."
            ),
        ),
    ]

    sections = detect_sections(pages)

    assert [section.name for section in sections] == [
        "Abstract",
        "Introduction",
        "Methodology",
        "Results",
    ]

    assert sections[0].start_page == 1
    assert sections[0].end_page == 1

    assert sections[2].start_page == 2
    assert sections[2].end_page == 2

    assert "deep learning models" in sections[2].text

def test_unstructured_document_is_preserved():
    pages = [
        PageContent(
            page_number=1,
            text="This document has no recognized section headings.",
        )
    ]

    sections = detect_sections(pages)

    assert len(sections) == 1
    assert sections[0].name == "Unstructured Content"
    assert "no recognized section headings" in sections[0].text