
import re

from researchx.ingestion.document import (
    DocumentSection,
    PageContent,
)

SECTION_ALIASES = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "background": "Background",
    "related work": "Related Work",
    "literature review": "Literature Review",
    "materials and methods": "Methodology",
    "methodology": "Methodology",
    "methods": "Methodology",
    "experimental setup": "Experimental Setup",
    "experiments": "Experiments",
    "results": "Results",
    "results and discussion": "Results and Discussion",
    "discussion": "Discussion",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "limitations": "Limitations",
    "references": "References",
    "bibliography": "References",
}

def normalize_heading(line: str) -> str:
    line = line.strip()

    # Remove numbering such as 1., 2.1, or IV.
    line = re.sub(
        r"^(?:(?:\d+(?:\.\d+)*)|(?:[IVXLCDM]+))[.)]?\s+",
        "",
        line,
        flags=re.IGNORECASE,
    )

    line = line.rstrip(":.-").strip()

    return re.sub(r"\s+", " ", line).lower()

def detect_heading(line: str) -> str | None:
    normalized = normalize_heading(line)
    return SECTION_ALIASES.get(normalized)

def detect_sections(
    pages: list[PageContent],
) -> list[DocumentSection]:

    sections = []
    current_name = None
    current_start_page = None
    current_end_page = None
    current_lines = []

    def save_section():
        nonlocal current_lines

        text = "\n".join(current_lines).strip()

        if current_name and text:
            sections.append(
                DocumentSection(
                    name=current_name,
                    start_page=current_start_page,
                    end_page=current_end_page,
                    text=text,
                )
            )

        current_lines = []

    for page in pages:
        for line in page.text.splitlines():
            heading = detect_heading(line)

            if heading:
                save_section()

                current_name = heading
                current_start_page = page.page_number
                current_end_page = page.page_number

            elif line.strip():
                if current_name is None:
                    current_name = "Front Matter"
                    current_start_page = page.page_number

                current_end_page = page.page_number
                current_lines.append(line.strip())

    save_section()

    # Preserve the document even when no recognized heading exists.
    if len(sections) == 1 and sections[0].name == "Front Matter":
        sections[0].name = "Unstructured Content"

    return sections