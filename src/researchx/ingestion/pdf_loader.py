
from pathlib import Path

import pymupdf

from researchx.ingestion.document import (
    PageContent,
    ResearchDocument,
)
from researchx.ingestion.metadata import extract_metadata
from researchx.ingestion.section_detector import detect_sections
from researchx.ingestion.text_cleaner import clean_text


class PDFLoader:

    def load(self, file_path: str | Path) -> ResearchDocument:
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"PDF file not found: {path}"
            )

        with pymupdf.open(path) as pdf:

            if pdf.needs_pass:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

            metadata = extract_metadata(pdf.metadata)
            pages = []

            for page_number, page in enumerate(pdf, start=1):
                pages.append(
                    PageContent(
                        page_number=page_number,
                        text=clean_text(page.get_text("text")),
                    )
                )

            return ResearchDocument(
                file_name=path.name,
                source_path=str(path.resolve()),
                page_count=len(pdf),
                metadata=metadata,
                pages=pages,
                sections=detect_sections(pages),
            )
