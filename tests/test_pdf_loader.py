
import pymupdf
import pytest

from researchx.ingestion.pdf_loader import PDFLoader


def create_test_pdf(file_path):
    pdf = pymupdf.open()

    page = pdf.new_page()
    page.insert_text((72, 72), "ResearchX PDF ingestion test.")

    page = pdf.new_page()
    page.insert_text((72, 72), "Second page of the research paper.")

    pdf.set_metadata({
        "title": "ResearchX Test Paper",
        "author": "ResearchX",
    })

    pdf.save(file_path)
    pdf.close()


def test_pdf_loader_extracts_pages_and_metadata(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path)

    document = PDFLoader().load(pdf_path)

    assert document.file_name == "sample.pdf"
    assert document.page_count == 2
    assert document.metadata.title == "ResearchX Test Paper"
    assert document.metadata.author == "ResearchX"

    assert document.pages[0].page_number == 1
    assert "ResearchX PDF ingestion test" in document.pages[0].text

    assert document.pages[1].page_number == 2
    assert "Second page" in document.pages[1].text


def test_pdf_loader_rejects_missing_file(tmp_path):
    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        PDFLoader().load(pdf_path)
