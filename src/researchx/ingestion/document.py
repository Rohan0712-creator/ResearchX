
from dataclasses import dataclass, field


@dataclass
class DocumentMetadata:
    title: str | None = None
    author: str | None = None
    subject: str | None = None
    keywords: str | None = None
    creation_date: str | None = None

@dataclass
class PageContent:
    page_number: int
    text: str

@dataclass
class DocumentSection:
    name: str
    start_page: int
    end_page: int
    text: str

@dataclass
class ResearchDocument:
    file_name: str
    source_path: str
    page_count: int
    metadata: DocumentMetadata
    pages: list[PageContent]
    sections: list[DocumentSection] = field(default_factory=list)