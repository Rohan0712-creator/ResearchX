
from dataclasses import dataclass


@dataclass
class TextChunk:
    chunk_id: str
    document_name: str
    section_name: str
    chunk_index: int
    start_page: int
    end_page: int
    text: str
    token_count: int