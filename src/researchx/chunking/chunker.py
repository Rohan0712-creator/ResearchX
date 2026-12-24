
import hashlib
import re

import tiktoken

from researchx.chunking.chunk import TextChunk
from researchx.chunking.config import ChunkingConfig
from researchx.ingestion.document import DocumentSection


class SemanticChunker:
    """Create section-aware, token-limited research chunks.

    Sentence boundaries are preferred, but long sentences are
    split at token boundaries when necessary.
    """

    def __init__(
        self,
        config: ChunkingConfig | None = None,
    ):
        self.config = config or ChunkingConfig()
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        paragraphs = re.split(r"\n\s*\n", text.strip())
        sentences = []

        for paragraph in paragraphs:
            parts = re.split(r"(?<=[.!?])\s+", paragraph.strip())
            sentences.extend(part for part in parts if part.strip())

        return sentences

    def _create_chunk(
        self,
        token_ids: list[int],
        section: DocumentSection,
        document_name: str,
        chunk_index: int,
    ) -> TextChunk | None:

        text = self.tokenizer.decode(token_ids).strip()

        if not text:
            return None

        token_count = len(token_ids)

        if token_count < self.config.min_tokens:
            return None

        identity = (
            f"{document_name}|{section.name}|"
            f"{chunk_index}|{text}"
        )

        chunk_id = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

        return TextChunk(
            chunk_id=chunk_id,
            document_name=document_name,
            section_name=section.name,
            chunk_index=chunk_index,
            start_page=section.start_page,
            end_page=section.end_page,
            text=text,
            token_count=token_count,
        )

    def chunk_section(
        self,
        section: DocumentSection,
        document_name: str,
    ) -> list[TextChunk]:

        if not section.text.strip():
            return []

        sentences = self._split_sentences(section.text)

        chunks = []
        current_tokens = []

        def save_current():
            nonlocal current_tokens

            chunk = self._create_chunk(
                current_tokens,
                section,
                document_name,
                len(chunks),
            )

            if chunk is not None:
                chunks.append(chunk)

            current_tokens = []

        for sentence in sentences:
            sentence_tokens = self.tokenizer.encode(sentence)

            # Handle sentences larger than the token budget.
            if len(sentence_tokens) > self.config.max_tokens:
                save_current()

                step = (
                    self.config.max_tokens
                    - self.config.overlap_tokens
                )

                for start in range(
                    0,
                    len(sentence_tokens),
                    step,
                ):
                    window = sentence_tokens[
                        start:start + self.config.max_tokens
                    ]

                    chunk = self._create_chunk(
                        window,
                        section,
                        document_name,
                        len(chunks),
                    )

                    if chunk is not None:
                        chunks.append(chunk)

                continue

            if (
                current_tokens
                and len(current_tokens) + len(sentence_tokens)
                > self.config.max_tokens
            ):
                previous_tokens = current_tokens
                save_current()

                overlap_size = min(
                    self.config.overlap_tokens,
                    self.config.max_tokens - len(sentence_tokens),
                    len(previous_tokens),
                )

                if overlap_size:
                    current_tokens = previous_tokens[-overlap_size:]

            current_tokens.extend(sentence_tokens)

        save_current()

        return chunks

    def chunk_document(
        self,
        sections: list[DocumentSection],
        document_name: str,
    ) -> list[TextChunk]:

        all_chunks = []

        for section in sections:
            all_chunks.extend(
                self.chunk_section(section, document_name)
            )

        return all_chunks