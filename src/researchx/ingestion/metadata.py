
from researchx.ingestion.document import DocumentMetadata


def extract_metadata(raw_metadata: dict | None) -> DocumentMetadata:
    raw_metadata = raw_metadata or {}

    def clean(value):
        if not isinstance(value, str):
            return None

        value = value.strip()
        return value or None

    return DocumentMetadata(
        title=clean(raw_metadata.get("title")),
        author=clean(raw_metadata.get("author")),
        subject=clean(raw_metadata.get("subject")),
        keywords=clean(raw_metadata.get("keywords")),
        creation_date=clean(raw_metadata.get("creationDate")),
    )
