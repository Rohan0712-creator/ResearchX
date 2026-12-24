
from dataclasses import dataclass


@dataclass(frozen=True)
class VectorStoreConfig:
    collection_name: str = "researchx_chunks"
    persist_directory: str = "data/vector_db"
    embedding_model: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dimension: int = 384

    def __post_init__(self):
        if not self.collection_name.strip():
            raise ValueError(
                "collection_name cannot be empty."
            )

        if not self.persist_directory.strip():
            raise ValueError(
                "persist_directory cannot be empty."
            )

        if not self.embedding_model.strip():
            raise ValueError(
                "embedding_model cannot be empty."
            )

        if self.embedding_dimension <= 0:
            raise ValueError(
                "embedding_dimension must be positive."
            )
