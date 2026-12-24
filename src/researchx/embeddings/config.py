from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    expected_dimension: int = 384
    batch_size: int = 32
    normalize_embeddings: bool = True
    device: str | None = None

    def __post_init__(self):
        if self.expected_dimension <= 0:
            raise ValueError(
                "expected_dimension must be positive."
            )

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if not self.model_name.strip():
            raise ValueError("model_name cannot be empty.")