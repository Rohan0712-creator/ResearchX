
from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkingConfig:
    max_tokens: int = 350
    overlap_tokens: int = 50
    min_tokens: int = 30

    def __post_init__(self):
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")

        if self.overlap_tokens < 0:
            raise ValueError("overlap_tokens cannot be negative.")

        if self.overlap_tokens >= self.max_tokens:
            raise ValueError(
                "overlap_tokens must be smaller than max_tokens."
            )

        if self.min_tokens <= 0:
            raise ValueError("min_tokens must be positive.")

        if self.min_tokens > self.max_tokens:
            raise ValueError(
                "min_tokens cannot exceed max_tokens."
            )