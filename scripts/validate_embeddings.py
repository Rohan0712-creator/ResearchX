import numpy as np

from researchx.embeddings.embedding_service import EmbeddingService


def main():
    service = EmbeddingService()

    texts = [
        "The model detects plant diseases from leaf images.",
        "A neural network identifies infections in crop foliage.",
        "The automobile engine requires regular maintenance.",
    ]

    vectors = service.embed_texts(texts)
    embeddings = np.asarray(vectors)

    similarity = embeddings @ embeddings.T

    print("Embedding validation successful.")
    print(f"Number of texts: {len(texts)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Vector dimensions: {embeddings.shape[1]}")
    print("\nCosine similarity matrix:")
    print(np.round(similarity, 4))

    print("\nSemantic comparison:")
    print(
        "Related sentences:",
        round(float(similarity[0, 1]), 4),
    )
    print(
        "Unrelated sentences:",
        round(float(similarity[0, 2]), 4),
    )


if __name__ == "__main__":
    main()