from researchx.retrieval.bm25_retriever import BM25Retriever


def test_bm25_retrieves_matching_document():
    documents = [
        "The model uses MobileNetV2 architecture.",
        "The dataset contains medical images.",
        "The proposed method uses EfficientNetB0.",
    ]

    retriever = BM25Retriever(documents)

    results = retriever.retrieve("MobileNetV2 architecture", top_k=2)

    assert len(results) > 0
    assert results[0]["document"] == documents[0]


def test_bm25_returns_empty_for_unmatched_query():
    documents = [
        "The model uses MobileNetV2 architecture.",
        "The dataset contains medical images.",
    ]

    retriever = BM25Retriever(documents)

    results = retriever.retrieve("quantum computing", top_k=2)

    assert results == []