from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(self, documents: list[str]):
        self.documents = documents
        self.tokenized_documents = [
            document.lower().split()
            for document in documents
        ]
        self.bm25 = (
            BM25Okapi(self.tokenized_documents)
            if documents else None
        )

    def retrieve(self, query: str, top_k: int = 5):
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if self.bm25 is None:
            return []

        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        return [
            {
                "index": index,
                "document": self.documents[index],
                "score": float(scores[index]),
            }
            for index in ranked_indices[:top_k]
            if scores[index] > 0
        ]