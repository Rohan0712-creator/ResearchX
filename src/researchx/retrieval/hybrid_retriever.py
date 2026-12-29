from researchx.retrieval.bm25_retriever import BM25Retriever
from researchx.retrieval.rrf import reciprocal_rank_fusion
from researchx.vector_store.store import VectorStore


class HybridRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        candidate_k: int = 20,
    ):
        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("Retrieval limits must be positive.")

        semantic_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=candidate_k,
        )

        all_chunks = self.vector_store.collection.get(
            include=["documents"],
        )

        documents = all_chunks["documents"] or []
        chunk_ids = all_chunks["ids"]

        if not documents:
            return []

        bm25 = BM25Retriever(documents)
        keyword_results = bm25.retrieve(
            query,
            top_k=candidate_k,
        )

        semantic_ids = [
            result.chunk_id for result in semantic_results
        ]

        keyword_ids = [
            chunk_ids[result["index"]]
            for result in keyword_results
        ]

        fused_ids = reciprocal_rank_fusion(
            [semantic_ids, keyword_ids],
            top_k=top_k,
        )

        result_by_id = {
            result.chunk_id: result
            for result in semantic_results
        }

        return [
            result_by_id[chunk_id]
            for chunk_id in fused_ids
            if chunk_id in result_by_id
        ]