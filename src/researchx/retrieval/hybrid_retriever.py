
from researchx.retrieval.bm25_retriever import BM25Retriever
from researchx.retrieval.reranker import CrossEncoderReranker
from researchx.retrieval.rrf import reciprocal_rank_fusion
from researchx.vector_store.store import SearchResult, VectorStore


class HybridRetriever:
    def __init__(
        self,
        vector_store: VectorStore,
        reranker: CrossEncoderReranker | None = None,
    ):
        self.vector_store = vector_store
        self.reranker = reranker or CrossEncoderReranker()

    def retrieve(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[SearchResult]:
        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("Retrieval limits must be positive.")

        semantic_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=candidate_k,
        )

        all_chunks = self.vector_store.collection.get(
            include=["documents", "metadatas"],
        )

        documents = all_chunks["documents"] or []
        chunk_ids = all_chunks["ids"]
        metadatas = all_chunks["metadatas"] or []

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
            top_k=candidate_k,
        )

        result_by_id = {
            result.chunk_id: result
            for result in semantic_results
        }

        missing_ids = [
            chunk_id
            for chunk_id in fused_ids
            if chunk_id not in result_by_id
        ]

        metadata_by_id = dict(zip(chunk_ids, metadatas))
        document_by_id = dict(zip(chunk_ids, documents))

        for chunk_id in missing_ids:
            metadata = metadata_by_id[chunk_id]

            result_by_id[chunk_id] = SearchResult(
                chunk_id=chunk_id,
                document_name=metadata["document_name"],
                section_name=metadata["section_name"],
                start_page=metadata["start_page"],
                end_page=metadata["end_page"],
                text=document_by_id[chunk_id],
                token_count=metadata["token_count"],
                similarity=0.0,
            )

        fused_results = [
            result_by_id[chunk_id]
            for chunk_id in fused_ids
        ]

        return self.reranker.rerank(
            query=query,
            results=fused_results,
            top_k=top_k,
        )
