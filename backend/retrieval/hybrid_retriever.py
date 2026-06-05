from typing import List, Tuple

class HybridRetriever:
    def __init__(self, semantic_retriever, bm25_retriever, k: int = 60, db_conn=None):
        self.semantic = semantic_retriever
        self.bm25 = bm25_retriever
        self.k = k
        self.db = db_conn

    def retrieve(self, query: str, query_vector=None, top_k: int = 5) -> List[Tuple[str, float, str]]:
        if query_vector is None:
            # Need to handle embedding query if semantic expects vector
            pass

        semantic_results = self.semantic.search(query_vector, top_k=20)
        semantic_ranking = {chunk_id: rank for rank, (chunk_id, _, _) in enumerate(semantic_results, 1)}
        semantic_content_map = {chunk_id: content for chunk_id, _, content in semantic_results}

        bm25_results = self.bm25.search(query, top_k=20)
        bm25_ranking = {chunk_id: rank for rank, (chunk_id, _) in enumerate(bm25_results, 1)}

        all_chunk_ids = set(semantic_ranking.keys()) | set(bm25_ranking.keys())
        fused_scores = {}

        for chunk_id in all_chunk_ids:
            semantic_rank = semantic_ranking.get(chunk_id, float('inf'))
            bm25_rank = bm25_ranking.get(chunk_id, float('inf'))

            score = 0
            if semantic_rank < float('inf'):
                score += 1 / (self.k + semantic_rank)
            if bm25_rank < float('inf'):
                score += 1 / (self.k + bm25_rank)

            fused_scores[chunk_id] = score

        sorted_results = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results_with_content = []
        for chunk_id, score in sorted_results:
            content = semantic_content_map.get(chunk_id)
            if content is None:
                content = self._get_chunk_content(chunk_id)
            results_with_content.append((chunk_id, score, content))

        return results_with_content

    def _get_chunk_content(self, chunk_id: str) -> str:
        # In a real app, query db
        return f"Content for {chunk_id}"
