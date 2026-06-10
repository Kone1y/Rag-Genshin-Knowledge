from app.services.vector_store import VectorStore
from app.services.embedding_service import EmbeddingService


class Retriever:
    def __init__(self, vector_store: VectorStore, embedding_service: EmbeddingService):
        self.vector_store = vector_store
        self.embedding_service = embedding_service

    def retrieve(self, query: str, top_k: int = 5, use_hybrid: bool = False) -> list[dict]:
        query_embedding = self.embedding_service.embed_texts([query])[0]

        if use_hybrid:
            vector_results = self.vector_store.search(query_embedding, top_k=top_k)
            keyword_results = self.vector_store.keyword_search(query, top_k=top_k)
            return self._merge_results(vector_results, keyword_results, top_k)

        return self.vector_store.search(query_embedding, top_k=top_k)

    def _merge_results(
        self, vector_results: list[dict], keyword_results: list[dict], top_k: int
    ) -> list[dict]:
        seen = {}
        for i, r in enumerate(vector_results):
            seen[r["id"]] = {**r, "vector_rank": i + 1, "keyword_rank": len(vector_results) + len(keyword_results) + 1}
        for i, r in enumerate(keyword_results):
            if r["id"] in seen:
                seen[r["id"]]["keyword_rank"] = i + 1
            else:
                seen[r["id"]] = {**r, "vector_rank": len(vector_results) + len(keyword_results) + 1, "keyword_rank": i + 1}

        ranked = list(seen.values())
        for item in ranked:
            item["rrf_score"] = 1 / (60 + item["vector_rank"]) + 1 / (60 + item["keyword_rank"])

        ranked.sort(key=lambda x: x["rrf_score"], reverse=True)
        return ranked[:top_k]
