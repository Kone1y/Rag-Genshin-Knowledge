import pytest
from unittest.mock import MagicMock


class TestRetriever:
    def test_vector_search(self):
        from app.services.retrieval import Retriever
        mock_store = MagicMock()
        mock_store.search.return_value = [
            {"id": "c1", "text": "result one", "metadata": {"doc_id": "d1"}, "score": 0.1}
        ]
        mock_embed = MagicMock()
        mock_embed.embed_texts.return_value = [[0.1] * 384]
        retriever = Retriever(vector_store=mock_store, embedding_service=mock_embed)
        results = retriever.retrieve(query="test query", top_k=5)
        assert len(results) == 1
        assert results[0]["text"] == "result one"

    def test_hybrid_search(self):
        from app.services.retrieval import Retriever
        mock_store = MagicMock()
        mock_store.search.return_value = [
            {"id": "v1", "text": "vector result", "metadata": {"doc_id": "d1"}, "score": 0.1}
        ]
        mock_store.keyword_search.return_value = [
            {"id": "k1", "text": "keyword result", "metadata": {"doc_id": "d1"}, "score": 0.15}
        ]
        mock_embed = MagicMock()
        mock_embed.embed_texts.return_value = [[0.1] * 384]
        retriever = Retriever(vector_store=mock_store, embedding_service=mock_embed)
        results = retriever.retrieve(query="test", top_k=5, use_hybrid=True)
        # hybrid should merge results
        assert len(results) >= 1

    def test_hybrid_deduplication(self):
        from app.services.retrieval import Retriever
        mock_store = MagicMock()
        mock_store.search.return_value = [
            {"id": "shared", "text": "shared result", "metadata": {"doc_id": "d1"}, "score": 0.1}
        ]
        mock_store.keyword_search.return_value = [
            {"id": "shared", "text": "shared result", "metadata": {"doc_id": "d1"}, "score": 0.15}
        ]
        mock_embed = MagicMock()
        mock_embed.embed_texts.return_value = [[0.1] * 384]
        retriever = Retriever(vector_store=mock_store, embedding_service=mock_embed)
        results = retriever.retrieve(query="test", top_k=5, use_hybrid=True)
        # Should deduplicate - same id appears once
        assert len(results) == 1
