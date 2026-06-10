import pytest
from unittest.mock import MagicMock


class TestEmbeddingService:
    def test_embed_single_text(self):
        from app.services.embedding_service import EmbeddingService
        fake_embedding = [0.1] * 1536
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = MagicMock(
            data=[MagicMock(embedding=fake_embedding)]
        )
        svc = EmbeddingService.__new__(EmbeddingService)
        svc.client = mock_client
        svc.model = "text-embedding-3-small"
        result = svc.embed_texts(["hello world"])
        assert len(result) == 1
        assert len(result[0]) == 1536

    def test_embed_batch(self):
        from app.services.embedding_service import EmbeddingService
        fake_embedding = [0.2] * 1536
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = MagicMock(
            data=[MagicMock(embedding=fake_embedding), MagicMock(embedding=[0.3] * 1536)]
        )
        svc = EmbeddingService.__new__(EmbeddingService)
        svc.client = mock_client
        svc.model = "text-embedding-3-small"
        result = svc.embed_texts(["text one", "text two"])
        assert len(result) == 2

    def test_embed_empty_list(self):
        from app.services.embedding_service import EmbeddingService
        svc = EmbeddingService.__new__(EmbeddingService)
        result = svc.embed_texts([])
        assert result == []
