import pytest
import chromadb


@pytest.fixture
def make_store():
    def _make(collection_name: str = "test_col"):
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return client, collection
    return _make


class TestVectorStore:
    def test_add_and_search(self, make_store):
        from app.services.vector_store import VectorStore
        client, collection = make_store("test_col")
        store = VectorStore.__new__(VectorStore)
        store.collection = collection

        store.add_texts(
            texts=["Python is a programming language", "Java is also a language"],
            embeddings=[[0.1] * 384, [0.9] * 384],
            metadatas=[{"document_id": "1"}, {"document_id": "2"}],
            ids=["chunk-0", "chunk-1"],
        )
        results = store.search(query_embedding=[0.1] * 384, top_k=2)
        assert len(results) == 2
        ids = {r["id"] for r in results}
        assert "chunk-0" in ids
        assert "chunk-1" in ids
        assert all("text" in r and "metadata" in r and "score" in r for r in results)

    def test_delete_by_document_id(self, make_store):
        from app.services.vector_store import VectorStore
        client, collection = make_store("test_del")
        store = VectorStore.__new__(VectorStore)
        store.collection = collection

        store.add_texts(
            texts=["doc a content"],
            embeddings=[[0.1] * 384],
            metadatas=[{"document_id": "doc-a"}],
            ids=["a-0"],
        )
        store.delete_by_document_id("doc-a")
        results = store.search(query_embedding=[0.1] * 384, top_k=5)
        assert len(results) == 0

    def test_list_documents(self, make_store):
        from app.services.vector_store import VectorStore
        client, collection = make_store("test_list")
        store = VectorStore.__new__(VectorStore)
        store.collection = collection

        store.add_texts(
            texts=["text1", "text2"],
            embeddings=[[0.1] * 384, [0.2] * 384],
            metadatas=[{"document_id": "doc-1", "filename": "a.pdf"}, {"document_id": "doc-1", "filename": "a.pdf"}],
            ids=["x-0", "x-1"],
        )
        docs = store.list_documents()
        assert len(docs) == 1
        assert docs[0]["document_id"] == "doc-1"
        assert docs[0]["chunks_count"] == 2
