import chromadb
from chromadb.config import Settings as ChromaSettings
from pathlib import Path


class VectorStore:
    def __init__(self, persist_dir: str = "./chroma_db", collection_name: str = "rag_docs"):
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_texts(self, texts: list[str], embeddings: list[list[float]], metadatas: list[dict], ids: list[str]):
        self.collection.add(documents=texts, embeddings=embeddings, metadatas=metadatas, ids=ids)

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[dict]:
        results = self.collection.query(query_embeddings=[query_embedding], n_results=top_k)
        items = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                items.append({
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": results["distances"][0][i] if results["distances"] else 0.0,
                })
        return items

    def keyword_search(self, query_text: str, top_k: int = 5) -> list[dict]:
        results = self.collection.query(query_texts=[query_text], n_results=top_k)
        items = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                items.append({
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": results["distances"][0][i] if results["distances"] else 0.0,
                })
        return items

    def delete_by_document_id(self, document_id: str):
        self.collection.delete(where={"document_id": document_id})

    def list_documents(self) -> list[dict]:
        all_data = self.collection.get()
        doc_map = {}
        for meta in all_data["metadatas"]:
            doc_id = meta.get("document_id", "")
            if doc_id not in doc_map:
                doc_map[doc_id] = {
                    "document_id": doc_id,
                    "filename": meta.get("filename", ""),
                    "chunks_count": 0,
                }
            doc_map[doc_id]["chunks_count"] += 1
        return list(doc_map.values())
