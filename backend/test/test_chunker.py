import pytest


class TestChunker:
    def test_fixed_chunking(self):
        from app.services.chunker import Chunker
        chunks = Chunker().chunk(
            paragraphs=["A" * 100 + "B" * 100 + "C" * 100],
            strategy="fixed",
            chunk_size=80,
            chunk_overlap=20,
        )
        assert len(chunks) >= 2
        for c in chunks:
            assert len(c["text"]) <= 160

    def test_paragraph_chunking(self):
        from app.services.chunker import Chunker
        paragraphs = ["Short paragraph one.", "Another short paragraph two.", "Third paragraph here."]
        chunks = Chunker().chunk(
            paragraphs=paragraphs,
            strategy="paragraph",
            chunk_size=200,
            chunk_overlap=0,
        )
        assert len(chunks) == 3
        assert "Short paragraph" in chunks[0]["text"]

    def test_paragraph_chunking_merges_short(self):
        from app.services.chunker import Chunker
        paragraphs = ["Tiny.", "Also tiny.", "Much longer paragraph that should stand alone."]
        chunks = Chunker().chunk(
            paragraphs=paragraphs,
            strategy="paragraph",
            chunk_size=60,
            chunk_overlap=0,
        )
        assert any("Tiny." in c["text"] and "Also tiny." in c["text"] for c in chunks)

    def test_returns_metadata(self):
        from app.services.chunker import Chunker
        chunks = Chunker().chunk(
            paragraphs=["Hello world paragraph."],
            strategy="paragraph",
            chunk_size=100,
            chunk_overlap=0,
            document_id="doc-123",
        )
        assert len(chunks) == 1
        assert "text" in chunks[0]
        assert chunks[0]["metadata"]["document_id"] == "doc-123"
        assert "index" in chunks[0]["metadata"]
