class Chunker:
    def chunk(
        self,
        paragraphs: list[str],
        strategy: str = "paragraph",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        document_id: str = "",
    ) -> list[dict]:
        if strategy == "fixed":
            results = self._fixed_chunk(paragraphs, chunk_size, chunk_overlap)
        elif strategy == "paragraph":
            results = self._paragraph_chunk(paragraphs, chunk_size)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        return [
            {
                "text": text,
                "metadata": {
                    "document_id": document_id,
                    "index": idx,
                    "strategy": strategy,
                },
            }
            for idx, text in enumerate(results)
        ]

    def _fixed_chunk(self, paragraphs: list[str], size: int, overlap: int) -> list[str]:
        full_text = "\n".join(paragraphs)
        chunks = []
        start = 0
        while start < len(full_text):
            end = start + size
            chunks.append(full_text[start:end])
            start = end - overlap
        return [c.strip() for c in chunks if len(c.strip()) > 5]

    def _paragraph_chunk(self, paragraphs: list[str], max_size: int) -> list[str]:
        # Each paragraph is its own chunk. Very short paragraphs (<20 chars)
        # are merged with adjacent short paragraphs as long as the combined
        # text stays within max_size.
        short_threshold = 20
        chunks = []
        buffer = ""
        for p in paragraphs:
            if not p.strip():
                continue
            if len(p) < short_threshold:
                # Short paragraph: try to merge with buffer
                candidate = (buffer + "\n" + p).strip() if buffer else p.strip()
                if len(candidate) <= max_size:
                    buffer = candidate
                else:
                    if buffer:
                        chunks.append(buffer)
                    buffer = p
            else:
                # Normal-length paragraph: emit buffer first, then this paragraph
                if buffer:
                    chunks.append(buffer)
                    buffer = ""
                chunks.append(p.strip())
        if buffer.strip():
            chunks.append(buffer.strip())
        return [c for c in chunks if len(c.strip()) > 5]
