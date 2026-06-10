# RAG 知识库问答系统 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个生产级 RAG 知识库问答系统，支持多文档格式上传、智能分块、向量检索、多轮对话、来源溯源，以及 RAGAS 评估仪表盘。

**Architecture:** 前后端分离架构。后端 FastAPI 提供 REST API，LangChain 编排 RAG 流水线（文档解析 → 分块 → Embedding → 向量存储 → 检索 → 生成），Chroma 作为向量数据库（轻量无需额外服务），前端 React + Vite 构建聊天界面。评估模块使用 RAGAS 框架独立运行。

**Tech Stack:** Python 3.11+ / Conda / FastAPI / LangChain / LangChain-OpenAI / ChromaDB / RAGAS / React + Vite + TypeScript / TailwindCSS

**项目结构总览：**

```
rag-knowledge-qa/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI 入口
│   │   ├── config.py            # 配置管理
│   │   ├── routers/
│   │   │   ├── chat.py          # 对话接口
│   │   │   ├── documents.py     # 文档管理接口
│   │   │   └── evaluation.py   # RAGAS 评估接口
│   │   ├── services/
│   │   │   ├── document_parser.py   # 文档解析（PDF/Word/HTML/MD）
│   │   │   ├── chunker.py           # 分块策略
│   │   │   ├── embedding_service.py # Embedding 封装
│   │   │   ├── vector_store.py      # 向量存储操作
│   │   │   ├── retrieval.py         # 检索逻辑（含 Hybrid Search）
│   │   │   ├── reranker.py          # Reranker 排序
│   │   │   └── rag_pipeline.py      # RAG 主流水线
│   │   ├── models/
│   │   │   └── schemas.py       # Pydantic 模型
│   │   └── evaluation/
│   │       └── ragas_eval.py     # RAGAS 评估逻辑
│   ├── requirements.txt
│   ├── test/
│   │   ├── test_document_parser.py
│   │   ├── test_chunker.py
│   │   ├── test_embedding_service.py
│   │   ├── test_vector_store.py
│   │   ├── test_retrieval.py
│   │   ├── test_rag_pipeline.py
│   │   ├── test_ragas_eval.py
│   │   └── test_api.py
│   └── data/                    # 测试用文档
│       └── sample.pdf
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── main.tsx
│   │   ├── components/
│   │   │   ├── ChatPanel.tsx        # 聊天面板
│   │   │   ├── MessageBubble.tsx    # 消息气泡（含来源高亮）
│   │   │   ├── SourceCard.tsx       # 来源溯源卡片
│   │   │   ├── DocumentUpload.tsx   # 文档上传组件
│   │   │   ├── DocumentList.tsx     # 已上传文档列表
│   │   │   ├── EvaluationDashboard.tsx # RAGAS 评估仪表盘
│   │   │   └── Sidebar.tsx          # 侧边栏导航
│   │   ├── hooks/
│   │   │   ├── useChat.ts           # 对话逻辑
│   │   │   └── useDocuments.ts      # 文档管理逻辑
│   │   ├── api/
│   │   │   └── client.ts            # API 客户端
│   │   └── types/
│   │       └── index.ts             # TypeScript 类型
│   ├── package.json
│   ├── vite.config.ts
│   ├── tsconfig.json
│   └── tailwind.config.js
├── IMPLEMENTATION_PLAN.md           # 本文件
├── .env.example
└── README.md
```

---

## Phase 1: 环境搭建与项目骨架

### Task 1: 创建 Conda 环境

- [ ] **Step 1: 创建 conda 环境**

```bash
conda create -n rag-qa python=3.11 -y
conda activate rag-qa
```

- [ ] **Step 2: 安装后端核心依赖**

```bash
cd D:/AppCode/langchain/rag-knowledge-qa
mkdir -p backend/app/routers backend/app/services backend/app/models backend/app/evaluation backend/test backend/data
touch backend/app/__init__.py backend/app/routers/__init__.py backend/app/services/__init__.py backend/app/models/__init__.py backend/app/evaluation/__init__.py backend/test/__init__.py
```

```bash
pip install fastapi uvicorn langchain langchain-openai langchain-community chromadb python-multipart unstructured python-docx beautifulsoup4 markdownify pydantic pydantic-settings python-dotenv httpx orjson ragas tiktoken
```

- [ ] **Step 3: 创建 .env.example**

```
OPENAI_API_KEY=sk-your-api-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-4o-mini
CHUNK_SIZE=500
CHUNK_OVERLAP=50
CHUNK_STRATEGY=paragraph
RERANKER_ENABLED=false
CHROMA_PERSIST_DIR=./chroma_db
```

- [ ] **Step 4: 创建 backend/app/config.py**

```python
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    chunk_size: int = 500
    chunk_overlap: int = 50
    chunk_strategy: str = "paragraph"  # paragraph | semantic | fixed
    reranker_enabled: bool = False
    chroma_persist_dir: str = "./chroma_db"

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_persist_dir)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
```

- [ ] **Step 5: 创建 backend/app/models/schemas.py**

```python
from pydantic import BaseModel
from typing import Optional


# --- 请求/响应模型 ---

class ChatRequest(BaseModel):
    question: str
    conversation_id: Optional[str] = None
    top_k: int = 5
    use_hybrid: bool = False


class SourceRef(BaseModel):
    chunk_id: str
    content: str
    score: float
    metadata: dict = {}


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceRef]
    conversation_id: str


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks_count: int
    message: str


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunks_count: int
    uploaded_at: str


class EvaluationRequest(BaseModel):
    questions: list[str]
    ground_truths: list[str]


class EvaluationMetrics(BaseModel):
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevancy: float


class EvaluationResponse(BaseModel):
    metrics: list[EvaluationMetrics]
    average: EvaluationMetrics
```

- [ ] **Step 6: 创建最小 FastAPI 入口 backend/app/main.py**

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="RAG Knowledge QA System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok"}
```

- [ ] **Step 7: 验证后端能启动**

```bash
cd D:/AppCode/langchain/rag-knowledge-qa/backend
uvicorn app.main:app --reload --port 8000
# 访问 http://localhost:8000/health 应返回 {"status":"ok"}
# Ctrl+C 停止
```

- [ ] **Step 8: Commit**

```bash
git init
git add -A
git commit -m "feat: project skeleton with conda env, FastAPI entry, config, schemas"
```

---

## Phase 2: 文档解析服务

### Task 2: 文档解析器（Document Parser）

**Files:**
- Create: `backend/app/services/document_parser.py`
- Test: `backend/test/test_document_parser.py`

- [ ] **Step 1: 写失败测试**

```python
# backend/test/test_document_parser.py
import pytest
from pathlib import Path


class TestDocumentParser:
    def test_parse_txt_file(self, tmp_path):
        from app.services.document_parser import DocumentParser
        parser = DocumentParser()
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("Hello world. This is a test document.\nSecond paragraph here.", encoding="utf-8")
        result = parser.parse(txt_file)
        assert len(result) > 0
        assert "Hello world" in result[0]

    def test_parse_md_file(self, tmp_path):
        from app.services.document_parser import DocumentParser
        parser = DocumentParser()
        md_file = tmp_path / "test.md"
        md_file.write_text("# Title\n\nSome markdown content.\n\n## Section 2\nMore content.", encoding="utf-8")
        result = parser.parse(md_file)
        assert len(result) > 0
        assert "Title" in result[0]

    def test_parse_html_file(self, tmp_path):
        from app.services.document_parser import DocumentParser
        parser = DocumentParser()
        html_file = tmp_path / "test.html"
        html_file.write_text("<html><body><h1>Hello</h1><p>Content paragraph.</p></body></html>", encoding="utf-8")
        result = parser.parse(html_file)
        assert len(result) > 0
        assert "Hello" in result[0]

    def test_unsupported_format_raises(self, tmp_path):
        from app.services.document_parser import DocumentParser, UnsupportedFormatError
        parser = DocumentParser()
        bad_file = tmp_path / "test.xyz"
        bad_file.write_text("nothing", encoding="utf-8")
        with pytest.raises(UnsupportedFormatError):
            parser.parse(bad_file)

    def test_nonexistent_file_raises(self):
        from app.services.document_parser import DocumentParser, FileNotFoundError_
        parser = DocumentParser()
        with pytest.raises(FileNotFoundError_):
            parser.parse(Path("nonexistent.pdf"))
```

- [ ] **Step 2: 运行测试确认失败**

```bash
cd D:/AppCode/langchain/rag-knowledge-qa/backend
python -m pytest test/test_document_parser.py -v
# Expected: FAIL (ImportError)
```

- [ ] **Step 3: 实现 DocumentParser**

```python
# backend/app/services/document_parser.py
from pathlib import Path
import re

SUPPORTED_EXTENSIONS = {".txt", ".md", ".html", ".htm", ".pdf", ".docx"}


class UnsupportedFormatError(ValueError):
    pass


class FileNotFoundError_(FileNotFoundError):
    pass


class DocumentParser:
    """解析多种文档格式为纯文本段落列表。"""

    def parse(self, file_path: Path) -> list[str]:
        if not file_path.exists():
            raise FileNotFoundError_(f"File not found: {file_path}")

        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFormatError(f"Unsupported format: {ext}")

        text = file_path.read_text(encoding="utf-8")

        if ext in {".html", ".htm"}:
            text = self._strip_html(text)
        elif ext == ".md":
            pass  # markdown 直接按段落拆分
        elif ext == ".pdf":
            text = self._parse_pdf(file_path)
        elif ext == ".docx":
            text = self._parse_docx(file_path)

        return self._split_paragraphs(text)

    def _strip_html(self, html: str) -> str:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        return soup.get_text(separator="\n")

    def _parse_pdf(self, file_path: Path) -> str:
        try:
            import pypdf
            reader = pypdf.PdfReader(str(file_path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages)
        except ImportError:
            # fallback: 用 unstructured
            from unstructured.partition.auto import partition
            elements = partition(filename=str(file_path))
            return "\n\n".join(str(el) for el in elements)

    def _parse_docx(self, file_path: Path) -> str:
        from docx import Document
        doc = Document(str(file_path))
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())

    def _split_paragraphs(self, text: str) -> list[str]:
        # 按连续换行拆分，过滤空段
        raw = re.split(r"\n{2,}", text.strip())
        cleaned = [re.sub(r"\s+", " ", p.strip()) for p in raw]
        return [p for p in cleaned if len(p) > 10]  # 过滤过短段落
```

- [ ] **Step 4: 安装 PDF 解析依赖并运行测试**

```bash
pip install pypdf python-docx beautifulsoup4
python -m pytest test/test_document_parser.py -v
# Expected: ALL PASS
```

- [ ] **Step 5: Commit**

```bash
git add backend/app/services/document_parser.py backend/test/test_document_parser.py
git commit -m "feat: document parser supporting txt/md/html/pdf/docx"
```

---

## Phase 3: 分块策略

### Task 3: 智能分块器（Chunker）

**Files:**
- Create: `backend/app/services/chunker.py`
- Test: `backend/test/test_chunker.py`

- [ ] **Step 1: 写失败测试**

```python
# backend/test/test_chunker.py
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
        # 每个 chunk 不超过 chunk_size (token 近似用字符数)
        for c in chunks:
            assert len(c) <= 160  # 允许一定弹性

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
        assert "Short paragraph" in chunks[0]

    def test_paragraph_chunking_merges_short(self):
        from app.services.chunker import Chunker
        paragraphs = ["Tiny.", "Also tiny.", "Much longer paragraph that should stand alone."]
        chunks = Chunker().chunk(
            paragraphs=paragraphs,
            strategy="paragraph",
            chunk_size=60,
            chunk_overlap=0,
        )
        # 前两个短段落应该合并
        assert any("Tiny." in c and "Also tiny." in c for c in chunks)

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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest test/test_chunker.py -v
```

- [ ] **Step 3: 实现 Chunker**

```python
# backend/app/services/chunker.py
from dataclasses import dataclass


@dataclass
class ChunkResult:
    text: str
    metadata: dict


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
        chunks = []
        buffer = ""
        for p in paragraphs:
            if not p.strip():
                continue
            if len(buffer) + len(p) + 1 > max_size and buffer:
                chunks.append(buffer.strip())
                buffer = p
            else:
                buffer = buffer + "\n" + p if buffer else p
        if buffer.strip():
            chunks.append(buffer.strip())
        return [c for c in chunks if len(c.strip()) > 5]
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest test/test_chunker.py -v
```

- [ ] **Step 5: Commit**

```bash
git add backend/app/services/chunker.py backend/test/test_chunker.py
git commit -m "feat: chunker with paragraph and fixed strategies"
```

---

## Phase 4: Embedding 与向量存储

### Task 4: Embedding 服务

**Files:**
- Create: `backend/app/services/embedding_service.py`
- Test: `backend/test/test_embedding_service.py`

- [ ] **Step 1: 写失败测试**

```python
# backend/test/test_embedding_service.py
import pytest
from unittest.mock import patch, MagicMock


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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest test/test_embedding_service.py -v
```

- [ ] **Step 3: 实现 EmbeddingService**

```python
# backend/app/services/embedding_service.py
from openai import OpenAI
from app.config import settings


class EmbeddingService:
    def __init__(self):
        self.client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        self.model = settings.embedding_model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.embeddings.create(input=texts, model=self.model)
        return [item.embedding for item in response.data]
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest test/test_embedding_service.py -v
```

- [ ] **Step 5: Commit**

```bash
git add backend/app/services/embedding_service.py backend/test/test_embedding_service.py
git commit -m "feat: embedding service wrapping OpenAI embeddings API"
```

### Task 5: 向量存储（Vector Store）

**Files:**
- Create: `backend/app/services/vector_store.py`
- Test: `backend/test/test_vector_store.py`

- [ ] **Step 1: 写失败测试**

```python
# backend/test/test_vector_store.py
import pytest
import tempfile
from pathlib import Path


class TestVectorStore:
    def test_add_and_search(self):
        from app.services.vector_store import VectorStore
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(persist_dir=tmpdir, collection_name="test_col")
            store.add_texts(
                texts=["Python is a programming language", "Java is also a language"],
                embeddings=[[0.1] * 384, [0.2] * 384],
                metadatas=[{"doc_id": "1"}, {"doc_id": "2"}],
                ids=["chunk-0", "chunk-1"],
            )
            results = store.search(query_embedding=[0.1] * 384, top_k=1)
            assert len(results) == 1
            assert results[0]["id"] == "chunk-0"

    def test_delete_by_document_id(self):
        from app.services.vector_store import VectorStore
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(persist_dir=tmpdir, collection_name="test_del")
            store.add_texts(
                texts=["doc a content"],
                embeddings=[[0.1] * 384],
                metadatas=[{"doc_id": "doc-a"}],
                ids=["a-0"],
            )
            store.delete_by_document_id("doc-a")
            results = store.search(query_embedding=[0.1] * 384, top_k=5)
            assert len(results) == 0

    def test_list_documents(self):
        from app.services.vector_store import VectorStore
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(persist_dir=tmpdir, collection_name="test_list")
            store.add_texts(
                texts=["text1", "text2"],
                embeddings=[[0.1] * 384, [0.2] * 384],
                metadatas=[{"doc_id": "doc-1", "filename": "a.pdf"}, {"doc_id": "doc-1", "filename": "a.pdf"}],
                ids=["x-0", "x-1"],
            )
            docs = store.list_documents()
            assert len(docs) == 1
            assert docs[0]["document_id"] == "doc-1"
            assert docs[0]["chunks_count"] == 2
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest test/test_vector_store.py -v
```

- [ ] **Step 3: 实现 VectorStore**

```python
# backend/app/services/vector_store.py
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

    def add_texts(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
        ids: list[str],
    ):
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
        results = self.collection.query(query_texts=[query_text], n_results=top_k, where_document={"$contains": query_text})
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
        self.collection.delete(where={"doc_id": document_id})

    def list_documents(self) -> list[dict]:
        all_data = self.collection.get()
        doc_map = {}
        for meta in all_data["metadatas"]:
            doc_id = meta.get("doc_id", "")
            if doc_id not in doc_map:
                doc_map[doc_id] = {
                    "document_id": doc_id,
                    "filename": meta.get("filename", ""),
                    "chunks_count": 0,
                }
            doc_map[doc_id]["chunks_count"] += 1
        return list(doc_map.values())
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pip install chromadb
python -m pytest test/test_vector_store.py -v
```

- [ ] **Step 5: Commit**

```bash
git add backend/app/services/vector_store.py backend/test/test_vector_store.py
git commit -m "feat: vector store with ChromaDB, search, delete, list"
```

---

## Phase 5: 检索与 RAG 流水线

### Task 6: 检索服务（Retriever）

**Files:**
- Create: `backend/app/services/retrieval.py`
- Test: `backend/test/test_retrieval.py`

- [ ] **Step 1: 写失败测试**

```python
# backend/test/test_retrieval.py
import pytest
import tempfile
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
        # hybrid 应合并去重
        assert len(results) >= 1
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest test/test_retrieval.py -v
```

- [ ] **Step 3: 实现 Retriever**

```python
# backend/app/services/retrieval.py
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
        for r in vector_results:
            seen[r["id"]] = {**r, "vector_score": r["score"], "keyword_score": None}
        for r in keyword_results:
            if r["id"] in seen:
                seen[r["id"]]["keyword_score"] = r["score"]
            else:
                seen[r["id"]] = {**r, "vector_score": None, "keyword_score": r["score"]}

        # 用 reciprocal rank fusion 合并排序
        ranked = list(seen.values())
        for i, item in enumerate(ranked):
            v_rank = i + 1 if item["vector_score"] is not None else len(ranked) + 1
            k_rank = i + 1 if item["keyword_score"] is not None else len(ranked) + 1
            item["rrf_score"] = 1 / (60 + v_rank) + 1 / (60 + k_rank)

        ranked.sort(key=lambda x: x["rrf_score"], reverse=True)
        return ranked[:top_k]
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest test/test_retrieval.py -v
```

- [ ] **Step 5: Commit**

```bash
git add backend/app/services/retrieval.py backend/test/test_retrieval.py
git commit -m "feat: retriever with vector and hybrid search (RRF fusion)"
```

### Task 7: RAG 主流水线

**Files:**
- Create: `backend/app/services/rag_pipeline.py`
- Test: `backend/test/test_rag_pipeline.py`

- [ ] **Step 1: 写失败测试**

```python
# backend/test/test_rag_pipeline.py
import pytest
from unittest.mock import MagicMock, patch


class TestRAGPipeline:
    def test_generate_answer(self):
        from app.services.rag_pipeline import RAGPipeline
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            {"id": "c1", "text": "LangChain is a framework for LLM apps.", "metadata": {"doc_id": "d1", "filename": "intro.pdf"}, "score": 0.1}
        ]
        mock_embed = MagicMock()
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content="LangChain is a framework for building LLM applications.")

        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.retriever = mock_retriever
        pipeline.chat_model = mock_llm

        answer, sources = pipeline.answer("What is LangChain?")
        assert "LangChain" in answer
        assert len(sources) == 1

    def test_answer_with_context_formatting(self):
        from app.services.rag_pipeline import RAGPipeline
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            {"id": "c1", "text": "Fact A about topic.", "metadata": {"doc_id": "d1", "filename": "doc.pdf"}, "score": 0.1},
            {"id": "c2", "text": "Fact B about topic.", "metadata": {"doc_id": "d2", "filename": "doc2.pdf"}, "score": 0.2},
        ]
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content="Based on the documents, topic involves A and B.")

        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.retriever = mock_retriever
        pipeline.chat_model = mock_llm

        answer, sources = pipeline.answer("Tell me about topic")
        # LLM 应该被传入了 context
        call_args = mock_llm.invoke.call_args
        assert call_args is not None
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest test/test_rag_pipeline.py -v
```

- [ ] **Step 3: 实现 RAGPipeline**

```python
# backend/app/services/rag_pipeline.py
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from app.services.retrieval import Retriever
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.config import settings


SYSTEM_PROMPT = """你是一个专业的知识库问答助手。请根据以下检索到的上下文来回答用户的问题。

规则：
1. 仅根据提供的上下文回答，不要编造信息
2. 如果上下文中没有足够信息，请如实说明
3. 在回答中标注信息来源

上下文：
{context}"""


class RAGPipeline:
    def __init__(self):
        self.vector_store = VectorStore(persist_dir=str(settings.chroma_path))
        self.embedding_service = EmbeddingService()
        self.retriever = Retriever(self.vector_store, self.embedding_service)
        self.chat_model = ChatOpenAI(
            model=settings.chat_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])
        self._conversation_history: dict[str, list] = {}

    def answer(
        self,
        question: str,
        conversation_id: str = "default",
        top_k: int = 5,
        use_hybrid: bool = False,
    ) -> tuple[str, list[dict]]:
        # 1. 检索
        results = self.retriever.retrieve(query=question, top_k=top_k, use_hybrid=use_hybrid)

        # 2. 构建 context
        context_parts = []
        sources = []
        for r in results:
            context_parts.append(f"[来源 {r['id']}] {r['text']}")
            sources.append({
                "chunk_id": r["id"],
                "content": r["text"],
                "score": r["score"],
                "metadata": r["metadata"],
            })
        context = "\n\n".join(context_parts)

        # 3. 多轮对话：拼接历史
        history = self._conversation_history.get(conversation_id, [])
        history.append(HumanMessage(content=question))

        # 4. LLM 生成
        chain = self.prompt | self.chat_model
        response = chain.invoke({
            "context": context or "无相关上下文",
            "question": question,
        })

        answer = response.content
        history.append(SystemMessage(content=answer))
        self._conversation_history[conversation_id] = history[-20:]  # 保留最近 20 轮

        return answer, sources
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest test/test_rag_pipeline.py -v
```

- [ ] **Step 5: Commit**

```bash
git add backend/app/services/rag_pipeline.py backend/test/test_rag_pipeline.py
git commit -m "feat: RAG pipeline with retrieval, context formatting, multi-turn conversation"
```

---

## Phase 6: API 路由

### Task 8: 文档管理 API

**Files:**
- Create: `backend/app/routers/documents.py`
- Modify: `backend/app/main.py`

- [ ] **Step 1: 写 API 测试**

```python
# backend/test/test_api.py
import pytest
from httpx import AsyncClient, ASGITransport
import tempfile
from pathlib import Path


class TestDocumentAPI:
    @pytest.fixture
    def tmp_chroma(self, tmp_path):
        from app.config import settings
        original = settings.chroma_persist_dir
        settings.chroma_persist_dir = str(tmp_path / "chroma")
        yield tmp_path
        settings.chroma_persist_dir = original

    @pytest.mark.anyio
    async def test_upload_txt(self, tmp_chroma):
        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            txt_content = b"Hello world. This is a test document.\n\nSecond paragraph with more content."
            resp = await ac.post(
                "/api/documents/upload",
                files={"file": ("test.txt", txt_content, "text/plain")},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["filename"] == "test.txt"
        assert data["chunks_count"] > 0

    @pytest.mark.anyio
    async def test_list_documents(self, tmp_chroma):
        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            txt = b"Test content for listing."
            await ac.post("/api/documents/upload", files={"file": ("list_test.txt", txt, "text/plain")})
            resp = await ac.get("/api/documents/")
        assert resp.status_code == 200
        assert len(resp.json()) >= 1

    @pytest.mark.anyio
    async def test_delete_document(self, tmp_chroma):
        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            txt = b"Content to delete."
            upload_resp = await ac.post("/api/documents/upload", files={"file": ("del_test.txt", txt, "text/plain")})
            doc_id = upload_resp.json()["document_id"]
            del_resp = await ac.delete(f"/api/documents/{doc_id}")
        assert del_resp.status_code == 200
```

- [ ] **Step 2: 实现 documents router**

```python
# backend/app/routers/documents.py
import uuid
import shutil
from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path

from app.models.schemas import DocumentUploadResponse, DocumentInfo
from app.services.document_parser import DocumentParser
from app.services.chunker import Chunker
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.config import settings

router = APIRouter(prefix="/api/documents", tags=["documents"])

UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

parser = DocumentParser()
chunker = Chunker()
embedding_svc = EmbeddingService()
vector_store = VectorStore(persist_dir=str(settings.chroma_path))


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    doc_id = str(uuid.uuid4())[:8]
    save_path = UPLOAD_DIR / f"{doc_id}_{file.filename}"
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        paragraphs = parser.parse(save_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Parse error: {e}")

    chunks = chunker.chunk(
        paragraphs=paragraphs,
        strategy=settings.chunk_strategy,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        document_id=doc_id,
    )

    texts = [c["text"] for c in chunks]
    embeddings = embedding_svc.embed_texts(texts)
    metadatas = [
        {**c["metadata"], "filename": file.filename}
        for c in chunks
    ]
    ids = [f"{doc_id}_{c['metadata']['index']}" for c in chunks]

    vector_store.add_texts(texts=texts, embeddings=embeddings, metadatas=metadatas, ids=ids)

    return DocumentUploadResponse(
        document_id=doc_id,
        filename=file.filename,
        chunks_count=len(chunks),
        message=f"Successfully uploaded and indexed {len(chunks)} chunks",
    )


@router.get("/", response_model=list[DocumentInfo])
def list_documents():
    docs = vector_store.list_documents()
    return [DocumentInfo(**d) for d in docs]


@router.delete("/{document_id}")
def delete_document(document_id: str):
    vector_store.delete_by_document_id(document_id)
    return {"message": f"Document {document_id} deleted"}
```

- [ ] **Step 3: 注册路由到 main.py**

在 `backend/app/main.py` 中添加：

```python
from app.routers import documents, chat

app.include_router(documents.router)
app.include_router(chat.router)
```

> 注意：chat router 在 Task 9 中创建。先注释掉 chat import，Task 9 完成后取消注释。

- [ ] **Step 4: 运行 API 测试**

```bash
pip install pytest-anyio
python -m pytest test/test_api.py::TestDocumentAPI::test_upload_txt -v
```

- [ ] **Step 5: Commit**

```bash
git add backend/app/routers/documents.py backend/app/main.py backend/test/test_api.py
git commit -m "feat: document upload/list/delete API endpoints"
```

### Task 9: 对话 API

**Files:**
- Create: `backend/app/routers/chat.py`
- Modify: `backend/app/main.py`

- [ ] **Step 1: 写对话 API 测试**

```python
# 在 backend/test/test_api.py 中添加

class TestChatAPI:
    @pytest.mark.anyio
    async def test_chat_endpoint_exists(self):
        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            resp = await ac.post("/api/chat/", json={"question": "test"})
        # 可能 200 也可能 500（无 API key），但不应 404
        assert resp.status_code != 404
```

- [ ] **Step 2: 实现 chat router**

```python
# backend/app/routers/chat.py
import uuid
from fastapi import APIRouter
from app.models.schemas import ChatRequest, ChatResponse, SourceRef
from app.services.rag_pipeline import RAGPipeline

router = APIRouter(prefix="/api/chat", tags=["chat"])

pipeline = RAGPipeline()


@router.post("/", response_model=ChatResponse)
def chat(request: ChatRequest):
    conversation_id = request.conversation_id or str(uuid.uuid4())[:8]
    answer, sources_raw = pipeline.answer(
        question=request.question,
        conversation_id=conversation_id,
        top_k=request.top_k,
        use_hybrid=request.use_hybrid,
    )
    sources = [
        SourceRef(
            chunk_id=s["chunk_id"],
            content=s["content"],
            score=s["score"],
            metadata=s["metadata"],
        )
        for s in sources_raw
    ]
    return ChatResponse(answer=answer, sources=sources, conversation_id=conversation_id)
```

- [ ] **Step 3: 取消 main.py 中 chat import 注释**

- [ ] **Step 4: 运行测试**

```bash
python -m pytest test/test_api.py::TestChatAPI -v
```

- [ ] **Step 5: Commit**

```bash
git add backend/app/routers/chat.py backend/app/main.py
git commit -m "feat: chat API endpoint with multi-turn conversation"
```

---

## Phase 7: RAGAS 评估模块

### Task 10: RAGAS 评估

**Files:**
- Create: `backend/app/evaluation/ragas_eval.py`
- Create: `backend/app/routers/evaluation.py`
- Test: `backend/test/test_ragas_eval.py`

- [ ] **Step 1: 写失败测试**

```python
# backend/test/test_ragas_eval.py
import pytest
from unittest.mock import patch, MagicMock


class TestRAGASEvaluation:
    def test_evaluate_single_qa(self):
        from app.evaluation.ragas_eval import evaluate
        # mock RAGAS 返回
        mock_result = MagicMock()
        mock_result.__getitem__ = lambda self, key: MagicMock() if key == "context_precision" else [0.85]
        mock_result.to_pandas.return_value = MagicMock()
        # 简化：直接测试函数能调用
        with patch("app.evaluation.ragas_eval.evaluate_single") as mock_eval:
            mock_eval.return_value = {"context_precision": 0.85, "context_recall": 0.78, "faithfulness": 0.90, "answer_relevancy": 0.88}
            result = evaluate(
                questions=["What is LangChain?"],
                ground_truths=["LangChain is an LLM framework."],
                rag_pipeline=MagicMock(),
            )
        assert "average" in result
        assert result["average"]["context_precision"] == 0.85
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest test/test_ragas_eval.py -v
```

- [ ] **Step 3: 实现 RAGAS 评估**

```python
# backend/app/evaluation/ragas_eval.py
from ragas import evaluate as ragas_evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)
from datasets import Dataset


def evaluate_single(question: str, ground_truth: str, rag_pipeline) -> dict:
    """对单个问答对做 RAGAS 评估。"""
    answer, sources = rag_pipeline.answer(question)
    contexts = [s["content"] for s in sources]

    dataset = Dataset.from_dict({
        "question": [question],
        "answer": [answer],
        "contexts": [contexts],
        "ground_truth": [ground_truth],
    })

    results = ragas_evaluate(
        dataset=dataset,
        metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
    )

    return {
        "context_precision": float(results["context_precision"][0]),
        "context_recall": float(results["context_recall"][0]),
        "faithfulness": float(results["faithfulness"][0]),
        "answer_relevancy": float(results["answer_relevancy"][0]),
    }


def evaluate(questions: list[str], ground_truths: list[str], rag_pipeline) -> dict:
    """批量评估并返回汇总结果。"""
    all_metrics = []
    for q, gt in zip(questions, ground_truths):
        metrics = evaluate_single(q, gt, rag_pipeline)
        all_metrics.append(metrics)

    n = len(all_metrics)
    avg = {
        k: sum(m[k] for m in all_metrics) / n
        for k in ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]
    }

    return {"per_question": all_metrics, "average": avg}
```

- [ ] **Step 4: 实现 evaluation router**

```python
# backend/app/routers/evaluation.py
from fastapi import APIRouter
from app.models.schemas import EvaluationRequest, EvaluationResponse, EvaluationMetrics
from app.evaluation.ragas_eval import evaluate
from app.services.rag_pipeline import RAGPipeline

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.post("/", response_model=EvaluationResponse)
def run_evaluation(request: EvaluationRequest):
    pipeline = RAGPipeline()
    result = evaluate(
        questions=request.questions,
        ground_truths=request.ground_truths,
        rag_pipeline=pipeline,
    )

    metrics_list = [EvaluationMetrics(**m) for m in result["per_question"]]
    avg = EvaluationMetrics(**result["average"])

    return EvaluationResponse(metrics=metrics_list, average=avg)
```

- [ ] **Step 5: 注册到 main.py 并运行测试**

```python
# 在 main.py 中添加
from app.routers import evaluation
app.include_router(evaluation.router)
```

```bash
pip install ragas datasets
python -m pytest test/test_ragas_eval.py -v
```

- [ ] **Step 6: Commit**

```bash
git add backend/app/evaluation/ backend/app/routers/evaluation.py backend/test/test_ragas_eval.py backend/app/main.py
git commit -m "feat: RAGAS evaluation module with precision/recall/faithfulness/relevancy"
```

---

## Phase 8: 前端 React 应用

### Task 11: 前端项目初始化

- [ ] **Step 1: 创建 React + Vite + TypeScript 项目**

```bash
cd D:/AppCode/langchain/rag-knowledge-qa
npm create vite@latest frontend -- --template react-ts
cd frontend
npm install
npm install -D tailwindcss @tailwindcss/vite
npm install axios
```

- [ ] **Step 2: 配置 TailwindCSS**

在 `frontend/vite.config.ts` 中：

```typescript
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
```

在 `frontend/src/index.css` 中：

```css
@import "tailwindcss";
```

- [ ] **Step 3: 创建 API 客户端 `frontend/src/api/client.ts`**

```typescript
import axios from 'axios';

const api = axios.create({
  baseURL: '/api',
  timeout: 30000,
});

export interface ChatRequest {
  question: string;
  conversation_id?: string;
  top_k?: number;
  use_hybrid?: boolean;
}

export interface SourceRef {
  chunk_id: string;
  content: string;
  score: number;
  metadata: Record<string, unknown>;
}

export interface ChatResponse {
  answer: string;
  sources: SourceRef[];
  conversation_id: string;
}

export interface DocumentInfo {
  document_id: string;
  filename: string;
  chunks_count: number;
  uploaded_at: string;
}

export interface EvaluationMetrics {
  context_precision: number;
  context_recall: number;
  faithfulness: number;
  answer_relevancy: number;
}

export const chatApi = {
  send: (data: ChatRequest) => api.post<ChatResponse>('/chat/', data).then(r => r.data),
};

export const documentApi = {
  upload: (file: File) => {
    const form = new FormData();
    form.append('file', file);
    return api.post('/documents/upload', form).then(r => r.data);
  },
  list: () => api.get<DocumentInfo[]>('/documents/').then(r => r.data),
  delete: (id: string) => api.delete(`/documents/${id}`).then(r => r.data),
};

export const evaluationApi = {
  evaluate: (questions: string[], ground_truths: string[]) =>
    api.post('/evaluation/', { questions, ground_truths }).then(r => r.data),
};
```

- [ ] **Step 4: 创建类型定义 `frontend/src/types/index.ts`**

```typescript
export interface Message {
  role: 'user' | 'assistant';
  content: string;
  sources?: import('../api/client').SourceRef[];
  timestamp: Date;
}

export interface Conversation {
  id: string;
  title: string;
  messages: Message[];
}
```

- [ ] **Step 5: 验证前端能启动**

```bash
cd frontend
npm run dev
# 浏览器访问 http://localhost:5173 应看到 Vite + React 页面
```

- [ ] **Step 6: Commit**

```bash
cd D:/AppCode/langchain/rag-knowledge-qa
git add frontend/
git commit -m "feat: frontend scaffold with React+Vite+TS+TailwindCSS, API client"
```

### Task 12: 核心前端组件

**Files:**
- Create: `frontend/src/components/Sidebar.tsx`
- Create: `frontend/src/components/ChatPanel.tsx`
- Create: `frontend/src/components/MessageBubble.tsx`
- Create: `frontend/src/components/SourceCard.tsx`
- Create: `frontend/src/components/DocumentUpload.tsx`
- Create: `frontend/src/components/DocumentList.tsx`
- Create: `frontend/src/components/EvaluationDashboard.tsx`
- Create: `frontend/src/hooks/useChat.ts`
- Create: `frontend/src/hooks/useDocuments.ts`
- Modify: `frontend/src/App.tsx`

- [ ] **Step 1: 实现 useChat hook**

```typescript
// frontend/src/hooks/useChat.ts
import { useState, useCallback } from 'react';
import { chatApi, type SourceRef } from '../api/client';

export interface Message {
  role: 'user' | 'assistant';
  content: string;
  sources?: SourceRef[];
  timestamp: Date;
}

export function useChat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [conversationId, setConversationId] = useState<string>('');

  const send = useCallback(async (question: string) => {
    const userMsg: Message = { role: 'user', content: question, timestamp: new Date() };
    setMessages(prev => [...prev, userMsg]);
    setLoading(true);

    try {
      const response = await chatApi.send({
        question,
        conversation_id: conversationId || undefined,
        top_k: 5,
      });
      setConversationId(response.conversation_id);
      const assistantMsg: Message = {
        role: 'assistant',
        content: response.answer,
        sources: response.sources,
        timestamp: new Date(),
      };
      setMessages(prev => [...prev, assistantMsg]);
    } catch (err) {
      const errorMsg: Message = {
        role: 'assistant',
        content: `Error: ${err instanceof Error ? err.message : 'Unknown error'}`,
        timestamp: new Date(),
      };
      setMessages(prev => [...prev, errorMsg]);
    } finally {
      setLoading(false);
    }
  }, [conversationId]);

  const clear = useCallback(() => {
    setMessages([]);
    setConversationId('');
  }, []);

  return { messages, loading, send, clear };
}
```

- [ ] **Step 2: 实现 useDocuments hook**

```typescript
// frontend/src/hooks/useDocuments.ts
import { useState, useEffect, useCallback } from 'react';
import { documentApi, type DocumentInfo } from '../api/client';

export function useDocuments() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [uploading, setUploading] = useState(false);

  const refresh = useCallback(async () => {
    const list = await documentApi.list();
    setDocuments(list);
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  const upload = useCallback(async (file: File) => {
    setUploading(true);
    try {
      const result = await documentApi.upload(file);
      await refresh();
      return result;
    } finally {
      setUploading(false);
    }
  }, [refresh]);

  const remove = useCallback(async (id: string) => {
    await documentApi.delete(id);
    await refresh();
  }, [refresh]);

  return { documents, uploading, upload, remove, refresh };
}
```

- [ ] **Step 3: 实现所有组件**

由于组件较多，这里给出每个组件的关键代码结构。完整实现需要参考 React + TailwindCSS 最佳实践。

**ChatPanel.tsx** — 聊天面板，包含消息列表、输入框、发送按钮：

```tsx
import { useState, useRef, useEffect } from 'react';
import { useChat } from '../hooks/useChat';
import { MessageBubble } from './MessageBubble';

export function ChatPanel() {
  const { messages, loading, send, clear } = useChat();
  const [input, setInput] = useState('');
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSend = () => {
    const q = input.trim();
    if (!q || loading) return;
    setInput('');
    send(q);
  };

  return (
    <div className="flex flex-col h-full">
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.length === 0 && (
          <div className="text-center text-gray-400 mt-20">
            Upload documents and start asking questions
          </div>
        )}
        {messages.map((msg, i) => (
          <MessageBubble key={i} message={msg} />
        ))}
        <div ref={bottomRef} />
      </div>
      <div className="border-t p-4 flex gap-2">
        <input
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && handleSend()}
          placeholder="Type your question..."
          className="flex-1 border rounded-lg px-4 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500"
        />
        <button
          onClick={handleSend}
          disabled={loading || !input.trim()}
          className="bg-blue-600 text-white px-6 py-2 rounded-lg disabled:opacity-50"
        >
          {loading ? 'Thinking...' : 'Send'}
        </button>
      </div>
    </div>
  );
}
```

**MessageBubble.tsx** — 消息气泡，助手消息带来源高亮：

```tsx
import type { Message } from '../hooks/useChat';
import { SourceCard } from './SourceCard';

export function MessageBubble({ message }: { message: Message }) {
  const isUser = message.role === 'user';
  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      <div className={`max-w-[75%] rounded-lg p-3 ${isUser ? 'bg-blue-600 text-white' : 'bg-gray-100 text-gray-900'}`}>
        <p className="whitespace-pre-wrap">{message.content}</p>
        {message.sources && message.sources.length > 0 && (
          <div className="mt-3 space-y-2">
            <p className="text-xs font-semibold text-gray-500">Sources:</p>
            {message.sources.map((s, i) => (
              <SourceCard key={i} source={s} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
```

**SourceCard.tsx** — 来源溯源卡片：

```tsx
export function SourceCard({ source }: { source: { chunk_id: string; content: string; score: number; metadata: Record<string, unknown> } }) {
  return (
    <div className="border-l-2 border-blue-400 pl-3 py-1 bg-blue-50 rounded text-sm">
      <div className="flex justify-between text-xs text-gray-400">
        <span>{(source.metadata.filename as string) || source.chunk_id}</span>
        <span>Score: {source.score.toFixed(3)}</span>
      </div>
      <p className="text-gray-700 line-clamp-2 mt-1">{source.content}</p>
    </div>
  );
}
```

**DocumentUpload.tsx** — 文档上传拖拽组件：

```tsx
import { useState, useRef } from 'react';

export function DocumentUpload({ onUpload, uploading }: { onUpload: (file: File) => void; uploading: boolean }) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  return (
    <div
      onDragOver={e => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={e => { e.preventDefault(); setDragging(false); const f = e.dataTransfer.files[0]; if (f) onUpload(f); }}
      onClick={() => inputRef.current?.click()}
      className={`border-2 border-dashed rounded-lg p-6 text-center cursor-pointer transition-colors ${dragging ? 'border-blue-500 bg-blue-50' : 'border-gray-300 hover:border-gray-400'}`}
    >
      <input ref={inputRef} type="file" accept=".pdf,.docx,.txt,.md,.html" className="hidden" onChange={e => { const f = e.target.files?.[0]; if (f) onUpload(f); }} />
      <p className="text-gray-500">{uploading ? 'Uploading...' : 'Drop files here or click to upload'}</p>
      <p className="text-xs text-gray-400 mt-1">PDF, Word, TXT, Markdown, HTML</p>
    </div>
  );
}
```

**DocumentList.tsx** — 已上传文档列表：

```tsx
export function DocumentList({ documents, onDelete }: { documents: { document_id: string; filename: string; chunks_count: number }[]; onDelete: (id: string) => void }) {
  if (documents.length === 0) return <p className="text-sm text-gray-400">No documents uploaded yet.</p>;
  return (
    <ul className="space-y-2">
      {documents.map(doc => (
        <li key={doc.document_id} className="flex items-center justify-between p-2 bg-gray-50 rounded text-sm">
          <div>
            <p className="font-medium">{doc.filename}</p>
            <p className="text-xs text-gray-400">{doc.chunks_count} chunks</p>
          </div>
          <button onClick={() => onDelete(doc.document_id)} className="text-red-500 text-xs hover:underline">Delete</button>
        </li>
      ))}
    </ul>
  );
}
```

**EvaluationDashboard.tsx** — RAGAS 评估仪表盘（四个指标卡片）：

```tsx
export function EvaluationDashboard() {
  const [questions, setQuestions] = useState('');
  const [groundTruths, setGroundTruths] = useState('');
  const [results, setResults] = useState<{ context_precision: number; context_recall: number; faithfulness: number; answer_relevancy: number } | null>(null);
  const [loading, setLoading] = useState(false);

  const handleEvaluate = async () => {
    setLoading(true);
    try {
      const qList = questions.split('\n').filter(Boolean);
      const gList = groundTruths.split('\n').filter(Boolean);
      const resp = await fetch('/api/evaluation/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ questions: qList, ground_truths: gList }),
      });
      const data = await resp.json();
      setResults(data.average);
    } finally {
      setLoading(false);
    }
  };

  const metrics = results ? [
    { label: 'Context Precision', value: results.context_precision, color: 'bg-blue-500' },
    { label: 'Context Recall', value: results.context_recall, color: 'bg-green-500' },
    { label: 'Faithfulness', value: results.faithfulness, color: 'bg-purple-500' },
    { label: 'Answer Relevancy', value: results.answer_relevancy, color: 'bg-orange-500' },
  ] : [];

  return (
    <div className="space-y-4">
      <h3 className="font-semibold">RAGAS Evaluation</h3>
      <div className="grid grid-cols-2 gap-2">
        <textarea placeholder="Questions (one per line)" value={questions} onChange={e => setQuestions(e.target.value)} className="border rounded p-2 text-sm" rows={4} />
        <textarea placeholder="Ground truths (one per line)" value={groundTruths} onChange={e => setGroundTruths(e.target.value)} className="border rounded p-2 text-sm" rows={4} />
      </div>
      <button onClick={handleEvaluate} disabled={loading} className="bg-purple-600 text-white px-4 py-2 rounded text-sm">{loading ? 'Evaluating...' : 'Run Evaluation'}</button>
      {metrics.length > 0 && (
        <div className="grid grid-cols-4 gap-3">
          {metrics.map(m => (
            <div key={m.label} className={`${m.color} text-white rounded-lg p-4 text-center`}>
              <p className="text-2xl font-bold">{(m.value * 100).toFixed(1)}%</p>
              <p className="text-xs mt-1">{m.label}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
```

- [ ] **Step 4: 组装 App.tsx**

```tsx
import { ChatPanel } from './components/ChatPanel';
import { DocumentUpload } from './components/DocumentUpload';
import { DocumentList } from './components/DocumentList';
import { EvaluationDashboard } from './components/EvaluationDashboard';
import { useDocuments } from './hooks/useDocuments';

type Tab = 'chat' | 'documents' | 'evaluation';

export default function App() {
  const [activeTab, setActiveTab] = useState<Tab>('chat');
  const { documents, uploading, upload, remove } = useDocuments();

  return (
    <div className="flex h-screen bg-gray-50">
      {/* Sidebar */}
      <div className="w-64 bg-gray-900 text-white flex flex-col">
        <h1 className="text-lg font-bold p-4">RAG Knowledge QA</h1>
        <nav className="flex-1 space-y-1 px-2">
          {(['chat', 'documents', 'evaluation'] as Tab[]).map(tab => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`w-full text-left px-3 py-2 rounded text-sm ${activeTab === tab ? 'bg-gray-700' : 'hover:bg-gray-800'}`}
            >
              {tab.charAt(0).toUpperCase() + tab.slice(1)}
            </button>
          ))}
        </nav>
      </div>

      {/* Main Content */}
      <div className="flex-1 flex flex-col">
        {activeTab === 'chat' && <ChatPanel />}
        {activeTab === 'documents' && (
          <div className="p-6 space-y-6 max-w-2xl">
            <DocumentUpload onUpload={upload} uploading={uploading} />
            <DocumentList documents={documents} onDelete={remove} />
          </div>
        )}
        {activeTab === 'evaluation' && (
          <div className="p-6 max-w-3xl">
            <EvaluationDashboard />
          </div>
        )}
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 验证前端启动**

```bash
cd frontend
npm run dev
# 浏览器访问 http://localhost:5173 应看到三页签布局
```

- [ ] **Step 6: Commit**

```bash
cd D:/AppCode/langchain/rag-knowledge-qa
git add frontend/src/
git commit -m "feat: all frontend components - chat, documents, evaluation dashboard"
```

---

## Phase 9: 集成联调与收尾

### Task 13: 端到端集成测试

- [ ] **Step 1: 启动后端**

```bash
conda activate rag-qa
cd D:/AppCode/langchain/rag-knowledge-qa/backend
# 确保 .env 文件中有有效的 OPENAI_API_KEY
uvicorn app.main:app --reload --port 8000
```

- [ ] **Step 2: 启动前端**

```bash
cd D:/AppCode/langchain/rag-knowledge-qa/frontend
npm run dev
```

- [ ] **Step 3: 手动端到端测试流程**

1. 访问 http://localhost:5173
2. 切到 Documents 页签，上传一个 TXT 文件
3. 切到 Chat 页签，输入与文档内容相关的问题
4. 验证回答包含来源引用
5. 切到 Evaluation 页签，输入问题和标准答案，运行评估

- [ ] **Step 4: 修复集成中发现的问题**

根据端到端测试结果修复 bug。

- [ ] **Step 5: 最终 Commit**

```bash
cd D:/AppCode/langchain/rag-knowledge-qa
git add -A
git commit -m "feat: end-to-end integration - all modules working"
```

### Task 14: README 与项目收尾

- [ ] **Step 1: 写 README.md**

在 `D:/AppCode/langchain/rag-knowledge-qa/README.md` 中写项目文档：
- 项目介绍
- 功能特性
- 技术架构
- 安装步骤
- 使用方法
- 评估方法
- 面试要点总结（Embedding选型、Chunking策略、Hybrid Search、Reranker）

- [ ] **Step 2: 最终 Commit**

```bash
git add README.md
git commit -m "docs: README with architecture, usage, and interview talking points"
```

---

## 自查清单

| 需求 | 覆盖任务 |
|------|----------|
| 文档上传与解析（PDF/Word/HTML/MD） | Task 2, Task 8 |
| 智能分块策略（段落/固定长度） | Task 3 |
| 向量化存储与检索（ChromaDB） | Task 4, Task 5 |
| 多种 Embedding 模型切换 | Task 4 (config.py 控制) |
| 多轮对话上下文管理 | Task 7 |
| 检索结果高亮与来源溯源 | Task 7, 前端 MessageBubble + SourceCard |
| RAGAS 评估仪表盘 | Task 10, 前端 EvaluationDashboard |
| FastAPI 后端 | Task 1, Task 8, Task 9 |
| React 前端 | Task 11, Task 12 |
| Hybrid Search | Task 6 |
