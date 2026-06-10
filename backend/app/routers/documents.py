import uuid
import shutil
import logging
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException

from app.models.schemas import DocumentUploadResponse, DocumentInfo
from app.services.document_parser import DocumentParser
from app.services.chunker import Chunker
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.genshin_crawler import crawl_all
from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["documents"])

UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


def get_vector_store():
    return VectorStore(persist_dir=str(settings.chroma_path))


def get_embedding_service():
    return EmbeddingService()


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    doc_id = str(uuid.uuid4())[:8]
    save_path = UPLOAD_DIR / f"{doc_id}_{file.filename}"
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        parser = DocumentParser()
        paragraphs = parser.parse(save_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Parse error: {e}")

    chunker = Chunker()
    chunks = chunker.chunk(
        paragraphs=paragraphs,
        strategy=settings.chunk_strategy,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        document_id=doc_id,
    )

    texts = [c["text"] for c in chunks]
    embeddings = get_embedding_service().embed_texts(texts)
    metadatas = [{**c["metadata"], "filename": file.filename} for c in chunks]
    ids = [f"{doc_id}_{c['metadata']['index']}" for c in chunks]

    get_vector_store().add_texts(texts=texts, embeddings=embeddings, metadatas=metadatas, ids=ids)

    return DocumentUploadResponse(
        document_id=doc_id,
        filename=file.filename,
        chunks_count=len(chunks),
        message=f"Successfully uploaded and indexed {len(chunks)} chunks",
    )


@router.get("/", response_model=list[DocumentInfo])
def list_documents():
    docs = get_vector_store().list_documents()
    return [DocumentInfo(document_id=d["document_id"], filename=d["filename"], chunks_count=d["chunks_count"], uploaded_at="") for d in docs]


@router.delete("/{document_id}")
def delete_document(document_id: str):
    get_vector_store().delete_by_document_id(document_id)
    return {"message": f"Document {document_id} deleted"}


@router.post("/load-genshin", response_model=DocumentUploadResponse)
async def load_genshin_data():
    """Crawl Genshin Impact data from genshin.jmp.blue and index into vector store."""
    items = await crawl_all()
    if not items:
        raise HTTPException(status_code=500, detail="Failed to crawl any data")

    store = get_vector_store()
    embed_svc = get_embedding_service()

    doc_id = "genshin-kb"
    texts = [item["text"] for item in items]
    metadatas = []
    ids = []
    for i, item in enumerate(items):
        metadatas.append({
            **item["metadata"],
            "document_id": doc_id,
            "index": i,
        })
        ids.append(f"{doc_id}_{i}")

    batch_size = 32
    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        batch_texts = texts[start:end]
        batch_embeddings = embed_svc.embed_texts(batch_texts)
        store.add_texts(
            texts=batch_texts,
            embeddings=batch_embeddings,
            metadatas=metadatas[start:end],
            ids=ids[start:end],
        )
        logger.info(f"Indexed batch {start//batch_size + 1}: {end-start} items")

    return DocumentUploadResponse(
        document_id=doc_id,
        filename="原神知识库 (genshin-builds.com)",
        chunks_count=len(items),
        message=f"成功爬取并索引 {len(items)} 条原神数据（角色、武器、圣遗物）",
    )
