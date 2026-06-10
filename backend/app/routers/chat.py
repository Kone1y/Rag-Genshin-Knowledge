import uuid
from fastapi import APIRouter
from app.models.schemas import ChatRequest, ChatResponse, SourceRef
from app.services.rag_pipeline import get_rag_pipeline

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("/", response_model=ChatResponse)
def chat(request: ChatRequest):
    pipeline = get_rag_pipeline()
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
