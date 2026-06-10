from pydantic import BaseModel
from typing import Optional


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
