from fastapi import APIRouter
from app.models.schemas import EvaluationRequest, EvaluationResponse, EvaluationMetrics
from app.evaluation.ragas_eval import evaluate
from app.services.rag_pipeline import get_rag_pipeline

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.post("/", response_model=EvaluationResponse)
def run_evaluation(request: EvaluationRequest):
    pipeline = get_rag_pipeline()
    result = evaluate(
        questions=request.questions,
        ground_truths=request.ground_truths,
        rag_pipeline=pipeline,
    )

    metrics_list = [EvaluationMetrics(**m) for m in result["per_question"]]
    avg = EvaluationMetrics(**result["average"])

    return EvaluationResponse(metrics=metrics_list, average=avg)
