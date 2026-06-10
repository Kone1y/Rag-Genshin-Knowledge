import pytest
from unittest.mock import patch, MagicMock


class TestRAGASEvaluation:
    def test_evaluate_single_qa(self):
        from app.evaluation.ragas_eval import evaluate
        with patch("app.evaluation.ragas_eval.evaluate_single") as mock_eval:
            mock_eval.return_value = {
                "context_precision": 0.85,
                "context_recall": 0.78,
                "faithfulness": 0.90,
                "answer_relevancy": 0.88,
            }
            result = evaluate(
                questions=["What is LangChain?"],
                ground_truths=["LangChain is an LLM framework."],
                rag_pipeline=MagicMock(),
            )
        assert "average" in result
        assert result["average"]["context_precision"] == 0.85

    def test_evaluate_multiple_qa(self):
        from app.evaluation.ragas_eval import evaluate
        with patch("app.evaluation.ragas_eval.evaluate_single") as mock_eval:
            mock_eval.side_effect = [
                {"context_precision": 0.8, "context_recall": 0.7, "faithfulness": 0.9, "answer_relevancy": 0.85},
                {"context_precision": 0.9, "context_recall": 0.85, "faithfulness": 0.95, "answer_relevancy": 0.9},
            ]
            result = evaluate(
                questions=["Q1", "Q2"],
                ground_truths=["GT1", "GT2"],
                rag_pipeline=MagicMock(),
            )
        assert len(result["per_question"]) == 2
        assert result["average"]["context_precision"] == 0.85  # (0.8 + 0.9) / 2
