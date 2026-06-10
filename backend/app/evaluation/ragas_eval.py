def _import_ragas():
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
    )
    from datasets import Dataset
    return ragas_evaluate, [context_precision, context_recall, faithfulness, answer_relevancy], Dataset


def evaluate_single(question: str, ground_truth: str, rag_pipeline) -> dict:
    ragas_evaluate, metrics, Dataset = _import_ragas()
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
        metrics=metrics,
    )

    return {
        "context_precision": float(results["context_precision"][0]),
        "context_recall": float(results["context_recall"][0]),
        "faithfulness": float(results["faithfulness"][0]),
        "answer_relevancy": float(results["answer_relevancy"][0]),
    }


def evaluate(questions: list[str], ground_truths: list[str], rag_pipeline) -> dict:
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
