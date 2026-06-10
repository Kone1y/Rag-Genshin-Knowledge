import { useState } from 'react';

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
    <div className="space-y-6">
      <h2 className="text-xl font-semibold">RAGAS Evaluation</h2>
      <div className="grid grid-cols-2 gap-4">
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Questions (one per line)</label>
          <textarea
            value={questions}
            onChange={e => setQuestions(e.target.value)}
            className="w-full border rounded-lg p-3 text-sm"
            rows={4}
            placeholder="What is LangChain?"
          />
        </div>
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Ground Truths (one per line)</label>
          <textarea
            value={groundTruths}
            onChange={e => setGroundTruths(e.target.value)}
            className="w-full border rounded-lg p-3 text-sm"
            rows={4}
            placeholder="LangChain is an LLM framework."
          />
        </div>
      </div>
      <button
        onClick={handleEvaluate}
        disabled={loading || !questions.trim()}
        className="bg-purple-600 text-white px-6 py-2 rounded-lg hover:bg-purple-700 disabled:opacity-50 transition-colors"
      >
        {loading ? 'Evaluating...' : 'Run Evaluation'}
      </button>
      {metrics.length > 0 && (
        <div className="grid grid-cols-4 gap-4">
          {metrics.map(m => (
            <div key={m.label} className={`${m.color} text-white rounded-lg p-6 text-center`}>
              <p className="text-3xl font-bold">{(m.value * 100).toFixed(1)}%</p>
              <p className="text-sm mt-2">{m.label}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
