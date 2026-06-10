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
