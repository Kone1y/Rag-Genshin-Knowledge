export function DocumentList({ documents, onDelete }: {
  documents: { document_id: string; filename: string; chunks_count: number }[];
  onDelete: (id: string) => void;
}) {
  if (documents.length === 0) return <p className="text-sm text-gray-400 mt-4">No documents uploaded yet.</p>;
  return (
    <ul className="space-y-2 mt-4">
      {documents.map(doc => (
        <li key={doc.document_id} className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
          <div>
            <p className="font-medium text-gray-800">{doc.filename}</p>
            <p className="text-xs text-gray-400">{doc.chunks_count} chunks</p>
          </div>
          <button onClick={() => onDelete(doc.document_id)} className="text-red-500 text-xs hover:underline">Delete</button>
        </li>
      ))}
    </ul>
  );
}
