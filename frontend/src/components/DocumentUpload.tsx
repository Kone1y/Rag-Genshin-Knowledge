import { useRef } from 'react';

export function DocumentUpload({ onUpload, uploading }: { onUpload: (file: File) => void; uploading: boolean }) {
  const inputRef = useRef<HTMLInputElement>(null);

  return (
    <div
      onClick={() => inputRef.current?.click()}
      className="border-2 border-dashed rounded-lg p-8 text-center cursor-pointer hover:border-blue-400 hover:bg-blue-50 transition-colors"
    >
      <input
        ref={inputRef}
        type="file"
        accept=".pdf,.docx,.txt,.md,.html"
        className="hidden"
        onChange={e => { const f = e.target.files?.[0]; if (f) onUpload(f); }}
      />
      <p className="text-gray-500 text-lg">{uploading ? 'Uploading...' : 'Click to upload files'}</p>
      <p className="text-xs text-gray-400 mt-2">PDF, Word, TXT, Markdown, HTML</p>
    </div>
  );
}
