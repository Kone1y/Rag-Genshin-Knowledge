import { useState } from 'react';
import { ChatPanel } from './components/ChatPanel';
import { DocumentUpload } from './components/DocumentUpload';
import { DocumentList } from './components/DocumentList';
import { EvaluationDashboard } from './components/EvaluationDashboard';
import { useDocuments } from './hooks/useDocuments';

type Tab = 'chat' | 'documents' | 'evaluation';

export default function App() {
  const [activeTab, setActiveTab] = useState<Tab>('chat');
  const { documents, uploading, upload, remove } = useDocuments();

  return (
    <div className="flex h-screen bg-gray-50">
      {/* Sidebar */}
      <div className="w-56 bg-gray-900 text-white flex flex-col">
        <div className="p-4">
          <h1 className="text-lg font-bold">RAG Knowledge QA</h1>
          <p className="text-xs text-gray-400 mt-1">v1.0.0</p>
        </div>
        <nav className="flex-1 space-y-1 px-2">
          {(['chat', 'documents', 'evaluation'] as Tab[]).map(tab => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`w-full text-left px-3 py-2.5 rounded-lg text-sm capitalize transition-colors ${activeTab === tab ? 'bg-gray-700 text-white' : 'text-gray-300 hover:bg-gray-800'}`}
            >
              {tab}
            </button>
          ))}
        </nav>
      </div>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        {activeTab === 'chat' && <ChatPanel />}
        {activeTab === 'documents' && (
          <div className="p-6 space-y-6 max-w-2xl">
            <h2 className="text-xl font-semibold">Documents</h2>
            <DocumentUpload onUpload={upload} uploading={uploading} />
            <DocumentList documents={documents} onDelete={remove} />
          </div>
        )}
        {activeTab === 'evaluation' && (
          <div className="p-6 max-w-3xl">
            <EvaluationDashboard />
          </div>
        )}
      </div>
    </div>
  );
}
