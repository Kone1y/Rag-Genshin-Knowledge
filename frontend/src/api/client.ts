import axios from 'axios';

const api = axios.create({
  baseURL: '/api',
  timeout: 30000,
});

export interface SourceRef {
  chunk_id: string;
  content: string;
  score: number;
  metadata: Record<string, unknown>;
}

export interface ChatResponse {
  answer: string;
  sources: SourceRef[];
  conversation_id: string;
}

export interface DocumentInfo {
  document_id: string;
  filename: string;
  chunks_count: number;
  uploaded_at: string;
}

export interface EvaluationMetrics {
  context_precision: number;
  context_recall: number;
  faithfulness: number;
  answer_relevancy: number;
}

export const chatApi = {
  send: (data: { question: string; conversation_id?: string; top_k?: number; use_hybrid?: boolean }) =>
    api.post<ChatResponse>('/chat/', data).then(r => r.data),
};

export const documentApi = {
  upload: (file: File) => {
    const form = new FormData();
    form.append('file', file);
    return api.post('/documents/upload', form).then(r => r.data);
  },
  list: () => api.get<DocumentInfo[]>('/documents/').then(r => r.data),
  delete: (id: string) => api.delete(`/documents/${id}`).then(r => r.data),
};

export const evaluationApi = {
  evaluate: (questions: string[], ground_truths: string[]) =>
    api.post<{ metrics: EvaluationMetrics[]; average: EvaluationMetrics }>('/evaluation/', { questions, ground_truths }).then(r => r.data),
};
