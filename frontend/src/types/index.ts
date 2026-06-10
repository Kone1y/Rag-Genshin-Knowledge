export interface Message {
  role: 'user' | 'assistant';
  content: string;
  sources?: import('../api/client').SourceRef[];
  timestamp: Date;
}
