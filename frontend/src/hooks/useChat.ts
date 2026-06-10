import { useState, useCallback } from 'react';
import { chatApi, type SourceRef } from '../api/client';

export interface Message {
  role: 'user' | 'assistant';
  content: string;
  sources?: SourceRef[];
  timestamp: Date;
}

export function useChat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [conversationId, setConversationId] = useState<string>('');

  const send = useCallback(async (question: string) => {
    const userMsg: Message = { role: 'user', content: question, timestamp: new Date() };
    setMessages(prev => [...prev, userMsg]);
    setLoading(true);

    try {
      const response = await chatApi.send({
        question,
        conversation_id: conversationId || undefined,
        top_k: 5,
      });
      setConversationId(response.conversation_id);
      const assistantMsg: Message = {
        role: 'assistant',
        content: response.answer,
        sources: response.sources,
        timestamp: new Date(),
      };
      setMessages(prev => [...prev, assistantMsg]);
    } catch (err) {
      const errorMsg: Message = {
        role: 'assistant',
        content: `Error: ${err instanceof Error ? err.message : 'Unknown error'}`,
        timestamp: new Date(),
      };
      setMessages(prev => [...prev, errorMsg]);
    } finally {
      setLoading(false);
    }
  }, [conversationId]);

  const clear = useCallback(() => {
    setMessages([]);
    setConversationId('');
  }, []);

  return { messages, loading, send, clear };
}
