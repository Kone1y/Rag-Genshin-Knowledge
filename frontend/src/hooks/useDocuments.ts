import { useState, useEffect, useCallback } from 'react';
import { documentApi, type DocumentInfo } from '../api/client';

export function useDocuments() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [uploading, setUploading] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const list = await documentApi.list();
      setDocuments(list);
    } catch { /* ignore */ }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  const upload = useCallback(async (file: File) => {
    setUploading(true);
    try {
      const result = await documentApi.upload(file);
      await refresh();
      return result;
    } finally {
      setUploading(false);
    }
  }, [refresh]);

  const remove = useCallback(async (id: string) => {
    await documentApi.delete(id);
    await refresh();
  }, [refresh]);

  return { documents, uploading, upload, remove, refresh };
}
