import pytest
import json
from pathlib import Path
from unittest.mock import MagicMock, patch


class TestRAGPipeline:
    def test_generate_answer(self):
        from app.services.rag_pipeline import RAGPipeline
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            {"id": "c1", "text": "LangChain is a framework for LLM apps.", "metadata": {"doc_id": "d1", "filename": "intro.pdf"}, "score": 0.1}
        ]
        mock_response = MagicMock()
        mock_response.content = "LangChain is a framework for building LLM applications."
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = mock_response
        mock_llm = MagicMock()
        mock_llm.__or__ = MagicMock(return_value=mock_chain)

        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.retriever = mock_retriever
        pipeline.chat_model = mock_llm
        pipeline.prompt = MagicMock()
        pipeline.prompt.__or__ = MagicMock(return_value=mock_chain)

        answer, sources = pipeline.answer("What is LangChain?")
        assert "LangChain" in answer
        assert len(sources) == 1

    def test_answer_with_sources(self):
        from app.services.rag_pipeline import RAGPipeline
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            {"id": "c1", "text": "Fact A about topic.", "metadata": {"doc_id": "d1", "filename": "doc.pdf"}, "score": 0.1},
            {"id": "c2", "text": "Fact B about topic.", "metadata": {"doc_id": "d2", "filename": "doc2.pdf"}, "score": 0.2},
        ]
        mock_response = MagicMock()
        mock_response.content = "Based on the documents, topic involves A and B."
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = mock_response
        mock_llm = MagicMock()
        mock_llm.__or__ = MagicMock(return_value=mock_chain)

        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.retriever = mock_retriever
        pipeline.chat_model = mock_llm
        pipeline.prompt = MagicMock()
        pipeline.prompt.__or__ = MagicMock(return_value=mock_chain)

        answer, sources = pipeline.answer("Tell me about topic")
        assert len(sources) == 2
        assert sources[0]["chunk_id"] == "c1"

    def test_multi_turn_persists_to_disk(self, tmp_path):
        from app.services.rag_pipeline import RAGPipeline, HISTORY_DIR
        original_dir = HISTORY_DIR
        try:
            import app.services.rag_pipeline as mod
            mod.HISTORY_DIR = tmp_path

            mock_retriever = MagicMock()
            mock_retriever.retrieve.return_value = [
                {"id": "c1", "text": "response text", "metadata": {"doc_id": "d1"}, "score": 0.1}
            ]
            mock_response = MagicMock()
            mock_response.content = "answer"
            mock_chain = MagicMock()
            mock_chain.invoke.return_value = mock_response
            mock_llm = MagicMock()
            mock_llm.__or__ = MagicMock(return_value=mock_chain)

            pipeline = RAGPipeline.__new__(RAGPipeline)
            pipeline.retriever = mock_retriever
            pipeline.chat_model = mock_llm
            pipeline.prompt = MagicMock()
            pipeline.prompt.__or__ = MagicMock(return_value=mock_chain)

            pipeline.answer("q1", conversation_id="conv-test")
            pipeline.answer("q2", conversation_id="conv-test")

            history_file = tmp_path / "conv-test.json"
            assert history_file.exists()
            history = json.loads(history_file.read_text(encoding="utf-8"))
            assert len(history) == 4  # 2 human + 2 ai
            assert history[0]["role"] == "human"
            assert history[0]["content"] == "q1"
            assert history[1]["role"] == "ai"
            assert history[2]["content"] == "q2"
        finally:
            mod.HISTORY_DIR = original_dir

    def test_system_prompt_contains_genshin(self):
        from app.services.rag_pipeline import SYSTEM_PROMPT
        assert "原神" in SYSTEM_PROMPT


class TestConversationPersistence:
    def test_load_empty_history(self, tmp_path):
        from app.services.rag_pipeline import _load_history, HISTORY_DIR
        original_dir = HISTORY_DIR
        try:
            import app.services.rag_pipeline as mod
            mod.HISTORY_DIR = tmp_path
            result = _load_history("nonexistent")
            assert result == []
        finally:
            mod.HISTORY_DIR = original_dir

    def test_save_and_load_history(self, tmp_path):
        from app.services.rag_pipeline import _load_history, _save_history, HISTORY_DIR
        original_dir = HISTORY_DIR
        try:
            import app.services.rag_pipeline as mod
            mod.HISTORY_DIR = tmp_path

            history = [
                {"role": "human", "content": "你好"},
                {"role": "ai", "content": "你好！有什么可以帮助你的？"},
            ]
            _save_history("test-conv", history)
            loaded = _load_history("test-conv")
            assert len(loaded) == 2
            assert loaded[0]["content"] == "你好"
            assert loaded[1]["content"] == "你好！有什么可以帮助你的？"
        finally:
            mod.HISTORY_DIR = original_dir

    def test_history_truncated_to_20(self, tmp_path):
        from app.services.rag_pipeline import _save_history, _load_history, HISTORY_DIR
        original_dir = HISTORY_DIR
        try:
            import app.services.rag_pipeline as mod
            mod.HISTORY_DIR = tmp_path

            history = [{"role": "human", "content": f"msg {i}"} for i in range(30)]
            _save_history("big-conv", history)
            loaded = _load_history("big-conv")
            assert len(loaded) == 20
            assert loaded[0]["content"] == "msg 10"
        finally:
            mod.HISTORY_DIR = original_dir
