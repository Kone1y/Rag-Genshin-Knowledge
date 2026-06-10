import pytest
from unittest.mock import MagicMock, patch


class TestRAGPipeline:
    def test_generate_answer(self):
        from app.services.rag_pipeline import RAGPipeline
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            {"id": "c1", "text": "LangChain is a framework for LLM apps.", "metadata": {"doc_id": "d1", "filename": "intro.pdf"}, "score": 0.1}
        ]
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "LangChain is a framework for building LLM applications."
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = mock_response
        mock_llm.__or__ = MagicMock(return_value=mock_chain)

        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.retriever = mock_retriever
        pipeline.chat_model = mock_llm
        pipeline.prompt = MagicMock()
        pipeline.prompt.__or__ = MagicMock(return_value=mock_chain)
        pipeline._conversation_history = {}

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
        pipeline._conversation_history = {}

        answer, sources = pipeline.answer("Tell me about topic")
        assert len(sources) == 2
        assert sources[0]["chunk_id"] == "c1"

    def test_multi_turn_conversation(self):
        from app.services.rag_pipeline import RAGPipeline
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
        pipeline._conversation_history = {}

        pipeline.answer("q1", conversation_id="conv1")
        pipeline.answer("q2", conversation_id="conv1")
        # History should have entries
        assert len(pipeline._conversation_history["conv1"]) > 0
