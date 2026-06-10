from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from app.services.retrieval import Retriever
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.config import settings


SYSTEM_PROMPT = """You are a professional knowledge base Q&A assistant. Answer user questions based on the retrieved context below.

Rules:
1. Answer only based on the provided context, do not make up information
2. If the context lacks sufficient information, say so honestly
3. Cite information sources in your answer

Context:
{context}"""


class RAGPipeline:
    def __init__(self):
        self.vector_store = VectorStore(persist_dir=str(settings.chroma_path))
        self.embedding_service = EmbeddingService()
        self.retriever = Retriever(self.vector_store, self.embedding_service)
        self.chat_model = ChatOpenAI(
            model=settings.chat_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])
        self._conversation_history: dict[str, list] = {}

    def answer(
        self,
        question: str,
        conversation_id: str = "default",
        top_k: int = 5,
        use_hybrid: bool = False,
    ) -> tuple[str, list[dict]]:
        # 1. Retrieve
        results = self.retriever.retrieve(query=question, top_k=top_k, use_hybrid=use_hybrid)

        # 2. Build context
        context_parts = []
        sources = []
        for r in results:
            context_parts.append(f"[Source {r['id']}] {r['text']}")
            sources.append({
                "chunk_id": r["id"],
                "content": r["text"],
                "score": r["score"],
                "metadata": r["metadata"],
            })
        context = "\n\n".join(context_parts)

        # 3. Multi-turn: append to history
        history = self._conversation_history.get(conversation_id, [])
        history.append(HumanMessage(content=question))

        # 4. LLM generate
        chain = self.prompt | self.chat_model
        response = chain.invoke({
            "context": context or "No relevant context",
            "question": question,
        })

        answer = response.content
        history.append(SystemMessage(content=answer))
        self._conversation_history[conversation_id] = history[-20:]  # Keep last 20 turns

        return answer, sources
