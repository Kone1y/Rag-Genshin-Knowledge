import json
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from app.services.retrieval import Retriever
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.config import settings

HISTORY_DIR = Path(settings.chroma_persist_dir) / "conversations"
HISTORY_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = """你是《原神》游戏知识专家助手。基于以下检索到的上下文回答用户的问题。

规则：
1. 仅基于提供的上下文回答，不要编造信息
2. 如果上下文信息不足，请诚实说明
3. 在回答中引用信息来源
4. 尽可能使用中文回答，角色名可用中英文对照
5. 回答要专业、详细，体现对原神的深入了解

如果用户的问题与原神无关但上下文中有相关内容，仍然尽力基于上下文回答。
如果上下文完全无关，礼貌地告知你目前的知识范围限于原神相关内容。

Context:
{context}"""


def _load_history(conversation_id: str) -> list[dict]:
    path = HISTORY_DIR / f"{conversation_id}.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save_history(conversation_id: str, history: list[dict]):
    path = HISTORY_DIR / f"{conversation_id}.json"
    path.write_text(json.dumps(history[-20:], ensure_ascii=False), encoding="utf-8")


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

        # 3. Load conversation history from disk
        history = _load_history(conversation_id)

        # 4. LLM generate
        chain = self.prompt | self.chat_model
        response = chain.invoke({
            "context": context or "没有找到相关上下文",
            "question": question,
        })

        answer = response.content

        # 5. Persist conversation history to disk
        history.append({"role": "human", "content": question})
        history.append({"role": "ai", "content": answer})
        _save_history(conversation_id, history)

        return answer, sources


_pipeline: RAGPipeline | None = None


def get_rag_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline
