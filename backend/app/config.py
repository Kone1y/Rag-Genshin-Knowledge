from pydantic_settings import BaseSettings
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    # Chat (DeepSeek)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    chat_model: str = "gpt-4o-mini"

    # Embedding (Zhipu)
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = "embedding-3"

    chunk_size: int = 500
    chunk_overlap: int = 50
    chunk_strategy: str = "paragraph"
    reranker_enabled: bool = False
    chroma_persist_dir: str = "./chroma_db"

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_persist_dir)

    class Config:
        env_file = str(_ROOT / ".env")
        env_file_encoding = "utf-8"


settings = Settings()
