from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    chunk_size: int = 500
    chunk_overlap: int = 50
    chunk_strategy: str = "paragraph"
    reranker_enabled: bool = False
    chroma_persist_dir: str = "./chroma_db"

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_persist_dir)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
