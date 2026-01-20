from pathlib import Path
from typing import List
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Paths
    BASE_DIR: Path = Path.cwd()
    
    @property
    def DATA_DIR(self) -> Path:
        return self.BASE_DIR / "research_papers"
    
    @property
    def DB_DIR(self) -> Path:
        return self.BASE_DIR / "chroma_db"

    # Model Params
    # OLLAMA Configuration
    OLLAMA_MODEL: str = "llama3"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    
    # Embedding Model (HuggingFace Local)
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Retrieval Params
    CHUNK_THRESHOLD_TYPE: str = "percentile"
    CHUNK_THRESHOLD_AMOUNT: float = 95.0
    SEARCH_K: int = 10

    GLOBAL_SUMMARY_QUERIES: List[str] = [
        "describe the documents",
        "what papers are available",
        "give me an overview",
        "summarize all papers"
    ]

    @field_validator('CHUNK_THRESHOLD_AMOUNT')
    @classmethod
    def validate_threshold(cls, v: float) -> float:
        if not 0 <= v <= 100:
            raise ValueError("Threshold must be 0-100")
        return v

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()