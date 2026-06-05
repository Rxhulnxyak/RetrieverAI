import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "RetrieverAI"
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./retrieverai.db")
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    
    # Vector DB Config
    VECTOR_DIMENSION: int = 384
    INDEX_TYPE: str = "hnsw"
    
    # Retrieval Config
    BM25_K1: float = 1.5
    BM25_B: float = 0.75
    RRF_K: int = 60

settings = Settings()
