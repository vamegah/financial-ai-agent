# config/settings.py
import os
from typing import Dict, Any, Optional
from pydantic import Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    """Application settings"""

    # API Keys
    OPENAI_API_KEY: str = Field("sk-dummy-key-for-development", env="OPENAI_API_KEY")
    ANTHROPIC_API_KEY: Optional[str] = Field(None, env="ANTHROPIC_API_KEY")
    ALPHA_VANTAGE_API_KEY: str = Field("demo", env="ALPHA_VANTAGE_API_KEY")
    FRED_API_KEY: str = Field("demo", env="FRED_API_KEY")
    POLYGON_API_KEY: str = Field("demo", env="POLYGON_API_KEY")
    SERPAPI_KEY: Optional[str] = Field(None, env="SERPAPI_KEY")
    serper_api_key: Optional[str] = Field(None, env="SERPER_API_KEY")
    newsapi_key: Optional[str] = Field(None, env="NEWSAPI_KEY")

    # Database
    DATABASE_URL: str = Field(
        "postgresql://fintool:fintool_password@localhost:5432/fintool",
        env="DATABASE_URL",
    )
    REDIS_URL: str = Field("redis://localhost:6379/0", env="REDIS_URL")
    VECTOR_DB_PATH: str = Field(
        "./data/vector_databases/chromadb", env="VECTOR_DB_PATH"
    )

    # Model Configuration
    DEFAULT_MODEL: str = Field("gpt-4-turbo-preview", env="DEFAULT_MODEL")
    EMBEDDING_MODEL: str = Field("all-MiniLM-L6-v2", env="EMBEDDING_MODEL")
    TEMPERATURE: float = Field(0.1, env="TEMPERATURE")
    MAX_TOKENS: int = Field(4000, env="MAX_TOKENS")

    # Application
    DEBUG: bool = Field(False, env="DEBUG")
    LOG_LEVEL: str = Field("INFO", env="LOG_LEVEL")
    MAX_CONVERSATION_HISTORY: int = Field(10, env="MAX_CONVERSATION_HISTORY")
    VERSION: str = Field("1.0.0", env="VERSION")
    API_HOST: str = Field("0.0.0.0", env="API_HOST")
    API_PORT: int = Field(8002, env="API_PORT")
    CORS_ORIGINS: list = Field(["*"], env="CORS_ORIGINS")

    # Limits
    MAX_TOOL_CALLS: int = Field(20, env="MAX_TOOL_CALLS")
    REQUEST_TIMEOUT: int = Field(30, env="REQUEST_TIMEOUT")
    MAX_DOCUMENT_SIZE_MB: int = Field(10, env="MAX_DOCUMENT_SIZE_MB")

    class Config:
        env_file = ".env"
        case_sensitive = False

    # Backwards compatibility properties
    @property
    def redis_url(self) -> str:
        return self.REDIS_URL

    @property
    def database_url(self) -> str:
        return self.DATABASE_URL

    @property
    def vector_db_path(self) -> str:
        return self.VECTOR_DB_PATH

    @property
    def chroma_db_path(self) -> str:
        return self.VECTOR_DB_PATH

    @property
    def embedding_model(self) -> str:
        return self.EMBEDDING_MODEL

    @property
    def version(self) -> str:
        return self.VERSION

    @property
    def api_host(self) -> str:
        return self.API_HOST

    @property
    def api_port(self) -> int:
        return self.API_PORT

    @property
    def cors_origins(self) -> list:
        return self.CORS_ORIGINS

    @property
    def debug(self) -> bool:
        return self.DEBUG


settings = Settings()
