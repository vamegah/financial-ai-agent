# config/settings.py
from typing import Optional
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Agentic Alpha application settings"""

    # App metadata
    app_name: str = "Agentic Alpha"
    app_version: str = "1.0.0"
    environment: str = Field("development", env="ENVIRONMENT")

    # API server
    api_host: str = Field("0.0.0.0", env="API_HOST")
    api_port: int = Field(8000, env="API_PORT")
    debug: bool = Field(False, env="DEBUG")
    log_level: str = Field("info", env="LOG_LEVEL")

    # API keys
    OPENAI_API_KEY: Optional[str] = Field(None, env="OPENAI_API_KEY")
    ANTHROPIC_API_KEY: Optional[str] = Field(None, env="ANTHROPIC_API_KEY")

    # Databases & caching
    DATABASE_URL: Optional[str] = Field(None, env="DATABASE_URL")
    REDIS_URL: Optional[str] = Field(None, env="REDIS_URL")

    class Config:
        env_file = ".env"
        case_sensitive = False
