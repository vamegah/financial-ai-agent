"""
Application settings and configuration
"""

from typing import Dict, List, Optional, Any
from pydantic import Field
from pydantic_settings import BaseSettings
import os
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    """Application settings"""

    # Application
    app_name: str = "SWIFTGuard"
    app_version: str = "1.0.0"
    environment: str = Field("development", env="ENVIRONMENT")
    debug: bool = Field(False, env="DEBUG")

    # API
    api_host: str = Field("0.0.0.0", env="API_HOST")
    api_port: int = Field(8000, env="API_PORT")
    api_workers: int = Field(4, env="API_WORKERS")

    # OpenAI
    openai_api_key: str = Field("sk-dummy-key-for-development", env="OPENAI_API_KEY")
    openai_model: str = Field("gpt-4", env="OPENAI_MODEL")
    openai_temperature: float = Field(0.1, env="OPENAI_TEMPERATURE")
    openai_max_tokens: int = Field(2000, env="OPENAI_MAX_TOKENS")

    # Database
    database_url: str = Field(
        "postgresql://localhost:5432/swiftguard", env="DATABASE_URL"
    )
    database_pool_size: int = Field(20, env="DATABASE_POOL_SIZE")
    database_max_overflow: int = Field(40, env="DATABASE_MAX_OVERFLOW")

    # Redis
    redis_url: str = Field("redis://localhost:6379", env="REDIS_URL")
    redis_cache_ttl: int = Field(3600, env="REDIS_CACHE_TTL")

    # External APIs
    sanctions_api_url: str = Field(
        "http://localhost:9000/sanctions", env="SANCTIONS_API_URL"
    )
    sanctions_api_key: str = Field("dev-sanctions-key", env="SANCTIONS_API_KEY")

    banking_api_url: str = Field("http://localhost:9001/banking", env="BANKING_API_URL")
    banking_api_key: str = Field("dev-banking-key", env="BANKING_API_KEY")

    # Monitoring
    prometheus_enabled: bool = Field(True, env="PROMETHEUS_ENABLED")
    prometheus_port: int = Field(9090, env="PROMETHEUS_PORT")

    sentry_dsn: Optional[str] = Field(None, env="SENTRY_DSN")

    # Alerting
    alert_email_recipients: List[str] = Field([], env="ALERT_EMAIL_RECIPIENTS")
    alert_slack_webhook: Optional[str] = Field(None, env="ALERT_SLACK_WEBHOOK")

    # Security
    secret_key: str = Field("dev-secret-key-change-in-production", env="SECRET_KEY")
    algorithm: str = Field("HS256", env="ALGORITHM")
    access_token_expire_minutes: int = Field(30, env="ACCESS_TOKEN_EXPIRE_MINUTES")

    # Rate limiting
    rate_limit_requests: int = Field(100, env="RATE_LIMIT_REQUESTS")
    rate_limit_period: int = Field(60, env="RATE_LIMIT_PERIOD")  # seconds

    # Workflow settings
    max_parallel_workers: int = Field(10, env="MAX_PARALLEL_WORKERS")
    max_feedback_iterations: int = Field(3, env="MAX_FEEDBACK_ITERATIONS")
    workflow_timeout_seconds: int = Field(30, env="WORKFLOW_TIMEOUT_SECONDS")

    # Logging
    log_level: str = Field("INFO", env="LOG_LEVEL")
    log_format: str = Field("json", env="LOG_FORMAT")
    log_file: Optional[str] = Field(None, env="LOG_FILE")

    class Config:
        env_file = ".env"
        case_sensitive = False

    def get_database_config(self) -> Dict[str, Any]:
        """Get database configuration"""
        return {
            "url": self.database_url,
            "pool_size": self.database_pool_size,
            "max_overflow": self.database_max_overflow,
            "echo": self.debug,
        }

    def get_redis_config(self) -> Dict[str, Any]:
        """Get Redis configuration"""
        return {"url": self.redis_url, "cache_ttl": self.redis_cache_ttl}

    def get_openai_config(self) -> Dict[str, Any]:
        """Get OpenAI configuration"""
        return {
            "api_key": self.openai_api_key,
            "model": self.openai_model,
            "temperature": self.openai_temperature,
            "max_tokens": self.openai_max_tokens,
        }

    def get_monitoring_config(self) -> Dict[str, Any]:
        """Get monitoring configuration"""
        return {
            "prometheus": {
                "enabled": self.prometheus_enabled,
                "port": self.prometheus_port,
            },
            "sentry": {"dsn": self.sentry_dsn, "environment": self.environment},
        }


# Global settings instance
settings = Settings()
