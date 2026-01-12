"""
Settings configuration for TRACE system.
Using Pydantic Settings for environment variable management.
"""

from pydantic_settings import BaseSettings
from typing import Optional, List, Dict, Any
from enum import Enum
import os
from pathlib import Path


class Environment(str, Enum):
    DEVELOPMENT = "development"
    PRODUCTION = "production"
    TESTING = "testing"


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class DatabaseType(str, Enum):
    POSTGRESQL = "postgresql"
    MYSQL = "mysql"
    SQLITE = "sqlite"


class Settings(BaseSettings):
    # Application Settings
    APP_NAME: str = "TRACE Engine"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: Environment = Environment.DEVELOPMENT
    DEBUG: bool = False

    # Server Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 4
    RELOAD: bool = True

    # API Settings
    API_PREFIX: str = "/api/v1"
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # Security Settings
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # Database Settings
    DATABASE_TYPE: DatabaseType = DatabaseType.POSTGRESQL
    DATABASE_HOST: str = "localhost"
    DATABASE_PORT: int = 5432
    DATABASE_NAME: str = "trace_db"
    DATABASE_USER: str = "trace_user"
    DATABASE_PASSWORD: str = "trace_password"
    DATABASE_URL: Optional[str] = None

    # Redis Settings
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_PASSWORD: Optional[str] = None
    REDIS_DB: int = 0
    REDIS_URL: Optional[str] = None

    # LLM Settings
    OPENAI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    GROQ_API_KEY: Optional[str] = None
    LLM_MODEL: str = "gpt-4-turbo-preview"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 2000

    # External API Settings
    RISK_API_URL: str = "https://api.riskservice.example.com"
    RISK_API_KEY: Optional[str] = None

    SANCTIONS_API_URL: str = "https://api.sanctions.example.com"
    SANCTIONS_API_KEY: Optional[str] = None

    COMPLIANCE_API_URL: str = "https://api.compliance.example.com"
    COMPLIANCE_API_KEY: Optional[str] = None

    # Risk Thresholds
    RISK_THRESHOLD_CRITICAL: float = 0.8
    RISK_THRESHOLD_HIGH: float = 0.6
    RISK_THRESHOLD_MEDIUM: float = 0.4
    RISK_THRESHOLD_LOW: float = 0.2

    # Transaction Limits
    DAILY_TRANSACTION_LIMIT: float = 10000.0
    WEEKLY_TRANSACTION_LIMIT: float = 50000.0
    MONTHLY_TRANSACTION_LIMIT: float = 200000.0

    # Compliance Settings
    AML_ENABLED: bool = True
    KYC_ENABLED: bool = True
    SANCTIONS_CHECK_ENABLED: bool = True
    PEP_CHECK_ENABLED: bool = True

    # Logging Settings
    LOG_LEVEL: LogLevel = LogLevel.INFO
    LOG_TO_FILE: bool = True
    LOG_DIR: str = "logs"
    LOG_FORMAT: str = "json"

    # File Storage
    DATA_DIR: str = "data"
    UPLOAD_DIR: str = "uploads"
    ARCHIVE_DIR: str = "archive"

    # Performance Settings
    MAX_WORKERS: int = 10
    REQUEST_TIMEOUT: int = 30
    CACHE_TTL: int = 300

    # Monitoring
    METRICS_ENABLED: bool = True
    HEALTH_CHECK_INTERVAL: int = 30
    ALERTING_ENABLED: bool = False

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._post_init()

    def _post_init(self):
        """Post-initialization setup"""
        # Set database URL if not provided
        if not self.DATABASE_URL:
            if self.DATABASE_TYPE == DatabaseType.POSTGRESQL:
                self.DATABASE_URL = (
                    f"postgresql://{self.DATABASE_USER}:{self.DATABASE_PASSWORD}"
                    f"@{self.DATABASE_HOST}:{self.DATABASE_PORT}/{self.DATABASE_NAME}"
                )
            elif self.DATABASE_TYPE == DatabaseType.SQLITE:
                self.DATABASE_URL = f"sqlite:///{self.DATA_DIR}/{self.DATABASE_NAME}.db"

        # Set Redis URL if not provided
        if not self.REDIS_URL:
            auth_part = f":{self.REDIS_PASSWORD}@" if self.REDIS_PASSWORD else ""
            self.REDIS_URL = f"redis://{auth_part}{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

        # Create directories
        self._create_directories()

    def _create_directories(self):
        """Create necessary directories"""
        directories = [
            self.LOG_DIR,
            self.DATA_DIR,
            self.UPLOAD_DIR,
            self.ARCHIVE_DIR,
            f"{self.DATA_DIR}/transactions",
            f"{self.DATA_DIR}/reports",
            f"{self.DATA_DIR}/exports",
        ]

        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)

    @property
    def is_development(self) -> bool:
        """Check if environment is development"""
        return self.ENVIRONMENT == Environment.DEVELOPMENT

    @property
    def is_production(self) -> bool:
        """Check if environment is production"""
        return self.ENVIRONMENT == Environment.PRODUCTION

    @property
    def is_testing(self) -> bool:
        """Check if environment is testing"""
        return self.ENVIRONMENT == Environment.TESTING

    def get_database_config(self) -> Dict[str, Any]:
        """Get database configuration"""
        return {
            "url": self.DATABASE_URL,
            "pool_size": 5,
            "max_overflow": 10,
            "pool_timeout": 30,
            "pool_recycle": 3600,
            "echo": self.DEBUG,
        }

    def get_redis_config(self) -> Dict[str, Any]:
        """Get Redis configuration"""
        return {
            "url": self.REDIS_URL,
            "socket_timeout": 5,
            "socket_connect_timeout": 5,
            "retry_on_timeout": True,
            "health_check_interval": 30,
        }

    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration"""
        return {
            "level": self.LOG_LEVEL.value,
            "format": self.LOG_FORMAT,
            "file": self.LOG_TO_FILE,
            "directory": self.LOG_DIR,
        }

    def get_llm_config(self) -> Dict[str, Any]:
        """Get LLM configuration"""
        return {
            "model": self.LLM_MODEL,
            "temperature": self.LLM_TEMPERATURE,
            "max_tokens": self.LLM_MAX_TOKENS,
            "api_key": self.OPENAI_API_KEY,
        }


# Global settings instance
settings = Settings()
