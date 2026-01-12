from typing import Generator, Optional
from openai import OpenAI
import redis
import asyncio
from contextlib import contextmanager
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

# OpenAI Client (lazy init to avoid import-time failures)
openai_client: Optional[OpenAI] = None

# Redis Cache
redis_client: Optional[redis.Redis] = None
try:
    if getattr(settings, "REDIS_URL", None):
        redis_client = redis.Redis.from_url(settings.REDIS_URL)
except Exception as e:
    logger.warning(f"Failed to initialize Redis client: {e}")

# Database Engine
SessionLocal: Optional[sessionmaker] = None
try:
    if getattr(settings, "DATABASE_URL", None):
        engine = create_engine(settings.DATABASE_URL)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
except Exception as e:
    logger.warning(f"Failed to initialize database engine: {e}")


def get_db() -> Generator[Session, None, None]:
    """Database dependency for FastAPI"""
    if SessionLocal is None:
        raise RuntimeError(
            "Database is not configured. Set DATABASE_URL in environment."
        )
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_llm_client() -> OpenAI:
    """Get LLM client, initializing on first use and validating API key."""
    global openai_client
    if openai_client is not None:
        return openai_client
    api_key = getattr(settings, "OPENAI_API_KEY", None)
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Configure it in .env or environment variables."
        )
    openai_client = OpenAI(api_key=api_key)
    return openai_client


def get_cache() -> redis.Redis:
    """Get Redis cache client"""
    if redis_client is None:
        raise RuntimeError("Redis is not configured. Set REDIS_URL in environment.")
    return redis_client


@contextmanager
def performance_timer(name: str):
    """Context manager for performance monitoring"""
    import time

    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    logger.info(f"{name} took {elapsed:.4f} seconds")
