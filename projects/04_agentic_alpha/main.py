"""
Agentic Alpha Main Application
"""

import sys
from pathlib import Path
import uvicorn

# Ensure src is on the path
sys.path.append(str(Path(__file__).parent / "src"))

try:
    from src.api.main import app
except Exception as e:
    raise RuntimeError(f"Failed to import Agentic Alpha API app: {e}")

import os

try:
    from config.settings import Settings  # type: ignore

    settings = Settings()
    API_HOST = settings.api_host
    API_PORT = settings.api_port
    DEBUG = settings.debug
    LOG_LEVEL = settings.log_level.lower()
    APP_VERSION = settings.app_version
    ENVIRONMENT = settings.environment
except Exception:
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", 8003))
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "info").lower()
    APP_VERSION = "1.0.0"
    ENVIRONMENT = os.getenv("ENVIRONMENT", "development")


def main() -> None:
    """Main entry point for Agentic Alpha"""
    print(
        f"""
	╔══════════════════════════════════════════════════════════════╗
	║                 Agentic Alpha v{APP_VERSION}                         ║
	║     Multi-Agent AI Trading System (FastAPI server)            ║
	╚══════════════════════════════════════════════════════════════╝

	Environment: {ENVIRONMENT}
	Host: {API_HOST}
	Port: {API_PORT}
	Debug: {DEBUG}

	Starting server...
	"""
    )

    uvicorn.run(
        "src.api.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=DEBUG,
        log_level=LOG_LEVEL,
    )


if __name__ == "__main__":
    main()
