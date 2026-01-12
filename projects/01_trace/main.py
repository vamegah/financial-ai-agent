"""
TRACE Engine Main Application
"""

import sys
from pathlib import Path
import uvicorn

# Ensure src is on the path
sys.path.append(str(Path(__file__).parent / "src"))

try:
    from src.api.main import app
except Exception as e:
    raise RuntimeError(f"Failed to import TRACE API app: {e}")

import os
from pathlib import Path

# Settings are optional but preferred
try:
    from config.settings import settings  # type: ignore

    API_HOST = getattr(settings, "api_host", os.getenv("API_HOST", "0.0.0.0"))
    API_PORT = int(getattr(settings, "api_port", os.getenv("API_PORT", 8000)))
    DEBUG = bool(
        getattr(settings, "debug", os.getenv("DEBUG", "false").lower() == "true")
    )
    LOG_LEVEL = str(
        getattr(settings, "log_level", os.getenv("LOG_LEVEL", "info"))
    ).lower()
    APP_VERSION = getattr(settings, "app_version", "1.0.0")
    ENVIRONMENT = getattr(
        settings, "environment", os.getenv("ENVIRONMENT", "development")
    )
except Exception:
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", 8000))
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "info").lower()
    APP_VERSION = "1.0.0"
    ENVIRONMENT = os.getenv("ENVIRONMENT", "development")


def main() -> None:
    """Main entrypoint for TRACE Engine"""
    print(
        f"""
	╔══════════════════════════════════════════════════════════════╗
	║                      TRACE Engine v{APP_VERSION}                      ║
	║   Transactional Risk Analysis & Compliance (FastAPI server)  ║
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
