"""
SWIFTGuard Main Application
"""

import asyncio
import uvicorn
import sys
import os
from pathlib import Path

# Add the src directory to the Python path
sys.path.append(str(Path(__file__).parent / "src"))

from src.api.main import app
from config.settings import settings


def main():
    """Main application entry point"""
    print(
        f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║                   SWIFTGuard v{settings.app_version}                    ║
    ║         Multi-Agent AI for SWIFT Transaction Security        ║
    ╚══════════════════════════════════════════════════════════════╝
    
    Environment: {settings.environment}
    Host: {settings.api_host}
    Port: {settings.api_port}
    Debug: {settings.debug}
    
    Starting server...
    """
    )

    # Start the FastAPI server
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
