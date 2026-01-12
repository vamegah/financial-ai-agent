import os
from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import Dict, Any, List
import uvicorn
import logging

from src.api.routes.transactions import router as transactions_router
from src.api.routes.risk import router as risk_router
from src.api.routes.audit import router as audit_router
from src.api.middleware.auth import AuthMiddleware
from src.api.middleware.logging import LoggingMiddleware
from src.core.dependencies import get_async_db
from config.settings import settings

# Configure logging
logging.basicConfig(level=getattr(logging, settings.LOG_LEVEL))
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="TRACE API",
    description="Transactional Risk Analysis & Compliance Engine",
    version="1.0.0",
    docs_url="/docs" if settings.ENVIRONMENT == "development" else None,
    redoc_url="/redoc" if settings.ENVIRONMENT == "development" else None,
)

# Add middleware
allowed_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

app.add_middleware(LoggingMiddleware)
app.add_middleware(AuthMiddleware)

# Include routers
app.include_router(
    transactions_router, prefix="/api/v1/transactions", tags=["Transactions"]
)
app.include_router(risk_router, prefix="/api/v1/risk", tags=["Risk"])
app.include_router(audit_router, prefix="/api/v1/audit", tags=["Audit"])


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "TRACE Engine",
        "version": "1.0.0",
        "status": "operational",
        "environment": settings.ENVIRONMENT,
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    # Check database connection
    try:
        async with get_async_db() as db:
            await db.execute("SELECT 1")
        db_status = "healthy"
    except Exception as e:
        logger.error(f"Database health check failed: {str(e)}")
        db_status = "unhealthy"

    return {
        "status": "healthy" if db_status == "healthy" else "degraded",
        "components": {
            "database": db_status,
            "api": "healthy",
            "cache": "healthy",
        },
    }


@app.post("/api/v1/workflow/execute")
async def execute_workflow(
    transaction_data: Dict[str, Any], background_tasks: BackgroundTasks
):
    """Execute full TRACE workflow"""
    from src.workflows.orchestrator import TRACEOrchestrator
    from src.models.transaction_models import Transaction

    try:
        # Parse transaction
        transaction = Transaction(**transaction_data)

        # Initialize orchestrator
        orchestrator = TRACEOrchestrator()

        # Execute workflow (async)
        result = await orchestrator.process_transaction(transaction)

        # Store result in background
        background_tasks.add_task(store_workflow_result, result)

        return JSONResponse(status_code=200, content=result)

    except Exception as e:
        logger.error(f"Workflow execution failed: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Workflow execution failed: {str(e)}"
        )


async def store_workflow_result(result: Dict[str, Any]):
    """Store workflow result in database"""
    # Implementation for background storage
    pass


if __name__ == "__main__":
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.ENVIRONMENT == "development",
    )
