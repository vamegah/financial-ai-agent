import os
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.openapi.docs import (
    get_swagger_ui_html,
    get_swagger_ui_oauth2_redirect_html,
    get_redoc_html,
)
from typing import List, Dict, Any, Optional
import uvicorn
from datetime import datetime
import asyncio

from src.api.routes.swift import router as swift_router
from src.api.routes.validation import router as validation_router
from src.api.routes.monitoring import router as monitoring_router
from src.api.websocket.realtime import router as websocket_router
from src.workflows.workflow_manager import WorkflowManager, WorkflowType

app = FastAPI(
    title="SWIFTGuard API",
    description="Multi-agent AI system for SWIFT message processing and fraud detection",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url="/openapi.json",
)

# Add CORS middleware
allowed_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

# Include routers
app.include_router(swift_router, prefix="/api/v1/swift", tags=["SWIFT"])
app.include_router(validation_router, prefix="/api/v1/validation", tags=["Validation"])
app.include_router(monitoring_router, prefix="/api/v1/monitoring", tags=["Monitoring"])
app.include_router(websocket_router, prefix="/ws", tags=["WebSocket"])


# Initialize workflow manager
workflow_manager = WorkflowManager()


@app.on_event("startup")
async def startup_event():
    """Initialize application on startup"""
    print("SWIFTGuard API starting up...")
    print(f"[OK] API Documentation available at: http://0.0.0.0:8001/docs")
    # Initialize any required services here


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    print("SWIFTGuard API shutting down...")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "SWIFTGuard API",
        "version": "1.0.0",
        "status": "operational",
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "services": {
            "workflow_manager": "operational",
            "agent_registry": "operational",
            "swift_parser": "operational",
        },
    }


@app.get("/docs", include_in_schema=False)
async def get_swagger_documentation():
    """Swagger UI documentation"""
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="SWIFTGuard API Docs",
        swagger_ui_parameters={"defaultModelsExpandDepth": 1},
    )


@app.get("/redoc", include_in_schema=False)
async def get_redoc_documentation():
    """ReDoc documentation"""
    return get_redoc_html(
        openapi_url="/openapi.json",
        title="SWIFTGuard API ReDoc",
    )


@app.post("/api/v1/workflows/execute")
async def execute_workflow(
    workflow_type: str, input_data: Dict[str, Any], background_tasks: BackgroundTasks
):
    """Execute a specific workflow"""
    try:
        # Convert string to WorkflowType enum
        wf_type = WorkflowType(workflow_type.lower())

        # Execute workflow
        result = await workflow_manager.execute_workflow(wf_type, input_data)

        if result.get("success", False):
            return JSONResponse(status_code=200, content=result)
        else:
            raise HTTPException(
                status_code=500, detail=result.get("error", "Workflow execution failed")
            )

    except ValueError:
        raise HTTPException(
            status_code=400, detail=f"Invalid workflow type: {workflow_type}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/workflows/capabilities")
async def get_workflow_capabilities():
    """Get capabilities of all workflows"""
    return workflow_manager.get_workflow_capabilities()


@app.post("/api/v1/workflows/benchmark")
async def benchmark_workflows(
    test_data: List[Dict[str, Any]], background_tasks: BackgroundTasks
):
    """Benchmark all workflows"""
    try:
        # Run benchmark in background
        async def run_benchmark():
            return await workflow_manager.benchmark_workflows(test_data)

        # For simplicity, run synchronously
        results = await run_benchmark()

        return JSONResponse(
            status_code=200, content={"success": True, "results": results}
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(
        "src.api.main:app", host="0.0.0.0", port=8000, reload=True, log_level="info"
    )
