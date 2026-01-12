# src/api/main.py
from fastapi import FastAPI, HTTPException, Depends, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import List, Dict, Any, Optional
import asyncio
import json
from datetime import datetime
import uuid

from config.settings import settings
from src.agents.fintool_analyst import FinToolAnalyst
from src.memory.memory_manager import MemoryManager
from src.models.conversation_models import (
    Conversation,
    ConversationMessage,
    UserProfile,
)

app = FastAPI(
    title="FinTool Analyst API",
    description="Advanced AI Financial Analyst Agent System",
    version=settings.version,
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Global instances
memory_manager: Optional[MemoryManager] = None
analyst_agent: Optional[FinToolAnalyst] = None


@app.on_event("startup")
async def startup_event():
    """Initialize application on startup"""
    global memory_manager, analyst_agent

    print("[*] Starting FinTool Analyst API...")

    # Initialize memory manager
    memory_manager = MemoryManager(
        user_id="api_user",
        agent_id="fintool_analyst",
        use_short_term=True,
        use_long_term=True,
        use_vector=True,
    )
    await memory_manager.initialize()

    # Initialize analyst agent
    analyst_agent = FinToolAnalyst(memory_manager)
    await analyst_agent.initialize()

    print("[OK] FinTool Analyst API ready")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    if analyst_agent:
        await analyst_agent.cleanup()
    if memory_manager:
        await memory_manager.cleanup()
    print("[*] FinTool Analyst API shutdown")


# Dependency to get current user
async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    """Get current user from token"""
    # In production, would validate JWT token
    # For now, return default user
    return {"user_id": "api_user", "name": "API User", "email": "user@example.com"}


# REST API Routes
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "FinTool Analyst API",
        "version": settings.version,
        "status": "operational",
        "docs": "/docs",
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "services": {
            "api": "running",
            "agent": "initialized" if analyst_agent else "not_initialized",
            "memory": "initialized" if memory_manager else "not_initialized",
        },
    }


@app.get("/api/v1/status")
async def get_status(user: Dict = Depends(get_current_user)):
    """Get system status"""
    if not analyst_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    agent_status = await analyst_agent.get_agent_status()
    memory_stats = await memory_manager.get_memory_stats()

    return {
        "agent": agent_status,
        "memory": memory_stats,
        "user": user,
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/api/v1/analyze")
async def analyze_query(
    request: Dict[str, Any], user: Dict = Depends(get_current_user)
):
    """Analyze a financial query"""
    if not analyst_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    query = request.get("query")
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")

    conversation_id = request.get("conversation_id", str(uuid.uuid4()))
    analysis_type = request.get("analysis_type")

    try:
        # Create agent message
        message = {
            "id": str(uuid.uuid4()),
            "sender": "user",
            "recipient": "FinTool Analyst",
            "content": query,
            "metadata": {
                "conversation_id": conversation_id,
                "user_id": user["user_id"],
                "analysis_type": analysis_type,
            },
            "requires_response": True,
        }

        # Process with agent
        response = await analyst_agent.process_message(message)

        # Store in memory
        await memory_manager.store_conversation(
            conversation_id=conversation_id,
            user_message=query,
            agent_response=response["content"],
            analysis_type=analysis_type or "general",
            key_points=request.get("key_points"),
        )

        return {
            "conversation_id": conversation_id,
            "query": query,
            "response": response["content"],
            "metadata": response.get("metadata", {}),
            "timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/api/v1/portfolio/analyze")
async def analyze_portfolio(
    portfolio_data: Dict[str, Any], user: Dict = Depends(get_current_user)
):
    """Analyze a portfolio"""
    if not analyst_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    try:
        # Use portfolio analyst tool
        result = await analyst_agent.specialized_agents["portfolio"].analyze_portfolio(
            portfolio_data
        )

        return {
            "analysis": result,
            "portfolio_id": portfolio_data.get("portfolio_id", "unknown"),
            "timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Portfolio analysis failed: {str(e)}"
        )


@app.get("/api/v1/market/{symbol}")
async def get_market_analysis(
    symbol: str, analysis_type: str = "overview", user: Dict = Depends(get_current_user)
):
    """Get market analysis for a symbol"""
    if not analyst_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    try:
        market_agent = analyst_agent.specialized_agents["market"]

        if analysis_type == "overview":
            result = await market_agent.get_company_info(symbol)
        elif analysis_type == "technical":
            result = await market_agent.calculate_technical_indicators(symbol)
        elif analysis_type == "sentiment":
            result = await market_agent.get_market_sentiment(symbol)
        else:
            raise HTTPException(status_code=400, detail="Invalid analysis type")

        return {
            "symbol": symbol,
            "analysis_type": analysis_type,
            "result": result,
            "timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Market analysis failed: {str(e)}")


@app.get("/api/v1/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: str, limit: int = 20, user: Dict = Depends(get_current_user)
):
    """Get conversation history"""
    if not memory_manager:
        raise HTTPException(status_code=503, detail="Memory manager not initialized")

    try:
        history = await memory_manager.get_conversation_history(conversation_id, limit)

        return {
            "conversation_id": conversation_id,
            "history": history,
            "count": len(history),
            "timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to get conversation: {str(e)}"
        )


@app.get("/api/v1/tools")
async def list_tools(
    category: Optional[str] = None,
    search: Optional[str] = None,
    user: Dict = Depends(get_current_user),
):
    """List available tools"""
    from ..tools.tool_registry import tool_registry

    tools = []

    if search:
        search_results = tool_registry.search_tools(search, limit=20)
        tools = [tool.to_dict() for tool in search_results]
    elif category:
        category_enum = None
        try:
            from ..tools.tool_registry import ToolCategory

            category_enum = ToolCategory(category)
        except:
            raise HTTPException(status_code=400, detail="Invalid category")

        category_tools = tool_registry.get_tools_by_category(category_enum)
        tools = [tool.to_dict() for tool in category_tools]
    else:
        all_tools = tool_registry.get_all_tools()
        tools = [tool.to_dict() for tool in all_tools]

    return {
        "tools": tools,
        "count": len(tools),
        "category": category,
        "search": search,
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/v1/tools/stats")
async def get_tool_stats(user: Dict = Depends(get_current_user)):
    """Get tool usage statistics"""
    from ..tools.tool_registry import tool_registry

    stats = tool_registry.get_tool_usage_stats()

    return {"stats": stats, "timestamp": datetime.now().isoformat()}


# WebSocket for real-time chat
@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """WebSocket for real-time chat with agent"""
    await websocket.accept()

    conversation_id = str(uuid.uuid4())

    try:
        while True:
            # Receive message
            data = await websocket.receive_json()
            message_type = data.get("type", "message")

            if message_type == "message":
                query = data.get("content", "")

                if not query:
                    await websocket.send_json(
                        {"type": "error", "content": "Empty message"}
                    )
                    continue

                # Send typing indicator
                await websocket.send_json(
                    {"type": "typing", "conversation_id": conversation_id}
                )

                # Process with agent
                try:
                    agent_message = {
                        "id": str(uuid.uuid4()),
                        "sender": "user",
                        "recipient": "FinTool Analyst",
                        "content": query,
                        "metadata": {
                            "conversation_id": conversation_id,
                            "websocket": True,
                        },
                        "requires_response": True,
                    }

                    response = await analyst_agent.process_message(agent_message)

                    # Store in memory
                    await memory_manager.store_conversation(
                        conversation_id=conversation_id,
                        user_message=query,
                        agent_response=response["content"],
                        analysis_type="chat",
                    )

                    # Send response
                    await websocket.send_json(
                        {
                            "type": "message",
                            "conversation_id": conversation_id,
                            "content": response["content"],
                            "metadata": response.get("metadata", {}),
                        }
                    )

                except Exception as e:
                    await websocket.send_json(
                        {"type": "error", "content": f"Processing error: {str(e)}"}
                    )

            elif message_type == "ping":
                await websocket.send_json(
                    {"type": "pong", "timestamp": datetime.now().isoformat()}
                )

            else:
                await websocket.send_json(
                    {
                        "type": "error",
                        "content": f"Unknown message type: {message_type}",
                    }
                )

    except WebSocketDisconnect:
        print(f"WebSocket disconnected for conversation {conversation_id}")
    except Exception as e:
        print(f"WebSocket error: {str(e)}")
        try:
            await websocket.send_json(
                {"type": "error", "content": f"Internal error: {str(e)}"}
            )
        except:
            pass


# Run the application
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )
