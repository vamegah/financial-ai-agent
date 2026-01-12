# src/api/websocket/chat.py
from fastapi import WebSocket, WebSocketDisconnect, APIRouter
from typing import Dict, List, Optional, Any
import asyncio
import json
from datetime import datetime
import uuid

from src.agents.fintool_analyst import FinToolAnalyst
from src.memory.short_term_memory import ShortTermMemory
from src.memory.memory_manager import MemoryManager
from src.tools.tool_registry import ToolRegistry

router = APIRouter()


class ConnectionManager:
    """Manage WebSocket connections"""

    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.user_sessions: Dict[str, Dict[str, Any]] = {}
        self.analyst_agent = FinToolAnalyst()
        self.memory_manager = MemoryManager()

    async def connect(self, websocket: WebSocket, user_id: str, session_id: str):
        """Accept WebSocket connection and initialize session"""
        await websocket.accept()

        self.active_connections[session_id] = websocket

        # Initialize user session
        self.user_sessions[session_id] = {
            "user_id": user_id,
            "session_id": session_id,
            "connected_at": datetime.now().isoformat(),
            "message_count": 0,
            "conversation_history": [],
            "short_term_memory": ShortTermMemory(max_messages=50),
            "tools_used": set(),
            "current_context": {},
        }

        # Send welcome message
        await self.send_personal_message(
            json.dumps(
                {
                    "type": "system",
                    "message": f"Welcome to FinTool Analyst! Session {session_id[:8]}...",
                    "session_id": session_id,
                    "timestamp": datetime.now().isoformat(),
                    "capabilities": [
                        "Financial Analysis",
                        "Portfolio Management",
                        "Market Research",
                        "Document Analysis",
                        "Real-time Data",
                    ],
                }
            ),
            websocket,
        )

    async def disconnect(self, session_id: str):
        """Handle WebSocket disconnection"""
        if session_id in self.active_connections:
            del self.active_connections[session_id]

        # Save conversation to long-term memory
        if session_id in self.user_sessions:
            session_data = self.user_sessions[session_id]
            await self.memory_manager.save_conversation(
                user_id=session_data["user_id"],
                session_id=session_id,
                conversation_history=session_data["conversation_history"],
                summary=self._generate_conversation_summary(session_data),
            )
            del self.user_sessions[session_id]

    async def send_personal_message(self, message: str, websocket: WebSocket):
        """Send message to specific WebSocket connection"""
        await websocket.send_text(message)

    async def broadcast(self, message: str):
        """Broadcast message to all connections"""
        for connection in self.active_connections.values():
            await connection.send_text(message)

    async def handle_message(self, session_id: str, message_data: Dict):
        """Handle incoming WebSocket message"""
        try:
            session = self.user_sessions[session_id]
            websocket = self.active_connections[session_id]

            message_type = message_data.get("type", "message")

            if message_type == "message":
                await self._handle_user_message(session, websocket, message_data)
            elif message_type == "tool_invocation":
                await self._handle_tool_invocation(session, websocket, message_data)
            elif message_type == "context_update":
                await self._handle_context_update(session, message_data)
            elif message_type == "memory_query":
                await self._handle_memory_query(session, websocket, message_data)
            elif message_type == "analysis_request":
                await self._handle_analysis_request(session, websocket, message_data)

        except Exception as e:
            error_msg = {
                "type": "error",
                "message": f"Error processing message: {str(e)}",
                "timestamp": datetime.now().isoformat(),
            }
            await self.send_personal_message(json.dumps(error_msg), websocket)

    async def _handle_user_message(
        self, session: Dict, websocket: WebSocket, message_data: Dict
    ):
        """Handle regular user message"""
        user_message = message_data.get("message", "")
        message_id = str(uuid.uuid4())

        # Store in conversation history
        session["conversation_history"].append(
            {
                "id": message_id,
                "role": "user",
                "content": user_message,
                "timestamp": datetime.now().isoformat(),
            }
        )
        session["message_count"] += 1

        # Update short-term memory
        session["short_term_memory"].add_message("user", user_message)

        # Send acknowledgment
        await self.send_personal_message(
            json.dumps(
                {
                    "type": "acknowledgment",
                    "message_id": message_id,
                    "status": "processing",
                    "timestamp": datetime.now().isoformat(),
                }
            ),
            websocket,
        )

        # Process with agent (in background to keep WebSocket responsive)
        asyncio.create_task(
            self._process_with_agent(session, websocket, user_message, message_id)
        )

    async def _process_with_agent(
        self, session: Dict, websocket: WebSocket, user_message: str, message_id: str
    ):
        """Process message with AI agent"""
        try:
            # Get conversation context
            context = session["short_term_memory"].get_context()

            # Check if tools are needed
            tool_registry = ToolRegistry()
            tools_needed = await tool_registry.identify_tools_needed(
                user_message, context
            )

            if tools_needed:
                # Use tools for enhanced response
                response = await self.analyst_agent.process_with_tools(
                    message=user_message,
                    context=context,
                    available_tools=tools_needed,
                    session_id=session["session_id"],
                )

                # Track tools used
                for tool_used in response.get("tools_used", []):
                    session["tools_used"].add(tool_used)

            else:
                # Direct conversation
                response = await self.analyst_agent.process_message(
                    message=user_message,
                    context=context,
                    session_id=session["session_id"],
                )

            # Store agent response
            session["conversation_history"].append(
                {
                    "id": str(uuid.uuid4()),
                    "role": "assistant",
                    "content": response.get("message", ""),
                    "metadata": response.get("metadata", {}),
                    "timestamp": datetime.now().isoformat(),
                }
            )
            session["short_term_memory"].add_message(
                "assistant", response.get("message", "")
            )

            # Send response
            await self.send_personal_message(
                json.dumps(
                    {
                        "type": "response",
                        "message_id": message_id,
                        "response": response.get("message", ""),
                        "metadata": {
                            "tools_used": response.get("tools_used", []),
                            "processing_time": response.get("processing_time", 0),
                            "confidence": response.get("confidence", 1.0),
                            "sources": response.get("sources", []),
                            "suggested_followups": response.get(
                                "suggested_followups", []
                            ),
                        },
                        "timestamp": datetime.now().isoformat(),
                    }
                ),
                websocket,
            )

            # Send any data visualizations
            if response.get("visualization_data"):
                await self.send_personal_message(
                    json.dumps(
                        {
                            "type": "visualization",
                            "data": response.get("visualization_data"),
                            "format": response.get("visualization_format", "chart"),
                            "timestamp": datetime.now().isoformat(),
                        }
                    ),
                    websocket,
                )

            # Update session context
            if response.get("updated_context"):
                session["current_context"] = response["updated_context"]

        except Exception as e:
            error_response = {
                "type": "error",
                "message_id": message_id,
                "response": f"I encountered an error: {str(e)}",
                "timestamp": datetime.now().isoformat(),
            }
            await self.send_personal_message(json.dumps(error_response), websocket)

    async def _handle_tool_invocation(
        self, session: Dict, websocket: WebSocket, message_data: Dict
    ):
        """Handle direct tool invocation from client"""
        tool_name = message_data.get("tool_name")
        parameters = message_data.get("parameters", {})

        # Get tool from registry
        tool_registry = ToolRegistry()
        tool = tool_registry.get_tool(tool_name)

        if not tool:
            await self.send_personal_message(
                json.dumps(
                    {
                        "type": "tool_error",
                        "message": f"Tool '{tool_name}' not found",
                        "timestamp": datetime.now().isoformat(),
                    }
                ),
                websocket,
            )
            return

        try:
            # Execute tool
            tool_result = await tool.execute(**parameters)

            # Send result
            await self.send_personal_message(
                json.dumps(
                    {
                        "type": "tool_result",
                        "tool_name": tool_name,
                        "result": tool_result,
                        "execution_time": datetime.now().isoformat(),
                    }
                ),
                websocket,
            )

            # Store in session
            session["tools_used"].add(tool_name)

        except Exception as e:
            await self.send_personal_message(
                json.dumps(
                    {
                        "type": "tool_error",
                        "tool_name": tool_name,
                        "error": str(e),
                        "timestamp": datetime.now().isoformat(),
                    }
                ),
                websocket,
            )

    async def _handle_context_update(self, session: Dict, message_data: Dict):
        """Update conversation context"""
        context_updates = message_data.get("context", {})
        session["current_context"].update(context_updates)

        # Also update short-term memory context
        session["short_term_memory"].update_context(context_updates)

    async def _handle_memory_query(
        self, session: Dict, websocket: WebSocket, message_data: Dict
    ):
        """Query conversation memory"""
        query_type = message_data.get("query_type", "recent")

        if query_type == "recent":
            # Get recent messages
            recent_messages = session["conversation_history"][-10:]  # Last 10 messages
            result = recent_messages

        elif query_type == "summary":
            # Get conversation summary
            result = self._generate_conversation_summary(session)

        elif query_type == "tools_used":
            # Get tools used in this session
            result = list(session["tools_used"])

        else:
            result = []

        await self.send_personal_message(
            json.dumps(
                {
                    "type": "memory_response",
                    "query_type": query_type,
                    "result": result,
                    "timestamp": datetime.now().isoformat(),
                }
            ),
            websocket,
        )

    async def _handle_analysis_request(
        self, session: Dict, websocket: WebSocket, message_data: Dict
    ):
        """Handle complex analysis request"""
        analysis_type = message_data.get("analysis_type")
        parameters = message_data.get("parameters", {})

        # Send analysis started notification
        analysis_id = str(uuid.uuid4())
        await self.send_personal_message(
            json.dumps(
                {
                    "type": "analysis_started",
                    "analysis_id": analysis_id,
                    "analysis_type": analysis_type,
                    "timestamp": datetime.now().isoformat(),
                }
            ),
            websocket,
        )

        # Process analysis in background
        asyncio.create_task(
            self._perform_analysis(
                analysis_id, analysis_type, parameters, session, websocket
            )
        )

    async def _perform_analysis(
        self,
        analysis_id: str,
        analysis_type: str,
        parameters: Dict,
        session: Dict,
        websocket: WebSocket,
    ):
        """Perform complex analysis in background"""
        try:
            # Route to appropriate analysis function
            if analysis_type == "financial_statement":
                from src.api.routes.analysis import _run_financial_analysis

                # Simplified - would integrate with actual analysis routes
                result = {"status": "completed", "summary": "Analysis performed"}

            elif analysis_type == "portfolio_optimization":
                from src.api.routes.portfolio import _generate_implementation_plan

                result = {"status": "completed", "plan": "Optimization plan generated"}

            elif analysis_type == "market_research":
                from src.api.routes.research import conduct_market_research

                # Simplified
                result = {"status": "completed", "research": "Research conducted"}

            else:
                result = {
                    "status": "failed",
                    "error": f"Unknown analysis type: {analysis_type}",
                }

            # Send analysis result
            await self.send_personal_message(
                json.dumps(
                    {
                        "type": "analysis_completed",
                        "analysis_id": analysis_id,
                        "result": result,
                        "timestamp": datetime.now().isoformat(),
                    }
                ),
                websocket,
            )

        except Exception as e:
            await self.send_personal_message(
                json.dumps(
                    {
                        "type": "analysis_error",
                        "analysis_id": analysis_id,
                        "error": str(e),
                        "timestamp": datetime.now().isoformat(),
                    }
                ),
                websocket,
            )

    def _generate_conversation_summary(self, session: Dict) -> str:
        """Generate summary of conversation"""
        # Simplified - in production would use LLM
        messages = session["conversation_history"]
        if len(messages) < 5:
            return "Beginning of conversation"

        user_messages = [m["content"] for m in messages if m["role"] == "user"]
        topics = []

        # Extract potential topics from user messages
        for msg in user_messages[-5:]:  # Last 5 user messages
            if any(word in msg.lower() for word in ["stock", "price", "market"]):
                topics.append("market analysis")
            if any(
                word in msg.lower() for word in ["portfolio", "invest", "allocation"]
            ):
                topics.append("portfolio management")
            if any(word in msg.lower() for word in ["risk", "volatility", "safe"]):
                topics.append("risk assessment")

        unique_topics = list(set(topics))
        return f"Conversation topics: {', '.join(unique_topics)}. {len(messages)} messages exchanged."


# Global connection manager
manager = ConnectionManager()


@router.websocket("/ws/chat/{user_id}")
async def websocket_endpoint(websocket: WebSocket, user_id: str):
    """Main WebSocket endpoint for chat"""
    session_id = f"{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    await manager.connect(websocket, user_id, session_id)

    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message_data = json.loads(data)

            # Handle message
            await manager.handle_message(session_id, message_data)

    except WebSocketDisconnect:
        await manager.disconnect(session_id)
    except Exception as e:
        print(f"WebSocket error: {str(e)}")
        await manager.disconnect(session_id)


@router.websocket("/ws/stream/{user_id}")
async def websocket_stream_endpoint(websocket: WebSocket, user_id: str):
    """WebSocket endpoint for streaming responses"""
    session_id = f"{user_id}_stream_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    await websocket.accept()

    try:
        while True:
            data = await websocket.receive_text()
            message_data = json.loads(data)

            # For streaming, we'll send chunks of response
            if message_data.get("type") == "stream_query":
                query = message_data.get("message", "")

                # Send initial acknowledgment
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "stream_start",
                            "timestamp": datetime.now().isoformat(),
                        }
                    )
                )

                # Simulate streaming response (in production, would stream from LLM)
                words = query.split()
                for i, word in enumerate(words):
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "stream_chunk",
                                "chunk": word + " ",
                                "chunk_index": i,
                                "is_final": i == len(words) - 1,
                                "timestamp": datetime.now().isoformat(),
                            }
                        )
                    )
                    await asyncio.sleep(0.1)  # Simulate processing time

                # Send completion
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "stream_complete",
                            "timestamp": datetime.now().isoformat(),
                        }
                    )
                )

    except WebSocketDisconnect:
        print(f"Stream disconnected: {session_id}")
    except Exception as e:
        print(f"Stream error: {str(e)}")
        await websocket.close()


@router.get("/ws/sessions/{user_id}")
async def get_active_sessions(user_id: str):
    """Get active WebSocket sessions for a user"""
    active_sessions = []

    for session_id, session_data in manager.user_sessions.items():
        if session_data["user_id"] == user_id:
            active_sessions.append(
                {
                    "session_id": session_id,
                    "connected_at": session_data["connected_at"],
                    "message_count": session_data["message_count"],
                    "tools_used": list(session_data["tools_used"]),
                    "is_active": session_id in manager.active_connections,
                }
            )

    return {
        "user_id": user_id,
        "active_sessions": active_sessions,
        "total_sessions": len(active_sessions),
    }
