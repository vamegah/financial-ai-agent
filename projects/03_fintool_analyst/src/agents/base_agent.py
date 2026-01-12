# src/agents/base_agent.py
from typing import Dict, Any, List, Optional, Callable
from abc import ABC, abstractmethod
import asyncio
import json
import logging
from datetime import datetime
from uuid import uuid4
from pydantic import BaseModel

from ..core.agent_framework import BaseAgent, AgentMessage, AgentState
from ..core.state_machine import StateMachine, State, Event
from ..models.conversation_models import Conversation, ConversationMessage, MessageRole
from ..memory.memory_manager import MemoryManager

logger = logging.getLogger(__name__)


class ToolCallResult(BaseModel):
    """Result of a tool call"""

    tool_name: str
    success: bool
    result: Any
    error: Optional[str] = None
    execution_time: float


class ReasoningStep(BaseModel):
    """Step in agent's reasoning process"""

    step_id: str
    thought: str
    action: Optional[str] = None
    observation: Optional[str] = None
    timestamp: datetime


class EnhancedBaseAgent(BaseAgent, ABC):
    """Enhanced base agent with reasoning, memory, and tools"""

    def __init__(
        self,
        name: str,
        description: str,
        capabilities: List[str],
        system_prompt: str,
        model: str = "gpt-4",
        temperature: float = 0.1,
        max_tokens: int = 2000,
        memory_manager: Optional[MemoryManager] = None,
    ):
        super().__init__(
            name, description, capabilities, model, temperature, max_tokens
        )
        self.system_prompt = system_prompt
        self.memory_manager = memory_manager
        self.state_machine = StateMachine()
        self.reasoning_chain: List[ReasoningStep] = []
        self.current_tools: Dict[str, Dict[str, Any]] = {}

        # Conversation context
        self.current_conversation_id: Optional[str] = None
        self.user_context: Dict[str, Any] = {}

    async def initialize(self) -> None:
        """Initialize the agent"""
        logger.info(f"Initializing agent: {self.name}")

        # Load tools
        await self._load_tools()

        # Initialize memory if available
        if self.memory_manager:
            await self.memory_manager.initialize()

        self.state = AgentState.IDLE
        logger.info(f"Agent {self.name} initialized successfully")

    async def _load_tools(self) -> None:
        """Load agent-specific tools"""
        # Base tools available to all agents
        base_tools = {
            "search_memory": self.search_memory,
            "update_memory": self.update_memory,
            "get_conversation_history": self.get_conversation_history,
            "log_reasoning_step": self.log_reasoning_step,
        }

        for tool_name, tool_func in base_tools.items():
            self.register_tool(tool_name, tool_func)

    async def process_message(self, message: AgentMessage) -> AgentMessage:
        """Process incoming message with full agent workflow"""
        start_time = datetime.now()

        try:
            # Update state
            await self.state_machine.trigger_event(
                Event.QUERY_RECEIVED, {"message": message}
            )

            # Store message
            self.message_history.append(message)

            # Extract and validate conversation context
            conversation_id = message.metadata.get("conversation_id")
            if conversation_id:
                self.current_conversation_id = conversation_id

            # Process with reasoning
            response_content = await self._process_with_reasoning(message.content)

            # Generate response
            response = AgentMessage(
                id=str(uuid4()),
                sender=self.name,
                recipient=message.sender,
                content=response_content,
                metadata={
                    "processing_time": (datetime.now() - start_time).total_seconds(),
                    "reasoning_steps": len(self.reasoning_chain),
                    "tools_used": list(self.current_tools.keys()),
                },
                response_to=message.id,
            )

            # Update state
            await self.state_machine.trigger_event(
                Event.RESPONSE_GENERATED, {"response": response}
            )

            # Store response
            self.message_history.append(response)

            # Update memory
            if self.memory_manager and self.current_conversation_id:
                await self.memory_manager.store_conversation(
                    conversation_id=self.current_conversation_id,
                    user_message=message.content,
                    agent_response=response_content,
                )

            return response

        except Exception as e:
            logger.error(f"Error processing message: {str(e)}")
            await self.state_machine.trigger_event(
                Event.ERROR_OCCURRED, {"error": str(e)}
            )

            return AgentMessage(
                id=str(uuid4()),
                sender=self.name,
                recipient=message.sender,
                content=f"Error processing request: {str(e)}",
                metadata={"error": True},
                response_to=message.id,
            )

    async def _process_with_reasoning(self, query: str) -> Any:
        """Process query with chain-of-thought reasoning"""

        # Log initial reasoning step
        await self.log_reasoning_step(f"Received query: {query}")

        # Analyze query
        analysis = await self._analyze_query(query)
        await self.log_reasoning_step(f"Query analysis: {analysis}")

        # Determine if tools are needed
        if analysis.get("requires_tools", False):
            tools_to_use = analysis.get("tools", [])
            await self.log_reasoning_step(f"Tools required: {tools_to_use}")

            # Execute tools
            tool_results = []
            for tool_spec in tools_to_use:
                tool_name = tool_spec.get("name")
                tool_args = tool_spec.get("arguments", {})

                await self.log_reasoning_step(
                    f"Calling tool: {tool_name} with args: {tool_args}"
                )

                try:
                    result = await self.call_tool(tool_name, **tool_args)
                    tool_results.append(
                        {"tool": tool_name, "result": result, "success": True}
                    )
                    await self.log_reasoning_step(f"Tool {tool_name} succeeded")
                except Exception as e:
                    tool_results.append(
                        {"tool": tool_name, "error": str(e), "success": False}
                    )
                    await self.log_reasoning_step(f"Tool {tool_name} failed: {str(e)}")

            # Process tool results
            await self.log_reasoning_step("Processing tool results")
            processed_data = await self._process_tool_results(tool_results)

        # Generate response
        await self.log_reasoning_step("Generating final response")
        response = await self._generate_response(
            query, analysis, processed_data if "processed_data" in locals() else None
        )

        await self.log_reasoning_step(f"Response generated: {response[:100]}...")

        return response

    async def _analyze_query(self, query: str) -> Dict[str, Any]:
        """Analyze query to determine required actions"""
        prompt = f"""
        Analyze the following query from a financial perspective:
        
        Query: {query}
        
        Determine:
        1. What type of financial analysis is needed (portfolio, market research, risk, etc.)
        2. What tools or data sources are required
        3. What information needs to be extracted or calculated
        4. What format the response should take
        
        Respond in JSON format:
        {{
            "analysis_type": "portfolio|market|risk|valuation|general",
            "requires_tools": true/false,
            "tools": [
                {{"name": "tool_name", "arguments": {{"arg1": "value1"}}}}
            ],
            "key_requirements": ["requirement1", "requirement2"],
            "response_format": "text|structured|report"
        }}
        """

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]

        response = await self.call_llm(
            messages, response_format={"type": "json_object"}
        )

        try:
            return json.loads(response["content"])
        except json.JSONDecodeError:
            logger.warning("Failed to parse analysis JSON, using defaults")
            return {
                "analysis_type": "general",
                "requires_tools": False,
                "tools": [],
                "key_requirements": [],
                "response_format": "text",
            }

    async def _process_tool_results(
        self, tool_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Process and aggregate tool results"""
        # Simple aggregation - can be overridden by specialized agents
        aggregated = {
            "successful_tools": [r for r in tool_results if r["success"]],
            "failed_tools": [r for r in tool_results if not r["success"]],
            "data": {},
        }

        for result in tool_results:
            if result["success"] and "result" in result:
                aggregated["data"][result["tool"]] = result["result"]

        return aggregated

    async def _generate_response(
        self,
        query: str,
        analysis: Dict[str, Any],
        tool_data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate response based on analysis and tool data"""

        # Build context
        context_parts = [f"Original query: {query}"]

        if tool_data:
            context_parts.append("Tool results:")
            for tool_name, result in tool_data.get("data", {}).items():
                context_parts.append(f"{tool_name}: {str(result)[:200]}...")

        context = "\n".join(context_parts)

        prompt = f"""
        Based on the following context, provide a comprehensive financial analysis response:
        
        {context}
        
        Requirements from analysis:
        - Type: {analysis.get('analysis_type', 'general')}
        - Format: {analysis.get('response_format', 'text')}
        - Key requirements: {', '.join(analysis.get('key_requirements', []))}
        
        Provide a detailed, accurate, and helpful response. If using data from tools, 
        cite the sources and explain what the data means in the context of the query.
        
        Response:
        """

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]

        response = await self.call_llm(messages)
        return response["content"]

    # Tool implementations
    async def search_memory(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Search agent memory"""
        if not self.memory_manager:
            return []

        return await self.memory_manager.search(query, limit=limit)

    async def update_memory(
        self, key: str, value: Any, category: str = "general"
    ) -> bool:
        """Update agent memory"""
        if not self.memory_manager:
            return False

        return await self.memory_manager.store(key, value, category)

    async def get_conversation_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get conversation history"""
        return self.get_conversation_history(limit)

    async def log_reasoning_step(
        self,
        thought: str,
        action: Optional[str] = None,
        observation: Optional[str] = None,
    ) -> None:
        """Log a reasoning step"""
        step = ReasoningStep(
            step_id=str(uuid4()),
            thought=thought,
            action=action,
            observation=observation,
            timestamp=datetime.now(),
        )
        self.reasoning_chain.append(step)

        # Keep only recent steps to avoid memory bloat
        if len(self.reasoning_chain) > 50:
            self.reasoning_chain = self.reasoning_chain[-50:]

    def get_reasoning_chain(self) -> List[Dict[str, Any]]:
        """Get the reasoning chain"""
        return [step.dict() for step in self.reasoning_chain]

    async def cleanup(self) -> None:
        """Cleanup agent resources"""
        if self.memory_manager:
            await self.memory_manager.cleanup()

        self.state = AgentState.IDLE
        self.reasoning_chain = []
        self.current_tools = {}
