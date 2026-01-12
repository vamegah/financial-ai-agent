# src/core/agent_framework.py
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Type, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
import json
import asyncio
from datetime import datetime
import logging
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class AgentState(str, Enum):
    INITIALIZING = "initializing"
    IDLE = "idle"
    PROCESSING = "processing"
    AWAITING_INPUT = "awaiting_input"
    ERROR = "error"
    COMPLETED = "completed"


@dataclass
class AgentMessage:
    """Message between agents or from user"""

    id: str
    sender: str
    recipient: str
    content: Union[str, Dict[str, Any]]
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    requires_response: bool = False
    response_to: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "sender": self.sender,
            "recipient": self.recipient,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "requires_response": self.requires_response,
            "response_to": self.response_to,
        }


class BaseAgent(ABC):
    """Abstract base class for all agents"""

    def __init__(
        self,
        name: str,
        description: str,
        capabilities: List[str],
        model: str = "gpt-4",
        temperature: float = 0.1,
        max_tokens: int = 2000,
    ):
        self.name = name
        self.description = description
        self.capabilities = capabilities
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.state: AgentState = AgentState.INITIALIZING
        self.message_history: List[AgentMessage] = []
        self.tool_registry: Dict[str, Callable] = {}
        self.system_prompt: Optional[str] = None

        # Performance tracking
        self.metrics = {
            "total_requests": 0,
            "successful_requests": 0,
            "average_response_time": 0.0,
            "tool_usage": {},
        }

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the agent"""
        pass

    @abstractmethod
    async def process_message(self, message: AgentMessage) -> AgentMessage:
        """Process an incoming message"""
        pass

    def register_tool(self, tool_name: str, tool_func: Callable) -> None:
        """Register a tool for the agent to use"""
        self.tool_registry[tool_name] = tool_func
        logger.info(f"Registered tool '{tool_name}' for agent '{self.name}'")

    async def call_tool(self, tool_name: str, **kwargs) -> Any:
        """Call a registered tool"""
        if tool_name not in self.tool_registry:
            raise ValueError(f"Tool '{tool_name}' not registered")

        tool_func = self.tool_registry[tool_name]
        try:
            result = (
                await tool_func(**kwargs)
                if asyncio.iscoroutinefunction(tool_func)
                else tool_func(**kwargs)
            )
            self._record_tool_usage(tool_name, success=True)
            return result
        except Exception as e:
            self._record_tool_usage(tool_name, success=False)
            logger.error(f"Tool '{tool_name}' failed: {str(e)}")
            raise

    def _record_tool_usage(self, tool_name: str, success: bool) -> None:
        """Record tool usage metrics"""
        if tool_name not in self.metrics["tool_usage"]:
            self.metrics["tool_usage"][tool_name] = {
                "total_calls": 0,
                "successful_calls": 0,
                "failed_calls": 0,
            }

        self.metrics["tool_usage"][tool_name]["total_calls"] += 1
        if success:
            self.metrics["tool_usage"][tool_name]["successful_calls"] += 1
        else:
            self.metrics["tool_usage"][tool_name]["failed_calls"] += 1

    @retry(
        stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10)
    )
    async def call_llm(
        self,
        messages: List[Dict[str, str]],
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Call LLM with retry logic"""
        import openai

        self.metrics["total_requests"] += 1
        start_time = datetime.now()

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format=response_format,
            )

            # Update metrics
            response_time = (datetime.now() - start_time).total_seconds()
            self.metrics["successful_requests"] += 1
            total_time = self.metrics["average_response_time"] * (
                self.metrics["successful_requests"] - 1
            )
            self.metrics["average_response_time"] = (
                total_time + response_time
            ) / self.metrics["successful_requests"]

            return {
                "content": response.choices[0].message.content,
                "usage": response.usage,
                "finish_reason": response.choices[0].finish_reason,
            }

        except Exception as e:
            logger.error(f"LLM call failed: {str(e)}")
            raise

    def get_conversation_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Get recent conversation history"""
        recent_messages = self.message_history[-limit:] if self.message_history else []
        return [msg.to_dict() for msg in recent_messages]

    def get_status(self) -> Dict[str, Any]:
        """Get agent status and metrics"""
        return {
            "name": self.name,
            "state": self.state.value,
            "capabilities": self.capabilities,
            "metrics": self.metrics,
            "message_count": len(self.message_history),
            "tool_count": len(self.tool_registry),
        }
