# src/agents/base_agent.py
"""
Base agent framework using Pydantic AI.
"""

import asyncio
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any, Callable, Union, Type
from enum import Enum
from dataclasses import dataclass, field
import uuid
import json

from pydantic import BaseModel, Field, ConfigDict
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIModel

from src.models.trading_models import TradingSignal
from src.models.market_models import MarketData
from src.models.risk_models import RiskMetrics

logger = logging.getLogger(__name__)


class AgentRole(str, Enum):
    """Agent role enumeration."""

    MARKET_ANALYST = "market_analyst"
    RISK_ANALYST = "risk_analyst"
    COMPLIANCE_OFFICER = "compliance_officer"
    PORTFOLIO_MANAGER = "portfolio_manager"
    EXECUTION_TRADER = "execution_trader"
    SUPERVISOR = "supervisor"


class AgentState(str, Enum):
    """Agent state enumeration."""

    IDLE = "idle"
    PROCESSING = "processing"
    WAITING_INPUT = "waiting_input"
    EXECUTING_TOOL = "executing_tool"
    ERROR = "error"
    COMPLETED = "completed"


class AgentMessage(BaseModel):
    """Message for agent communication."""

    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.now)
    sender: str
    receiver: str
    message_type: str
    content: Dict[str, Any] = Field(default_factory=dict)
    priority: int = Field(default=1, ge=1, le=10)
    requires_response: bool = Field(default=False)
    correlation_id: Optional[str] = None

    model_config = ConfigDict(json_encoders={datetime: lambda dt: dt.isoformat()})


class AgentResult(BaseModel):
    """Result from agent processing."""

    agent_id: str
    task_id: str
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    execution_time_ms: int = 0
    timestamp: datetime = Field(default_factory=datetime.now)
    next_steps: List[str] = Field(default_factory=list)

    model_config = ConfigDict(json_encoders={datetime: lambda dt: dt.isoformat()})


class ToolDefinition(BaseModel):
    """Definition for agent tools."""

    name: str
    description: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    function: Optional[Callable] = None
    required: bool = True

    model_config = ConfigDict(arbitrary_types_allowed=True)


@dataclass
class AgentConfig:
    """Agent configuration."""

    name: str
    role: AgentRole
    model: str = "gpt-4-turbo-preview"
    temperature: float = 0.1
    max_tokens: int = 2000
    system_prompt: Optional[str] = None
    tools: List[Callable] = field(default_factory=list)
    rate_limit_per_minute: int = 60
    timeout_seconds: int = 30


class BaseAgent:
    """
    Base agent class using Pydantic AI framework.
    All specialized agents inherit from this.
    """

    def __init__(self, config: AgentConfig):
        self.config = config
        self.agent_id = str(uuid.uuid4())
        self.state = AgentState.IDLE
        self.metrics: Dict[str, Any] = {
            "total_tasks": 0,
            "successful_tasks": 0,
            "failed_tasks": 0,
            "avg_execution_time_ms": 0,
            "total_tokens_used": 0,
            "start_time": datetime.now(),
        }

        # Initialize Pydantic AI agent
        self._initialize_pydantic_ai_agent()

        # Message queue for communication
        self.message_queue = asyncio.Queue()

        # Task tracking
        self.active_tasks: Dict[str, asyncio.Task] = {}

        # Event handlers
        self.event_handlers: Dict[str, List[Callable]] = {
            "state_change": [],
            "task_completed": [],
            "error": [],
            "message_received": [],
        }

        logger.info(f"Initialized agent: {config.name} ({config.role.value})")

    def _initialize_pydantic_ai_agent(self) -> None:
        """Initialize Pydantic AI agent with tools and prompts."""
        model = OpenAIModel(
            self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        # Build system prompt
        system_prompt = self.config.system_prompt or self._build_default_system_prompt()

        # Create agent
        self.ai_agent = Agent(
            model=model,
            system_prompt=system_prompt,
            deps_type=AgentDependencies,
            tool_plain=True,
        )

        # Register tools
        for tool in self.config.tools:
            self.ai_agent.tool(tool)

    def _build_default_system_prompt(self) -> str:
        """Build default system prompt based on agent role."""
        role_descriptions = {
            AgentRole.MARKET_ANALYST: """You are a senior market analyst with expertise in:
                - Technical analysis and chart patterns
                - Fundamental analysis and valuation
                - Market sentiment and news analysis
                - Macroeconomic indicators
                Your analysis must be data-driven, evidence-based, and include clear reasoning.""",
            AgentRole.RISK_ANALYST: """You are a chief risk officer with expertise in:
                - Value at Risk (VaR) and Expected Shortfall
                - Stress testing and scenario analysis
                - Portfolio risk decomposition
                - Regulatory capital requirements
                Your assessments must be conservative, thorough, and include mitigation strategies.""",
            AgentRole.COMPLIANCE_OFFICER: """You are a compliance officer with expertise in:
                - SEC and FINRA regulations
                - Anti-Money Laundering (AML) rules
                - Insider trading prevention
                - Market manipulation detection
                Your checks must be rigorous, documented, and enforce regulatory compliance.""",
            AgentRole.PORTFOLIO_MANAGER: """You are a portfolio manager with expertise in:
                - Asset allocation and diversification
                - Position sizing and rebalancing
                - Performance attribution
                - Tax optimization
                Your decisions must align with investment objectives and risk tolerance.""",
            AgentRole.EXECUTION_TRADER: """You are an execution trader with expertise in:
                - Order routing and venue selection
                - Market microstructure
                - Transaction cost analysis
                - Algorithmic execution strategies
                Your executions must minimize market impact and achieve best execution.""",
            AgentRole.SUPERVISOR: """You are a trading supervisor with expertise in:
                - Multi-agent coordination
                - Conflict resolution
                - Performance monitoring
                - Exception handling
                Your oversight must ensure system integrity and regulatory compliance.""",
        }

        base_prompt = f"""You are {self.config.name}, {role_descriptions.get(self.config.role, '')}

AGENT GUIDELINES:
1. Always provide structured, actionable outputs
2. Use available tools for real-time data
3. Document your reasoning chain
4. Consider regulatory implications
5. Maintain professional financial standards

AVAILABLE TOOLS: {', '.join([tool.__name__ for tool in self.config.tools]) if self.config.tools else 'None'}

IMPORTANT: Your outputs will be used for automated trading decisions. Accuracy and compliance are critical."""

        return base_prompt

    async def process(self, task: Dict[str, Any]) -> AgentResult:
        """Process a task with the agent."""
        start_time = datetime.now()
        task_id = task.get("task_id", str(uuid.uuid4()))

        try:
            self._update_state(AgentState.PROCESSING)
            logger.info(f"Agent {self.config.name} processing task {task_id}")

            # Update metrics
            self.metrics["total_tasks"] += 1

            # Create dependencies
            deps = AgentDependencies(
                agent_id=self.agent_id,
                task_id=task_id,
                context=task.get("context", {}),
                timestamp=start_time,
            )

            # Process with Pydantic AI
            result = await self.ai_agent.run(prompt=task.get("prompt", ""), deps=deps)

            # Extract data from result
            data = self._extract_result_data(result)

            # Calculate execution time
            execution_time = int((datetime.now() - start_time).total_seconds() * 1000)

            # Update metrics
            self.metrics["successful_tasks"] += 1
            self.metrics["avg_execution_time_ms"] = (
                self.metrics["avg_execution_time_ms"]
                * (self.metrics["successful_tasks"] - 1)
                + execution_time
            ) / self.metrics["successful_tasks"]

            self._update_state(AgentState.COMPLETED)

            # Create result
            agent_result = AgentResult(
                agent_id=self.agent_id,
                task_id=task_id,
                success=True,
                data=data,
                execution_time_ms=execution_time,
            )

            # Notify handlers
            await self._notify_event_handlers("task_completed", agent_result)

            logger.info(
                f"Agent {self.config.name} completed task {task_id} in {execution_time}ms"
            )

            return agent_result

        except Exception as e:
            logger.error(f"Agent {self.config.name} failed task {task_id}: {str(e)}")

            self.metrics["failed_tasks"] += 1
            self._update_state(AgentState.ERROR)

            agent_result = AgentResult(
                agent_id=self.agent_id,
                task_id=task_id,
                success=False,
                error=str(e),
                execution_time_ms=int(
                    (datetime.now() - start_time).total_seconds() * 1000
                ),
            )

            await self._notify_event_handlers("error", agent_result)

            return agent_result

    def _extract_result_data(self, result) -> Dict[str, Any]:
        """Extract structured data from Pydantic AI result."""
        try:
            # The result structure depends on how the agent is defined
            # For now, return a generic extraction
            return {
                "response": str(result.data),
                "tool_calls": getattr(result, "tool_calls", []),
                "usage": {
                    "input_tokens": getattr(result, "usage_input_tokens", 0),
                    "output_tokens": getattr(result, "usage_output_tokens", 0),
                    "total_tokens": getattr(result, "usage_total_tokens", 0),
                },
                "confidence": getattr(result, "confidence", 0.8),
            }
        except Exception as e:
            logger.error(f"Failed to extract result data: {str(e)}")
            return {"error": "Failed to extract result data"}

    async def send_message(self, message: AgentMessage) -> None:
        """Send a message to this agent."""
        try:
            await self.message_queue.put(message)
            await self._notify_event_handlers("message_received", message)
            logger.debug(f"Message {message.message_id} sent to {self.config.name}")
        except Exception as e:
            logger.error(f"Failed to send message to {self.config.name}: {str(e)}")

    async def receive_messages(self) -> None:
        """Continuously receive and process messages."""
        while True:
            try:
                message = await self.message_queue.get()

                logger.info(
                    f"Agent {self.config.name} received message {message.message_id}"
                )

                # Process message based on type
                await self._process_message(message)

                self.message_queue.task_done()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(
                    f"Error processing message in {self.config.name}: {str(e)}"
                )
                await asyncio.sleep(1)

    async def _process_message(self, message: AgentMessage) -> None:
        """Process a received message."""
        # Base implementation - specialized agents should override
        logger.info(
            f"Agent {self.config.name} processing message type: {message.message_type}"
        )

        # Default response for messages requiring response
        if message.requires_response:
            response = AgentMessage(
                sender=self.config.name,
                receiver=message.sender,
                message_type="response",
                content={"status": "received", "agent": self.config.name},
                correlation_id=message.message_id,
            )

            # In production, this would send back through a message bus

    def _update_state(self, new_state: AgentState) -> None:
        """Update agent state."""
        old_state = self.state
        self.state = new_state
        logger.debug(
            f"Agent {self.config.name} state changed: {old_state.value} -> {new_state.value}"
        )

        # Notify state change handlers
        asyncio.create_task(
            self._notify_event_handlers(
                "state_change",
                {
                    "agent": self.config.name,
                    "old_state": old_state,
                    "new_state": new_state,
                    "timestamp": datetime.now(),
                },
            )
        )

    async def _notify_event_handlers(self, event_type: str, data: Any) -> None:
        """Notify registered event handlers."""
        handlers = self.event_handlers.get(event_type, [])
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(data)
                else:
                    handler(data)
            except Exception as e:
                logger.error(f"Event handler error: {str(e)}")

    def register_event_handler(self, event_type: str, handler: Callable) -> None:
        """Register an event handler."""
        if event_type not in self.event_handlers:
            self.event_handlers[event_type] = []
        self.event_handlers[event_type].append(handler)

    async def get_status(self) -> Dict[str, Any]:
        """Get agent status and metrics."""
        uptime = (datetime.now() - self.metrics["start_time"]).total_seconds()

        return {
            "agent_id": self.agent_id,
            "name": self.config.name,
            "role": self.config.role.value,
            "state": self.state.value,
            "metrics": {
                **self.metrics,
                "uptime_seconds": uptime,
                "success_rate": (
                    self.metrics["successful_tasks"] / self.metrics["total_tasks"]
                    if self.metrics["total_tasks"] > 0
                    else 0
                ),
                "queue_size": self.message_queue.qsize(),
                "active_tasks": len(self.active_tasks),
            },
            "timestamp": datetime.now().isoformat(),
        }

    async def shutdown(self) -> None:
        """Gracefully shutdown the agent."""
        logger.info(f"Shutting down agent: {self.config.name}")

        # Cancel all active tasks
        for task_id, task in self.active_tasks.items():
            task.cancel()

        # Wait for queue to empty
        await self.message_queue.join()

        self._update_state(AgentState.IDLE)
        logger.info(f"Agent {self.config.name} shutdown complete")


class AgentDependencies(BaseModel):
    """Dependencies for Pydantic AI agent."""

    agent_id: str
    task_id: str
    context: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)

    model_config = ConfigDict(arbitrary_types_allowed=True)
