"""
Agent Registry for managing agent instances
"""

from typing import Dict, Any, Optional
from src.agents.base_agent import BaseAgent
from src.agents.validation_agent import ValidationAgent
from src.agents.fraud_agent import FraudAgent
from src.agents.sanctions_agent import SanctionsAgent
from src.agents.compliance_agent import ComplianceAgent
from src.agents.orchestration_agent import OrchestrationAgent
import threading


class AgentRegistry:
    """Registry for managing agent instances"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        """Initialize the registry"""
        self.agents = {}
        self.agent_classes = {
            "validation": ValidationAgent,
            "fraud": FraudAgent,
            "sanctions": SanctionsAgent,
            "compliance": ComplianceAgent,
            "orchestration": OrchestrationAgent,
        }

    def register_agent(self, agent_type: str, agent: BaseAgent):
        """Register an agent instance"""
        self.agents[agent_type] = agent

    def get_agent(self, agent_type: str, api_key: Optional[str] = None) -> BaseAgent:
        """Get or create an agent instance"""
        if agent_type in self.agents:
            return self.agents[agent_type]

        if agent_type in self.agent_classes:
            agent_class = self.agent_classes[agent_type]
            agent = agent_class(api_key)
            self.register_agent(agent_type, agent)
            return agent

        raise ValueError(f"Unknown agent type: {agent_type}")

    def get_all_agents(self) -> Dict[str, BaseAgent]:
        """Get all registered agents"""
        return self.agents.copy()

    def clear_registry(self):
        """Clear all agent instances"""
        self.agents.clear()

    def get_agent_status(self) -> Dict[str, Any]:
        """Get status of all agents"""
        status = {}
        for agent_type, agent in self.agents.items():
            if hasattr(agent, "config"):
                status[agent_type] = {
                    "name": agent.config.name,
                    "role": agent.config.role,
                    "model": agent.config.model,
                    "is_initialized": True,
                }
            else:
                status[agent_type] = {
                    "is_initialized": False,
                }
        return status
