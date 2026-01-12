"""
Routing Workflow Pattern
"""

from typing import Dict, List, Any, Optional
from enum import Enum
import asyncio
from src.agents.base_agent import BaseAgent
from src.agents.agent_registry import AgentRegistry


class RouteType(Enum):
    """Types of routing decisions"""

    STANDARD = "standard"
    HIGH_RISK = "high_risk"
    URGENT = "urgent"
    COMPLEX = "complex"
    SUSPICIOUS = "suspicious"


class RoutingWorkflow:
    """
    Implement Routing pattern:
    Classify incoming tasks and direct them to appropriate processing paths
    """

    def __init__(self):
        self.registry = AgentRegistry()
        self.routing_rules = self._initialize_routing_rules()

    def _initialize_routing_rules(self) -> Dict[str, Any]:
        """Initialize routing rules"""
        return {
            "amount_threshold": 100000,  # $100k
            "high_risk_countries": ["IR", "KP", "SY", "VE", "ZW"],
            "urgent_codes": ["URGT", "HIGH"],
            "complex_message_types": ["299", "950", "940"],
        }

    async def route_message(self, swift_message: Dict[str, Any]) -> Dict[str, Any]:
        """Route SWIFT message to appropriate processing path"""

        routing_decision = await self._determine_route(swift_message)

        route_result = {
            "routing_decision": routing_decision,
            "assigned_path": None,
            "processing_result": None,
        }

        # Execute appropriate processing path
        if routing_decision == RouteType.STANDARD:
            route_result["assigned_path"] = "standard_processing"
            route_result["processing_result"] = await self._execute_standard_path(
                swift_message
            )

        elif routing_decision == RouteType.HIGH_RISK:
            route_result["assigned_path"] = "enhanced_due_diligence"
            route_result["processing_result"] = await self._execute_high_risk_path(
                swift_message
            )

        elif routing_decision == RouteType.URGENT:
            route_result["assigned_path"] = "expedited_processing"
            route_result["processing_result"] = await self._execute_urgent_path(
                swift_message
            )

        elif routing_decision == RouteType.COMPLEX:
            route_result["assigned_path"] = "complex_message_processing"
            route_result["processing_result"] = await self._execute_complex_path(
                swift_message
            )

        elif routing_decision == RouteType.SUSPICIOUS:
            route_result["assigned_path"] = "fraud_investigation"
            route_result["processing_result"] = await self._execute_suspicious_path(
                swift_message
            )

        return route_result

    async def _determine_route(self, swift_message: Dict[str, Any]) -> RouteType:
        """Determine the appropriate route for a message"""

        # Check for urgent messages
        if self._is_urgent_message(swift_message):
            return RouteType.URGENT

        # Check for high-risk indicators
        if self._has_high_risk_indicators(swift_message):
            return RouteType.HIGH_RISK

        # Check for suspicious patterns
        if self._has_suspicious_patterns(swift_message):
            return RouteType.SUSPICIOUS

        # Check for complex message types
        if self._is_complex_message(swift_message):
            return RouteType.COMPLEX

        # Default to standard processing
        return RouteType.STANDARD

    def _is_urgent_message(self, swift_message: Dict[str, Any]) -> bool:
        """Check if message is urgent"""
        priority = swift_message.get("message_priority", "N")
        return priority in ["U", "S"]  # Urgent or System

    def _has_high_risk_indicators(self, swift_message: Dict[str, Any]) -> bool:
        """Check for high-risk indicators"""

        # Check amount
        amount = self._extract_amount(swift_message)
        if amount and amount >= self.routing_rules["amount_threshold"]:
            return True

        # Check beneficiary country
        beneficiary_country = self._extract_beneficiary_country(swift_message)
        if beneficiary_country in self.routing_rules["high_risk_countries"]:
            return True

        # Check message type
        message_type = swift_message.get("message_type", "")
        if message_type in ["103", "202"]:  # Customer and bank transfers
            return True

        return False

    def _has_suspicious_patterns(self, swift_message: Dict[str, Any]) -> bool:
        """Check for suspicious patterns"""
        text_block = swift_message.get("text_block", {})

        # Check for keywords in field 70 (remittance info)
        if "70" in text_block:
            remittance = text_block["70"].upper()
            suspicious_keywords = [
                "URGENT",
                "SECRET",
                "CONFIDENTIAL",
                "DO NOT DISCLOSE",
            ]
            if any(keyword in remittance for keyword in suspicious_keywords):
                return True

        # Check for just-below-threshold amounts
        amount = self._extract_amount(swift_message)
        if amount and 9000 <= amount <= 10000:  # Just below $10k
            return True

        return False

    def _is_complex_message(self, swift_message: Dict[str, Any]) -> bool:
        """Check if message is complex"""
        message_type = swift_message.get("message_type", "")
        return message_type in self.routing_rules["complex_message_types"]

    def _extract_amount(self, swift_message: Dict[str, Any]) -> Optional[float]:
        """Extract amount from message"""
        text_block = swift_message.get("text_block", {})
        if "32A" in text_block:
            try:
                # Format: YYMMDDCURRENCYAMOUNT
                amount_str = text_block["32A"][9:].replace(",", "")
                return float(amount_str)
            except:
                return None
        return None

    def _extract_beneficiary_country(
        self, swift_message: Dict[str, Any]
    ) -> Optional[str]:
        """Extract beneficiary country"""
        # Simplified extraction - in reality would parse BIC or address
        return None

    async def _execute_standard_path(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute standard processing path"""
        validation_agent = self.registry.get_agent("validation")
        fraud_agent = self.registry.get_agent("fraud")

        # Parallel execution
        validation_task = validation_agent.process({"raw_message": swift_message})
        fraud_task = fraud_agent.process({"transaction": swift_message})

        validation_result, fraud_result = await asyncio.gather(
            validation_task, fraud_task
        )

        return {
            "validation": validation_result.data if validation_result.success else {},
            "fraud_detection": fraud_result.data if fraud_result.success else {},
            "path": "standard",
            "requires_human_review": False,
        }

    async def _execute_high_risk_path(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute enhanced due diligence path"""
        agents = ["validation", "fraud", "sanctions", "compliance"]
        tasks = []

        for agent_type in agents:
            agent = self.registry.get_agent(agent_type)
            if agent_type == "validation":
                task = agent.process({"raw_message": swift_message})
            else:
                task = agent.process({"transaction": swift_message})
            tasks.append(task)

        results = await asyncio.gather(*tasks)

        return {
            "results": [r.data if r.success else {} for r in results],
            "agents": agents,
            "path": "enhanced_due_diligence",
            "requires_human_review": True,
        }

    async def _execute_urgent_path(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute expedited processing path"""
        # Fast-track validation only
        validation_agent = self.registry.get_agent("validation")
        validation_result = await validation_agent.process(
            {"raw_message": swift_message}
        )

        return {
            "validation": validation_result.data if validation_result.success else {},
            "path": "expedited",
            "requires_human_review": validation_result.data.get("is_valid", False),
        }

    async def _execute_complex_path(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute complex message processing path"""
        # Special handling for complex messages
        return {
            "path": "complex",
            "requires_specialist_review": True,
            "message_type": swift_message.get("message_type"),
            "processing_notes": "Complex message type requiring specialist review",
        }

    async def _execute_suspicious_path(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute fraud investigation path"""
        fraud_agent = self.registry.get_agent("fraud")
        sanctions_agent = self.registry.get_agent("sanctions")

        fraud_result = await fraud_agent.process({"transaction": swift_message})
        sanctions_result = await sanctions_agent.process(
            {
                "transaction": swift_message,
                "parties": self._extract_parties(swift_message),
            }
        )

        return {
            "fraud_analysis": fraud_result.data if fraud_result.success else {},
            "sanctions_screening": (
                sanctions_result.data if sanctions_result.success else {}
            ),
            "path": "fraud_investigation",
            "requires_immediate_attention": True,
            "alert_level": "HIGH",
        }

    def _extract_parties(self, swift_message: Dict[str, Any]) -> List[Dict[str, str]]:
        """Extract parties for sanctions screening"""
        parties = []
        text_block = swift_message.get("text_block", {})

        if "50A" in text_block:
            parties.append({"type": "ordering_customer", "info": text_block["50A"]})
        if "59" in text_block:
            parties.append({"type": "beneficiary", "info": text_block["59"]})

        return parties
