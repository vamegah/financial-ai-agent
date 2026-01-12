# projects/04_agentic_alpha/src/agents/supervisor_agent.py
"""
Supervisor Agent
Coordinates and oversees the entire multi-agent trading system
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json

from .base_agent import BaseTradingAgent, AgentResponse
from .market_analyst_agent import MarketAnalystAgent
from .risk_assessment_agent import RiskAssessmentAgent
from .compliance_agent import ComplianceAgent
from .portfolio_agent import PortfolioAgent
from .execution_agent import ExecutionAgent

from ..models.trading_models import TradeSignal, Portfolio
from ..models.order_models import Order
from ..models.risk_models import RiskAssessment
from ..models.compliance_models import ComplianceCheck
from ..core.market_infrastructure import MarketData


class SupervisorAction(str, Enum):
    """Supervisor actions"""

    APPROVE_TRADE = "approve_trade"
    REJECT_TRADE = "reject_trade"
    MODIFY_TRADE = "modify_trade"
    ESCALATE = "escalate"
    HALT_TRADING = "halt_trading"
    RESUME_TRADING = "resume_trading"
    ADJUST_RISK_PARAMETERS = "adjust_risk_parameters"
    REBALANCE_PORTFOLIO = "rebalance_portfolio"


class SupervisorDecision(BaseModel):
    """Supervisor decision model"""

    action: SupervisorAction
    trade_id: Optional[str] = None
    portfolio_id: Optional[str] = None
    reason: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)
    timestamp: datetime = Field(default_factory=datetime.now)


class TradingSystemStatus(BaseModel):
    """Overall trading system status"""

    system_state: str  # NORMAL, CAUTION, WARNING, HALTED
    active_agents: List[str]
    failed_agents: List[str]
    pending_trades: int
    executed_trades: int
    rejected_trades: int
    portfolio_value: float
    system_health_score: float = Field(ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=datetime.now)


class SupervisorAgent(BaseTradingAgent):
    """
    Supervisor agent that coordinates the entire trading system.
    Makes final decisions based on inputs from specialized agents.
    """

    def __init__(self, agent_id: str, config: Dict[str, Any] = None):
        super().__init__(
            agent_id=agent_id,
            agent_name="Trading Supervisor",
            agent_type="supervisor",
            description="Coordinates all trading agents and makes final trading decisions",
            config=config,
        )

        # Sub-agents
        self.market_analyst = MarketAnalystAgent(f"{agent_id}_market", config)
        self.risk_assessor = RiskAssessmentAgent(f"{agent_id}_risk", config)
        self.compliance_agent = ComplianceAgent(f"{agent_id}_compliance", config)
        self.portfolio_agent = PortfolioAgent(f"{agent_id}_portfolio", config)
        self.execution_agent = ExecutionAgent(f"{agent_id}_execution", config)

        # System state
        self.system_state = "NORMAL"
        self.trading_halted = False
        self.risk_limits = config.get("risk_limits", {})
        self.compliance_rules = config.get("compliance_rules", {})

        # Decision history
        self.decision_history: List[SupervisorDecision] = []
        self.trade_history: List[Dict[str, Any]] = []

        # Performance tracking
        self.performance_metrics = {
            "total_decisions": 0,
            "approved_trades": 0,
            "rejected_trades": 0,
            "modified_trades": 0,
            "escalations": 0,
            "avg_decision_time": timedelta(0),
            "system_uptime": timedelta(0),
        }

        # Alert thresholds
        self.alert_thresholds = {
            "risk_limit_breach": 0.9,
            "concentration_limit": 0.25,
            "daily_loss_limit": -0.05,
            "system_latency": 5.0,  # seconds
        }

        self.system_start_time = datetime.now()

    async def evaluate_trade_signal(
        self, signal: TradeSignal, market_data: MarketData, portfolio: Portfolio
    ) -> AgentResponse:
        """
        Evaluate a trade signal through the complete agent pipeline
        """
        start_time = datetime.now()

        try:
            # Check if trading is halted
            if self.trading_halted:
                return AgentResponse(
                    success=False,
                    error_message="Trading is currently halted",
                    agent_id=self.agent_id,
                    timestamp=datetime.now(),
                )

            # Step 1: Market Analysis
            market_response = await self.market_analyst.analyze_market_conditions(
                signal.symbol, market_data
            )

            if not market_response.success:
                return AgentResponse(
                    success=False,
                    error_message=f"Market analysis failed: {market_response.error_message}",
                    agent_id=self.agent_id,
                    timestamp=datetime.now(),
                )

            # Step 2: Risk Assessment
            risk_response = await self.risk_assessor.assess_trade_risk(
                signal, portfolio, market_data
            )

            if not risk_response.success:
                return AgentResponse(
                    success=False,
                    error_message=f"Risk assessment failed: {risk_response.error_message}",
                    agent_id=self.agent_id,
                    timestamp=datetime.now(),
                )

            # Step 3: Compliance Check
            compliance_response = await self.compliance_agent.check_trade_compliance(
                signal, portfolio
            )

            if not compliance_response.success:
                return AgentResponse(
                    success=False,
                    error_message=f"Compliance check failed: {compliance_response.error_message}",
                    agent_id=self.agent_id,
                    timestamp=datetime.now(),
                )

            # Step 4: Portfolio Impact Analysis
            portfolio_response = await self.portfolio_agent.analyze_portfolio(
                portfolio, market_data, portfolio.risk_tolerance
            )

            # Step 5: Make final decision
            decision = await self._make_trading_decision(
                signal,
                market_response.data,
                risk_response.data,
                compliance_response.data,
                portfolio_response.data if portfolio_response.success else None,
                portfolio,
            )

            # Step 6: Execute if approved
            execution_result = None
            if decision.action == SupervisorAction.APPROVE_TRADE:
                execution_result = await self._execute_trade(
                    signal, decision, market_data
                )

            # Update metrics and history
            self._update_decision_metrics(decision, start_time)
            self.decision_history.append(decision)

            # Check if system state needs adjustment
            await self._monitor_system_state()

            result = {
                "trade_signal": signal.dict(),
                "market_analysis": market_response.data,
                "risk_assessment": risk_response.data,
                "compliance_check": compliance_response.data,
                "portfolio_analysis": (
                    portfolio_response.data if portfolio_response.success else None
                ),
                "supervisor_decision": decision.dict(),
                "execution_result": execution_result,
                "timestamp": datetime.now().isoformat(),
            }

            return AgentResponse(
                success=True,
                data=result,
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Trade evaluation failed: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    async def manage_portfolio_rebalancing(
        self, portfolio: Portfolio, market_data: MarketData
    ) -> AgentResponse:
        """
        Manage portfolio rebalancing process
        """
        try:
            # Get portfolio analysis
            portfolio_response = await self.portfolio_agent.analyze_portfolio(
                portfolio, market_data, portfolio.risk_tolerance
            )

            if not portfolio_response.success:
                return AgentResponse(
                    success=False,
                    error_message=f"Portfolio analysis failed: {portfolio_response.error_message}",
                    agent_id=self.agent_id,
                )

            # Check if rebalancing is needed
            if portfolio_response.data.get("needs_rebalancing", False):
                # Get optimization suggestions
                optimization_response = await self.portfolio_agent.optimize_allocation(
                    portfolio, market_data, {}
                )

                if not optimization_response.success:
                    return AgentResponse(
                        success=False,
                        error_message=f"Portfolio optimization failed: {optimization_response.error_message}",
                        agent_id=self.agent_id,
                    )

                # Create rebalancing plan
                rebalancing_plan = self._create_rebalancing_plan(
                    optimization_response.data
                )

                # Execute rebalancing
                execution_response = await self.portfolio_agent.execute_rebalancing(
                    portfolio, rebalancing_plan, market_data
                )

                if not execution_response.success:
                    return AgentResponse(
                        success=False,
                        error_message=f"Rebalancing execution failed: {execution_response.error_message}",
                        agent_id=self.agent_id,
                    )

                result = {
                    "portfolio_id": portfolio.portfolio_id,
                    "rebalancing_needed": True,
                    "optimization_result": optimization_response.data,
                    "execution_result": execution_response.data,
                    "timestamp": datetime.now().isoformat(),
                }
            else:
                result = {
                    "portfolio_id": portfolio.portfolio_id,
                    "rebalancing_needed": False,
                    "message": "Portfolio is within acceptable allocation ranges",
                    "timestamp": datetime.now().isoformat(),
                }

            return AgentResponse(
                success=True,
                data=result,
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Portfolio management failed: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    async def handle_exception(self, exception: Dict[str, Any]) -> AgentResponse:
        """
        Handle system exceptions and errors
        """
        try:
            exception_type = exception.get("type", "unknown")
            severity = exception.get("severity", "medium")
            data = exception.get("data", {})

            decision = None

            if exception_type == "risk_limit_breach":
                decision = await self._handle_risk_limit_breach(data)
            elif exception_type == "compliance_violation":
                decision = await self._handle_compliance_violation(data)
            elif exception_type == "market_abnormality":
                decision = await self._handle_market_abnormality(data)
            elif exception_type == "system_error":
                decision = await self._handle_system_error(data)
            elif exception_type == "agent_failure":
                decision = await self._handle_agent_failure(data)
            else:
                decision = SupervisorDecision(
                    action=SupervisorAction.ESCALATE,
                    reason=f"Unknown exception type: {exception_type}",
                    confidence=0.5,
                    parameters=exception,
                )

            # Log exception
            self._log_exception(exception, decision)

            # Update system state if needed
            if severity in ["high", "critical"]:
                await self._adjust_system_state(severity)

            result = {
                "exception": exception,
                "supervisor_decision": decision.dict(),
                "system_state": self.system_state,
                "timestamp": datetime.now().isoformat(),
            }

            return AgentResponse(
                success=True,
                data=result,
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Exception handling failed: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    async def get_system_status(self) -> AgentResponse:
        """
        Get comprehensive system status
        """
        try:
            # Check sub-agent statuses
            agent_statuses = await self._check_agent_statuses()

            # Calculate system health score
            health_score = self._calculate_health_score(agent_statuses)

            # Update system state based on health
            self.system_state = self._determine_system_state(health_score)

            # Calculate metrics
            system_uptime = datetime.now() - self.system_start_time

            status = TradingSystemStatus(
                system_state=self.system_state,
                active_agents=[
                    agent["id"]
                    for agent in agent_statuses
                    if agent["status"] == "active"
                ],
                failed_agents=[
                    agent["id"]
                    for agent in agent_statuses
                    if agent["status"] == "failed"
                ],
                pending_trades=len(
                    [
                        d
                        for d in self.decision_history
                        if d.action == SupervisorAction.APPROVE_TRADE
                    ]
                ),
                executed_trades=self.performance_metrics["approved_trades"],
                rejected_trades=self.performance_metrics["rejected_trades"],
                portfolio_value=0.0,  # Would come from portfolio
                system_health_score=health_score,
                timestamp=datetime.now(),
            )

            return AgentResponse(
                success=True,
                data=status.dict(),
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Failed to get system status: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    async def _make_trading_decision(
        self,
        signal: TradeSignal,
        market_analysis: Dict[str, Any],
        risk_assessment: Dict[str, Any],
        compliance_check: Dict[str, Any],
        portfolio_analysis: Optional[Dict[str, Any]],
        portfolio: Portfolio,
    ) -> SupervisorDecision:
        """Make final trading decision based on all inputs"""

        # Extract key metrics
        market_confidence = market_analysis.get("confidence_score", 0.5)
        risk_score = risk_assessment.get("risk_score", 0.5)
        compliance_approved = compliance_check.get("approved", False)
        compliance_confidence = compliance_check.get("confidence_score", 0.5)

        # Portfolio considerations
        if portfolio_analysis:
            concentration_risks = portfolio_analysis.get("concentration_risks", [])
            diversification_score = portfolio_analysis.get("diversification_score", 0.5)
        else:
            concentration_risks = []
            diversification_score = 0.5

        # Decision logic
        if not compliance_approved:
            return SupervisorDecision(
                action=SupervisorAction.REJECT_TRADE,
                trade_id=signal.signal_id,
                reason="Trade rejected by compliance check",
                confidence=compliance_confidence,
                parameters={
                    "compliance_violations": compliance_check.get("violations", [])
                },
            )

        if risk_score > 0.8:  # High risk
            return SupervisorDecision(
                action=SupervisorAction.REJECT_TRADE,
                trade_id=signal.signal_id,
                reason=f"Risk too high: {risk_score:.2f}",
                confidence=0.9,
                parameters={"risk_score": risk_score},
            )

        if market_confidence < 0.4:  # Low market confidence
            return SupervisorDecision(
                action=SupervisorAction.REJECT_TRADE,
                trade_id=signal.signal_id,
                reason=f"Low market confidence: {market_confidence:.2f}",
                confidence=0.7,
                parameters={"market_confidence": market_confidence},
            )

        # Check concentration risks
        if concentration_risks:
            high_risk_concentration = any(
                risk.get("severity") == "high" for risk in concentration_risks
            )
            if high_risk_concentration and signal.side == "BUY":
                return SupervisorDecision(
                    action=SupervisorAction.MODIFY_TRADE,
                    trade_id=signal.signal_id,
                    reason="High concentration risk, reducing position size",
                    confidence=0.8,
                    parameters={
                        "original_quantity": signal.quantity,
                        "reduced_quantity": signal.quantity * 0.5,
                        "concentration_risks": concentration_risks,
                    },
                )

        # Calculate overall confidence
        overall_confidence = (
            market_confidence * 0.3
            + (1 - risk_score) * 0.3  # Invert risk score for confidence
            + compliance_confidence * 0.2
            + diversification_score * 0.2
        )

        if overall_confidence >= 0.7:
            return SupervisorDecision(
                action=SupervisorAction.APPROVE_TRADE,
                trade_id=signal.signal_id,
                reason=f"Trade approved with confidence {overall_confidence:.2f}",
                confidence=overall_confidence,
                parameters={
                    "market_confidence": market_confidence,
                    "risk_score": risk_score,
                    "compliance_confidence": compliance_confidence,
                    "diversification_score": diversification_score,
                },
            )
        elif overall_confidence >= 0.5:
            return SupervisorDecision(
                action=SupervisorAction.MODIFY_TRADE,
                trade_id=signal.signal_id,
                reason=f"Moderate confidence {overall_confidence:.2f}, adjusting position",
                confidence=overall_confidence,
                parameters={
                    "original_quantity": signal.quantity,
                    "adjusted_quantity": signal.quantity * 0.7,
                    "confidence_factors": {
                        "market": market_confidence,
                        "risk": risk_score,
                        "compliance": compliance_confidence,
                    },
                },
            )
        else:
            return SupervisorDecision(
                action=SupervisorAction.REJECT_TRADE,
                trade_id=signal.signal_id,
                reason=f"Low overall confidence: {overall_confidence:.2f}",
                confidence=1 - overall_confidence,  # High confidence in rejection
                parameters={"overall_confidence": overall_confidence},
            )

    async def _execute_trade(
        self, signal: TradeSignal, decision: SupervisorDecision, market_data: MarketData
    ) -> Dict[str, Any]:
        """Execute approved trade"""

        # Create order from signal
        from ..models.order_models import Order, OrderType, OrderSide

        # Adjust quantity if modified
        if decision.action == SupervisorAction.MODIFY_TRADE:
            quantity = decision.parameters.get("adjusted_quantity", signal.quantity)
        else:
            quantity = signal.quantity

        order = Order(
            symbol=signal.symbol,
            quantity=quantity,
            side=OrderSide.BUY if signal.side == "BUY" else OrderSide.SELL,
            order_type=OrderType.MARKET,  # Default to market
            signal_id=signal.signal_id,
        )

        # Execute order
        execution_response = await self.execution_agent.execute_order(
            order, market_data
        )

        if execution_response.success:
            # Update trade history
            trade_record = {
                "trade_id": signal.signal_id,
                "symbol": signal.symbol,
                "side": signal.side,
                "quantity": quantity,
                "execution_price": execution_response.data["avg_price"],
                "total_cost": execution_response.data["total_cost"],
                "slippage": execution_response.data["slippage"],
                "execution_time": execution_response.data[
                    "execution_time"
                ].total_seconds(),
                "timestamp": datetime.now().isoformat(),
                "supervisor_confidence": decision.confidence,
            }
            self.trade_history.append(trade_record)

            return execution_response.data
        else:
            return {
                "success": False,
                "error": execution_response.error_message,
                "order_id": order.order_id,
            }

    async def _handle_risk_limit_breach(
        self, data: Dict[str, Any]
    ) -> SupervisorDecision:
        """Handle risk limit breach"""
        limit_type = data.get("limit_type", "unknown")
        current_value = data.get("current_value", 0)
        limit_value = data.get("limit_value", 0)
        breach_pct = (current_value - limit_value) / limit_value

        if breach_pct > 0.5:  # Severe breach
            return SupervisorDecision(
                action=SupervisorAction.HALT_TRADING,
                reason=f"Severe {limit_type} breach: {breach_pct:.1%} above limit",
                confidence=0.95,
                parameters=data,
            )
        else:  # Moderate breach
            return SupervisorDecision(
                action=SupervisorAction.ADJUST_RISK_PARAMETERS,
                reason=f"{limit_type} limit breached by {breach_pct:.1%}",
                confidence=0.8,
                parameters={
                    **data,
                    "adjustment": "reduce_position_sizes",
                    "reduction_pct": min(0.5, breach_pct * 2),
                },
            )

    async def _handle_compliance_violation(
        self, data: Dict[str, Any]
    ) -> SupervisorDecision:
        """Handle compliance violation"""
        violation_type = data.get("violation_type", "unknown")
        severity = data.get("severity", "medium")

        if severity == "critical":
            return SupervisorDecision(
                action=SupervisorAction.HALT_TRADING,
                reason=f"Critical compliance violation: {violation_type}",
                confidence=0.99,
                parameters=data,
            )
        else:
            return SupervisorDecision(
                action=SupervisorAction.ESCALATE,
                reason=f"Compliance violation: {violation_type}",
                confidence=0.7,
                parameters={**data, "requires_human_review": True},
            )

    async def _handle_market_abnormality(
        self, data: Dict[str, Any]
    ) -> SupervisorDecision:
        """Handle market abnormality"""
        abnormality_type = data.get("type", "unknown")
        severity = data.get("severity", "medium")

        if severity == "high" and abnormality_type in [
            "flash_crash",
            "circuit_breaker",
        ]:
            return SupervisorDecision(
                action=SupervisorAction.HALT_TRADING,
                reason=f"Market abnormality: {abnormality_type}",
                confidence=0.9,
                parameters=data,
            )
        else:
            return SupervisorDecision(
                action=SupervisorAction.ADJUST_RISK_PARAMETERS,
                reason=f"Market condition: {abnormality_type}",
                confidence=0.7,
                parameters={
                    **data,
                    "adjustment": "increase_slippage_limits",
                    "slippage_increase_pct": 0.5,
                },
            )

    async def _handle_system_error(self, data: Dict[str, Any]) -> SupervisorDecision:
        """Handle system error"""
        error_component = data.get("component", "unknown")

        if error_component in ["execution_engine", "risk_engine"]:
            return SupervisorDecision(
                action=SupervisorAction.HALT_TRADING,
                reason=f"Critical system error in {error_component}",
                confidence=0.95,
                parameters=data,
            )
        else:
            return SupervisorDecision(
                action=SupervisorAction.ESCALATE,
                reason=f"System error in {error_component}",
                confidence=0.8,
                parameters={**data, "requires_maintenance": True},
            )

    async def _handle_agent_failure(self, data: Dict[str, Any]) -> SupervisorDecision:
        """Handle agent failure"""
        agent_id = data.get("agent_id", "unknown")

        if agent_id in ["risk_assessor", "compliance_agent"]:
            return SupervisorDecision(
                action=SupervisorAction.HALT_TRADING,
                reason=f"Critical agent failure: {agent_id}",
                confidence=0.9,
                parameters=data,
            )
        else:
            # Try to restart the agent
            return SupervisorDecision(
                action=SupervisorAction.ESCALATE,
                reason=f"Agent failure: {agent_id}",
                confidence=0.7,
                parameters={**data, "action": "restart_agent"},
            )

    async def _check_agent_statuses(self) -> List[Dict[str, Any]]:
        """Check status of all sub-agents"""
        agents = [
            self.market_analyst,
            self.risk_assessor,
            self.compliance_agent,
            self.portfolio_agent,
            self.execution_agent,
        ]

        statuses = []
        for agent in agents:
            try:
                state = agent.get_agent_state()
                statuses.append(
                    {
                        "id": agent.agent_id,
                        "name": agent.agent_name,
                        "status": "active",
                        "state": state,
                    }
                )
            except Exception as e:
                statuses.append(
                    {
                        "id": agent.agent_id,
                        "name": agent.agent_name,
                        "status": "failed",
                        "error": str(e),
                    }
                )

        return statuses

    def _calculate_health_score(self, agent_statuses: List[Dict[str, Any]]) -> float:
        """Calculate system health score (0-1)"""
        if not agent_statuses:
            return 0.0

        # Agent health component
        active_agents = sum(
            1 for agent in agent_statuses if agent["status"] == "active"
        )
        agent_health = active_agents / len(agent_statuses)

        # Decision quality component (simplified)
        total_decisions = self.performance_metrics["total_decisions"]
        if total_decisions > 0:
            approval_rate = (
                self.performance_metrics["approved_trades"] / total_decisions
            )
            # Assuming 70-80% approval rate is optimal
            if 0.7 <= approval_rate <= 0.8:
                decision_quality = 1.0
            else:
                decision_quality = 1.0 - abs(approval_rate - 0.75) / 0.75
        else:
            decision_quality = 1.0

        # System uptime component
        uptime_hours = (datetime.now() - self.system_start_time).total_seconds() / 3600
        uptime_score = min(1.0, uptime_hours / 24)  # Normalize to 24 hours

        # Weighted average
        health_score = agent_health * 0.4 + decision_quality * 0.3 + uptime_score * 0.3

        return health_score

    def _determine_system_state(self, health_score: float) -> str:
        """Determine system state based on health score"""
        if health_score >= 0.8:
            return "NORMAL"
        elif health_score >= 0.6:
            return "CAUTION"
        elif health_score >= 0.4:
            return "WARNING"
        else:
            return "HALTED"

    async def _monitor_system_state(self):
        """Monitor and adjust system state"""
        status_response = await self.get_system_status()

        if status_response.success:
            status = status_response.data
            if status["system_health_score"] < 0.4:
                self.trading_halted = True
                self.system_state = "HALTED"
            elif status["system_health_score"] < 0.6:
                self.system_state = "WARNING"
            elif status["system_health_score"] < 0.8:
                self.system_state = "CAUTION"
                self.trading_halted = False
            else:
                self.system_state = "NORMAL"
                self.trading_halted = False

    async def _adjust_system_state(self, severity: str):
        """Adjust system state based on severity"""
        if severity == "critical":
            self.trading_halted = True
            self.system_state = "HALTED"
        elif severity == "high":
            self.system_state = "WARNING"
        elif severity == "medium":
            self.system_state = "CAUTION"

    def _update_decision_metrics(
        self, decision: SupervisorDecision, start_time: datetime
    ):
        """Update performance metrics after a decision"""
        self.performance_metrics["total_decisions"] += 1

        if decision.action == SupervisorAction.APPROVE_TRADE:
            self.performance_metrics["approved_trades"] += 1
        elif decision.action == SupervisorAction.REJECT_TRADE:
            self.performance_metrics["rejected_trades"] += 1
        elif decision.action == SupervisorAction.MODIFY_TRADE:
            self.performance_metrics["modified_trades"] += 1
        elif decision.action == SupervisorAction.ESCALATE:
            self.performance_metrics["escalations"] += 1

        # Update average decision time
        decision_time = datetime.now() - start_time
        current_avg = self.performance_metrics["avg_decision_time"]
        total_decisions = self.performance_metrics["total_decisions"]
        self.performance_metrics["avg_decision_time"] = (
            current_avg * (total_decisions - 1) + decision_time
        ) / total_decisions

    def _log_exception(self, exception: Dict[str, Any], decision: SupervisorDecision):
        """Log exception and corresponding decision"""
        log_entry = {
            "exception": exception,
            "decision": decision.dict(),
            "timestamp": datetime.now().isoformat(),
            "system_state": self.system_state,
        }
        # In production, would write to a log file or database
        print(f"Exception logged: {json.dumps(log_entry, indent=2)}")

    def _create_rebalancing_plan(
        self, optimization_result: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Create rebalancing plan from optimization result"""
        plan = []

        allocations = optimization_result.get("optimized_allocations", {})
        for symbol, allocation in allocations.items():
            if abs(allocation.get("suggested_change", 0)) > 0.01:  # 1% threshold
                action = {
                    "symbol": symbol,
                    "action": "BUY" if allocation["suggested_change"] > 0 else "SELL",
                    "amount_pct": abs(allocation["suggested_change"]),
                    "target_weight": allocation["target_weight"],
                    "current_weight": allocation["current_weight"],
                }
                plan.append(action)

        return plan

    def get_agent_state(self) -> Dict[str, Any]:
        """Get current agent state"""
        return {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "system_state": self.system_state,
            "trading_halted": self.trading_halted,
            "performance_metrics": {
                **self.performance_metrics,
                "avg_decision_time_seconds": self.performance_metrics[
                    "avg_decision_time"
                ].total_seconds(),
            },
            "decision_history_count": len(self.decision_history),
            "trade_history_count": len(self.trade_history),
            "sub_agents": [
                self.market_analyst.agent_id,
                self.risk_assessor.agent_id,
                self.compliance_agent.agent_id,
                self.portfolio_agent.agent_id,
                self.execution_agent.agent_id,
            ],
            "status": "active" if not self.trading_halted else "halted",
        }
