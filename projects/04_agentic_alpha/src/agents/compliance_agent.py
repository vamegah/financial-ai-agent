# src/agents/compliance_agent.py
"""
Compliance agent for regulatory checks and surveillance.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Set
from decimal import Decimal
import re

from pydantic import BaseModel, Field

from .base_agent import BaseTradingAgent, AgentRole, AgentMessage
from src.models.compliance_models import (
    RegulatoryRule,
    ComplianceCheck,
    ComplianceStatus,
    TradeSurveillanceAlert,
    RuleType,
)
from src.models.order_models import Order
from src.models.trading_models import Portfolio, Position

logger = logging.getLogger(__name__)


class ComplianceCheckResult(BaseModel):
    """Compliance check result model."""

    check_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.now)
    entity_type: str  # "order", "portfolio", "trade"
    entity_id: str

    # Rule checks
    rules_checked: List[str] = Field(default_factory=list)
    rules_passed: List[str] = Field(default_factory=list)
    rules_failed: List[str] = Field(default_factory=list)
    rules_warning: List[str] = Field(default_factory=list)

    # Overall status
    overall_status: ComplianceStatus = Field(default=ComplianceStatus.PASSED)
    is_compliant: bool = Field(default=True)
    requires_manual_review: bool = Field(default=False)

    # Violation details
    violations: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[Dict[str, Any]] = Field(default_factory=list)

    # Recommendations
    recommendations: List[str] = Field(default_factory=list)
    required_actions: List[str] = Field(default_factory=list)

    # Metadata
    check_duration: float = Field(default=0.0)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    checked_by: str = Field(default="compliance_agent")


class ComplianceAgent(BaseTradingAgent):
    """
    Compliance agent specializing in:
    1. Regulatory rule checking
    2. Trade surveillance
    3. Anti-money laundering (AML)
    4. Know Your Customer (KYC)
    5. Market abuse detection
    """

    def __init__(
        self,
        agent_id: str = "compliance_officer_001",
        model_name: str = "gpt-4-turbo-preview",
    ):
        super().__init__(
            agent_id=agent_id,
            role=AgentRole.COMPLIANCE_OFFICER,
            description="Chief Compliance Officer with expertise in financial regulations, AML/CFT, and market surveillance",
            model_name=model_name,
            temperature=0.0,  # Zero tolerance for compliance
        )

        # Regulatory rules database (in production, this would be in a database)
        self.rules: Dict[str, RegulatoryRule] = self._load_default_rules()

        # Surveillance patterns
        self.surveillance_patterns = {
            "wash_trading": {
                "description": "Buying and selling the same security to create false volume",
                "threshold": 0.8,  # 80% correlation threshold
            },
            "spoofing": {
                "description": "Placing orders with intent to cancel before execution",
                "cancellation_rate_threshold": 0.9,  # 90% cancellation rate
            },
            "layering": {
                "description": "Placing orders on one side to create false market depth",
                "depth_imbalance_threshold": 0.7,  # 70% imbalance
            },
            "insider_pattern": {
                "description": "Trading before material news announcements",
                "time_window_hours": 24,
            },
        }

        # Watchlists (in production, these would be external databases)
        self.watchlists = {
            "sanctions": set(["BAD_ACTOR_LLC", "ILLEGAL_ENTERPRISES_INC"]),
            "pep": set(["POLITICIAN_JOHN", "GOVERNMENT_OFFICIAL"]),
            "high_risk_countries": set(["IR", "KP", "SY", "VE"]),
        }

        # Register compliance-specific tools
        self._register_compliance_tools()

        # Audit trail
        self.audit_trail: List[Dict[str, Any]] = []

        logger.info(f"Compliance Agent {agent_id} initialized")

    def _load_default_rules(self) -> Dict[str, RegulatoryRule]:
        """Load default regulatory rules."""
        from datetime import date

        rules = {}

        # Position limit rule
        rules["position_limit_rule"] = RegulatoryRule(
            rule_id="position_limit_001",
            name="Position Concentration Limit",
            description="Limit position size to 10% of portfolio value",
            rule_type=RuleType.POSITION_LIMIT,
            regulation="MiFID II / EMIR",
            jurisdiction="EU",
            condition={"metric": "position_concentration", "operator": ">"},
            threshold=Decimal("0.10"),
            severity="high",
            action_on_violation="block_and_alert",
            effective_date=date.today(),
            created_by="system",
        )

        # Short selling rule
        rules["short_selling_rule"] = RegulatoryRule(
            rule_id="short_selling_001",
            name="Short Selling Disclosure",
            description="Require disclosure for significant short positions",
            rule_type=RuleType.SHORT_SELLING,
            regulation="SEC Regulation SHO",
            jurisdiction="US",
            condition={
                "metric": "short_position",
                "operator": ">",
                "threshold_pct": 0.05,
            },
            threshold=Decimal("0.05"),
            severity="medium",
            action_on_violation="require_approval",
            effective_date=date.today(),
            created_by="system",
        )

        # Wash sale rule
        rules["wash_sale_rule"] = RegulatoryRule(
            rule_id="wash_sale_001",
            name="Wash Sale Prevention",
            description="Prevent wash sales within 30 days",
            rule_type=RuleType.WASH_SALE,
            regulation="IRS Wash Sale Rule",
            jurisdiction="US",
            condition={"time_window_days": 30, "same_security": True},
            severity="high",
            action_on_violation="block",
            effective_date=date.today(),
            created_by="system",
        )

        # Insider trading rule
        rules["insider_trading_rule"] = RegulatoryRule(
            rule_id="insider_trading_001",
            name="Insider Trading Prevention",
            description="Monitor for trading around material news",
            rule_type=RuleType.INSIDER_TRADING,
            regulation="SEC Rule 10b-5",
            jurisdiction="US",
            condition={"monitor_news_correlation": True, "threshold_confidence": 0.7},
            severity="critical",
            action_on_violation="block_and_report",
            effective_date=date.today(),
            created_by="system",
        )

        return rules

    def _register_compliance_tools(self):
        """Register compliance-specific tools."""
        compliance_tools = {
            "check_regulatory_rules": self._check_regulatory_rules,
            "screen_against_watchlists": self._screen_against_watchlists,
            "detect_market_abuse": self._detect_market_abuse,
            "validate_kyc": self._validate_kyc,
            "check_aml": self._check_aml,
            "generate_compliance_report": self._generate_compliance_report,
            "log_audit_trail": self._log_audit_trail,
        }

        self.tools.update(compliance_tools)

    async def _handle_check_compliance(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle compliance check request."""
        start_time = datetime.now()

        try:
            entity_type = content.get("entity_type", "order")
            entity_data = content.get("entity_data", {})
            context_data = content.get("context", {})

            logger.info(f"Checking compliance for {entity_type}")

            if entity_type == "order":
                result = await self._check_order_compliance(entity_data, context_data)
            elif entity_type == "portfolio":
                result = await self._check_portfolio_compliance(
                    entity_data, context_data
                )
            elif entity_type == "trade":
                result = await self._check_trade_surveillance(entity_data, context_data)
            elif entity_type == "customer":
                result = await self._check_customer_compliance(
                    entity_data, context_data
                )
            else:
                return {
                    "error": f"Unknown entity type: {entity_type}",
                    "confidence": 0.0,
                }

            # Calculate check duration
            result.check_duration = (datetime.now() - start_time).total_seconds()

            # Log to audit trail
            await self._log_audit_trail_entry(result)

            return {
                "success": True,
                "compliance_check": result.dict(),
                "confidence": result.confidence,
                "timestamp": datetime.now().isoformat(),
            }

        except Exception as e:
            logger.error(f"Compliance check failed: {str(e)}")
            return {
                "error": str(e),
                "confidence": 0.0,
                "timestamp": datetime.now().isoformat(),
            }

    async def _check_order_compliance(
        self, order_data: Dict[str, Any], context: Dict[str, Any]
    ) -> ComplianceCheckResult:
        """Check order compliance with regulations."""
        try:
            order = Order(**order_data) if isinstance(order_data, dict) else order_data
            portfolio_data = context.get("portfolio", {})

            # Initialize result
            result = ComplianceCheckResult(
                entity_type="order", entity_id=order.order_id
            )

            violations = []
            warnings = []
            rules_checked = []
            rules_passed = []
            rules_failed = []
            rules_warning = []

            # Check each applicable rule
            for rule_id, rule in self.rules.items():
                if not self._is_rule_applicable(rule, "order", order, portfolio_data):
                    continue

                rules_checked.append(rule_id)

                # Perform rule check
                rule_result = await self._check_single_rule(rule, order, portfolio_data)

                if rule_result["status"] == "violation":
                    rules_failed.append(rule_id)
                    violations.append(
                        {
                            "rule_id": rule_id,
                            "rule_name": rule.name,
                            "violation_details": rule_result["details"],
                            "severity": rule.severity,
                        }
                    )
                elif rule_result["status"] == "warning":
                    rules_warning.append(rule_id)
                    warnings.append(
                        {
                            "rule_id": rule_id,
                            "rule_name": rule.name,
                            "warning_details": rule_result["details"],
                        }
                    )
                else:
                    rules_passed.append(rule_id)

            # Check against watchlists
            watchlist_result = await self._screen_order_against_watchlists(
                order, context
            )
            if watchlist_result["matches"]:
                rules_failed.append("watchlist_screening")
                violations.append(
                    {
                        "rule_id": "watchlist_screening",
                        "rule_name": "Watchlist Screening",
                        "violation_details": watchlist_result["details"],
                        "severity": "critical",
                    }
                )

            # Determine overall status
            if violations:
                critical_violations = [
                    v for v in violations if v["severity"] == "critical"
                ]
                if critical_violations:
                    result.overall_status = ComplianceStatus.FAILED
                    result.requires_manual_review = True
                else:
                    result.overall_status = ComplianceStatus.WARNING
                    result.requires_manual_review = len(violations) > 0
            elif warnings:
                result.overall_status = ComplianceStatus.WARNING
            else:
                result.overall_status = ComplianceStatus.PASSED

            result.is_compliant = result.overall_status in [
                ComplianceStatus.PASSED,
                ComplianceStatus.WARNING,
            ]

            # Update result
            result.rules_checked = rules_checked
            result.rules_passed = rules_passed
            result.rules_failed = rules_failed
            result.rules_warning = rules_warning
            result.violations = violations
            result.warnings = warnings

            # Generate recommendations
            result.recommendations = self._generate_order_recommendations(
                violations, warnings
            )
            result.required_actions = self._generate_required_actions(
                violations, rule_result.get("actions", [])
            )

            return result

        except Exception as e:
            logger.error(f"Order compliance check failed: {str(e)}")
            return ComplianceCheckResult(
                entity_type="order",
                entity_id=(
                    order_data.get("order_id")
                    if isinstance(order_data, dict)
                    else "unknown"
                ),
                overall_status=ComplianceStatus.EXCEPTION,
                is_compliant=False,
                requires_manual_review=True,
                recommendations=["Compliance check failed - manual review required"],
                warnings=[f"Check error: {str(e)}"],
                confidence=0.0,
            )

    async def _check_portfolio_compliance(
        self, portfolio_data: Dict[str, Any], context: Dict[str, Any]
    ) -> ComplianceCheckResult:
        """Check portfolio compliance with regulations."""
        try:
            portfolio = (
                Portfolio(**portfolio_data)
                if isinstance(portfolio_data, dict)
                else portfolio_data
            )
            positions = context.get("positions", [])

            result = ComplianceCheckResult(
                entity_type="portfolio", entity_id=portfolio.portfolio_id
            )

            violations = []
            warnings = []
            rules_checked = []
            rules_passed = []
            rules_failed = []
            rules_warning = []

            # Check position concentration
            position_values = []
            for pos_data in positions:
                position = (
                    Position(**pos_data) if isinstance(pos_data, dict) else pos_data
                )
                position_values.append(float(position.market_value))

            total_value = float(portfolio.total_value)
            if total_value > 0:
                concentrations = [v / total_value for v in position_values]
                max_concentration = max(concentrations) if concentrations else 0.0

                # Check against position limit rule
                position_rule = self.rules.get("position_limit_rule")
                if position_rule and max_concentration > float(position_rule.threshold):
                    rules_checked.append("position_limit_rule")
                    rules_failed.append("position_limit_rule")
                    violations.append(
                        {
                            "rule_id": "position_limit_rule",
                            "rule_name": position_rule.name,
                            "violation_details": f"Maximum position concentration: {max_concentration:.1%} exceeds {float(position_rule.threshold):.1%}",
                            "severity": position_rule.severity,
                        }
                    )
                elif position_rule:
                    rules_checked.append("position_limit_rule")
                    rules_passed.append("position_limit_rule")

            # Check short positions
            short_positions = []
            for pos_data in positions:
                position = (
                    Position(**pos_data) if isinstance(pos_data, dict) else pos_data
                )
                if position.quantity < 0:
                    short_positions.append(position)

            if short_positions:
                short_rule = self.rules.get("short_selling_rule")
                if short_rule:
                    rules_checked.append("short_selling_rule")
                    # Check if any short position exceeds threshold
                    for position in short_positions:
                        position_pct = abs(float(position.market_value)) / total_value
                        if position_pct > float(short_rule.threshold):
                            rules_warning.append("short_selling_rule")
                            warnings.append(
                                {
                                    "rule_id": "short_selling_rule",
                                    "rule_name": short_rule.name,
                                    "warning_details": f"Short position {position.symbol}: {position_pct:.1%} exceeds {float(short_rule.threshold):.1%} - disclosure may be required",
                                }
                            )
                        else:
                            rules_passed.append("short_selling_rule")

            # Determine overall status
            if violations:
                result.overall_status = ComplianceStatus.FAILED
                result.requires_manual_review = True
            elif warnings:
                result.overall_status = ComplianceStatus.WARNING
                result.requires_manual_review = (
                    len(warnings) > 2
                )  # Manual review for multiple warnings
            else:
                result.overall_status = ComplianceStatus.PASSED

            result.is_compliant = result.overall_status in [
                ComplianceStatus.PASSED,
                ComplianceStatus.WARNING,
            ]

            # Update result
            result.rules_checked = rules_checked
            result.rules_passed = rules_passed
            result.rules_failed = rules_failed
            result.rules_warning = rules_warning
            result.violations = violations
            result.warnings = warnings

            # Generate recommendations
            result.recommendations = self._generate_portfolio_recommendations(
                violations, warnings, portfolio
            )

            return result

        except Exception as e:
            logger.error(f"Portfolio compliance check failed: {str(e)}")
            return ComplianceCheckResult(
                entity_type="portfolio",
                entity_id=(
                    portfolio_data.get("portfolio_id")
                    if isinstance(portfolio_data, dict)
                    else "unknown"
                ),
                overall_status=ComplianceStatus.EXCEPTION,
                is_compliant=False,
                requires_manual_review=True,
                recommendations=[
                    "Portfolio compliance check failed - manual review required"
                ],
                warnings=[f"Check error: {str(e)}"],
                confidence=0.0,
            )

    async def _check_trade_surveillance(
        self, trade_data: Dict[str, Any], context: Dict[str, Any]
    ) -> ComplianceCheckResult:
        """Check trades for market abuse patterns."""
        try:
            result = ComplianceCheckResult(
                entity_type="trade", entity_id=trade_data.get("trade_id", "unknown")
            )

            # Check for suspicious patterns
            suspicious_patterns = await self._detect_suspicious_patterns(
                trade_data, context
            )

            if suspicious_patterns:
                result.overall_status = ComplianceStatus.FAILED
                result.is_compliant = False
                result.requires_manual_review = True
                result.violations = suspicious_patterns
                result.recommendations = [
                    "Trade flagged for suspicious activity - manual review required"
                ]

                # Generate surveillance alert
                alert = await self._generate_surveillance_alert(
                    trade_data, suspicious_patterns
                )
                result.warnings = [f"Surveillance alert generated: {alert.alert_type}"]
            else:
                result.overall_status = ComplianceStatus.PASSED
                result.is_compliant = True
                result.recommendations = ["No suspicious activity detected"]

            return result

        except Exception as e:
            logger.error(f"Trade surveillance check failed: {str(e)}")
            return ComplianceCheckResult(
                entity_type="trade",
                entity_id=trade_data.get("trade_id", "unknown"),
                overall_status=ComplianceStatus.EXCEPTION,
                is_compliant=False,
                requires_manual_review=True,
                recommendations=["Surveillance check failed - manual review required"],
                warnings=[f"Check error: {str(e)}"],
                confidence=0.0,
            )

    async def _check_customer_compliance(
        self, customer_data: Dict[str, Any], context: Dict[str, Any]
    ) -> ComplianceCheckResult:
        """Check customer for KYC/AML compliance."""
        try:
            customer_id = customer_data.get("customer_id", "unknown")

            result = ComplianceCheckResult(
                entity_type="customer", entity_id=customer_id
            )

            # Perform KYC check
            kyc_result = await self._validate_kyc(customer_data)

            # Perform AML check
            aml_result = await self._check_aml(customer_data)

            violations = []
            warnings = []

            if not kyc_result.get("valid", False):
                violations.append(
                    {
                        "rule_id": "kyc_validation",
                        "rule_name": "Know Your Customer",
                        "violation_details": kyc_result.get(
                            "issues", ["KYC validation failed"]
                        ),
                        "severity": "high",
                    }
                )

            if aml_result.get("suspicious", False):
                violations.append(
                    {
                        "rule_id": "aml_screening",
                        "rule_name": "Anti-Money Laundering",
                        "violation_details": aml_result.get(
                            "red_flags", ["AML screening failed"]
                        ),
                        "severity": "critical",
                    }
                )

            if violations:
                result.overall_status = ComplianceStatus.FAILED
                result.is_compliant = False
                result.requires_manual_review = True
                result.violations = violations
                result.recommendations = [
                    "Customer failed compliance checks - account restriction recommended"
                ]
            else:
                result.overall_status = ComplianceStatus.PASSED
                result.is_compliant = True
                result.recommendations = ["Customer passed all compliance checks"]

            return result

        except Exception as e:
            logger.error(f"Customer compliance check failed: {str(e)}")
            return ComplianceCheckResult(
                entity_type="customer",
                entity_id=customer_data.get("customer_id", "unknown"),
                overall_status=ComplianceStatus.EXCEPTION,
                is_compliant=False,
                requires_manual_review=True,
                recommendations=[
                    "Customer compliance check failed - manual review required"
                ],
                warnings=[f"Check error: {str(e)}"],
                confidence=0.0,
            )

    def _is_rule_applicable(
        self,
        rule: RegulatoryRule,
        entity_type: str,
        entity_data: Any,
        context: Dict[str, Any],
    ) -> bool:
        """Check if a rule is applicable to the entity."""
        # Check entity type
        if entity_type == "order" and rule.rule_type in [
            RuleType.POSITION_LIMIT,
            RuleType.SHORT_SELLING,
            RuleType.WASH_SALE,
            RuleType.MARKET_MANIPULATION,
        ]:
            return True
        elif entity_type == "portfolio" and rule.rule_type in [
            RuleType.POSITION_LIMIT,
            RuleType.CONCENTRATION_LIMIT,
            RuleType.LEVERAGE_LIMIT,
        ]:
            return True

        # Check applicability based on rule configuration
        if rule.applies_to:
            entity_id = (
                getattr(entity_data, "portfolio_id", None)
                or getattr(entity_data, "account_id", None)
                or entity_data.get("portfolio_id")
                or entity_data.get("account_id")
            )

            if entity_id and entity_id not in rule.applies_to:
                return False

        return True

    async def _check_single_rule(
        self, rule: RegulatoryRule, order: Order, portfolio_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check a single rule against an order."""
        try:
            rule_type = rule.rule_type

            if rule_type == RuleType.POSITION_LIMIT:
                return await self._check_position_limit_rule(
                    rule, order, portfolio_data
                )
            elif rule_type == RuleType.SHORT_SELLING:
                return await self._check_short_selling_rule(rule, order, portfolio_data)
            elif rule_type == RuleType.WASH_SALE:
                return await self._check_wash_sale_rule(rule, order, portfolio_data)
            elif rule_type == RuleType.INSIDER_TRADING:
                return await self._check_insider_trading_rule(
                    rule, order, portfolio_data
                )
            elif rule_type == RuleType.MARKET_MANIPULATION:
                return await self._check_market_manipulation_rule(
                    rule, order, portfolio_data
                )
            else:
                return {
                    "status": "passed",
                    "details": f"Rule type {rule_type} not implemented",
                    "actions": [],
                }

        except Exception as e:
            logger.error(f"Rule check failed for {rule.rule_id}: {str(e)}")
            return {
                "status": "error",
                "details": f"Rule check error: {str(e)}",
                "actions": ["manual_review"],
            }

    async def _check_position_limit_rule(
        self, rule: RegulatoryRule, order: Order, portfolio_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check position limit rule."""
        try:
            portfolio = (
                Portfolio(**portfolio_data)
                if isinstance(portfolio_data, dict)
                else portfolio_data
            )
            positions = portfolio_data.get("positions", [])

            # Calculate current position for the symbol
            current_position_value = 0.0
            for pos_data in positions:
                position = (
                    Position(**pos_data) if isinstance(pos_data, dict) else pos_data
                )
                if position.symbol == order.symbol:
                    current_position_value = float(position.market_value)
                    break

            # Calculate order impact
            order_notional = float(order.calculate_notional())

            if order.side in ["buy", "cover"]:
                new_position_value = current_position_value + order_notional
            else:  # sell, short
                new_position_value = current_position_value - order_notional

            # Calculate concentration
            portfolio_value = float(portfolio.total_value)
            if portfolio_value > 0:
                new_concentration = abs(new_position_value) / portfolio_value
                threshold = float(rule.threshold)

                if new_concentration > threshold:
                    return {
                        "status": "violation",
                        "details": f"Position concentration would be {new_concentration:.1%} (limit: {threshold:.1%})",
                        "actions": ["block_order", "alert_compliance"],
                    }

            return {
                "status": "passed",
                "details": "Position within limits",
                "actions": [],
            }

        except Exception as e:
            return {
                "status": "error",
                "details": f"Position limit check error: {str(e)}",
                "actions": ["manual_review"],
            }

    async def _check_short_selling_rule(
        self, rule: RegulatoryRule, order: Order, portfolio_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check short selling rule."""
        try:
            if order.side != "short":
                return {
                    "status": "passed",
                    "details": "Not a short sale",
                    "actions": [],
                }

            portfolio = (
                Portfolio(**portfolio_data)
                if isinstance(portfolio_data, dict)
                else portfolio_data
            )

            # Calculate short position percentage
            order_notional = float(order.calculate_notional())
            portfolio_value = float(portfolio.total_value)

            if portfolio_value > 0:
                short_pct = order_notional / portfolio_value
                threshold = float(rule.threshold)

                if short_pct > threshold:
                    return {
                        "status": "warning",
                        "details": f"Short position {short_pct:.1%} exceeds disclosure threshold {threshold:.1%}",
                        "actions": ["require_approval", "flag_for_reporting"],
                    }

            return {
                "status": "passed",
                "details": "Short sale within limits",
                "actions": [],
            }

        except Exception as e:
            return {
                "status": "error",
                "details": f"Short selling check error: {str(e)}",
                "actions": ["manual_review"],
            }

    async def _check_wash_sale_rule(
        self, rule: RegulatoryRule, order: Order, portfolio_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check wash sale rule."""
        try:
            # This would check recent trades for the same security
            # For now, provide basic implementation

            recent_trades = portfolio_data.get("recent_trades", [])
            symbol = order.symbol

            # Check for recent loss trades in the same symbol
            wash_sale_detected = False
            wash_details = []

            for trade in recent_trades:
                trade_symbol = trade.get("symbol")
                trade_time = trade.get("timestamp")
                trade_side = trade.get("side")
                trade_pnl = trade.get("pnl", 0)

                if (
                    trade_symbol == symbol
                    and trade_side != order.side  # Opposite side
                    and trade_pnl < 0
                ):  # Loss trade
                    # Check if within wash sale window (30 days)
                    trade_date = (
                        datetime.fromisoformat(trade_time)
                        if isinstance(trade_time, str)
                        else trade_time
                    )
                    days_diff = (datetime.now() - trade_date).days

                    if days_diff <= 30:
                        wash_sale_detected = True
                        wash_details.append(f"Loss trade {days_diff} days ago")

            if wash_sale_detected:
                return {
                    "status": "violation",
                    "details": f"Potential wash sale detected: {', '.join(wash_details)}",
                    "actions": ["block_order", "alert_tax_department"],
                }

            return {
                "status": "passed",
                "details": "No wash sale detected",
                "actions": [],
            }

        except Exception as e:
            return {
                "status": "error",
                "details": f"Wash sale check error: {str(e)}",
                "actions": ["manual_review"],
            }

    async def _check_insider_trading_rule(
        self, rule: RegulatoryRule, order: Order, portfolio_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check insider trading rule."""
        try:
            # This would integrate with news and insider trading databases
            # For now, provide simulated check

            symbol = order.symbol
            recent_news = portfolio_data.get("recent_news", {}).get(symbol, [])

            if recent_news:
                # Check if there's material news around the trade time
                material_news = [n for n in recent_news if n.get("material", False)]

                if material_news:
                    return {
                        "status": "warning",
                        "details": f"Trade around material news: {len(material_news)} news items",
                        "actions": ["require_approval", "flag_for_surveillance"],
                    }

            return {
                "status": "passed",
                "details": "No insider trading concerns detected",
                "actions": [],
            }

        except Exception as e:
            return {
                "status": "error",
                "details": f"Insider trading check error: {str(e)}",
                "actions": ["manual_review"],
            }

    async def _check_market_manipulation_rule(
        self, rule: RegulatoryRule, order: Order, portfolio_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check market manipulation rule."""
        try:
            # Check for spoofing/layering patterns
            order_size = float(order.quantity)
            order_price = float(order.price) if order.price else 0

            # Simple spoofing detection based on order size
            # In production, this would analyze order book patterns

            avg_trade_size = portfolio_data.get("avg_trade_size", 100)

            if order_size > avg_trade_size * 10:  # 10x average size
                return {
                    "status": "warning",
                    "details": f"Large order size ({order_size}) may impact market",
                    "actions": ["require_approval", "monitor_execution"],
                }

            return {
                "status": "passed",
                "details": "No market manipulation concerns",
                "actions": [],
            }

        except Exception as e:
            return {
                "status": "error",
                "details": f"Market manipulation check error: {str(e)}",
                "actions": ["manual_review"],
            }

    async def _screen_order_against_watchlists(
        self, order: Order, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Screen order against watchlists."""
        try:
            matches = []
            details = []

            # Check beneficiary name against sanctions list
            beneficiary_info = context.get("beneficiary", {})
            beneficiary_name = beneficiary_info.get("name", "").upper()

            for sanctioned_name in self.watchlists["sanctions"]:
                if sanctioned_name in beneficiary_name:
                    matches.append(f"sanctions:{sanctioned_name}")
                    details.append(
                        f"Beneficiary matches sanctions list: {sanctioned_name}"
                    )

            # Check for high-risk countries
            beneficiary_country = beneficiary_info.get("country", "").upper()
            if beneficiary_country in self.watchlists["high_risk_countries"]:
                matches.append(f"high_risk_country:{beneficiary_country}")
                details.append(
                    f"Beneficiary country is high-risk: {beneficiary_country}"
                )

            return {
                "matches": matches,
                "details": details,
                "is_clear": len(matches) == 0,
            }

        except Exception as e:
            return {
                "matches": [],
                "details": [f"Screening error: {str(e)}"],
                "is_clear": False,
                "error": str(e),
            }

    async def _detect_suspicious_patterns(
        self, trade_data: Dict[str, Any], context: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Detect suspicious trading patterns."""
        patterns = []

        try:
            symbol = trade_data.get("symbol")
            price = trade_data.get("price", 0)
            volume = trade_data.get("volume", 0)
            timestamp = trade_data.get("timestamp")

            # Get historical trades for pattern detection
            historical_trades = context.get("historical_trades", {}).get(symbol, [])

            if len(historical_trades) >= 10:
                # Check for wash trading pattern
                wash_pattern = self._detect_wash_trading_pattern(historical_trades)
                if wash_pattern["detected"]:
                    patterns.append(
                        {
                            "pattern": "wash_trading",
                            "confidence": wash_pattern["confidence"],
                            "details": wash_pattern["details"],
                        }
                    )

                # Check for spoofing pattern
                spoof_pattern = self._detect_spoofing_pattern(historical_trades)
                if spoof_pattern["detected"]:
                    patterns.append(
                        {
                            "pattern": "spoofing",
                            "confidence": spoof_pattern["confidence"],
                            "details": spoof_pattern["details"],
                        }
                    )

            return patterns

        except Exception as e:
            logger.error(f"Pattern detection failed: {str(e)}")
            return patterns

    def _detect_wash_trading_pattern(
        self, trades: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Detect wash trading pattern."""
        # Simple correlation-based detection
        buy_volumes = [t["volume"] for t in trades if t.get("side") in ["buy", "cover"]]
        sell_volumes = [
            t["volume"] for t in trades if t.get("side") in ["sell", "short"]
        ]

        if len(buy_volumes) > 5 and len(sell_volumes) > 5:
            # Calculate correlation (simplified)
            avg_buy = (
                np.mean(buy_volumes[-5:])
                if len(buy_volumes) >= 5
                else np.mean(buy_volumes)
            )
            avg_sell = (
                np.mean(sell_volumes[-5:])
                if len(sell_volumes) >= 5
                else np.mean(sell_volumes)
            )

            correlation = (
                min(avg_buy, avg_sell) / max(avg_buy, avg_sell)
                if max(avg_buy, avg_sell) > 0
                else 0
            )

            if correlation > self.surveillance_patterns["wash_trading"]["threshold"]:
                return {
                    "detected": True,
                    "confidence": correlation,
                    "details": f"High volume correlation between buys and sells: {correlation:.2f}",
                }

        return {"detected": False, "confidence": 0.0, "details": ""}

    def _detect_spoofing_pattern(self, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Detect spoofing pattern."""
        # Check for high cancellation rate
        total_orders = len(trades)
        cancelled_orders = len([t for t in trades if t.get("status") == "cancelled"])

        if total_orders > 0:
            cancellation_rate = cancelled_orders / total_orders

            if (
                cancellation_rate
                > self.surveillance_patterns["spoofing"]["cancellation_rate_threshold"]
            ):
                return {
                    "detected": True,
                    "confidence": cancellation_rate,
                    "details": f"High order cancellation rate: {cancellation_rate:.1%}",
                }

        return {"detected": False, "confidence": 0.0, "details": ""}

    async def _generate_surveillance_alert(
        self, trade_data: Dict[str, Any], patterns: List[Dict[str, Any]]
    ) -> TradeSurveillanceAlert:
        """Generate a surveillance alert."""
        alert = TradeSurveillanceAlert(
            alert_type=patterns[0]["pattern"] if patterns else "suspicious_activity",
            severity="high" if patterns else "medium",
            confidence_score=patterns[0]["confidence"] if patterns else 0.5,
            symbols=[trade_data.get("symbol", "unknown")],
            pattern_description="; ".join([p["details"] for p in patterns]),
            detected_pattern={"patterns": patterns},
            supporting_data=[{"trade": trade_data, "patterns": patterns}],
            is_reportable=len(patterns) > 0,
        )

        return alert

    def _generate_order_recommendations(
        self, violations: List[Dict[str, Any]], warnings: List[Dict[str, Any]]
    ) -> List[str]:
        """Generate order compliance recommendations."""
        recommendations = []

        if violations:
            critical_violations = [v for v in violations if v["severity"] == "critical"]
            if critical_violations:
                recommendations.append("ORDER BLOCKED: Critical compliance violations")
            else:
                recommendations.append(
                    "Order has compliance violations - review required"
                )

        if warnings:
            recommendations.append(f"Order has {len(warnings)} compliance warning(s)")

        if not violations and not warnings:
            recommendations.append("Order complies with all checked regulations")

        return recommendations

    def _generate_portfolio_recommendations(
        self,
        violations: List[Dict[str, Any]],
        warnings: List[Dict[str, Any]],
        portfolio: Portfolio,
    ) -> List[str]:
        """Generate portfolio compliance recommendations."""
        recommendations = []

        if violations:
            recommendations.append(
                "Portfolio has compliance violations - immediate action required"
            )

            for violation in violations:
                if violation["rule_id"] == "position_limit_rule":
                    recommendations.append(
                        "Reduce concentrated positions to meet regulatory limits"
                    )

        if warnings:
            recommendations.append(
                f"Portfolio has {len(warnings)} compliance warning(s)"
            )

            for warning in warnings:
                if warning["rule_id"] == "short_selling_rule":
                    recommendations.append("Consider short position disclosures")

        if not violations and not warnings:
            recommendations.append("Portfolio complies with all checked regulations")

        return recommendations

    def _generate_required_actions(
        self, violations: List[Dict[str, Any]], rule_actions: List[str]
    ) -> List[str]:
        """Generate required compliance actions."""
        actions = []

        for violation in violations:
            if violation["severity"] == "critical":
                actions.append("BLOCK_TRANSACTION")
                actions.append("ALERT_COMPLIANCE_OFFICER")
                actions.append("LOG_FOR_REGULATORY_REPORTING")
            elif violation["severity"] == "high":
                actions.append("REQUIRE_MANUAL_APPROVAL")
                actions.append("FLAG_FOR_REVIEW")

        actions.extend(rule_actions)

        return list(set(actions))  # Remove duplicates

    async def _log_audit_trail_entry(self, result: ComplianceCheckResult) -> None:
        """Log compliance check to audit trail."""
        audit_entry = {
            "timestamp": datetime.now().isoformat(),
            "agent_id": self.agent_id,
            "entity_type": result.entity_type,
            "entity_id": result.entity_id,
            "status": result.overall_status.value,
            "violations": result.violations,
            "warnings": result.warnings,
            "check_duration": result.check_duration,
        }

        self.audit_trail.append(audit_entry)

        # Keep only last 1000 entries
        if len(self.audit_trail) > 1000:
            self.audit_trail = self.audit_trail[-1000:]

    # Tool implementations
    async def _check_regulatory_rules(
        self,
        entity_type: str,
        entity_data: Dict[str, Any],
        context: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """Check entity against regulatory rules."""
        try:
            if entity_type == "order":
                result = await self._check_order_compliance(entity_data, context or {})
            elif entity_type == "portfolio":
                result = await self._check_portfolio_compliance(
                    entity_data, context or {}
                )
            else:
                return {
                    "success": False,
                    "error": f"Unsupported entity type: {entity_type}",
                }

            return {
                "success": True,
                "is_compliant": result.is_compliant,
                "status": result.overall_status.value,
                "violations": result.violations,
                "warnings": result.warnings,
                "requires_review": result.requires_manual_review,
            }

        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _screen_against_watchlists(
        self,
        entity_name: str,
        entity_country: str = None,
        entity_type: str = "individual",
    ) -> Dict[str, Any]:
        """Screen entity against watchlists."""
        try:
            matches = []
            details = []

            # Screen against sanctions list
            entity_name_upper = entity_name.upper()
            for sanctioned_name in self.watchlists["sanctions"]:
                if sanctioned_name in entity_name_upper:
                    matches.append(f"sanctions:{sanctioned_name}")
                    details.append(f"Matches sanctions list: {sanctioned_name}")

            # Screen against PEP list
            for pep_name in self.watchlists["pep"]:
                if pep_name in entity_name_upper:
                    matches.append(f"pep:{pep_name}")
                    details.append(f"Matches PEP list: {pep_name}")

            # Screen against high-risk countries
            if (
                entity_country
                and entity_country.upper() in self.watchlists["high_risk_countries"]
            ):
                matches.append(f"high_risk_country:{entity_country}")
                details.append(f"From high-risk country: {entity_country}")

            return {
                "success": True,
                "matches": matches,
                "details": details,
                "is_clear": len(matches) == 0,
                "screening_date": datetime.now().isoformat(),
            }

        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _detect_market_abuse(
        self, trade_data: List[Dict[str, Any]], symbol: str
    ) -> Dict[str, Any]:
        """Detect market abuse patterns in trades."""
        try:
            patterns = await self._detect_suspicious_patterns(
                {"symbol": symbol}, {"historical_trades": {symbol: trade_data}}
            )

            return {
                "success": True,
                "patterns_detected": [p["pattern"] for p in patterns],
                "details": patterns,
                "requires_investigation": len(patterns) > 0,
            }

        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _validate_kyc(self, customer_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate KYC information."""
        try:
            issues = []

            # Check required fields
            required_fields = [
                "name",
                "date_of_birth",
                "address",
                "identification_number",
            ]
            for field in required_fields:
                if field not in customer_data or not customer_data[field]:
                    issues.append(f"Missing {field}")

            # Validate identification number format
            id_number = customer_data.get("identification_number", "")
            if id_number and not re.match(r"^[A-Z0-9]{6,20}$", id_number):
                issues.append("Invalid identification number format")

            # Check address validity
            address = customer_data.get("address", {})
            if (
                not address.get("street")
                or not address.get("city")
                or not address.get("country")
            ):
                issues.append("Incomplete address")

            return {
                "success": True,
                "valid": len(issues) == 0,
                "issues": issues,
                "kyc_level": "standard" if len(issues) == 0 else "incomplete",
            }

        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _check_aml(self, customer_data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform AML screening."""
        try:
            red_flags = []

            # Check for high-risk indicators
            country = customer_data.get("country", "").upper()
            if country in self.watchlists["high_risk_countries"]:
                red_flags.append(f"High-risk country: {country}")

            # Check occupation
            occupation = customer_data.get("occupation", "").lower()
            high_risk_occupations = ["politician", "government", "cash_business"]
            if any(occ in occupation for occ in high_risk_occupations):
                red_flags.append(f"High-risk occupation: {occupation}")

            # Check transaction patterns (simplified)
            transaction_history = customer_data.get("transaction_history", [])
            if transaction_history:
                total_amount = sum(t.get("amount", 0) for t in transaction_history)
                if total_amount > 1000000:  # $1M threshold
                    red_flags.append(f"High transaction volume: ${total_amount:,.2f}")

            return {
                "success": True,
                "suspicious": len(red_flags) > 0,
                "red_flags": red_flags,
                "risk_level": (
                    "high"
                    if len(red_flags) > 2
                    else "medium"
                    if len(red_flags) > 0
                    else "low"
                ),
            }

        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _generate_compliance_report(
        self, period_start: datetime, period_end: datetime, entity_id: str = None
    ) -> Dict[str, Any]:
        """Generate compliance report for a period."""
        try:
            # Filter audit trail for period
            period_entries = [
                e
                for e in self.audit_trail
                if period_start <= datetime.fromisoformat(e["timestamp"]) <= period_end
                and (entity_id is None or e["entity_id"] == entity_id)
            ]

            # Calculate statistics
            total_checks = len(period_entries)
            passed_checks = len([e for e in period_entries if e["status"] == "passed"])
            failed_checks = len([e for e in period_entries if e["status"] == "failed"])
            warning_checks = len(
                [e for e in period_entries if e["status"] == "warning"]
            )

            # Extract violations
            all_violations = []
            for entry in period_entries:
                all_violations.extend(entry.get("violations", []))

            # Group by entity type
            entity_stats = {}
            for entry in period_entries:
                entity_type = entry["entity_type"]
                if entity_type not in entity_stats:
                    entity_stats[entity_type] = {"total": 0, "passed": 0, "failed": 0}

                entity_stats[entity_type]["total"] += 1
                if entry["status"] == "passed":
                    entity_stats[entity_type]["passed"] += 1
                elif entry["status"] == "failed":
                    entity_stats[entity_type]["failed"] += 1

            return {
                "success": True,
                "report_period": {
                    "start": period_start.isoformat(),
                    "end": period_end.isoformat(),
                },
                "statistics": {
                    "total_checks": total_checks,
                    "passed_checks": passed_checks,
                    "failed_checks": failed_checks,
                    "warning_checks": warning_checks,
                    "compliance_rate": (
                        passed_checks / total_checks if total_checks > 0 else 0
                    ),
                },
                "entity_statistics": entity_stats,
                "violations_summary": all_violations,
                "report_generated": datetime.now().isoformat(),
            }

        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _log_audit_trail(
        self, event_type: str, entity_type: str, entity_id: str, details: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Log an entry to the audit trail."""
        try:
            entry = {
                "timestamp": datetime.now().isoformat(),
                "event_type": event_type,
                "entity_type": entity_type,
                "entity_id": entity_id,
                "details": details,
                "agent_id": self.agent_id,
            }

            self.audit_trail.append(entry)

            # Keep only last 1000 entries
            if len(self.audit_trail) > 1000:
                self.audit_trail = self.audit_trail[-1000:]

            return {
                "success": True,
                "entry_id": f"audit_{len(self.audit_trail)}",
                "timestamp": entry["timestamp"],
            }

        except Exception as e:
            return {"success": False, "error": str(e)}
