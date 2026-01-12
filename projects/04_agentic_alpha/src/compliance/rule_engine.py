# projects/04_agentic_alpha/src/compliance/rule_engine.py
"""
Compliance Rule Engine for enforcing trading regulations and rules
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import re
import json
from pydantic import BaseModel, Field, validator
import asyncio


class RuleType(str, Enum):
    """Types of compliance rules"""

    RISK_LIMIT = "risk_limit"
    CONCENTRATION = "concentration"
    REPORTING = "reporting"
    MARKET_ABUSE = "market_abuse"
    INSIDER_TRADING = "insider_trading"
    SANCTIONS = "sanctions"
    AML = "aml"  # Anti-Money Laundering
    KYC = "kyc"  # Know Your Customer
    BEST_EXECUTION = "best_execution"
    TRADE_REPORTING = "trade_reporting"


class RuleSeverity(str, Enum):
    """Rule severity levels"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RuleCondition(BaseModel):
    """Condition for rule evaluation"""

    field: str
    operator: str  # "eq", "gt", "lt", "gte", "lte", "in", "contains", "regex"
    value: Any
    logic: str = "AND"  # "AND", "OR"


class ComplianceRule(BaseModel):
    """Compliance rule definition"""

    rule_id: str
    name: str
    description: str
    rule_type: RuleType
    severity: RuleSeverity
    conditions: List[RuleCondition]
    action: str  # "block", "warn", "require_approval", "report"
    jurisdiction: List[str]  # ["US", "EU", "UK", "HK", "SG"]
    effective_date: datetime
    expiration_date: Optional[datetime] = None
    priority: int = Field(default=1, ge=1, le=10)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RuleEvaluationResult(BaseModel):
    """Result of rule evaluation"""

    rule_id: str
    triggered: bool
    conditions_met: List[RuleCondition]
    conditions_failed: List[RuleCondition]
    message: str
    severity: RuleSeverity
    action: str
    timestamp: datetime = Field(default_factory=datetime.now)
    data_snapshot: Dict[str, Any] = Field(default_factory=dict)


class ComplianceRuleEngine:
    """
    Engine for evaluating compliance rules against trading activities
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Rule storage
        self.rules: Dict[str, ComplianceRule] = {}
        self.rule_groups: Dict[str, List[str]] = {}

        # Rule cache for performance
        self.rule_cache: Dict[str, Tuple[datetime, List[ComplianceRule]]] = {}
        self.cache_ttl = timedelta(minutes=5)

        # Evaluation history
        self.evaluation_history: List[RuleEvaluationResult] = []

        # Performance metrics
        self.metrics = {
            "total_evaluations": 0,
            "rules_triggered": 0,
            "blocks_issued": 0,
            "warnings_issued": 0,
            "avg_evaluation_time": timedelta(0),
            "rule_hit_rates": {},
        }

        # Load default rules
        self._load_default_rules()

    async def evaluate_trade(
        self,
        trade_data: Dict[str, Any],
        portfolio: Optional[Dict[str, Any]] = None,
        market_context: Optional[Dict[str, Any]] = None,
    ) -> List[RuleEvaluationResult]:
        """
        Evaluate a trade against all relevant compliance rules
        """
        start_time = datetime.now()

        try:
            # Determine applicable rules
            applicable_rules = await self._get_applicable_rules(
                trade_data, portfolio, market_context
            )

            # Evaluate each rule
            evaluation_results = []
            for rule in applicable_rules:
                result = await self._evaluate_rule(
                    rule, trade_data, portfolio, market_context
                )
                evaluation_results.append(result)

                # Update metrics
                self._update_rule_metrics(rule.rule_id, result.triggered)

            # Log evaluation
            self.evaluation_history.extend(evaluation_results)
            self.metrics["total_evaluations"] += 1

            # Update average evaluation time
            evaluation_time = datetime.now() - start_time
            self._update_evaluation_time_metrics(evaluation_time)

            return evaluation_results

        except Exception as e:
            # Create error result
            error_result = RuleEvaluationResult(
                rule_id="system_error",
                triggered=True,
                conditions_met=[],
                conditions_failed=[],
                message=f"Rule evaluation error: {str(e)}",
                severity=RuleSeverity.CRITICAL,
                action="block",
                data_snapshot={"error": str(e)},
            )

            return [error_result]

    async def evaluate_portfolio(
        self, portfolio: Dict[str, Any], market_context: Optional[Dict[str, Any]] = None
    ) -> List[RuleEvaluationResult]:
        """
        Evaluate portfolio against concentration and risk rules
        """
        try:
            # Get portfolio-specific rules
            portfolio_rules = self._get_rules_by_type(
                [RuleType.CONCENTRATION, RuleType.RISK_LIMIT]
            )

            # Evaluate each rule
            evaluation_results = []
            for rule in portfolio_rules:
                result = await self._evaluate_portfolio_rule(
                    rule, portfolio, market_context
                )
                evaluation_results.append(result)

                # Update metrics
                self._update_rule_metrics(rule.rule_id, result.triggered)

            return evaluation_results

        except Exception as e:
            error_result = RuleEvaluationResult(
                rule_id="portfolio_evaluation_error",
                triggered=True,
                conditions_met=[],
                conditions_failed=[],
                message=f"Portfolio evaluation error: {str(e)}",
                severity=RuleSeverity.HIGH,
                action="warn",
                data_snapshot={"error": str(e)},
            )

            return [error_result]

    async def batch_evaluate(
        self,
        trades: List[Dict[str, Any]],
        portfolio: Optional[Dict[str, Any]] = None,
        market_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[RuleEvaluationResult]]:
        """
        Evaluate multiple trades in batch
        """
        batch_results = {}

        # Use asyncio.gather for parallel evaluation
        tasks = []
        for trade in trades:
            task = asyncio.create_task(
                self.evaluate_trade(trade, portfolio, market_context)
            )
            tasks.append((trade.get("trade_id", "unknown"), task))

        # Wait for all evaluations
        for trade_id, task in tasks:
            try:
                results = await task
                batch_results[trade_id] = results
            except Exception as e:
                batch_results[trade_id] = [
                    RuleEvaluationResult(
                        rule_id="batch_evaluation_error",
                        triggered=True,
                        conditions_met=[],
                        conditions_failed=[],
                        message=f"Batch evaluation error: {str(e)}",
                        severity=RuleSeverity.MEDIUM,
                        action="warn",
                    )
                ]

        return batch_results

    def add_rule(self, rule: ComplianceRule):
        """Add a new compliance rule"""
        self.rules[rule.rule_id] = rule

        # Add to rule groups
        if rule.rule_type.value not in self.rule_groups:
            self.rule_groups[rule.rule_type.value] = []
        self.rule_groups[rule.rule_type.value].append(rule.rule_id)

        # Clear cache
        self.rule_cache.clear()

    def update_rule(self, rule_id: str, updates: Dict[str, Any]) -> bool:
        """Update an existing rule"""
        if rule_id not in self.rules:
            return False

        current_rule = self.rules[rule_id]
        updated_data = current_rule.dict()
        updated_data.update(updates)

        # Recreate rule with updates
        updated_rule = ComplianceRule(**updated_data)
        self.rules[rule_id] = updated_rule

        # Clear cache
        self.rule_cache.clear()

        return True

    def remove_rule(self, rule_id: str) -> bool:
        """Remove a compliance rule"""
        if rule_id not in self.rules:
            return False

        # Remove from rule groups
        rule = self.rules[rule_id]
        if rule.rule_type.value in self.rule_groups:
            self.rule_groups[rule.rule_type.value] = [
                rid for rid in self.rule_groups[rule.rule_type.value] if rid != rule_id
            ]

        # Remove rule
        del self.rules[rule_id]

        # Clear cache
        self.rule_cache.clear()

        return True

    async def validate_rule_syntax(
        self, rule_definition: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate rule syntax and logic"""
        validation_errors = []

        try:
            # Try to parse the rule
            rule = ComplianceRule(**rule_definition)

            # Validate conditions
            for condition in rule.conditions:
                if condition.operator not in [
                    "eq",
                    "gt",
                    "lt",
                    "gte",
                    "lte",
                    "in",
                    "contains",
                    "regex",
                ]:
                    validation_errors.append(f"Invalid operator: {condition.operator}")

                # Validate regex patterns
                if condition.operator == "regex":
                    try:
                        re.compile(condition.value)
                    except re.error as e:
                        validation_errors.append(
                            f"Invalid regex pattern: {condition.value} - {str(e)}"
                        )

            # Check for rule conflicts
            conflicts = await self._check_rule_conflicts(rule)

            return {
                "valid": len(validation_errors) == 0,
                "rule": rule.dict(),
                "validation_errors": validation_errors,
                "conflicts": conflicts,
            }

        except Exception as e:
            validation_errors.append(f"Rule parsing error: {str(e)}")
            return {
                "valid": False,
                "validation_errors": validation_errors,
                "rule_definition": rule_definition,
            }

    async def get_rule_statistics(self) -> Dict[str, Any]:
        """Get statistics about rule usage and effectiveness"""
        # Calculate rule hit rates
        hit_rates = {}
        for rule_id in self.rules:
            if rule_id in self.metrics["rule_hit_rates"]:
                stats = self.metrics["rule_hit_rates"][rule_id]
                if stats["evaluations"] > 0:
                    hit_rate = stats["triggers"] / stats["evaluations"]
                else:
                    hit_rate = 0.0

                hit_rates[rule_id] = {
                    "hit_rate": hit_rate,
                    "evaluations": stats["evaluations"],
                    "triggers": stats["triggers"],
                }

        # Group by rule type
        rules_by_type = {}
        for rule in self.rules.values():
            rule_type = rule.rule_type.value
            if rule_type not in rules_by_type:
                rules_by_type[rule_type] = []
            rules_by_type[rule_type].append(rule.rule_id)

        # Calculate effectiveness
        effectiveness = self._calculate_rule_effectiveness()

        return {
            "total_rules": len(self.rules),
            "rules_by_type": rules_by_type,
            "hit_rates": hit_rates,
            "effectiveness": effectiveness,
            "metrics": {
                **self.metrics,
                "avg_evaluation_time_seconds": self.metrics[
                    "avg_evaluation_time"
                ].total_seconds(),
            },
            "timestamp": datetime.now().isoformat(),
        }

    async def _get_applicable_rules(
        self,
        trade_data: Dict[str, Any],
        portfolio: Optional[Dict[str, Any]],
        market_context: Optional[Dict[str, Any]],
    ) -> List[ComplianceRule]:
        """Get rules applicable to the current context"""
        cache_key = self._generate_cache_key(trade_data, portfolio, market_context)

        # Check cache
        if cache_key in self.rule_cache:
            cached_time, cached_rules = self.rule_cache[cache_key]
            if datetime.now() - cached_time < self.cache_ttl:
                return cached_rules

        # Determine applicable rules
        applicable_rules = []

        for rule in self.rules.values():
            # Check if rule is active
            if rule.expiration_date and datetime.now() > rule.expiration_date:
                continue

            # Check jurisdiction
            if trade_data.get("jurisdiction"):
                if trade_data["jurisdiction"] not in rule.jurisdiction:
                    continue

            # Check if rule applies to this trade type
            if self._rule_applies_to_trade(rule, trade_data):
                applicable_rules.append(rule)

        # Cache results
        self.rule_cache[cache_key] = (datetime.now(), applicable_rules)

        return applicable_rules

    async def _evaluate_rule(
        self,
        rule: ComplianceRule,
        trade_data: Dict[str, Any],
        portfolio: Optional[Dict[str, Any]],
        market_context: Optional[Dict[str, Any]],
    ) -> RuleEvaluationResult:
        """Evaluate a single rule against trade data"""

        # Prepare evaluation context
        context = {
            "trade": trade_data,
            "portfolio": portfolio or {},
            "market": market_context or {},
            "timestamp": datetime.now(),
        }

        # Evaluate conditions
        conditions_met = []
        conditions_failed = []

        for condition in rule.conditions:
            is_met = await self._evaluate_condition(condition, context)
            if is_met:
                conditions_met.append(condition)
            else:
                conditions_failed.append(condition)

        # Determine if rule is triggered
        triggered = len(conditions_met) > 0

        # Create result
        message = self._generate_rule_message(
            rule, triggered, conditions_met, conditions_failed
        )

        return RuleEvaluationResult(
            rule_id=rule.rule_id,
            triggered=triggered,
            conditions_met=conditions_met,
            conditions_failed=conditions_failed,
            message=message,
            severity=rule.severity,
            action=rule.action,
            data_snapshot={
                "trade_data": trade_data,
                "portfolio": portfolio,
                "market_context": market_context,
            },
        )

    async def _evaluate_portfolio_rule(
        self,
        rule: ComplianceRule,
        portfolio: Dict[str, Any],
        market_context: Optional[Dict[str, Any]],
    ) -> RuleEvaluationResult:
        """Evaluate a rule against portfolio data"""

        context = {
            "portfolio": portfolio,
            "market": market_context or {},
            "timestamp": datetime.now(),
        }

        conditions_met = []
        conditions_failed = []

        for condition in rule.conditions:
            is_met = await self._evaluate_condition(condition, context)
            if is_met:
                conditions_met.append(condition)
            else:
                conditions_failed.append(condition)

        triggered = len(conditions_met) > 0
        message = self._generate_rule_message(
            rule, triggered, conditions_met, conditions_failed
        )

        return RuleEvaluationResult(
            rule_id=rule.rule_id,
            triggered=triggered,
            conditions_met=conditions_met,
            conditions_failed=conditions_failed,
            message=message,
            severity=rule.severity,
            action=rule.action,
            data_snapshot={"portfolio": portfolio, "market_context": market_context},
        )

    async def _evaluate_condition(
        self, condition: RuleCondition, context: Dict[str, Any]
    ) -> bool:
        """Evaluate a single condition against context"""
        try:
            # Get field value
            field_value = self._get_field_value(condition.field, context)

            # Apply operator
            if condition.operator == "eq":
                return field_value == condition.value
            elif condition.operator == "gt":
                return field_value > condition.value
            elif condition.operator == "lt":
                return field_value < condition.value
            elif condition.operator == "gte":
                return field_value >= condition.value
            elif condition.operator == "lte":
                return field_value <= condition.value
            elif condition.operator == "in":
                return field_value in condition.value
            elif condition.operator == "contains":
                return condition.value in field_value
            elif condition.operator == "regex":
                return bool(re.match(condition.value, str(field_value)))
            else:
                return False

        except (KeyError, TypeError):
            # Field not found or type error
            return False

    def _get_field_value(self, field_path: str, context: Dict[str, Any]) -> Any:
        """Get value from nested context using dot notation"""
        parts = field_path.split(".")
        value = context

        for part in parts:
            if isinstance(value, dict) and part in value:
                value = value[part]
            else:
                raise KeyError(f"Field not found: {field_path}")

        return value

    def _generate_rule_message(
        self,
        rule: ComplianceRule,
        triggered: bool,
        conditions_met: List[RuleCondition],
        conditions_failed: List[RuleCondition],
    ) -> str:
        """Generate human-readable rule message"""
        if triggered:
            condition_descriptions = [
                f"{c.field} {c.operator} {c.value}" for c in conditions_met
            ]
            return f"Rule '{rule.name}' triggered: {', '.join(condition_descriptions)}"
        else:
            return f"Rule '{rule.name}' not triggered"

    def _rule_applies_to_trade(
        self, rule: ComplianceRule, trade_data: Dict[str, Any]
    ) -> bool:
        """Check if a rule applies to a specific trade type"""
        # Check trade type filters in metadata
        if "trade_types" in rule.metadata:
            trade_type = trade_data.get("trade_type", "unknown")
            return trade_type in rule.metadata["trade_types"]

        # Check asset class filters
        if "asset_classes" in rule.metadata:
            asset_class = trade_data.get("asset_class", "unknown")
            return asset_class in rule.metadata["asset_classes"]

        # Default: rule applies to all trades
        return True

    def _get_rules_by_type(self, rule_types: List[RuleType]) -> List[ComplianceRule]:
        """Get rules by type"""
        rules = []
        for rule in self.rules.values():
            if rule.rule_type in rule_types:
                rules.append(rule)
        return rules

    def _generate_cache_key(
        self,
        trade_data: Dict[str, Any],
        portfolio: Optional[Dict[str, Any]],
        market_context: Optional[Dict[str, Any]],
    ) -> str:
        """Generate cache key for rule applicability"""
        import hashlib
        import json

        key_data = {
            "trade": trade_data.get("trade_type", "unknown"),
            "jurisdiction": trade_data.get("jurisdiction", "unknown"),
            "portfolio_id": (
                portfolio.get("portfolio_id", "none") if portfolio else "none"
            ),
            "market_state": (
                market_context.get("market_state", "normal")
                if market_context
                else "normal"
            ),
        }

        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()

    async def _check_rule_conflicts(
        self, new_rule: ComplianceRule
    ) -> List[Dict[str, Any]]:
        """Check for conflicts with existing rules"""
        conflicts = []

        for existing_rule in self.rules.values():
            # Check for identical conditions
            if existing_rule.conditions == new_rule.conditions:
                conflicts.append(
                    {
                        "type": "identical_conditions",
                        "existing_rule": existing_rule.rule_id,
                        "new_rule": new_rule.rule_id,
                        "severity": "high",
                    }
                )

            # Check for contradictory actions on same conditions
            if (
                existing_rule.conditions == new_rule.conditions
                and existing_rule.action != new_rule.action
            ):
                conflicts.append(
                    {
                        "type": "contradictory_actions",
                        "existing_rule": existing_rule.rule_id,
                        "new_rule": new_rule.rule_id,
                        "existing_action": existing_rule.action,
                        "new_action": new_rule.action,
                        "severity": "critical",
                    }
                )

        return conflicts

    def _update_rule_metrics(self, rule_id: str, triggered: bool):
        """Update metrics for a rule"""
        if rule_id not in self.metrics["rule_hit_rates"]:
            self.metrics["rule_hit_rates"][rule_id] = {"evaluations": 0, "triggers": 0}

        stats = self.metrics["rule_hit_rates"][rule_id]
        stats["evaluations"] += 1

        if triggered:
            stats["triggers"] += 1

            # Update action counts
            rule = self.rules.get(rule_id)
            if rule:
                if rule.action == "block":
                    self.metrics["blocks_issued"] += 1
                elif rule.action == "warn":
                    self.metrics["warnings_issued"] += 1

    def _update_evaluation_time_metrics(self, evaluation_time: timedelta):
        """Update evaluation time metrics"""
        current_avg = self.metrics["avg_evaluation_time"]
        total_evaluations = self.metrics["total_evaluations"]

        if total_evaluations == 0:
            self.metrics["avg_evaluation_time"] = evaluation_time
        else:
            self.metrics["avg_evaluation_time"] = (
                current_avg * (total_evaluations - 1) + evaluation_time
            ) / total_evaluations

    def _calculate_rule_effectiveness(self) -> Dict[str, Any]:
        """Calculate rule effectiveness metrics"""
        total_rules = len(self.rules)
        active_rules = sum(
            1
            for r in self.rules.values()
            if not r.expiration_date or datetime.now() < r.expiration_date
        )

        # Calculate average hit rate
        hit_rates = []
        for stats in self.metrics["rule_hit_rates"].values():
            if stats["evaluations"] > 0:
                hit_rate = stats["triggers"] / stats["evaluations"]
                hit_rates.append(hit_rate)

        avg_hit_rate = sum(hit_rates) / len(hit_rates) if hit_rates else 0.0

        return {
            "total_rules": total_rules,
            "active_rules": active_rules,
            "average_hit_rate": avg_hit_rate,
            "most_triggered_rule": (
                max(
                    self.metrics["rule_hit_rates"].items(),
                    key=lambda x: x[1].get("triggers", 0),
                )[0]
                if self.metrics["rule_hit_rates"]
                else None
            ),
        }

    def _load_default_rules(self):
        """Load default compliance rules"""

        # Risk Limit Rules
        risk_limit_rule = ComplianceRule(
            rule_id="risk_limit_max_position",
            name="Maximum Position Size",
            description="Limit maximum position size to 20% of portfolio",
            rule_type=RuleType.RISK_LIMIT,
            severity=RuleSeverity.HIGH,
            conditions=[
                RuleCondition(
                    field="trade.position_size_pct", operator="gt", value=0.20
                )
            ],
            action="block",
            jurisdiction=["US", "EU", "UK"],
            effective_date=datetime.now(),
            priority=9,
            metadata={
                "trade_types": ["buy", "sell"],
                "asset_classes": ["equity", "etf"],
            },
        )

        # Concentration Rules
        concentration_rule = ComplianceRule(
            rule_id="concentration_sector_limit",
            name="Sector Concentration Limit",
            description="Limit exposure to any single sector to 30%",
            rule_type=RuleType.CONCENTRATION,
            severity=RuleSeverity.MEDIUM,
            conditions=[
                RuleCondition(
                    field="portfolio.sector_exposure.{sector}",
                    operator="gt",
                    value=0.30,
                )
            ],
            action="warn",
            jurisdiction=["US", "EU", "UK"],
            effective_date=datetime.now(),
            priority=7,
        )

        # Market Abuse Rules
        market_abuse_rule = ComplianceRule(
            rule_id="market_abuse_after_hours",
            name="After-Hours Trading Restrictions",
            description="Restrict certain trades outside market hours",
            rule_type=RuleType.MARKET_ABUSE,
            severity=RuleSeverity.CRITICAL,
            conditions=[
                RuleCondition(
                    field="trade.execution_time.hour", operator="lt", value=9
                ),
                RuleCondition(
                    field="trade.execution_time.hour",
                    operator="gt",
                    value=16,
                    logic="OR",
                ),
            ],
            action="require_approval",
            jurisdiction=["US", "EU"],
            effective_date=datetime.now(),
            priority=10,
            metadata={
                "trade_types": ["large_buy", "large_sell"],
                "threshold": 1000000,  # $1M
            },
        )

        # Sanctions Rules
        sanctions_rule = ComplianceRule(
            rule_id="sanctions_country_check",
            name="Sanctioned Country Check",
            description="Block trades involving sanctioned countries",
            rule_type=RuleType.SANCTIONS,
            severity=RuleSeverity.CRITICAL,
            conditions=[
                RuleCondition(
                    field="trade.counterparty.country",
                    operator="in",
                    value=["IR", "KP", "SY", "CU", "VE"],
                )
            ],
            action="block",
            jurisdiction=["US", "EU", "UK"],
            effective_date=datetime.now(),
            priority=10,
        )

        # Add default rules
        self.add_rule(risk_limit_rule)
        self.add_rule(concentration_rule)
        self.add_rule(market_abuse_rule)
        self.add_rule(sanctions_rule)

    def get_rule_engine_state(self) -> Dict[str, Any]:
        """Get current rule engine state"""
        return {
            "total_rules": len(self.rules),
            "rule_groups": {k: len(v) for k, v in self.rule_groups.items()},
            "metrics": {
                **self.metrics,
                "avg_evaluation_time_seconds": self.metrics[
                    "avg_evaluation_time"
                ].total_seconds(),
            },
            "cache_size": len(self.rule_cache),
            "evaluation_history_count": len(self.evaluation_history),
            "timestamp": datetime.now().isoformat(),
        }
