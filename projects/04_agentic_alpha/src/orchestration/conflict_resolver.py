# projects/04_agentic_alpha/src/orchestration/conflict_resolver.py
"""
Conflict resolver for handling conflicts between agents and decisions
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import numpy as np


class ConflictType(str, Enum):
    """Types of conflicts"""

    RISK_LIMIT = "risk_limit"
    COMPLIANCE_RULE = "compliance_rule"
    PORTFOLIO_ALLOCATION = "portfolio_allocation"
    TRADE_EXECUTION = "trade_execution"
    AGENT_DECISION = "agent_decision"
    RESOURCE_ALLOCATION = "resource_allocation"
    DATA_INCONSISTENCY = "data_inconsistency"


class ConflictSeverity(str, Enum):
    """Conflict severity levels"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Conflict(BaseModel):
    """Conflict definition"""

    conflict_id: str
    type: ConflictType
    severity: ConflictSeverity
    description: str
    conflicting_parties: List[str]  # Agent IDs or decision IDs
    conflicting_data: Dict[str, Any]
    detected_at: datetime = Field(default_factory=datetime.now)
    priority: int = Field(default=1, ge=1, le=10)


class ResolutionStrategy(str, Enum):
    """Conflict resolution strategies"""

    CONSENSUS = "consensus"
    AUTHORITY = "authority"
    COMPROMISE = "compromise"
    PRIORITY = "priority"
    RANDOM = "random"
    DEFERRAL = "deferral"
    ESCALATION = "escalation"


class Resolution(BaseModel):
    """Conflict resolution"""

    resolution_id: str
    conflict_id: str
    strategy: ResolutionStrategy
    resolution_data: Dict[str, Any]
    resolved_by: str  # Agent ID or "system"
    resolution_time: timedelta
    success: bool
    applied_at: datetime = Field(default_factory=datetime.now)
    notes: str = ""


class ConflictResolver:
    """
    Resolves conflicts between agents and decisions
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Conflict registry
        self.active_conflicts: Dict[str, Conflict] = {}
        self.resolved_conflicts: Dict[str, Resolution] = {}

        # Resolution strategies
        self.strategy_weights = config.get(
            "strategy_weights",
            {
                ResolutionStrategy.CONSENSUS: 0.3,
                ResolutionStrategy.AUTHORITY: 0.25,
                ResolutionStrategy.COMPROMISE: 0.2,
                ResolutionStrategy.PRIORITY: 0.15,
                ResolutionStrategy.ESCALATION: 0.1,
            },
        )

        # Authority hierarchy
        self.authority_hierarchy = config.get(
            "authority_hierarchy",
            [
                "supervisor_agent",
                "risk_assessor",
                "compliance_agent",
                "portfolio_agent",
                "execution_agent",
                "market_analyst",
            ],
        )

        # Resolution rules
        self.resolution_rules = config.get("resolution_rules", {})

        # Performance tracking
        self.metrics = {
            "total_conflicts": 0,
            "active_conflicts": 0,
            "resolved_conflicts": 0,
            "avg_resolution_time": timedelta(0),
            "strategy_usage": {strategy.value: 0 for strategy in ResolutionStrategy},
            "success_rate": 0.0,
        }

        # Conflict detection patterns
        self.detection_patterns = self._load_detection_patterns()

    async def detect_conflicts(
        self, workflow_results: Dict[str, Any]
    ) -> List[Conflict]:
        """
        Detect conflicts in workflow results
        """
        conflicts = []

        # Check for risk limit conflicts
        risk_conflicts = await self._detect_risk_conflicts(workflow_results)
        conflicts.extend(risk_conflicts)

        # Check for compliance conflicts
        compliance_conflicts = await self._detect_compliance_conflicts(workflow_results)
        conflicts.extend(compliance_conflicts)

        # Check for allocation conflicts
        allocation_conflicts = await self._detect_allocation_conflicts(workflow_results)
        conflicts.extend(allocation_conflicts)

        # Check for execution conflicts
        execution_conflicts = await self._detect_execution_conflicts(workflow_results)
        conflicts.extend(execution_conflicts)

        # Check for data inconsistency conflicts
        data_conflicts = await self._detect_data_inconsistencies(workflow_results)
        conflicts.extend(data_conflicts)

        # Register conflicts
        for conflict in conflicts:
            self.active_conflicts[conflict.conflict_id] = conflict
            self.metrics["total_conflicts"] += 1
            self.metrics["active_conflicts"] += 1

        return conflicts

    async def resolve_conflicts(
        self, conflicts: List[Conflict], agents: Dict[str, Any]
    ) -> Dict[str, Resolution]:
        """
        Resolve a list of conflicts
        """
        resolutions = {}

        # Sort conflicts by priority and severity
        sorted_conflicts = sorted(
            conflicts,
            key=lambda c: (c.priority, self._severity_to_numeric(c.severity)),
            reverse=True,
        )

        for conflict in sorted_conflicts:
            resolution = await self._resolve_single_conflict(conflict, agents)
            resolutions[conflict.conflict_id] = resolution

            # Update metrics
            if resolution.success:
                self.metrics["resolved_conflicts"] += 1
                self.metrics["active_conflicts"] -= 1
                self.metrics["strategy_usage"][resolution.strategy.value] += 1

            # Store resolution
            self.resolved_conflicts[resolution.resolution_id] = resolution

        # Update success rate
        if self.metrics["total_conflicts"] > 0:
            self.metrics["success_rate"] = (
                self.metrics["resolved_conflicts"] / self.metrics["total_conflicts"]
            )

        return resolutions

    async def resolve_conflict_with_strategy(
        self, conflict: Conflict, strategy: ResolutionStrategy, agents: Dict[str, Any]
    ) -> Resolution:
        """
        Resolve a conflict with a specific strategy
        """
        start_time = datetime.now()

        try:
            resolution_data = {}

            if strategy == ResolutionStrategy.CONSENSUS:
                resolution_data = await self._resolve_with_consensus(conflict, agents)

            elif strategy == ResolutionStrategy.AUTHORITY:
                resolution_data = await self._resolve_with_authority(conflict, agents)

            elif strategy == ResolutionStrategy.COMPROMISE:
                resolution_data = await self._resolve_with_compromise(conflict, agents)

            elif strategy == ResolutionStrategy.PRIORITY:
                resolution_data = await self._resolve_with_priority(conflict, agents)

            elif strategy == ResolutionStrategy.ESCALATION:
                resolution_data = await self._resolve_with_escalation(conflict, agents)

            else:  # RANDOM or DEFERRAL
                resolution_data = await self._resolve_with_fallback(conflict, agents)

            resolution_time = datetime.now() - start_time

            # Update average resolution time
            self._update_resolution_time_metrics(resolution_time)

            resolution = Resolution(
                resolution_id=f"resolution_{conflict.conflict_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                conflict_id=conflict.conflict_id,
                strategy=strategy,
                resolution_data=resolution_data,
                resolved_by="conflict_resolver",
                resolution_time=resolution_time,
                success=True,
            )

            return resolution

        except Exception as e:
            resolution_time = datetime.now() - start_time

            return Resolution(
                resolution_id=f"failed_resolution_{conflict.conflict_id}",
                conflict_id=conflict.conflict_id,
                strategy=strategy,
                resolution_data={"error": str(e)},
                resolved_by="conflict_resolver",
                resolution_time=resolution_time,
                success=False,
                notes=f"Resolution failed: {str(e)}",
            )

    async def batch_resolve_conflicts(
        self, conflict_batches: List[List[Conflict]], agents: Dict[str, Any]
    ) -> Dict[str, List[Resolution]]:
        """
        Resolve conflicts in batches
        """
        batch_results = {}

        for i, batch in enumerate(conflict_batches):
            batch_id = f"batch_{i}"
            batch_resolutions = await self.resolve_conflicts(batch, agents)
            batch_results[batch_id] = list(batch_resolutions.values())

        return batch_results

    async def analyze_conflict_patterns(self) -> Dict[str, Any]:
        """
        Analyze patterns in conflicts
        """
        # Group conflicts by type
        conflict_by_type = {}
        for conflict in list(self.active_conflicts.values()) + list(
            self.resolved_conflicts.values()
        ):
            conflict_type = conflict.type.value
            if conflict_type not in conflict_by_type:
                conflict_by_type[conflict_type] = []
            conflict_by_type[conflict_type].append(conflict)

        # Calculate statistics
        statistics = {}
        for conflict_type, conflicts in conflict_by_type.items():
            total = len(conflicts)
            resolved = sum(1 for c in conflicts if isinstance(c, Resolution))
            active = total - resolved

            avg_severity = np.mean(
                [
                    self._severity_to_numeric(c.severity)
                    for c in conflicts
                    if hasattr(c, "severity")
                ]
            )

            statistics[conflict_type] = {
                "total": total,
                "resolved": resolved,
                "active": active,
                "resolution_rate": resolved / total if total > 0 else 0,
                "avg_severity": avg_severity,
                "most_common_cause": self._identify_common_cause(conflicts),
            }

        # Identify recurring patterns
        recurring_patterns = self._identify_recurring_patterns()

        # Calculate resolution effectiveness
        effectiveness = self._calculate_resolution_effectiveness()

        result = {
            "statistics": statistics,
            "recurring_patterns": recurring_patterns,
            "effectiveness": effectiveness,
            "metrics": self.metrics,
            "timestamp": datetime.now().isoformat(),
        }

        return result

    async def prevent_conflicts(
        self, workflow_plan: Dict[str, Any], agents: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Proactively prevent conflicts in workflow plans
        """
        prevention_measures = []

        # Check for potential risk conflicts
        risk_prevention = await self._prevent_risk_conflicts(workflow_plan, agents)
        prevention_measures.extend(risk_prevention)

        # Check for potential allocation conflicts
        allocation_prevention = await self._prevent_allocation_conflicts(
            workflow_plan, agents
        )
        prevention_measures.extend(allocation_prevention)

        # Check for potential execution conflicts
        execution_prevention = await self._prevent_execution_conflicts(
            workflow_plan, agents
        )
        prevention_measures.extend(execution_prevention)

        # Apply prevention measures
        applied_measures = []
        for measure in prevention_measures:
            if measure.get("apply", False):
                applied = await self._apply_prevention_measure(
                    measure, workflow_plan, agents
                )
                applied_measures.append(applied)

        result = {
            "potential_conflicts": len(prevention_measures),
            "applied_measures": applied_measures,
            "prevention_effectiveness": self._estimate_prevention_effectiveness(
                prevention_measures
            ),
            "updated_workflow_plan": workflow_plan,
            "timestamp": datetime.now().isoformat(),
        }

        return result

    async def _resolve_single_conflict(
        self, conflict: Conflict, agents: Dict[str, Any]
    ) -> Resolution:
        """Resolve a single conflict"""

        # Determine best strategy for this conflict
        strategy = self._determine_best_strategy(conflict)

        # Resolve with chosen strategy
        resolution = await self.resolve_conflict_with_strategy(
            conflict, strategy, agents
        )

        # If resolution failed, try fallback strategies
        if not resolution.success:
            fallback_strategies = self._get_fallback_strategies(strategy)

            for fallback in fallback_strategies:
                fallback_resolution = await self.resolve_conflict_with_strategy(
                    conflict, fallback, agents
                )

                if fallback_resolution.success:
                    resolution = fallback_resolution
                    break

        return resolution

    async def _resolve_with_consensus(
        self, conflict: Conflict, agents: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Resolve conflict through consensus"""
        conflicting_parties = conflict.conflicting_parties

        # Get inputs from all parties
        party_inputs = {}
        for party in conflicting_parties:
            if party in agents:
                agent = agents[party]
                if hasattr(agent, "get_conflict_input"):
                    input_data = await agent.get_conflict_input(conflict)
                    party_inputs[party] = input_data

        if not party_inputs:
            raise ValueError("No party inputs available for consensus")

        # Find common ground
        common_elements = self._find_common_elements(party_inputs)

        if common_elements:
            # Build consensus from common elements
            consensus = self._build_consensus(common_elements, party_inputs)
        else:
            # No common ground, use weighted average
            consensus = self._calculate_weighted_consensus(party_inputs)

        # Apply consensus
        application_result = await self._apply_consensus(consensus, conflict, agents)

        return {
            "consensus_data": consensus,
            "party_inputs": party_inputs,
            "common_elements": common_elements,
            "application_result": application_result,
        }

    async def _resolve_with_authority(
        self, conflict: Conflict, agents: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Resolve conflict through authority hierarchy"""

        # Find highest authority among conflicting parties
        highest_authority = None
        highest_rank = -1

        for party in conflict.conflicting_parties:
            if party in self.authority_hierarchy:
                rank = self.authority_hierarchy.index(party)
                if rank > highest_rank:
                    highest_rank = rank
                    highest_authority = party

        if highest_authority is None:
            # No party in hierarchy, use default authority
            highest_authority = self.authority_hierarchy[0]

        # Get decision from authority
        if highest_authority in agents:
            authority_agent = agents[highest_authority]

            if hasattr(authority_agent, "make_authority_decision"):
                decision = await authority_agent.make_authority_decision(conflict)
            else:
                # Default authority decision
                decision = self._make_default_authority_decision(conflict)
        else:
            decision = self._make_default_authority_decision(conflict)

        # Apply authority decision
        application_result = await self._apply_authority_decision(
            decision, conflict, agents
        )

        return {
            "authority": highest_authority,
            "authority_rank": highest_rank,
            "decision": decision,
            "application_result": application_result,
        }

    async def _resolve_with_compromise(
        self, conflict: Conflict, agents: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Resolve conflict through compromise"""
        conflicting_data = conflict.conflicting_data

        if "values" in conflicting_data:
            # Numeric compromise (average)
            values = conflicting_data["values"]
            compromise_value = np.mean(values)

            # Find closest acceptable value
            if "constraints" in conflicting_data:
                constraints = conflicting_data["constraints"]
                compromise_value = self._apply_constraints(
                    compromise_value, constraints
                )

        elif "options" in conflicting_data:
            # Option-based compromise
            options = conflicting_data["options"]
            preferences = conflicting_data.get("preferences", {})

            # Find option with highest combined preference
            compromise_option = self._find_compromise_option(options, preferences)

        else:
            # Generic compromise
            compromise_value = self._find_generic_compromise(conflicting_data)

        # Apply compromise
        application_result = await self._apply_compromise(
            compromise_value, conflict, agents
        )

        return {
            "compromise_value": compromise_value,
            "conflicting_data": conflicting_data,
            "application_result": application_result,
        }

    async def _resolve_with_priority(
        self, conflict: Conflict, agents: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Resolve conflict based on priority"""

        # Get priorities of conflicting parties
        party_priorities = {}
        for party in conflict.conflicting_parties:
            if party in agents:
                agent = agents[party]
                if hasattr(agent, "get_priority"):
                    priority = await agent.get_priority()
                else:
                    priority = 1  # Default priority
            else:
                priority = 1

            party_priorities[party] = priority

        # Find highest priority party
        highest_priority = max(party_priorities.values())
        highest_priority_parties = [
            p for p, pri in party_priorities.items() if pri == highest_priority
        ]

        if len(highest_priority_parties) == 1:
            # Single highest priority party
            winning_party = highest_priority_parties[0]

            # Get decision from winning party
            if winning_party in agents:
                winning_agent = agents[winning_party]
                if hasattr(winning_agent, "get_priority_decision"):
                    decision = await winning_agent.get_priority_decision(conflict)
                else:
                    decision = self._get_default_priority_decision(
                        conflict, winning_party
                    )
            else:
                decision = self._get_default_priority_decision(conflict, winning_party)

        else:
            # Multiple parties with same priority, use consensus among them
            sub_conflict = Conflict(
                conflict_id=f"{conflict.conflict_id}_sub",
                type=conflict.type,
                severity=conflict.severity,
                description=f"Sub-conflict for {conflict.conflict_id}",
                conflicting_parties=highest_priority_parties,
                conflicting_data=conflict.conflicting_data,
            )

            # Resolve sub-conflict with consensus
            decision = await self._resolve_with_consensus(sub_conflict, agents)

        # Apply priority decision
        application_result = await self._apply_priority_decision(
            decision, conflict, agents
        )

        return {
            "party_priorities": party_priorities,
            "winning_party": winning_party if "winning_party" in locals() else None,
            "decision": decision,
            "application_result": application_result,
        }

    async def _resolve_with_escalation(
        self, conflict: Conflict, agents: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Resolve conflict through escalation"""

        # Log escalation
        escalation_record = {
            "conflict": conflict.dict(),
            "escalated_at": datetime.now().isoformat(),
            "escalation_level": "system",
            "requires_human_intervention": conflict.severity
            in [ConflictSeverity.HIGH, ConflictSeverity.CRITICAL],
        }

        # For now, use system default resolution
        # In production, this would trigger human intervention or higher-level system

        if conflict.severity in [ConflictSeverity.LOW, ConflictSeverity.MEDIUM]:
            # System can handle these
            resolution = await self._resolve_with_authority(conflict, agents)
            escalation_record["system_resolution"] = resolution
        else:
            # Needs human intervention
            resolution = {
                "status": "escalated",
                "requires_human_review": True,
                "escalation_reason": f"High severity conflict: {conflict.severity}",
            }
            escalation_record["human_intervention_required"] = True

        return {"escalation_record": escalation_record, "resolution": resolution}

    async def _detect_risk_conflicts(
        self, workflow_results: Dict[str, Any]
    ) -> List[Conflict]:
        """Detect risk-related conflicts"""
        conflicts = []

        # Check for risk limit breaches
        if "risk_assessment" in workflow_results:
            risk_data = workflow_results["risk_assessment"]

            if isinstance(risk_data, dict):
                risk_score = risk_data.get("risk_score", 0)
                risk_limits = risk_data.get("risk_limits", {})

                # Check against limits
                for limit_name, limit_value in risk_limits.items():
                    if risk_score > limit_value:
                        conflict = Conflict(
                            conflict_id=f"risk_limit_{limit_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                            type=ConflictType.RISK_LIMIT,
                            severity=self._determine_risk_severity(
                                risk_score, limit_value
                            ),
                            description=f"Risk limit {limit_name} breached: {risk_score} > {limit_value}",
                            conflicting_parties=["risk_assessor", "portfolio_agent"],
                            conflicting_data={
                                "risk_score": risk_score,
                                "limit_name": limit_name,
                                "limit_value": limit_value,
                                "breach_amount": risk_score - limit_value,
                            },
                            priority=self._severity_to_priority(
                                self._determine_risk_severity(risk_score, limit_value)
                            ),
                        )
                        conflicts.append(conflict)

        return conflicts

    async def _detect_compliance_conflicts(
        self, workflow_results: Dict[str, Any]
    ) -> List[Conflict]:
        """Detect compliance-related conflicts"""
        conflicts = []

        if "compliance_check" in workflow_results:
            compliance_data = workflow_results["compliance_check"]

            if isinstance(compliance_data, dict):
                violations = compliance_data.get("violations", [])

                for violation in violations:
                    conflict = Conflict(
                        conflict_id=f"compliance_violation_{violation.get('rule_id', 'unknown')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                        type=ConflictType.COMPLIANCE_RULE,
                        severity=ConflictSeverity.HIGH,  # Compliance violations are always high severity
                        description=f"Compliance violation: {violation.get('description', 'Unknown violation')}",
                        conflicting_parties=["compliance_agent", "execution_agent"],
                        conflicting_data={
                            "violation": violation,
                            "rule_id": violation.get("rule_id"),
                            "severity": violation.get("severity", "high"),
                        },
                        priority=9,  # High priority for compliance
                    )
                    conflicts.append(conflict)

        return conflicts

    def _determine_best_strategy(self, conflict: Conflict) -> ResolutionStrategy:
        """Determine best resolution strategy for a conflict"""

        # Check if there's a rule for this conflict type
        if conflict.type.value in self.resolution_rules:
            rule = self.resolution_rules[conflict.type.value]
            if "default_strategy" in rule:
                return ResolutionStrategy(rule["default_strategy"])

        # Use strategy weights based on conflict type
        if conflict.type == ConflictType.RISK_LIMIT:
            return ResolutionStrategy.AUTHORITY
        elif conflict.type == ConflictType.COMPLIANCE_RULE:
            return ResolutionStrategy.AUTHORITY
        elif conflict.type == ConflictType.PORTFOLIO_ALLOCATION:
            return ResolutionStrategy.COMPROMISE
        elif conflict.type == ConflictType.TRADE_EXECUTION:
            return ResolutionStrategy.PRIORITY
        elif conflict.type == ConflictType.AGENT_DECISION:
            return ResolutionStrategy.CONSENSUS
        else:
            # Default: use weighted random choice
            strategies = list(self.strategy_weights.keys())
            weights = list(self.strategy_weights.values())
            return np.random.choice(strategies, p=weights)

    def _severity_to_numeric(self, severity: ConflictSeverity) -> int:
        """Convert severity to numeric value"""
        mapping = {
            ConflictSeverity.LOW: 1,
            ConflictSeverity.MEDIUM: 2,
            ConflictSeverity.HIGH: 3,
            ConflictSeverity.CRITICAL: 4,
        }
        return mapping.get(severity, 1)

    def _severity_to_priority(self, severity: ConflictSeverity) -> int:
        """Convert severity to priority (1-10)"""
        mapping = {
            ConflictSeverity.LOW: 3,
            ConflictSeverity.MEDIUM: 5,
            ConflictSeverity.HIGH: 8,
            ConflictSeverity.CRITICAL: 10,
        }
        return mapping.get(severity, 5)

    def _determine_risk_severity(
        self, risk_score: float, limit: float
    ) -> ConflictSeverity:
        """Determine severity of risk limit breach"""
        breach_pct = (risk_score - limit) / limit if limit > 0 else 1.0

        if breach_pct > 0.5:
            return ConflictSeverity.CRITICAL
        elif breach_pct > 0.2:
            return ConflictSeverity.HIGH
        elif breach_pct > 0.1:
            return ConflictSeverity.MEDIUM
        else:
            return ConflictSeverity.LOW

    def _update_resolution_time_metrics(self, resolution_time: timedelta):
        """Update resolution time metrics"""
        current_avg = self.metrics["avg_resolution_time"]
        total_resolved = self.metrics["resolved_conflicts"]

        if total_resolved == 0:
            self.metrics["avg_resolution_time"] = resolution_time
        else:
            self.metrics["avg_resolution_time"] = (
                current_avg * total_resolved + resolution_time
            ) / (total_resolved + 1)

    def get_conflict_resolver_state(self) -> Dict[str, Any]:
        """Get current conflict resolver state"""
        return {
            "active_conflicts": len(self.active_conflicts),
            "resolved_conflicts": len(self.resolved_conflicts),
            "metrics": {
                **self.metrics,
                "avg_resolution_time_seconds": self.metrics[
                    "avg_resolution_time"
                ].total_seconds(),
            },
            "strategy_distribution": self.metrics["strategy_usage"],
            "authority_hierarchy": self.authority_hierarchy,
            "timestamp": datetime.now().isoformat(),
        }
