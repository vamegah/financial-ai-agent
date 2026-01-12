# projects/04_agentic_alpha/src/orchestration/state_coordinator.py
"""
State coordinator for managing and synchronizing state across agents
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import hashlib
from copy import deepcopy


class StateType(str, Enum):
    """Types of state"""

    AGENT_STATE = "agent_state"
    PORTFOLIO_STATE = "portfolio_state"
    MARKET_STATE = "market_state"
    RISK_STATE = "risk_state"
    COMPLIANCE_STATE = "compliance_state"
    SYSTEM_STATE = "system_state"


class StateSnapshot(BaseModel):
    """State snapshot"""

    snapshot_id: str
    state_type: StateType
    data: Dict[str, Any]
    version: int = 1
    hash: str
    created_at: datetime = Field(default_factory=datetime.now)
    parent_snapshot: Optional[str] = None

    @validator("hash", always=True)
    def calculate_hash(cls, v, values):
        """Calculate hash of state data"""
        data = values.get("data", {})
        data_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()


class StateTransition(BaseModel):
    """State transition"""

    transition_id: str
    from_snapshot: str
    to_snapshot: str
    agent_id: str
    action: str
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class StateConsistencyCheck(BaseModel):
    """State consistency check result"""

    check_id: str
    consistent: bool
    inconsistencies: List[Dict[str, Any]] = Field(default_factory=list)
    corrections_applied: List[Dict[str, Any]] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.now)


class StateCoordinator:
    """
    Coordinates state across multiple agents to ensure consistency
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # State storage
        self.state_snapshots: Dict[str, StateSnapshot] = {}
        self.state_transitions: List[StateTransition] = []

        # Consistency rules
        self.consistency_rules = config.get("consistency_rules", {})

        # Lock for state updates
        self.state_lock = asyncio.Lock()

        # State versioning
        self.state_versions: Dict[StateType, int] = {
            state_type: 0 for state_type in StateType
        }

        # State subscribers
        self.state_subscribers: Dict[StateType, List[Callable]] = {}

    async def coordinate_state(
        self, agents: Dict[str, Any], workflow_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Coordinate state across agents after workflow execution
        """
        async with self.state_lock:
            # Create state snapshots for each agent
            agent_states = {}
            for agent_id, agent in agents.items():
                if hasattr(agent, "get_agent_state"):
                    state = agent.get_agent_state()
                    snapshot = await self._create_state_snapshot(
                        StateType.AGENT_STATE,
                        {"agent_id": agent_id, "state": state},
                        f"agent_{agent_id}",
                    )
                    agent_states[agent_id] = snapshot

            # Create composite system state
            system_state = {
                "agent_states": {aid: s.data for aid, s in agent_states.items()},
                "workflow_results": workflow_results,
                "timestamp": datetime.now().isoformat(),
            }

            system_snapshot = await self._create_state_snapshot(
                StateType.SYSTEM_STATE, system_state, "system_composite"
            )

            # Check consistency
            consistency_check = await self._check_state_consistency(
                agent_states, system_snapshot
            )

            # Apply corrections if needed
            if not consistency_check.consistent:
                corrections = await self._apply_consistency_corrections(
                    consistency_check, agents
                )
                consistency_check.corrections_applied = corrections

            # Notify subscribers
            await self._notify_state_change(StateType.SYSTEM_STATE, system_snapshot)

            result = {
                "system_state": system_snapshot.dict(),
                "agent_states": {aid: s.dict() for aid, s in agent_states.items()},
                "consistency_check": consistency_check.dict(),
                "timestamp": datetime.now().isoformat(),
            }

            return result

    async def synchronize_state(
        self,
        agents: Dict[str, Any],
        state_type: StateType,
        target_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Synchronize specific state across agents
        """
        async with self.state_lock:
            # Create target snapshot
            target_snapshot = await self._create_state_snapshot(
                state_type, target_state, "synchronization_target"
            )

            # Apply to each agent
            synchronization_results = {}
            for agent_id, agent in agents.items():
                if self._should_synchronize_agent(agent, state_type):
                    result = await self._synchronize_agent_state(
                        agent, state_type, target_snapshot
                    )
                    synchronization_results[agent_id] = result

            # Check if synchronization was successful
            successful = all(
                r.get("success", False) for r in synchronization_results.values()
            )

            if successful:
                # Create new system snapshot
                system_state = await self._create_system_state_snapshot(agents)

                result = {
                    "success": True,
                    "target_state": target_snapshot.dict(),
                    "synchronization_results": synchronization_results,
                    "new_system_state": system_state.dict(),
                    "timestamp": datetime.now().isoformat(),
                }
            else:
                result = {
                    "success": False,
                    "target_state": target_snapshot.dict(),
                    "synchronization_results": synchronization_results,
                    "errors": [
                        f"Agent {aid} failed: {r.get('error')}"
                        for aid, r in synchronization_results.items()
                        if not r.get("success", False)
                    ],
                    "timestamp": datetime.now().isoformat(),
                }

            return result

    async def checkpoint_state(
        self, agents: Dict[str, Any], checkpoint_name: str
    ) -> Dict[str, Any]:
        """
        Create a checkpoint of current state
        """
        async with self.state_lock:
            # Create snapshots for all state types
            checkpoints = {}

            # Agent states
            agent_checkpoints = {}
            for agent_id, agent in agents.items():
                if hasattr(agent, "get_agent_state"):
                    state = agent.get_agent_state()
                    snapshot = await self._create_state_snapshot(
                        StateType.AGENT_STATE,
                        {"agent_id": agent_id, "state": state},
                        f"checkpoint_{checkpoint_name}_agent_{agent_id}",
                    )
                    agent_checkpoints[agent_id] = snapshot

            # System state
            system_state = await self._create_system_state_snapshot(agents)

            # Create checkpoint record
            checkpoint_record = {
                "checkpoint_name": checkpoint_name,
                "timestamp": datetime.now().isoformat(),
                "agent_checkpoints": {
                    aid: s.dict() for aid, s in agent_checkpoints.items()
                },
                "system_checkpoint": system_state.dict(),
                "state_transitions_since_last": len(self.state_transitions),
            }

            # Store checkpoint
            checkpoint_id = f"checkpoint_{checkpoint_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.state_snapshots[checkpoint_id] = StateSnapshot(
                snapshot_id=checkpoint_id,
                state_type=StateType.SYSTEM_STATE,
                data=checkpoint_record,
                hash=hashlib.sha256(json.dumps(checkpoint_record).encode()).hexdigest(),
            )

            return checkpoint_record

    async def restore_from_checkpoint(
        self, checkpoint_id: str, agents: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Restore state from a checkpoint
        """
        async with self.state_lock:
            if checkpoint_id not in self.state_snapshots:
                return {
                    "success": False,
                    "error": f"Checkpoint {checkpoint_id} not found",
                }

            checkpoint = self.state_snapshots[checkpoint_id]
            checkpoint_data = checkpoint.data

            # Restore agent states
            restoration_results = {}
            agent_checkpoints = checkpoint_data.get("agent_checkpoints", {})

            for agent_id, agent_snapshot in agent_checkpoints.items():
                if agent_id in agents:
                    agent = agents[agent_id]
                    if hasattr(agent, "restore_state"):
                        result = await agent.restore_state(
                            agent_snapshot["data"]["state"]
                        )
                        restoration_results[agent_id] = {
                            "success": result.get("success", False),
                            "message": result.get("message", ""),
                        }

            # Create state transition
            transition = StateTransition(
                transition_id=f"restore_{checkpoint_id}",
                from_snapshot=self._get_current_system_snapshot_id(),
                to_snapshot=checkpoint_id,
                agent_id="state_coordinator",
                action="restore_from_checkpoint",
                metadata={"checkpoint_name": checkpoint_data.get("checkpoint_name")},
            )
            self.state_transitions.append(transition)

            # Notify subscribers
            await self._notify_state_change(StateType.SYSTEM_STATE, checkpoint)

            return {
                "success": True,
                "checkpoint": checkpoint_data,
                "restoration_results": restoration_results,
                "transition": transition.dict(),
                "timestamp": datetime.now().isoformat(),
            }

    async def detect_state_drift(
        self, agents: Dict[str, Any], reference_state: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Detect state drift from reference or expected state
        """
        async with self.state_lock:
            # Get current system state
            current_system_state = await self._create_system_state_snapshot(agents)

            # Use provided reference or last checkpoint
            if reference_state:
                reference_snapshot = await self._create_state_snapshot(
                    StateType.SYSTEM_STATE, reference_state, "drift_reference"
                )
            else:
                # Find most recent checkpoint
                recent_checkpoints = [
                    s
                    for s in self.state_snapshots.values()
                    if s.state_type == StateType.SYSTEM_STATE
                    and "checkpoint" in s.snapshot_id
                ]
                if recent_checkpoints:
                    reference_snapshot = max(
                        recent_checkpoints, key=lambda x: x.created_at
                    )
                else:
                    return {"success": False, "error": "No reference state available"}

            # Calculate drift
            drift_analysis = await self._calculate_state_drift(
                current_system_state, reference_snapshot
            )

            result = {
                "current_state": current_system_state.dict(),
                "reference_state": reference_snapshot.dict(),
                "drift_analysis": drift_analysis,
                "timestamp": datetime.now().isoformat(),
            }

            return result

    async def resolve_state_conflicts(
        self, conflicting_states: List[Dict[str, Any]], conflict_type: str
    ) -> Dict[str, Any]:
        """
        Resolve conflicts between different states
        """
        async with self.state_lock:
            # Convert to snapshots
            snapshots = []
            for i, state in enumerate(conflicting_states):
                snapshot = await self._create_state_snapshot(
                    StateType.SYSTEM_STATE,  # Assuming system state conflicts
                    state,
                    f"conflict_{i}",
                )
                snapshots.append(snapshot)

            # Apply conflict resolution strategy
            if conflict_type == "portfolio_allocation":
                resolved = await self._resolve_portfolio_conflicts(snapshots)
            elif conflict_type == "risk_limits":
                resolved = await self._resolve_risk_conflicts(snapshots)
            elif conflict_type == "compliance_rules":
                resolved = await self._resolve_compliance_conflicts(snapshots)
            else:
                # Default: use most recent
                resolved = max(snapshots, key=lambda x: x.created_at)

            # Create resolution record
            resolution_record = {
                "conflict_type": conflict_type,
                "conflicting_states": [s.dict() for s in snapshots],
                "resolved_state": resolved.dict(),
                "resolution_strategy": self._get_resolution_strategy(conflict_type),
                "timestamp": datetime.now().isoformat(),
            }

            # Store resolution
            resolution_id = (
                f"resolution_{conflict_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            self.state_snapshots[resolution_id] = StateSnapshot(
                snapshot_id=resolution_id,
                state_type=StateType.SYSTEM_STATE,
                data=resolution_record,
                hash=hashlib.sha256(json.dumps(resolution_record).encode()).hexdigest(),
            )

            return resolution_record

    async def _create_state_snapshot(
        self, state_type: StateType, data: Dict[str, Any], suffix: str
    ) -> StateSnapshot:
        """Create a state snapshot"""
        snapshot_id = (
            f"{state_type.value}_{suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )

        # Increment version
        self.state_versions[state_type] += 1

        snapshot = StateSnapshot(
            snapshot_id=snapshot_id,
            state_type=state_type,
            data=data,
            version=self.state_versions[state_type],
        )

        # Store snapshot
        self.state_snapshots[snapshot_id] = snapshot

        return snapshot

    async def _check_state_consistency(
        self, agent_states: Dict[str, StateSnapshot], system_snapshot: StateSnapshot
    ) -> StateConsistencyCheck:
        """Check consistency between agent states and system state"""
        inconsistencies = []

        # Check 1: Agent state hashes match system state
        system_agent_states = system_snapshot.data.get("agent_states", {})

        for agent_id, agent_snapshot in agent_states.items():
            system_agent_state = system_agent_states.get(agent_id, {})

            # Compare hashes
            agent_hash = agent_snapshot.hash
            system_agent_hash = hashlib.sha256(
                json.dumps(system_agent_state, sort_keys=True).encode()
            ).hexdigest()

            if agent_hash != system_agent_hash:
                inconsistencies.append(
                    {
                        "type": "agent_state_mismatch",
                        "agent_id": agent_id,
                        "agent_hash": agent_hash,
                        "system_hash": system_agent_hash,
                        "severity": "medium",
                    }
                )

        # Check 2: Business rule consistency
        business_inconsistencies = await self._check_business_rules_consistency(
            agent_states, system_snapshot
        )
        inconsistencies.extend(business_inconsistencies)

        # Check 3: Temporal consistency (recent changes)
        temporal_inconsistencies = await self._check_temporal_consistency()
        inconsistencies.extend(temporal_inconsistencies)

        consistent = len(inconsistencies) == 0

        return StateConsistencyCheck(
            check_id=f"consistency_check_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            consistent=consistent,
            inconsistencies=inconsistencies,
        )

    async def _apply_consistency_corrections(
        self, check: StateConsistencyCheck, agents: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Apply corrections to fix inconsistencies"""
        corrections = []

        for inconsistency in check.inconsistencies:
            if inconsistency["type"] == "agent_state_mismatch":
                correction = await self._correct_agent_state_mismatch(
                    inconsistency, agents
                )
                corrections.append(correction)

            elif inconsistency["type"] == "business_rule_violation":
                correction = await self._correct_business_rule_violation(
                    inconsistency, agents
                )
                corrections.append(correction)

        return corrections

    async def _synchronize_agent_state(
        self, agent: Any, state_type: StateType, target_snapshot: StateSnapshot
    ) -> Dict[str, Any]:
        """Synchronize an agent's state with target"""
        try:
            if hasattr(agent, "update_state"):
                result = await agent.update_state(
                    state_type.value, target_snapshot.data
                )

                # Create state transition
                transition = StateTransition(
                    transition_id=f"sync_{agent.agent_id if hasattr(agent, 'agent_id') else 'unknown'}",
                    from_snapshot=self._get_agent_snapshot_id(agent),
                    to_snapshot=target_snapshot.snapshot_id,
                    agent_id=(
                        agent.agent_id if hasattr(agent, "agent_id") else "unknown"
                    ),
                    action="state_synchronization",
                    metadata={"state_type": state_type.value},
                )
                self.state_transitions.append(transition)

                return {
                    "success": True,
                    "agent_id": (
                        agent.agent_id if hasattr(agent, "agent_id") else "unknown"
                    ),
                    "state_type": state_type.value,
                    "transition": transition.dict(),
                }
            else:
                return {
                    "success": False,
                    "error": "Agent does not support state updates",
                }

        except Exception as e:
            return {"success": False, "error": str(e)}

    def _should_synchronize_agent(self, agent: Any, state_type: StateType) -> bool:
        """Check if agent should be synchronized for given state type"""
        # Check agent capabilities
        if hasattr(agent, "supported_state_types"):
            return state_type in agent.supported_state_types

        # Default: synchronize all agents for system state
        return state_type == StateType.SYSTEM_STATE

    async def _create_system_state_snapshot(
        self, agents: Dict[str, Any]
    ) -> StateSnapshot:
        """Create a snapshot of system state"""
        agent_states = {}

        for agent_id, agent in agents.items():
            if hasattr(agent, "get_agent_state"):
                state = agent.get_agent_state()
                agent_states[agent_id] = state

        system_state = {
            "agent_states": agent_states,
            "total_agents": len(agents),
            "active_agents": len(
                [a for a in agents.values() if hasattr(a, "get_agent_state")]
            ),
            "timestamp": datetime.now().isoformat(),
        }

        return await self._create_state_snapshot(
            StateType.SYSTEM_STATE, system_state, "system"
        )

    async def _calculate_state_drift(
        self, current: StateSnapshot, reference: StateSnapshot
    ) -> Dict[str, Any]:
        """Calculate drift between two states"""
        current_data = current.data
        reference_data = reference.data

        # Simple drift calculation
        drift_metrics = {}

        # Compare agent states
        if "agent_states" in current_data and "agent_states" in reference_data:
            current_agents = current_data["agent_states"]
            reference_agents = reference_data["agent_states"]

            agent_drift = {}
            for agent_id in set(current_agents.keys()) | set(reference_agents.keys()):
                current_state = current_agents.get(agent_id, {})
                reference_state = reference_agents.get(agent_id, {})

                # Calculate similarity (simplified)
                similarity = self._calculate_state_similarity(
                    current_state, reference_state
                )
                agent_drift[agent_id] = {
                    "similarity": similarity,
                    "drift": 1.0 - similarity,
                }

            drift_metrics["agent_drift"] = agent_drift

        # Overall drift
        overall_similarity = self._calculate_state_similarity(
            current_data, reference_data
        )
        drift_metrics["overall"] = {
            "similarity": overall_similarity,
            "drift": 1.0 - overall_similarity,
            "significant_drift": overall_similarity < 0.8,  # 80% similarity threshold
        }

        return drift_metrics

    def _calculate_state_similarity(
        self, state1: Dict[str, Any], state2: Dict[str, Any]
    ) -> float:
        """Calculate similarity between two states (0-1)"""
        if state1 == state2:
            return 1.0

        # Convert to JSON strings for comparison
        str1 = json.dumps(state1, sort_keys=True)
        str2 = json.dumps(state2, sort_keys=True)

        # Simple similarity based on string comparison
        # In production, would use more sophisticated metrics
        if len(str1) == 0 and len(str2) == 0:
            return 1.0

        # Use sequence matching for similarity
        import difflib

        similarity = difflib.SequenceMatcher(None, str1, str2).ratio()

        return similarity

    def _get_current_system_snapshot_id(self) -> str:
        """Get ID of current system snapshot"""
        system_snapshots = [
            s
            for s in self.state_snapshots.values()
            if s.state_type == StateType.SYSTEM_STATE
        ]

        if system_snapshots:
            return max(system_snapshots, key=lambda x: x.created_at).snapshot_id
        else:
            return "none"

    def _get_agent_snapshot_id(self, agent: Any) -> str:
        """Get latest snapshot ID for an agent"""
        agent_id = agent.agent_id if hasattr(agent, "agent_id") else "unknown"

        agent_snapshots = [
            s
            for s in self.state_snapshots.values()
            if s.state_type == StateType.AGENT_STATE
            and s.data.get("agent_id") == agent_id
        ]

        if agent_snapshots:
            return max(agent_snapshots, key=lambda x: x.created_at).snapshot_id
        else:
            return "none"

    async def _notify_state_change(
        self, state_type: StateType, snapshot: StateSnapshot
    ):
        """Notify subscribers of state change"""
        if state_type in self.state_subscribers:
            for callback in self.state_subscribers[state_type]:
                try:
                    await callback(snapshot)
                except Exception as e:
                    print(f"Error in state change callback: {e}")

    def subscribe_to_state_changes(self, state_type: StateType, callback: Callable):
        """Subscribe to state changes"""
        if state_type not in self.state_subscribers:
            self.state_subscribers[state_type] = []

        self.state_subscribers[state_type].append(callback)

    def get_state_coordinator_state(self) -> Dict[str, Any]:
        """Get current state coordinator state"""
        return {
            "total_snapshots": len(self.state_snapshots),
            "total_transitions": len(self.state_transitions),
            "state_versions": self.state_versions,
            "subscriber_counts": {
                st.value: len(callbacks)
                for st, callbacks in self.state_subscribers.items()
            },
            "recent_transitions": (
                [t.dict() for t in self.state_transitions[-5:]]  # Last 5 transitions
                if self.state_transitions
                else []
            ),
            "timestamp": datetime.now().isoformat(),
        }
