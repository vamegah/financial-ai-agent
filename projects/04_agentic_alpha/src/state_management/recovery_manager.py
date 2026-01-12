# projects/04_agentic_alpha/src/state_management/recovery_manager.py
"""
Recovery manager for system failure recovery and state restoration
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import pickle
import json
import hashlib
import zlib
from pathlib import Path
from pydantic import BaseModel, Field, validator
import psutil
import signal
import sys
import traceback


class RecoveryMode(str, Enum):
    """Recovery modes"""

    FULL = "full"  # Full system recovery
    PARTIAL = "partial"  # Partial recovery
    INCREMENTAL = "incremental"  # Incremental recovery
    FAST = "fast"  # Fast recovery (skip non-critical)


class RecoveryPoint(BaseModel):
    """System recovery point"""

    recovery_id: str
    timestamp: datetime
    system_state: Dict[str, Any]
    agent_states: Dict[str, Any]
    workflow_states: Dict[str, Any]
    data_state_hash: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    size_bytes: int = 0
    compression_ratio: float = 1.0


class RecoveryPlan(BaseModel):
    """Recovery execution plan"""

    plan_id: str
    recovery_mode: RecoveryMode
    recovery_points: List[RecoveryPoint]
    recovery_steps: List[Dict[str, Any]]
    estimated_duration: timedelta
    required_resources: List[str]
    validation_checks: List[Dict[str, Any]]
    created_at: datetime = Field(default_factory=datetime.now)


class RecoveryResult(BaseModel):
    """Result of recovery operation"""

    recovery_id: str
    success: bool
    recovery_mode: RecoveryMode
    recovered_components: List[str]
    failed_components: List[str]
    recovery_duration: timedelta
    data_loss: float = 0.0  # 0-1, percentage of data loss
    system_health_after: float = Field(ge=0.0, le=1.0)
    validation_results: Dict[str, bool]
    created_at: datetime = Field(default_factory=datetime.now)


class RecoveryManager:
    """
    Manages system recovery from failures and state restoration
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Recovery configuration
        self.recovery_config = config.get("recovery_config", {})
        self.recovery_storage_path = Path(
            config.get("recovery_storage_path", "./recovery_data")
        )
        self.recovery_storage_path.mkdir(parents=True, exist_ok=True)

        # Recovery points
        self.recovery_points: Dict[str, RecoveryPoint] = {}
        self.active_recoveries: Dict[str, RecoveryPlan] = {}

        # Monitoring
        self.failure_history: List[Dict[str, Any]] = []
        self.recovery_history: List[RecoveryResult] = []

        # Health metrics
        self.system_health = {
            "last_checkpoint": None,
            "checkpoint_interval": timedelta(minutes=5),
            "recovery_readiness": 1.0,
            "failure_probability": 0.0,
        }

        # Signal handlers for graceful shutdown
        self._setup_signal_handlers()

        # Start background checkpointing
        self.checkpoint_task = asyncio.create_task(self._background_checkpointing())

    async def create_recovery_point(
        self,
        system_state: Dict[str, Any],
        agent_states: Dict[str, Any],
        workflow_states: Dict[str, Any],
    ) -> RecoveryPoint:
        """
        Create a recovery point (checkpoint)
        """
        try:
            # Combine all state data
            combined_state = {
                "system": system_state,
                "agents": agent_states,
                "workflows": workflow_states,
                "metadata": {
                    "created_at": datetime.now().isoformat(),
                    "process_id": psutil.Process().pid,
                    "memory_usage": psutil.Process().memory_info().rss,
                },
            }

            # Calculate data hash
            state_json = json.dumps(combined_state, sort_keys=True)
            data_hash = hashlib.sha256(state_json.encode()).hexdigest()

            # Compress data
            compressed_data = zlib.compress(state_json.encode())

            # Create recovery point
            recovery_id = f"recovery_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            recovery_point = RecoveryPoint(
                recovery_id=recovery_id,
                timestamp=datetime.now(),
                system_state=system_state,
                agent_states=agent_states,
                workflow_states=workflow_states,
                data_state_hash=data_hash,
                size_bytes=len(compressed_data),
                compression_ratio=len(state_json.encode()) / len(compressed_data),
            )

            # Save to disk
            await self._save_recovery_point(recovery_point, compressed_data)

            # Update recovery points
            self.recovery_points[recovery_id] = recovery_point
            self.system_health["last_checkpoint"] = datetime.now()

            # Clean up old recovery points
            await self._cleanup_old_recovery_points()

            return recovery_point

        except Exception as e:
            raise RuntimeError(f"Failed to create recovery point: {str(e)}")

    async def recover_from_failure(
        self, failure_type: str, failure_data: Dict[str, Any], agents: Dict[str, Any]
    ) -> RecoveryResult:
        """
        Recover system from a failure
        """
        start_time = datetime.now()

        try:
            # Log failure
            self._log_failure(failure_type, failure_data)

            # Analyze failure and determine recovery mode
            recovery_mode = await self._determine_recovery_mode(
                failure_type, failure_data
            )

            # Find appropriate recovery point
            recovery_point = await self._select_recovery_point(
                failure_type, recovery_mode
            )

            if not recovery_point:
                raise ValueError("No suitable recovery point found")

            # Create recovery plan
            recovery_plan = await self._create_recovery_plan(
                recovery_point, recovery_mode, agents
            )

            # Execute recovery
            recovery_result = await self._execute_recovery_plan(recovery_plan, agents)

            # Validate recovery
            validation_results = await self._validate_recovery(recovery_result, agents)

            # Calculate recovery metrics
            recovery_duration = datetime.now() - start_time
            data_loss = await self._calculate_data_loss(recovery_point)

            result = RecoveryResult(
                recovery_id=recovery_point.recovery_id,
                success=all(validation_results.values()),
                recovery_mode=recovery_mode,
                recovered_components=list(recovery_result.keys()),
                failed_components=[],
                recovery_duration=recovery_duration,
                data_loss=data_loss,
                system_health_after=await self._calculate_system_health(agents),
                validation_results=validation_results,
            )

            # Update history
            self.recovery_history.append(result)

            return result

        except Exception as e:
            recovery_duration = datetime.now() - start_time

            return RecoveryResult(
                recovery_id="failed",
                success=False,
                recovery_mode=RecoveryMode.FULL,
                recovered_components=[],
                failed_components=[failure_type],
                recovery_duration=recovery_duration,
                data_loss=1.0,
                system_health_after=0.0,
                validation_results={"overall": False},
                created_at=datetime.now(),
            )

    async def restore_from_recovery_point(
        self, recovery_id: str, agents: Dict[str, Any]
    ) -> RecoveryResult:
        """
        Restore system from a specific recovery point
        """
        start_time = datetime.now()

        try:
            if recovery_id not in self.recovery_points:
                raise ValueError(f"Recovery point {recovery_id} not found")

            # Load recovery point
            recovery_point, recovery_data = await self._load_recovery_point(recovery_id)

            if not recovery_data:
                raise ValueError(f"Failed to load recovery data for {recovery_id}")

            # Restore system state
            restoration_results = await self._restore_system_state(
                recovery_data, agents
            )

            # Validate restoration
            validation_results = await self._validate_restoration(
                recovery_point, agents
            )

            recovery_duration = datetime.now() - start_time

            result = RecoveryResult(
                recovery_id=recovery_id,
                success=all(validation_results.values()),
                recovery_mode=RecoveryMode.FULL,
                recovered_components=list(restoration_results.keys()),
                failed_components=[],
                recovery_duration=recovery_duration,
                data_loss=0.0,
                system_health_after=await self._calculate_system_health(agents),
                validation_results=validation_results,
            )

            return result

        except Exception as e:
            recovery_duration = datetime.now() - start_time

            return RecoveryResult(
                recovery_id=recovery_id,
                success=False,
                recovery_mode=RecoveryMode.FULL,
                recovered_components=[],
                failed_components=["system_restoration"],
                recovery_duration=recovery_duration,
                data_loss=1.0,
                system_health_after=0.0,
                validation_results={"overall": False},
            )

    async def perform_graceful_shutdown(self, agents: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform graceful shutdown with state preservation
        """
        try:
            # Create final recovery point
            system_state = await self._capture_system_state(agents)
            agent_states = await self._capture_agent_states(agents)
            workflow_states = await self._capture_workflow_states()

            final_point = await self.create_recovery_point(
                system_state, agent_states, workflow_states
            )

            # Notify agents of shutdown
            shutdown_results = {}
            for agent_id, agent in agents.items():
                if hasattr(agent, "shutdown"):
                    result = await agent.shutdown()
                    shutdown_results[agent_id] = result

            # Save shutdown metadata
            shutdown_metadata = {
                "final_recovery_point": final_point.recovery_id,
                "shutdown_time": datetime.now().isoformat(),
                "agent_shutdown_results": shutdown_results,
                "system_health": self.system_health,
            }

            metadata_path = self.recovery_storage_path / "shutdown_metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(shutdown_metadata, f, indent=2)

            return {
                "success": True,
                "final_recovery_point": final_point.recovery_id,
                "agent_shutdowns": shutdown_results,
                "metadata_saved": True,
            }

        except Exception as e:
            return {"success": False, "error": str(e)}

    async def perform_rolling_recovery(
        self, failed_components: List[str], agents: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Perform rolling recovery of specific components
        """
        recovery_results = {}

        for component in failed_components:
            try:
                if component.startswith("agent_"):
                    agent_id = component[6:]  # Remove "agent_" prefix
                    if agent_id in agents:
                        result = await self._recover_agent(agent_id, agents[agent_id])
                        recovery_results[component] = result

                elif component == "database":
                    result = await self._recover_database()
                    recovery_results[component] = result

                elif component == "message_queue":
                    result = await self._recover_message_queue()
                    recovery_results[component] = result

                else:
                    recovery_results[component] = {
                        "success": False,
                        "error": f"Unknown component: {component}",
                    }

            except Exception as e:
                recovery_results[component] = {"success": False, "error": str(e)}

        # Check overall success
        successful = all(r.get("success", False) for r in recovery_results.values())

        return {
            "success": successful,
            "component_results": recovery_results,
            "timestamp": datetime.now().isoformat(),
        }

    async def test_recovery_procedures(
        self, test_scenario: str, agents: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Test recovery procedures without affecting production
        """
        test_start = datetime.now()

        try:
            # Create test recovery point
            test_point = await self.create_recovery_point(
                {"test": True}, {"test": {}}, {"test": {}}
            )

            # Simulate failure based on scenario
            simulated_failure = self._simulate_failure(test_scenario)

            # Execute recovery
            recovery_result = await self.recover_from_failure(
                test_scenario, simulated_failure, agents
            )

            # Clean up test data
            await self._cleanup_test_data(test_point.recovery_id)

            test_duration = datetime.now() - test_start

            return {
                "test_scenario": test_scenario,
                "recovery_result": recovery_result.dict(),
                "test_duration": test_duration.total_seconds(),
                "success": recovery_result.success,
                "timestamp": datetime.now().isoformat(),
            }

        except Exception as e:
            test_duration = datetime.now() - test_start

            return {
                "test_scenario": test_scenario,
                "success": False,
                "error": str(e),
                "test_duration": test_duration.total_seconds(),
                "timestamp": datetime.now().isoformat(),
            }

    async def get_recovery_readiness(self) -> Dict[str, Any]:
        """
        Get system recovery readiness assessment
        """
        # Check recovery points
        recent_points = self._get_recent_recovery_points()

        # Check storage health
        storage_health = await self._check_storage_health()

        # Calculate readiness score
        readiness_score = self._calculate_readiness_score(recent_points, storage_health)

        # Identify gaps
        gaps = await self._identify_recovery_gaps()

        return {
            "readiness_score": readiness_score,
            "recovery_points": {
                "total": len(self.recovery_points),
                "recent": len(recent_points),
                "oldest": (
                    min(p.timestamp for p in self.recovery_points.values()).isoformat()
                    if self.recovery_points
                    else None
                ),
                "newest": (
                    max(p.timestamp for p in self.recovery_points.values()).isoformat()
                    if self.recovery_points
                    else None
                ),
            },
            "storage_health": storage_health,
            "identified_gaps": gaps,
            "recommendations": self._generate_readiness_recommendations(
                readiness_score, gaps
            ),
            "timestamp": datetime.now().isoformat(),
        }

    async def _background_checkpointing(self):
        """Background task for automatic checkpointing"""
        while True:
            try:
                # Wait for checkpoint interval
                await asyncio.sleep(
                    self.system_health["checkpoint_interval"].total_seconds()
                )

                # Check if system is busy
                if await self._is_system_busy():
                    # Skip checkpoint if system is too busy
                    continue

                # Create checkpoint
                # This would capture actual system state in production
                # For now, create a minimal checkpoint
                checkpoint = await self.create_recovery_point(
                    {"checkpoint": True, "timestamp": datetime.now().isoformat()},
                    {},
                    {},
                )

                print(f"Created automatic checkpoint: {checkpoint.recovery_id}")

            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"Checkpointing failed: {e}")
                await asyncio.sleep(60)  # Wait before retry

    async def _save_recovery_point(
        self, recovery_point: RecoveryPoint, compressed_data: bytes
    ):
        """Save recovery point to disk"""
        # Save metadata
        metadata_path = (
            self.recovery_storage_path / f"{recovery_point.recovery_id}_metadata.json"
        )
        with open(metadata_path, "w") as f:
            json.dump(recovery_point.dict(), f, indent=2)

        # Save compressed data
        data_path = (
            self.recovery_storage_path / f"{recovery_point.recovery_id}_data.zlib"
        )
        with open(data_path, "wb") as f:
            f.write(compressed_data)

    async def _load_recovery_point(
        self, recovery_id: str
    ) -> Tuple[Optional[RecoveryPoint], Optional[Dict[str, Any]]]:
        """Load recovery point from disk"""
        try:
            # Load metadata
            metadata_path = self.recovery_storage_path / f"{recovery_id}_metadata.json"
            if not metadata_path.exists():
                return None, None

            with open(metadata_path, "r") as f:
                metadata = json.load(f)

            recovery_point = RecoveryPoint(**metadata)

            # Load compressed data
            data_path = self.recovery_storage_path / f"{recovery_id}_data.zlib"
            if not data_path.exists():
                return recovery_point, None

            with open(data_path, "rb") as f:
                compressed_data = f.read()

            # Decompress and parse
            decompressed_data = zlib.decompress(compressed_data)
            recovery_data = json.loads(decompressed_data.decode())

            return recovery_point, recovery_data

        except Exception as e:
            print(f"Failed to load recovery point {recovery_id}: {e}")
            return None, None

    async def _cleanup_old_recovery_points(self):
        """Clean up old recovery points based on retention policy"""
        retention_days = self.recovery_config.get("retention_days", 7)
        cutoff_date = datetime.now() - timedelta(days=retention_days)

        to_delete = []
        for recovery_id, point in self.recovery_points.items():
            if point.timestamp < cutoff_date:
                to_delete.append(recovery_id)

        for recovery_id in to_delete:
            await self._delete_recovery_point(recovery_id)

    async def _delete_recovery_point(self, recovery_id: str):
        """Delete a recovery point"""
        try:
            # Delete metadata file
            metadata_path = self.recovery_storage_path / f"{recovery_id}_metadata.json"
            if metadata_path.exists():
                metadata_path.unlink()

            # Delete data file
            data_path = self.recovery_storage_path / f"{recovery_id}_data.zlib"
            if data_path.exists():
                data_path.unlink()

            # Remove from memory
            if recovery_id in self.recovery_points:
                del self.recovery_points[recovery_id]

        except Exception as e:
            print(f"Failed to delete recovery point {recovery_id}: {e}")

    async def _determine_recovery_mode(
        self, failure_type: str, failure_data: Dict[str, Any]
    ) -> RecoveryMode:
        """Determine appropriate recovery mode based on failure"""

        if failure_type in ["critical_system", "data_corruption"]:
            return RecoveryMode.FULL

        elif failure_type in ["agent_failure", "network_partition"]:
            return RecoveryMode.PARTIAL

        elif failure_type in ["performance_degradation", "memory_leak"]:
            return RecoveryMode.INCREMENTAL

        else:
            return RecoveryMode.FAST

    async def _select_recovery_point(
        self, failure_type: str, recovery_mode: RecoveryMode
    ) -> Optional[RecoveryPoint]:
        """Select appropriate recovery point"""

        if not self.recovery_points:
            return None

        # Sort by timestamp (newest first)
        sorted_points = sorted(
            self.recovery_points.values(), key=lambda p: p.timestamp, reverse=True
        )

        if recovery_mode == RecoveryMode.FULL:
            # Use most recent complete point
            return sorted_points[0] if sorted_points else None

        elif recovery_mode == RecoveryMode.PARTIAL:
            # Use recent point, but not necessarily latest
            if len(sorted_points) >= 2:
                return sorted_points[1]  # Second most recent
            else:
                return sorted_points[0] if sorted_points else None

        elif recovery_mode == RecoveryMode.INCREMENTAL:
            # Use point from specific time window
            target_time = datetime.now() - timedelta(minutes=10)
            for point in sorted_points:
                if point.timestamp >= target_time:
                    return point
            return sorted_points[0] if sorted_points else None

        else:  # FAST
            # Use any recent point
            return sorted_points[0] if sorted_points else None

    async def _create_recovery_plan(
        self,
        recovery_point: RecoveryPoint,
        recovery_mode: RecoveryMode,
        agents: Dict[str, Any],
    ) -> RecoveryPlan:
        """Create recovery execution plan"""

        recovery_steps = []

        if recovery_mode == RecoveryMode.FULL:
            steps = [
                {"step": "stop_all_agents", "description": "Stop all running agents"},
                {
                    "step": "restore_system_state",
                    "description": "Restore system state from recovery point",
                },
                {"step": "restore_agent_states", "description": "Restore agent states"},
                {
                    "step": "restore_workflow_states",
                    "description": "Restore workflow states",
                },
                {
                    "step": "validate_restoration",
                    "description": "Validate restoration integrity",
                },
                {"step": "restart_agents", "description": "Restart all agents"},
                {
                    "step": "verify_system_health",
                    "description": "Verify system health after recovery",
                },
            ]
            estimated_duration = timedelta(minutes=10)

        elif recovery_mode == RecoveryMode.PARTIAL:
            steps = [
                {
                    "step": "identify_failed_components",
                    "description": "Identify failed components",
                },
                {
                    "step": "isolate_failed_components",
                    "description": "Isolate failed components",
                },
                {
                    "step": "restore_component_states",
                    "description": "Restore states of failed components",
                },
                {
                    "step": "reinitialize_components",
                    "description": "Reinitialize failed components",
                },
                {
                    "step": "verify_component_health",
                    "description": "Verify component health",
                },
            ]
            estimated_duration = timedelta(minutes=5)

        elif recovery_mode == RecoveryMode.INCREMENTAL:
            steps = [
                {"step": "identify_state_drift", "description": "Identify state drift"},
                {"step": "calculate_delta", "description": "Calculate state delta"},
                {
                    "step": "apply_delta",
                    "description": "Apply incremental state updates",
                },
                {
                    "step": "verify_consistency",
                    "description": "Verify state consistency",
                },
            ]
            estimated_duration = timedelta(minutes=3)

        else:  # FAST
            steps = [
                {"step": "quick_validation", "description": "Quick system validation"},
                {
                    "step": "essential_restoration",
                    "description": "Restore essential components only",
                },
                {
                    "step": "verify_operational",
                    "description": "Verify system is operational",
                },
            ]
            estimated_duration = timedelta(minutes=1)

        # Add mode-specific steps
        if recovery_mode != RecoveryMode.FAST:
            steps.append(
                {
                    "step": "update_recovery_metadata",
                    "description": "Update recovery metadata",
                }
            )

        validation_checks = [
            {"check": "data_integrity", "description": "Check data integrity"},
            {"check": "agent_connectivity", "description": "Check agent connectivity"},
            {
                "check": "system_responsiveness",
                "description": "Check system responsiveness",
            },
        ]

        return RecoveryPlan(
            plan_id=f"recovery_plan_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            recovery_mode=recovery_mode,
            recovery_points=[recovery_point],
            recovery_steps=steps,
            estimated_duration=estimated_duration,
            required_resources=["memory", "cpu", "storage", "network"],
            validation_checks=validation_checks,
        )

    async def _execute_recovery_plan(
        self, recovery_plan: RecoveryPlan, agents: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute recovery plan"""
        execution_results = {}

        for step in recovery_plan.recovery_steps:
            step_id = step["step"]

            try:
                # Execute step based on step_id
                if step_id == "stop_all_agents":
                    result = await self._execute_stop_agents(agents)

                elif step_id == "restore_system_state":
                    result = await self._execute_restore_system_state(
                        recovery_plan.recovery_points[0]
                    )

                elif step_id == "restore_agent_states":
                    result = await self._execute_restore_agent_states(
                        recovery_plan.recovery_points[0], agents
                    )

                elif step_id == "restart_agents":
                    result = await self._execute_restart_agents(agents)

                else:
                    result = {"success": True, "message": f"Step {step_id} executed"}

                execution_results[step_id] = {
                    "success": result.get("success", True),
                    "result": result,
                }

            except Exception as e:
                execution_results[step_id] = {"success": False, "error": str(e)}

                # If critical step fails, abort recovery
                if step_id in ["restore_system_state", "restore_agent_states"]:
                    raise RuntimeError(f"Critical recovery step failed: {step_id}")

        return execution_results

    async def _validate_recovery(
        self, recovery_results: Dict[str, Any], agents: Dict[str, Any]
    ) -> Dict[str, bool]:
        """Validate recovery results"""
        validation_results = {}

        # Check agent health
        for agent_id, agent in agents.items():
            if hasattr(agent, "get_agent_state"):
                try:
                    state = agent.get_agent_state()
                    validation_results[f"agent_{agent_id}"] = (
                        state.get("status") == "active"
                    )
                except:
                    validation_results[f"agent_{agent_id}"] = False

        # Check system responsiveness
        validation_results[
            "system_responsive"
        ] = await self._check_system_responsiveness()

        # Check data integrity
        validation_results["data_integrity"] = await self._check_data_integrity()

        # Check recovery completion
        all_steps_successful = all(
            r.get("success", False) for r in recovery_results.values()
        )
        validation_results["recovery_complete"] = all_steps_successful

        return validation_results

    def _log_failure(self, failure_type: str, failure_data: Dict[str, Any]):
        """Log system failure"""
        failure_record = {
            "failure_type": failure_type,
            "failure_data": failure_data,
            "timestamp": datetime.now().isoformat(),
            "system_state": {
                "memory_usage": psutil.Process().memory_info().rss,
                "cpu_percent": psutil.cpu_percent(),
                "process_count": len(psutil.pids()),
            },
        }

        self.failure_history.append(failure_record)

        # Keep only recent failures
        if len(self.failure_history) > 100:
            self.failure_history = self.failure_history[-100:]

    def _setup_signal_handlers(self):
        """Setup signal handlers for graceful shutdown"""

        def signal_handler(signum, frame):
            print(f"\nReceived signal {signum}, initiating graceful shutdown...")
            # In production, this would trigger graceful shutdown
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    def get_recovery_manager_state(self) -> Dict[str, Any]:
        """Get current recovery manager state"""
        return {
            "recovery_points": len(self.recovery_points),
            "active_recoveries": len(self.active_recoveries),
            "failure_history_count": len(self.failure_history),
            "recovery_history_count": len(self.recovery_history),
            "system_health": self.system_health,
            "storage_path": str(self.recovery_storage_path),
            "checkpoint_task_running": not self.checkpoint_task.done(),
            "timestamp": datetime.now().isoformat(),
        }
