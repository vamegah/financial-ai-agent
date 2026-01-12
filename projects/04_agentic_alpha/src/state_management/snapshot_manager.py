# projects/04_agentic_alpha/src/state_management/snapshot_manager.py
"""
Snapshot manager for creating and restoring system snapshots
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import pickle
import gzip
from pathlib import Path
import hashlib
import shutil
import tempfile
import pandas as pd


class SnapshotType(str, Enum):
    """Types of snapshots"""

    FULL_SYSTEM = "full_system"
    PORTFOLIO_STATE = "portfolio_state"
    TRADING_STATE = "trading_state"
    RISK_STATE = "risk_state"
    COMPLIANCE_STATE = "compliance_state"
    AGENT_STATE = "agent_state"
    CONFIGURATION = "configuration"


class SnapshotMetadata(BaseModel):
    """Snapshot metadata"""

    snapshot_id: str
    snapshot_type: SnapshotType
    description: str
    created_at: datetime = Field(default_factory=datetime.now)
    created_by: str
    system_version: str
    data_size_bytes: int = 0
    checksum: str
    dependencies: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    parent_snapshot: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "snapshot_type": self.snapshot_type.value,
            "description": self.description,
            "created_at": self.created_at.isoformat(),
            "created_by": self.created_by,
            "system_version": self.system_version,
            "data_size_bytes": self.data_size_bytes,
            "checksum": self.checksum,
            "dependencies": self.dependencies,
            "tags": self.tags,
            "parent_snapshot": self.parent_snapshot,
        }


class SnapshotResult(BaseModel):
    """Snapshot creation/restoration result"""

    snapshot_id: str
    success: bool
    operation: str  # "create", "restore", "delete"
    data_size_bytes: int = 0
    execution_time: timedelta
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.now)


class SnapshotManager:
    """
    Manages system snapshots for backup and recovery
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Snapshot storage
        self.snapshot_dir = Path(config.get("snapshot_dir", "./data/snapshots"))
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        # Metadata storage
        self.metadata_file = self.snapshot_dir / "metadata.json"
        self._load_metadata()

        # Compression settings
        self.compress_snapshots = config.get("compress_snapshots", True)
        self.compression_level = config.get("compression_level", 6)

        # Retention policy
        self.retention_policy = config.get(
            "retention_policy",
            {
                "max_snapshots": 100,
                "max_age_days": 30,
                "keep_daily": 7,
                "keep_weekly": 4,
                "keep_monthly": 12,
            },
        )

        # Performance metrics
        self.metrics = {
            "total_snapshots": 0,
            "snapshots_created": 0,
            "snapshots_restored": 0,
            "snapshots_deleted": 0,
            "total_storage_bytes": 0,
            "avg_creation_time": timedelta(0),
            "avg_restoration_time": timedelta(0),
        }

        # Snapshot dependencies
        self.dependency_graph = {}

    def _load_metadata(self):
        """Load snapshot metadata"""
        self.metadata: Dict[str, SnapshotMetadata] = {}

        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r") as f:
                    data = json.load(f)

                for snapshot_id, meta_data in data.items():
                    meta_data["snapshot_type"] = SnapshotType(
                        meta_data["snapshot_type"]
                    )
                    meta_data["created_at"] = datetime.fromisoformat(
                        meta_data["created_at"]
                    )
                    self.metadata[snapshot_id] = SnapshotMetadata(**meta_data)
            except Exception as e:
                print(f"Failed to load metadata: {e}")
                self.metadata = {}

    def _save_metadata(self):
        """Save snapshot metadata"""
        metadata_dict = {
            snapshot_id: metadata.to_dict()
            for snapshot_id, metadata in self.metadata.items()
        }

        with open(self.metadata_file, "w") as f:
            json.dump(metadata_dict, f, indent=2)

    async def create_snapshot(
        self,
        snapshot_type: SnapshotType,
        data: Dict[str, Any],
        description: str,
        created_by: str,
        system_version: str,
        tags: Optional[List[str]] = None,
        parent_snapshot: Optional[str] = None,
    ) -> SnapshotResult:
        """
        Create a new snapshot
        """
        start_time = datetime.now()

        try:
            # Generate snapshot ID
            snapshot_id = self._generate_snapshot_id(snapshot_type)

            # Prepare snapshot data
            snapshot_data = {
                "metadata": {
                    "snapshot_id": snapshot_id,
                    "snapshot_type": snapshot_type.value,
                    "description": description,
                    "created_at": datetime.now().isoformat(),
                    "created_by": created_by,
                    "system_version": system_version,
                    "parent_snapshot": parent_snapshot,
                    "tags": tags or [],
                },
                "data": data,
            }

            # Calculate checksum
            data_str = json.dumps(data, sort_keys=True)
            checksum = hashlib.sha256(data_str.encode()).hexdigest()

            # Save snapshot
            snapshot_path = await self._save_snapshot_data(snapshot_id, snapshot_data)

            # Create metadata
            metadata = SnapshotMetadata(
                snapshot_id=snapshot_id,
                snapshot_type=snapshot_type,
                description=description,
                created_by=created_by,
                system_version=system_version,
                data_size_bytes=snapshot_path.stat().st_size,
                checksum=checksum,
                dependencies=self._extract_dependencies(data),
                tags=tags or [],
                parent_snapshot=parent_snapshot,
            )

            # Store metadata
            self.metadata[snapshot_id] = metadata
            self._save_metadata()

            # Update dependency graph
            self._update_dependency_graph(snapshot_id, metadata.dependencies)

            # Update metrics
            self.metrics["total_snapshots"] += 1
            self.metrics["snapshots_created"] += 1
            self.metrics["total_storage_bytes"] += metadata.data_size_bytes

            execution_time = datetime.now() - start_time
            self._update_creation_metrics(execution_time)

            # Apply retention policy
            await self._apply_retention_policy()

            return SnapshotResult(
                snapshot_id=snapshot_id,
                success=True,
                operation="create",
                data_size_bytes=metadata.data_size_bytes,
                execution_time=execution_time,
            )

        except Exception as e:
            execution_time = datetime.now() - start_time

            return SnapshotResult(
                snapshot_id="error",
                success=False,
                operation="create",
                execution_time=execution_time,
                errors=[str(e)],
            )

    async def create_full_system_snapshot(
        self,
        system_data: Dict[str, Any],
        description: str,
        created_by: str,
        system_version: str,
    ) -> SnapshotResult:
        """
        Create a full system snapshot
        """
        return await self.create_snapshot(
            snapshot_type=SnapshotType.FULL_SYSTEM,
            data=system_data,
            description=description,
            created_by=created_by,
            system_version=system_version,
            tags=["full_system", "backup"],
        )

    async def restore_snapshot(
        self, snapshot_id: str
    ) -> Tuple[Optional[Dict[str, Any]], SnapshotResult]:
        """
        Restore a snapshot
        """
        start_time = datetime.now()

        try:
            # Check if snapshot exists
            if snapshot_id not in self.metadata:
                result = SnapshotResult(
                    snapshot_id=snapshot_id,
                    success=False,
                    operation="restore",
                    execution_time=datetime.now() - start_time,
                    errors=["Snapshot not found"],
                )
                return None, result

            # Load snapshot data
            snapshot_data = await self._load_snapshot_data(snapshot_id)

            if snapshot_data is None:
                result = SnapshotResult(
                    snapshot_id=snapshot_id,
                    success=False,
                    operation="restore",
                    execution_time=datetime.now() - start_time,
                    errors=["Failed to load snapshot data"],
                )
                return None, result

            # Verify checksum
            metadata = self.metadata[snapshot_id]
            data_str = json.dumps(snapshot_data["data"], sort_keys=True)
            current_checksum = hashlib.sha256(data_str.encode()).hexdigest()

            if current_checksum != metadata.checksum:
                result = SnapshotResult(
                    snapshot_id=snapshot_id,
                    success=False,
                    operation="restore",
                    execution_time=datetime.now() - start_time,
                    errors=["Checksum verification failed"],
                    warnings=["Data integrity may be compromised"],
                )
                return None, result

            # Check dependencies
            missing_deps = []
            for dep in metadata.dependencies:
                if dep not in self.metadata:
                    missing_deps.append(dep)

            if missing_deps:
                result = SnapshotResult(
                    snapshot_id=snapshot_id,
                    success=True,
                    operation="restore",
                    execution_time=datetime.now() - start_time,
                    warnings=[f"Missing dependencies: {missing_deps}"],
                )
            else:
                result = SnapshotResult(
                    snapshot_id=snapshot_id,
                    success=True,
                    operation="restore",
                    execution_time=datetime.now() - start_time,
                )

            # Update metrics
            self.metrics["snapshots_restored"] += 1
            self._update_restoration_metrics(datetime.now() - start_time)

            return snapshot_data["data"], result

        except Exception as e:
            execution_time = datetime.now() - start_time

            result = SnapshotResult(
                snapshot_id=snapshot_id,
                success=False,
                operation="restore",
                execution_time=execution_time,
                errors=[str(e)],
            )
            return None, result

    async def restore_with_dependencies(
        self, snapshot_id: str
    ) -> Dict[str, Dict[str, Any]]:
        """
        Restore a snapshot with all its dependencies
        """
        restored_data = {}

        # Get snapshot and its dependencies
        snapshot_tree = self._get_snapshot_dependency_tree(snapshot_id)

        # Restore in dependency order
        for dep_id in reversed(snapshot_tree):  # Reverse to restore dependencies first
            data, result = await self.restore_snapshot(dep_id)

            if result.success and data:
                restored_data[dep_id] = data
            else:
                raise ValueError(
                    f"Failed to restore dependency {dep_id}: {result.errors}"
                )

        return restored_data

    async def delete_snapshot(self, snapshot_id: str) -> SnapshotResult:
        """
        Delete a snapshot
        """
        start_time = datetime.now()

        try:
            # Check if snapshot exists
            if snapshot_id not in self.metadata:
                return SnapshotResult(
                    snapshot_id=snapshot_id,
                    success=False,
                    operation="delete",
                    execution_time=datetime.now() - start_time,
                    errors=["Snapshot not found"],
                )

            # Check if other snapshots depend on this one
            dependent_snapshots = self._get_dependent_snapshots(snapshot_id)

            if dependent_snapshots:
                return SnapshotResult(
                    snapshot_id=snapshot_id,
                    success=False,
                    operation="delete",
                    execution_time=datetime.now() - start_time,
                    errors=[
                        f"Cannot delete snapshot with dependencies: {dependent_snapshots}"
                    ],
                )

            # Delete snapshot file
            snapshot_path = self.snapshot_dir / f"{snapshot_id}.snapshot"
            if snapshot_path.exists():
                file_size = snapshot_path.stat().st_size
                snapshot_path.unlink()

                # Update storage metrics
                self.metrics["total_storage_bytes"] = max(
                    0, self.metrics["total_storage_bytes"] - file_size
                )

            # Remove from metadata
            del self.metadata[snapshot_id]
            self._save_metadata()

            # Update dependency graph
            self._remove_from_dependency_graph(snapshot_id)

            # Update metrics
            self.metrics["total_snapshots"] -= 1
            self.metrics["snapshots_deleted"] += 1

            execution_time = datetime.now() - start_time

            return SnapshotResult(
                snapshot_id=snapshot_id,
                success=True,
                operation="delete",
                execution_time=execution_time,
            )

        except Exception as e:
            execution_time = datetime.now() - start_time

            return SnapshotResult(
                snapshot_id=snapshot_id,
                success=False,
                operation="delete",
                execution_time=execution_time,
                errors=[str(e)],
            )

    async def list_snapshots(
        self, filters: Optional[Dict[str, Any]] = None
    ) -> List[SnapshotMetadata]:
        """
        List snapshots with optional filtering
        """
        snapshots = list(self.metadata.values())

        if filters:
            filtered_snapshots = []

            for snapshot in snapshots:
                include = True

                for key, value in filters.items():
                    if hasattr(snapshot, key):
                        attr_value = getattr(snapshot, key)

                        if isinstance(attr_value, SnapshotType):
                            attr_value = attr_value.value

                        if isinstance(attr_value, datetime):
                            # Handle date filtering
                            if key == "created_after":
                                include = include and attr_value >= value
                            elif key == "created_before":
                                include = include and attr_value <= value
                            else:
                                include = include and attr_value == value
                        else:
                            include = include and attr_value == value
                    else:
                        # Check in tags
                        if key == "tags":
                            include = include and any(
                                tag in snapshot.tags for tag in value
                            )
                        else:
                            include = False

                if include:
                    filtered_snapshots.append(snapshot)

            snapshots = filtered_snapshots

        # Sort by creation date (newest first)
        snapshots.sort(key=lambda x: x.created_at, reverse=True)

        return snapshots

    async def export_snapshot(
        self, snapshot_id: str, output_path: Path
    ) -> SnapshotResult:
        """
        Export snapshot to external location
        """
        start_time = datetime.now()

        try:
            if snapshot_id not in self.metadata:
                return SnapshotResult(
                    snapshot_id=snapshot_id,
                    success=False,
                    operation="export",
                    execution_time=datetime.now() - start_time,
                    errors=["Snapshot not found"],
                )

            # Get snapshot file
            snapshot_file = self.snapshot_dir / f"{snapshot_id}.snapshot"

            if not snapshot_file.exists():
                return SnapshotResult(
                    snapshot_id=snapshot_id,
                    success=False,
                    operation="export",
                    execution_time=datetime.now() - start_time,
                    errors=["Snapshot file not found"],
                )

            # Copy to output location
            shutil.copy2(snapshot_file, output_path)

            # Also export metadata
            metadata = self.metadata[snapshot_id]
            metadata_file = output_path.with_suffix(".metadata.json")

            with open(metadata_file, "w") as f:
                json.dump(metadata.to_dict(), f, indent=2)

            execution_time = datetime.now() - start_time

            return SnapshotResult(
                snapshot_id=snapshot_id,
                success=True,
                operation="export",
                data_size_bytes=metadata.data_size_bytes,
                execution_time=execution_time,
            )

        except Exception as e:
            execution_time = datetime.now() - start_time

            return SnapshotResult(
                snapshot_id=snapshot_id,
                success=False,
                operation="export",
                execution_time=execution_time,
                errors=[str(e)],
            )

    async def import_snapshot(
        self, snapshot_file: Path, metadata_file: Optional[Path] = None
    ) -> SnapshotResult:
        """
        Import snapshot from external location
        """
        start_time = datetime.now()

        try:
            # Load metadata
            if metadata_file and metadata_file.exists():
                with open(metadata_file, "r") as f:
                    meta_dict = json.load(f)
            else:
                # Try to extract from snapshot file
                snapshot_data = await self._load_snapshot_file(snapshot_file)
                if snapshot_data and "metadata" in snapshot_data:
                    meta_dict = snapshot_data["metadata"]
                else:
                    return SnapshotResult(
                        snapshot_id="unknown",
                        success=False,
                        operation="import",
                        execution_time=datetime.now() - start_time,
                        errors=["Metadata not found"],
                    )

            # Convert metadata
            meta_dict["snapshot_type"] = SnapshotType(meta_dict["snapshot_type"])
            meta_dict["created_at"] = datetime.fromisoformat(meta_dict["created_at"])

            snapshot_id = meta_dict["snapshot_id"]

            # Check if snapshot already exists
            if snapshot_id in self.metadata:
                return SnapshotResult(
                    snapshot_id=snapshot_id,
                    success=False,
                    operation="import",
                    execution_time=datetime.now() - start_time,
                    errors=["Snapshot already exists"],
                )

            # Copy snapshot file
            target_file = self.snapshot_dir / f"{snapshot_id}.snapshot"
            shutil.copy2(snapshot_file, target_file)

            # Create metadata object
            metadata = SnapshotMetadata(**meta_dict)
            metadata.data_size_bytes = target_file.stat().st_size

            # Store metadata
            self.metadata[snapshot_id] = metadata
            self._save_metadata()

            # Update metrics
            self.metrics["total_snapshots"] += 1
            self.metrics["total_storage_bytes"] += metadata.data_size_bytes

            execution_time = datetime.now() - start_time

            return SnapshotResult(
                snapshot_id=snapshot_id,
                success=True,
                operation="import",
                data_size_bytes=metadata.data_size_bytes,
                execution_time=execution_time,
            )

        except Exception as e:
            execution_time = datetime.now() - start_time

            return SnapshotResult(
                snapshot_id="error",
                success=False,
                operation="import",
                execution_time=execution_time,
                errors=[str(e)],
            )

    async def cleanup_old_snapshots(self):
        """Clean up old snapshots based on retention policy"""
        current_time = datetime.now()

        # Get all snapshots
        snapshots = await self.list_snapshots()

        # Sort by creation date (oldest first)
        snapshots.sort(key=lambda x: x.created_at)

        # Apply retention policy
        to_delete = []

        # Keep at most max_snapshots
        max_snapshots = self.retention_policy.get("max_snapshots", 100)
        if len(snapshots) > max_snapshots:
            to_delete.extend(snapshots[: len(snapshots) - max_snapshots])

        # Remove snapshots older than max_age_days
        max_age_days = self.retention_policy.get("max_age_days", 30)
        max_age = timedelta(days=max_age_days)

        for snapshot in snapshots:
            if current_time - snapshot.created_at > max_age:
                if snapshot not in to_delete:
                    to_delete.append(snapshot)

        # Delete selected snapshots
        for snapshot in to_delete:
            # Check if other snapshots depend on this one
            dependent_snapshots = self._get_dependent_snapshots(snapshot.snapshot_id)

            if not dependent_snapshots:
                await self.delete_snapshot(snapshot.snapshot_id)

    async def _save_snapshot_data(
        self, snapshot_id: str, snapshot_data: Dict[str, Any]
    ) -> Path:
        """Save snapshot data to file"""
        snapshot_path = self.snapshot_dir / f"{snapshot_id}.snapshot"

        # Convert to bytes
        data_bytes = pickle.dumps(snapshot_data)

        if self.compress_snapshots:
            # Compress data
            data_bytes = gzip.compress(data_bytes, compresslevel=self.compression_level)

        # Write to file
        with open(snapshot_path, "wb") as f:
            f.write(data_bytes)

        return snapshot_path

    async def _load_snapshot_data(self, snapshot_id: str) -> Optional[Dict[str, Any]]:
        """Load snapshot data from file"""
        snapshot_path = self.snapshot_dir / f"{snapshot_id}.snapshot"

        if not snapshot_path.exists():
            return None

        try:
            with open(snapshot_path, "rb") as f:
                data_bytes = f.read()

            # Check if data is compressed
            try:
                # Try to decompress
                data_bytes = gzip.decompress(data_bytes)
            except gzip.BadGzipFile:
                # Not compressed
                pass

            # Deserialize
            snapshot_data = pickle.loads(data_bytes)

            return snapshot_data

        except Exception as e:
            print(f"Failed to load snapshot {snapshot_id}: {e}")
            return None

    async def _load_snapshot_file(
        self, snapshot_file: Path
    ) -> Optional[Dict[str, Any]]:
        """Load snapshot data from arbitrary file"""
        try:
            with open(snapshot_file, "rb") as f:
                data_bytes = f.read()

            # Check if data is compressed
            try:
                data_bytes = gzip.decompress(data_bytes)
            except gzip.BadGzipFile:
                pass

            snapshot_data = pickle.loads(data_bytes)
            return snapshot_data

        except Exception as e:
            print(f"Failed to load snapshot file {snapshot_file}: {e}")
            return None

    def _generate_snapshot_id(self, snapshot_type: SnapshotType) -> str:
        """Generate unique snapshot ID"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        random_suffix = hashlib.md5(
            str(datetime.now().timestamp()).encode()
        ).hexdigest()[:8]
        return f"{snapshot_type.value}_{timestamp}_{random_suffix}"

    def _extract_dependencies(self, data: Dict[str, Any]) -> List[str]:
        """Extract dependencies from snapshot data"""
        dependencies = []

        # Look for references to other snapshots
        for key, value in data.items():
            if isinstance(value, dict):
                if "snapshot_id" in value:
                    dependencies.append(value["snapshot_id"])
                else:
                    # Recursively check nested dictionaries
                    dependencies.extend(self._extract_dependencies(value))
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        dependencies.extend(self._extract_dependencies(item))

        return list(set(dependencies))

    def _update_dependency_graph(self, snapshot_id: str, dependencies: List[str]):
        """Update dependency graph"""
        self.dependency_graph[snapshot_id] = dependencies

    def _remove_from_dependency_graph(self, snapshot_id: str):
        """Remove snapshot from dependency graph"""
        if snapshot_id in self.dependency_graph:
            del self.dependency_graph[snapshot_id]

        # Remove from other snapshots' dependencies
        for other_id, deps in self.dependency_graph.items():
            if snapshot_id in deps:
                deps.remove(snapshot_id)

    def _get_dependent_snapshots(self, snapshot_id: str) -> List[str]:
        """Get snapshots that depend on the given snapshot"""
        dependents = []

        for other_id, deps in self.dependency_graph.items():
            if snapshot_id in deps:
                dependents.append(other_id)

        return dependents

    def _get_snapshot_dependency_tree(self, snapshot_id: str) -> List[str]:
        """Get complete dependency tree for a snapshot"""
        visited = set()
        tree = []

        def traverse(current_id):
            if current_id in visited:
                return

            visited.add(current_id)

            # Add dependencies first
            if current_id in self.dependency_graph:
                for dep_id in self.dependency_graph[current_id]:
                    traverse(dep_id)

            # Add current snapshot
            tree.append(current_id)

        traverse(snapshot_id)
        return tree

    async def _apply_retention_policy(self):
        """Apply retention policy"""
        await self.cleanup_old_snapshots()

    def _update_creation_metrics(self, execution_time: timedelta):
        """Update creation performance metrics"""
        current_avg = self.metrics["avg_creation_time"]
        total_creations = self.metrics["snapshots_created"]

        if total_creations == 0:
            self.metrics["avg_creation_time"] = execution_time
        else:
            self.metrics["avg_creation_time"] = (
                current_avg * total_creations + execution_time
            ) / (total_creations + 1)

    def _update_restoration_metrics(self, execution_time: timedelta):
        """Update restoration performance metrics"""
        current_avg = self.metrics["avg_restoration_time"]
        total_restorations = self.metrics["snapshots_restored"]

        if total_restorations == 0:
            self.metrics["avg_restoration_time"] = execution_time
        else:
            self.metrics["avg_restoration_time"] = (
                current_avg * total_restorations + execution_time
            ) / (total_restorations + 1)

    def get_snapshot_manager_stats(self) -> Dict[str, Any]:
        """Get snapshot manager statistics"""
        # Calculate storage by type
        storage_by_type = {}
        for metadata in self.metadata.values():
            snapshot_type = metadata.snapshot_type.value
            storage_by_type[snapshot_type] = (
                storage_by_type.get(snapshot_type, 0) + metadata.data_size_bytes
            )

        return {
            "metrics": {
                **self.metrics,
                "avg_creation_time_seconds": self.metrics[
                    "avg_creation_time"
                ].total_seconds(),
                "avg_restoration_time_seconds": self.metrics[
                    "avg_restoration_time"
                ].total_seconds(),
                "storage_by_type_mb": {
                    k: v / (1024 * 1024) for k, v in storage_by_type.items()
                },
            },
            "storage": {
                "snapshot_dir": str(self.snapshot_dir),
                "total_snapshots": len(self.metadata),
                "total_storage_mb": self.metrics["total_storage_bytes"] / (1024 * 1024),
            },
            "configuration": {
                "compress_snapshots": self.compress_snapshots,
                "compression_level": self.compression_level,
                "retention_policy": self.retention_policy,
            },
            "dependency_graph_size": len(self.dependency_graph),
            "timestamp": datetime.now().isoformat(),
        }
