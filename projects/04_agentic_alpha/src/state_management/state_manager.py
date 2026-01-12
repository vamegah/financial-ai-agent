# projects/04_agentic_alpha/src/state_management/state_manager.py
"""
Persistent state manager for multi-agent trading system
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import csv
import pickle
from pathlib import Path
import hashlib
import pandas as pd


class StateType(str, Enum):
    """Types of system state"""

    TRADING_STATE = "trading_state"
    PORTFOLIO_STATE = "portfolio_state"
    RISK_STATE = "risk_state"
    COMPLIANCE_STATE = "compliance_state"
    AGENT_STATE = "agent_state"
    SYSTEM_STATE = "system_state"


class StateRecord(BaseModel):
    """Individual state record"""

    record_id: str
    state_type: StateType
    entity_id: str  # e.g., portfolio_id, agent_id
    state_data: Dict[str, Any]
    version: int = 1
    parent_record: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    checksum: str

    @validator("checksum", always=True)
    def calculate_checksum(cls, v, values):
        """Calculate checksum of state data"""
        data = values.get("state_data", {})
        data_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()

    def to_csv_row(self) -> List[str]:
        """Convert to CSV row format"""
        return [
            self.record_id,
            self.state_type.value,
            self.entity_id,
            json.dumps(self.state_data),
            str(self.version),
            self.parent_record or "",
            self.created_at.isoformat(),
            self.updated_at.isoformat(),
            self.checksum,
        ]


class StateManager:
    """
    Manages persistent state for the trading system using CSV files
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # State storage configuration
        self.data_dir = Path(config.get("data_dir", "./data/state"))
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # State files
        self.state_files = {
            StateType.TRADING_STATE: self.data_dir / "trading_state.csv",
            StateType.PORTFOLIO_STATE: self.data_dir / "portfolio_state.csv",
            StateType.RISK_STATE: self.data_dir / "risk_state.csv",
            StateType.COMPLIANCE_STATE: self.data_dir / "compliance_state.csv",
            StateType.AGENT_STATE: self.data_dir / "agent_state.csv",
            StateType.SYSTEM_STATE: self.data_dir / "system_state.csv",
        }

        # Initialize CSV files
        self._initialize_state_files()

        # In-memory cache for performance
        self.state_cache: Dict[str, Dict[str, StateRecord]] = {}
        self._load_state_cache()

        # State change listeners
        self.state_listeners: List[callable] = []

        # State validation rules
        self.validation_rules = config.get("validation_rules", {})

        # Performance metrics
        self.metrics = {
            "total_records": 0,
            "state_updates": 0,
            "state_queries": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "avg_write_time": timedelta(0),
            "avg_read_time": timedelta(0),
        }

    def _initialize_state_files(self):
        """Initialize CSV files with headers if they don't exist"""
        headers = [
            "record_id",
            "state_type",
            "entity_id",
            "state_data",
            "version",
            "parent_record",
            "created_at",
            "updated_at",
            "checksum",
        ]

        for state_file in self.state_files.values():
            if not state_file.exists():
                with open(state_file, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(headers)

    def _load_state_cache(self):
        """Load state data into memory cache"""
        for state_type, state_file in self.state_files.items():
            if state_file.exists():
                df = pd.read_csv(state_file)
                self.state_cache[state_type.value] = {}

                for _, row in df.iterrows():
                    record = StateRecord(
                        record_id=row["record_id"],
                        state_type=StateType(row["state_type"]),
                        entity_id=row["entity_id"],
                        state_data=json.loads(row["state_data"]),
                        version=int(row["version"]),
                        parent_record=(
                            row["parent_record"]
                            if pd.notna(row["parent_record"])
                            else None
                        ),
                        created_at=datetime.fromisoformat(row["created_at"]),
                        updated_at=datetime.fromisoformat(row["updated_at"]),
                        checksum=row["checksum"],
                    )
                    self.state_cache[state_type.value][row["entity_id"]] = record

        # Calculate total records
        self.metrics["total_records"] = sum(
            len(records) for records in self.state_cache.values()
        )

    async def save_state(
        self,
        state_type: StateType,
        entity_id: str,
        state_data: Dict[str, Any],
        parent_record: Optional[str] = None,
    ) -> StateRecord:
        """
        Save state to persistent storage
        """
        start_time = datetime.now()

        try:
            # Validate state data
            validation_result = self._validate_state_data(state_type, state_data)
            if not validation_result["valid"]:
                raise ValueError(
                    f"State validation failed: {validation_result['errors']}"
                )

            # Check if entity already has state
            existing_record = self._get_existing_record(state_type, entity_id)

            if existing_record:
                # Update existing record
                new_version = existing_record.version + 1

                # Check if state has actually changed
                existing_checksum = existing_record.checksum
                new_checksum = hashlib.sha256(
                    json.dumps(state_data, sort_keys=True).encode()
                ).hexdigest()

                if existing_checksum == new_checksum:
                    # No change, return existing record
                    self.metrics["cache_hits"] += 1
                    return existing_record

                record = StateRecord(
                    record_id=f"{state_type.value}_{entity_id}_v{new_version}",
                    state_type=state_type,
                    entity_id=entity_id,
                    state_data=state_data,
                    version=new_version,
                    parent_record=existing_record.record_id,
                    checksum=new_checksum,
                )
            else:
                # Create new record
                record = StateRecord(
                    record_id=f"{state_type.value}_{entity_id}_v1",
                    state_type=state_type,
                    entity_id=entity_id,
                    state_data=state_data,
                    parent_record=parent_record,
                )

            # Save to CSV
            await self._save_to_csv(record)

            # Update cache
            if state_type.value not in self.state_cache:
                self.state_cache[state_type.value] = {}
            self.state_cache[state_type.value][entity_id] = record

            # Update metrics
            self.metrics["state_updates"] += 1
            self.metrics["total_records"] += 1 if not existing_record else 0

            # Notify listeners
            await self._notify_state_change(record)

            # Update performance metrics
            execution_time = datetime.now() - start_time
            self._update_write_metrics(execution_time)

            return record

        except Exception as e:
            execution_time = datetime.now() - start_time
            self._update_write_metrics(execution_time)
            raise e

    async def save_bulk_state(
        self, state_records: List[Tuple[StateType, str, Dict[str, Any]]]
    ) -> List[StateRecord]:
        """
        Save multiple state records in bulk
        """
        start_time = datetime.now()
        saved_records = []

        try:
            for state_type, entity_id, state_data in state_records:
                record = await self.save_state(state_type, entity_id, state_data)
                saved_records.append(record)

            return saved_records

        finally:
            execution_time = datetime.now() - start_time
            self._update_write_metrics(execution_time)

    async def load_state(
        self, state_type: StateType, entity_id: str, version: Optional[int] = None
    ) -> Optional[StateRecord]:
        """
        Load state from persistent storage
        """
        start_time = datetime.now()

        try:
            # Check cache first
            cache_key = f"{state_type.value}_{entity_id}"
            if state_type.value in self.state_cache:
                if entity_id in self.state_cache[state_type.value]:
                    cached_record = self.state_cache[state_type.value][entity_id]

                    if version is None or cached_record.version == version:
                        self.metrics["cache_hits"] += 1
                        self.metrics["state_queries"] += 1

                        execution_time = datetime.now() - start_time
                        self._update_read_metrics(execution_time)

                        return cached_record

            self.metrics["cache_misses"] += 1

            # Load from CSV
            record = await self._load_from_csv(state_type, entity_id, version)

            if record and state_type.value in self.state_cache:
                # Update cache
                self.state_cache[state_type.value][entity_id] = record

            self.metrics["state_queries"] += 1

            execution_time = datetime.now() - start_time
            self._update_read_metrics(execution_time)

            return record

        except Exception as e:
            execution_time = datetime.now() - start_time
            self._update_read_metrics(execution_time)
            raise e

    async def load_state_history(
        self, state_type: StateType, entity_id: str, limit: int = 10
    ) -> List[StateRecord]:
        """
        Load state history for an entity
        """
        state_file = self.state_files[state_type]

        if not state_file.exists():
            return []

        records = []
        current_record = await self.load_state(state_type, entity_id)

        while current_record and len(records) < limit:
            records.append(current_record)

            if current_record.parent_record:
                # Extract version from parent_record_id
                parent_id = current_record.parent_record
                # Parse version from record_id
                version = int(parent_id.split("_v")[-1]) if "_v" in parent_id else 1
                current_record = await self.load_state(state_type, entity_id, version)
            else:
                break

        return records

    async def delete_state(self, state_type: StateType, entity_id: str) -> bool:
        """
        Delete state for an entity
        """
        try:
            # Remove from cache
            if state_type.value in self.state_cache:
                if entity_id in self.state_cache[state_type.value]:
                    del self.state_cache[state_type.value][entity_id]

            # Remove from CSV
            state_file = self.state_files[state_type]

            if state_file.exists():
                # Read all records
                df = pd.read_csv(state_file)

                # Filter out the record to delete
                df_filtered = df[df["entity_id"] != entity_id]

                # Write back
                df_filtered.to_csv(state_file, index=False)

            self.metrics["total_records"] = max(0, self.metrics["total_records"] - 1)

            return True

        except Exception as e:
            print(f"Failed to delete state: {e}")
            return False

    async def search_state(
        self, state_type: StateType, filters: Dict[str, Any]
    ) -> List[StateRecord]:
        """
        Search state records using filters
        """
        try:
            state_file = self.state_files[state_type]

            if not state_file.exists():
                return []

            df = pd.read_csv(state_file)

            # Apply filters
            for key, value in filters.items():
                if key in df.columns:
                    if key == "state_data":
                        # Special handling for JSON field
                        df = df[
                            df[key].apply(
                                lambda x: (
                                    value in json.loads(x)
                                    if isinstance(x, str)
                                    else False
                                )
                            )
                        ]
                    else:
                        df = df[df[key] == value]

            records = []
            for _, row in df.iterrows():
                record = StateRecord(
                    record_id=row["record_id"],
                    state_type=StateType(row["state_type"]),
                    entity_id=row["entity_id"],
                    state_data=json.loads(row["state_data"]),
                    version=int(row["version"]),
                    parent_record=(
                        row["parent_record"] if pd.notna(row["parent_record"]) else None
                    ),
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                    checksum=row["checksum"],
                )
                records.append(record)

            return records

        except Exception as e:
            print(f"Search failed: {e}")
            return []

    async def export_state(
        self, output_dir: Path, state_types: Optional[List[StateType]] = None
    ) -> Dict[str, str]:
        """
        Export state to files
        """
        export_files = {}

        if state_types is None:
            state_types = list(self.state_files.keys())

        for state_type in state_types:
            state_file = self.state_files[state_type]

            if state_file.exists():
                # Copy file to output directory
                output_file = (
                    output_dir
                    / f"{state_type.value}_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                )
                import shutil

                shutil.copy2(state_file, output_file)
                export_files[state_type.value] = str(output_file)

        return export_files

    async def import_state(
        self, import_files: Dict[StateType, Path]
    ) -> Dict[StateType, int]:
        """
        Import state from files
        """
        import_counts = {}

        for state_type, import_file in import_files.items():
            if import_file.exists():
                # Read import file
                df_import = pd.read_csv(import_file)

                # Get current state file
                state_file = self.state_files[state_type]

                if state_file.exists():
                    # Merge with existing data
                    df_current = pd.read_csv(state_file)

                    # Append new records
                    df_combined = pd.concat([df_current, df_import], ignore_index=True)

                    # Remove duplicates based on record_id
                    df_combined = df_combined.drop_duplicates(
                        subset=["record_id"], keep="last"
                    )
                else:
                    df_combined = df_import

                # Write combined data
                df_combined.to_csv(state_file, index=False)

                # Update cache
                self._load_state_cache()

                import_counts[state_type] = len(df_import)

        return import_counts

    def add_state_listener(self, listener: callable):
        """Add state change listener"""
        self.state_listeners.append(listener)

    def remove_state_listener(self, listener: callable):
        """Remove state change listener"""
        if listener in self.state_listeners:
            self.state_listeners.remove(listener)

    async def _save_to_csv(self, record: StateRecord):
        """Save record to CSV file"""
        state_file = self.state_files[record.state_type]

        # Read existing data
        if state_file.exists():
            df = pd.read_csv(state_file)
        else:
            df = pd.DataFrame(
                columns=[
                    "record_id",
                    "state_type",
                    "entity_id",
                    "state_data",
                    "version",
                    "parent_record",
                    "created_at",
                    "updated_at",
                    "checksum",
                ]
            )

        # Check if record already exists
        if record.record_id in df["record_id"].values:
            # Update existing record
            df.loc[
                df["record_id"] == record.record_id,
                ["state_data", "version", "parent_record", "updated_at", "checksum"],
            ] = [
                json.dumps(record.state_data),
                record.version,
                record.parent_record or "",
                record.updated_at.isoformat(),
                record.checksum,
            ]
        else:
            # Add new record
            new_row = pd.DataFrame([record.to_csv_row()], columns=df.columns)
            df = pd.concat([df, new_row], ignore_index=True)

        # Write back to CSV
        df.to_csv(state_file, index=False)

    async def _load_from_csv(
        self, state_type: StateType, entity_id: str, version: Optional[int] = None
    ) -> Optional[StateRecord]:
        """Load record from CSV file"""
        state_file = self.state_files[state_type]

        if not state_file.exists():
            return None

        df = pd.read_csv(state_file)

        # Filter by entity_id
        df_filtered = df[df["entity_id"] == entity_id]

        if df_filtered.empty:
            return None

        # Filter by version if specified
        if version is not None:
            df_filtered = df_filtered[df_filtered["version"] == version]

        if df_filtered.empty:
            return None

        # Get latest version if multiple records
        latest_record = df_filtered.iloc[-1]

        return StateRecord(
            record_id=latest_record["record_id"],
            state_type=StateType(latest_record["state_type"]),
            entity_id=latest_record["entity_id"],
            state_data=json.loads(latest_record["state_data"]),
            version=int(latest_record["version"]),
            parent_record=(
                latest_record["parent_record"]
                if pd.notna(latest_record["parent_record"])
                else None
            ),
            created_at=datetime.fromisoformat(latest_record["created_at"]),
            updated_at=datetime.fromisoformat(latest_record["updated_at"]),
            checksum=latest_record["checksum"],
        )

    def _get_existing_record(
        self, state_type: StateType, entity_id: str
    ) -> Optional[StateRecord]:
        """Get existing record from cache"""
        if state_type.value in self.state_cache:
            return self.state_cache[state_type.value].get(entity_id)
        return None

    def _validate_state_data(
        self, state_type: StateType, state_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate state data against rules"""
        errors = []

        if state_type.value in self.validation_rules:
            rules = self.validation_rules[state_type.value]

            # Check required fields
            required_fields = rules.get("required_fields", [])
            for field in required_fields:
                if field not in state_data:
                    errors.append(f"Missing required field: {field}")

            # Check field types
            field_types = rules.get("field_types", {})
            for field, expected_type in field_types.items():
                if field in state_data:
                    actual_type = type(state_data[field]).__name__
                    if actual_type != expected_type:
                        errors.append(
                            f"Field {field} has type {actual_type}, expected {expected_type}"
                        )

            # Check value ranges
            value_ranges = rules.get("value_ranges", {})
            for field, (min_val, max_val) in value_ranges.items():
                if field in state_data:
                    value = state_data[field]
                    if isinstance(value, (int, float)):
                        if not (min_val <= value <= max_val):
                            errors.append(
                                f"Field {field} value {value} outside range [{min_val}, {max_val}]"
                            )

        return {"valid": len(errors) == 0, "errors": errors}

    async def _notify_state_change(self, record: StateRecord):
        """Notify listeners of state change"""
        for listener in self.state_listeners:
            try:
                await listener(record)
            except Exception as e:
                print(f"Error in state change listener: {e}")

    def _update_write_metrics(self, execution_time: timedelta):
        """Update write performance metrics"""
        current_avg = self.metrics["avg_write_time"]
        total_writes = self.metrics["state_updates"]

        if total_writes == 0:
            self.metrics["avg_write_time"] = execution_time
        else:
            self.metrics["avg_write_time"] = (
                current_avg * total_writes + execution_time
            ) / (total_writes + 1)

    def _update_read_metrics(self, execution_time: timedelta):
        """Update read performance metrics"""
        current_avg = self.metrics["avg_read_time"]
        total_reads = self.metrics["state_queries"]

        if total_reads == 0:
            self.metrics["avg_read_time"] = execution_time
        else:
            self.metrics["avg_read_time"] = (
                current_avg * total_reads + execution_time
            ) / (total_reads + 1)

    def get_state_manager_stats(self) -> Dict[str, Any]:
        """Get state manager statistics"""
        return {
            "metrics": {
                **self.metrics,
                "avg_write_time_seconds": self.metrics[
                    "avg_write_time"
                ].total_seconds(),
                "avg_read_time_seconds": self.metrics["avg_read_time"].total_seconds(),
                "cache_hit_rate": self.metrics["cache_hits"]
                / max(1, self.metrics["state_queries"]),
            },
            "cache_sizes": {
                state_type: len(records)
                for state_type, records in self.state_cache.items()
            },
            "listener_count": len(self.state_listeners),
            "data_dir": str(self.data_dir),
            "timestamp": datetime.now().isoformat(),
        }
