# projects/04_agentic_alpha/src/state_management/audit_logger.py
"""
Audit logger for tracking all system activities and decisions
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import csv
from pathlib import Path
import hashlib
import pandas as pd
import gzip
import pickle


class AuditEventType(str, Enum):
    """Types of audit events"""

    TRADE_EXECUTION = "trade_execution"
    PORTFOLIO_CHANGE = "portfolio_change"
    RISK_VIOLATION = "risk_violation"
    COMPLIANCE_CHECK = "compliance_check"
    AGENT_DECISION = "agent_decision"
    SYSTEM_EVENT = "system_event"
    USER_ACTION = "user_action"
    API_CALL = "api_call"
    ERROR = "error"


class AuditSeverity(str, Enum):
    """Audit event severity levels"""

    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class AuditEvent(BaseModel):
    """Audit event record"""

    event_id: str
    event_type: AuditEventType
    severity: AuditSeverity
    timestamp: datetime = Field(default_factory=datetime.now)
    source: str  # e.g., agent_id, user_id, system_component
    action: str
    description: str
    data: Dict[str, Any] = Field(default_factory=dict)
    user_context: Optional[Dict[str, Any]] = None
    ip_address: Optional[str] = None
    session_id: Optional[str] = None
    correlation_id: Optional[str] = None
    parent_event: Optional[str] = None
    checksum: str

    @validator("checksum", always=True)
    def calculate_checksum(cls, v, values):
        """Calculate checksum of audit event"""
        # Create a deterministic string representation
        check_data = {
            "event_type": values.get("event_type"),
            "timestamp": (
                values.get("timestamp").isoformat() if values.get("timestamp") else ""
            ),
            "source": values.get("source"),
            "action": values.get("action"),
            "data": values.get("data", {}),
        }
        data_str = json.dumps(check_data, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()

    def to_csv_row(self) -> List[str]:
        """Convert to CSV row format"""
        return [
            self.event_id,
            self.event_type.value,
            self.severity.value,
            self.timestamp.isoformat(),
            self.source,
            self.action,
            self.description,
            json.dumps(self.data),
            json.dumps(self.user_context) if self.user_context else "",
            self.ip_address or "",
            self.session_id or "",
            self.correlation_id or "",
            self.parent_event or "",
            self.checksum,
        ]


class AuditLogger:
    """
    Comprehensive audit logging system for regulatory compliance
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Audit storage configuration
        self.audit_dir = Path(config.get("audit_dir", "./data/audit_logs"))
        self.audit_dir.mkdir(parents=True, exist_ok=True)

        # Current audit file
        self.current_date = datetime.now().date()
        self.current_audit_file = self._get_audit_file_path(self.current_date)

        # Initialize audit file
        self._initialize_audit_file()

        # Audit buffer for batching writes
        self.audit_buffer: List[AuditEvent] = []
        self.buffer_size = config.get("buffer_size", 100)
        self.buffer_flush_interval = config.get("buffer_flush_interval", 30)  # seconds

        # Start buffer flusher
        self.flusher_task = asyncio.create_task(self._buffer_flusher())

        # Retention policy
        self.retention_days = config.get("retention_days", 90)

        # Performance metrics
        self.metrics = {
            "total_events": 0,
            "events_today": 0,
            "buffer_flushes": 0,
            "disk_writes": 0,
            "compressed_size_mb": 0,
            "avg_write_time": timedelta(0),
        }

        # Event filters
        self.event_filters = config.get("event_filters", {})

        # Alert thresholds
        self.alert_thresholds = config.get(
            "alert_thresholds",
            {"high_severity_per_hour": 10, "error_rate_per_minute": 0.1},
        )

        # Alert handlers
        self.alert_handlers: List[callable] = []

    def _get_audit_file_path(self, date: datetime.date) -> Path:
        """Get audit file path for a specific date"""
        return self.audit_dir / f"audit_{date.strftime('%Y%m%d')}.csv"

    def _initialize_audit_file(self):
        """Initialize audit file with headers"""
        if not self.current_audit_file.exists():
            headers = [
                "event_id",
                "event_type",
                "severity",
                "timestamp",
                "source",
                "action",
                "description",
                "data",
                "user_context",
                "ip_address",
                "session_id",
                "correlation_id",
                "parent_event",
                "checksum",
            ]

            with open(self.current_audit_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headers)

    async def log_event(
        self,
        event_type: AuditEventType,
        source: str,
        action: str,
        description: str,
        data: Optional[Dict[str, Any]] = None,
        severity: AuditSeverity = AuditSeverity.INFO,
        user_context: Optional[Dict[str, Any]] = None,
        ip_address: Optional[str] = None,
        session_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
        parent_event: Optional[str] = None,
    ) -> AuditEvent:
        """
        Log an audit event
        """
        start_time = datetime.now()

        try:
            # Check if event should be filtered
            if self._should_filter_event(event_type, severity, source):
                return None

            # Create event
            event_id = (
                f"{event_type.value}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            )

            event = AuditEvent(
                event_id=event_id,
                event_type=event_type,
                severity=severity,
                source=source,
                action=action,
                description=description,
                data=data or {},
                user_context=user_context,
                ip_address=ip_address,
                session_id=session_id,
                correlation_id=correlation_id,
                parent_event=parent_event,
            )

            # Add to buffer
            self.audit_buffer.append(event)

            # Update metrics
            self.metrics["total_events"] += 1
            self.metrics["events_today"] += 1

            # Check if buffer needs flushing
            if len(self.audit_buffer) >= self.buffer_size:
                await self._flush_buffer()

            # Check for alerts
            await self._check_alerts(event)

            # Update performance metrics
            execution_time = datetime.now() - start_time
            self._update_metrics(execution_time)

            return event

        except Exception as e:
            # Log the logging error (meta-logging)
            error_event = AuditEvent(
                event_id=f"logging_error_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
                event_type=AuditEventType.ERROR,
                severity=AuditSeverity.ERROR,
                source="audit_logger",
                action="log_event",
                description=f"Failed to log audit event: {str(e)}",
                data={
                    "original_event_type": event_type.value,
                    "original_source": source,
                    "original_action": action,
                    "error": str(e),
                },
            )

            # Try to log the error event directly
            try:
                await self._write_event_directly(error_event)
            except:
                pass  # If we can't even log the error, there's nothing more we can do

            raise e

    async def log_trade_execution(
        self, trade_data: Dict[str, Any], agent_id: str, portfolio_id: str
    ) -> AuditEvent:
        """Log trade execution event"""
        return await self.log_event(
            event_type=AuditEventType.TRADE_EXECUTION,
            source=agent_id,
            action="trade_execution",
            description=f"Trade executed for portfolio {portfolio_id}",
            data=trade_data,
            severity=AuditSeverity.INFO,
            user_context={"portfolio_id": portfolio_id},
        )

    async def log_risk_violation(
        self, violation_data: Dict[str, Any], agent_id: str, portfolio_id: str
    ) -> AuditEvent:
        """Log risk violation event"""
        return await self.log_event(
            event_type=AuditEventType.RISK_VIOLATION,
            source=agent_id,
            action="risk_violation",
            description=f"Risk violation detected for portfolio {portfolio_id}",
            data=violation_data,
            severity=AuditSeverity.WARNING,
            user_context={"portfolio_id": portfolio_id},
        )

    async def log_compliance_check(
        self, check_data: Dict[str, Any], agent_id: str, portfolio_id: str
    ) -> AuditEvent:
        """Log compliance check event"""
        return await self.log_event(
            event_type=AuditEventType.COMPLIANCE_CHECK,
            source=agent_id,
            action="compliance_check",
            description=f"Compliance check performed for portfolio {portfolio_id}",
            data=check_data,
            severity=AuditSeverity.INFO,
            user_context={"portfolio_id": portfolio_id},
        )

    async def log_agent_decision(
        self, decision_data: Dict[str, Any], agent_id: str, portfolio_id: str
    ) -> AuditEvent:
        """Log agent decision event"""
        return await self.log_event(
            event_type=AuditEventType.AGENT_DECISION,
            source=agent_id,
            action="agent_decision",
            description=f"Agent decision made for portfolio {portfolio_id}",
            data=decision_data,
            severity=AuditSeverity.INFO,
            user_context={"portfolio_id": portfolio_id},
        )

    async def query_events(
        self,
        start_date: datetime,
        end_date: datetime,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 1000,
    ) -> List[AuditEvent]:
        """
        Query audit events within a date range
        """
        events = []

        # Iterate through dates
        current_date = start_date.date()
        end_date_date = end_date.date()

        while current_date <= end_date_date:
            audit_file = self._get_audit_file_path(current_date)

            if audit_file.exists():
                file_events = await self._read_events_from_file(
                    audit_file, start_date, end_date, filters, limit - len(events)
                )
                events.extend(file_events)

                if len(events) >= limit:
                    break

            current_date += timedelta(days=1)

        return events[:limit]

    async def search_events(
        self,
        query: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> List[AuditEvent]:
        """
        Search audit events using text query
        """
        if start_date is None:
            start_date = datetime.now() - timedelta(days=7)
        if end_date is None:
            end_date = datetime.now()

        # Get events in date range
        events = await self.query_events(start_date, end_date, limit=10000)

        # Filter by query
        filtered_events = []
        query_lower = query.lower()

        for event in events:
            # Search in description and data
            if query_lower in event.description.lower() or any(
                query_lower in str(value).lower() for value in event.data.values()
            ):
                filtered_events.append(event)

        return filtered_events

    async def generate_audit_report(
        self, start_date: datetime, end_date: datetime
    ) -> Dict[str, Any]:
        """
        Generate comprehensive audit report
        """
        # Get all events in date range
        events = await self.query_events(start_date, end_date, limit=100000)

        # Calculate statistics
        event_counts = {}
        severity_counts = {}
        source_counts = {}

        for event in events:
            # Count by event type
            event_type = event.event_type.value
            event_counts[event_type] = event_counts.get(event_type, 0) + 1

            # Count by severity
            severity = event.severity.value
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

            # Count by source
            source = event.source
            source_counts[source] = source_counts.get(source, 0) + 1

        # Find top events
        top_event_types = sorted(
            event_counts.items(), key=lambda x: x[1], reverse=True
        )[:10]
        top_sources = sorted(source_counts.items(), key=lambda x: x[1], reverse=True)[
            :10
        ]

        # Calculate daily statistics
        daily_stats = {}
        for event in events:
            date_str = event.timestamp.date().isoformat()
            if date_str not in daily_stats:
                daily_stats[date_str] = {
                    "total_events": 0,
                    "error_events": 0,
                    "warning_events": 0,
                }

            daily_stats[date_str]["total_events"] += 1
            if event.severity == AuditSeverity.ERROR:
                daily_stats[date_str]["error_events"] += 1
            elif event.severity == AuditSeverity.WARNING:
                daily_stats[date_str]["warning_events"] += 1

        # Generate report
        report = {
            "report_period": {
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
            },
            "summary": {
                "total_events": len(events),
                "event_type_distribution": event_counts,
                "severity_distribution": severity_counts,
                "source_distribution": source_counts,
            },
            "top_event_types": top_event_types,
            "top_sources": top_sources,
            "daily_statistics": daily_stats,
            "compliance_status": self._check_compliance_status(events),
            "anomalies": await self._detect_anomalies(events),
            "generated_at": datetime.now().isoformat(),
        }

        return report

    async def export_audit_logs(
        self, start_date: datetime, end_date: datetime, output_dir: Path
    ) -> Path:
        """
        Export audit logs to a compressed file
        """
        # Get events
        events = await self.query_events(start_date, end_date, limit=1000000)

        # Create export file
        export_file = (
            output_dir
            / f"audit_export_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.json.gz"
        )

        # Convert events to dict
        events_dict = [event.dict() for event in events]

        # Write to compressed JSON
        with gzip.open(export_file, "wt", encoding="utf-8") as f:
            json.dump(
                {
                    "export_info": {
                        "start_date": start_date.isoformat(),
                        "end_date": end_date.isoformat(),
                        "export_date": datetime.now().isoformat(),
                        "event_count": len(events),
                    },
                    "events": events_dict,
                },
                f,
                indent=2,
            )

        return export_file

    async def cleanup_old_logs(self):
        """Clean up audit logs older than retention period"""
        cutoff_date = datetime.now().date() - timedelta(days=self.retention_days)

        for audit_file in self.audit_dir.glob("audit_*.csv"):
            # Extract date from filename
            try:
                date_str = audit_file.stem.split("_")[1]
                file_date = datetime.strptime(date_str, "%Y%m%d").date()

                if file_date < cutoff_date:
                    # Compress before deletion (optional)
                    compressed_file = audit_file.with_suffix(".csv.gz")
                    with open(audit_file, "rb") as f_in:
                        with gzip.open(compressed_file, "wb") as f_out:
                            f_out.write(f_in.read())

                    # Delete original
                    audit_file.unlink()

            except (IndexError, ValueError):
                continue

    async def _buffer_flusher(self):
        """Periodically flush audit buffer"""
        while True:
            await asyncio.sleep(self.buffer_flush_interval)

            if self.audit_buffer:
                await self._flush_buffer()

    async def _flush_buffer(self):
        """Flush audit buffer to disk"""
        if not self.audit_buffer:
            return

        start_time = datetime.now()

        try:
            # Check if we need to rotate to new file
            today = datetime.now().date()
            if today != self.current_date:
                self.current_date = today
                self.current_audit_file = self._get_audit_file_path(today)
                self._initialize_audit_file()

            # Write events to CSV
            with open(self.current_audit_file, "a", newline="") as f:
                writer = csv.writer(f)

                for event in self.audit_buffer:
                    writer.writerow(event.to_csv_row())

            # Clear buffer
            self.audit_buffer.clear()

            # Update metrics
            self.metrics["buffer_flushes"] += 1
            self.metrics["disk_writes"] += 1

            # Update performance metrics
            execution_time = datetime.now() - start_time
            self._update_metrics(execution_time)

        except Exception as e:
            print(f"Failed to flush audit buffer: {e}")

    async def _write_event_directly(self, event: AuditEvent):
        """Write event directly to disk (bypass buffer)"""
        # Check if we need to rotate to new file
        today = datetime.now().date()
        if today != self.current_date:
            self.current_date = today
            self.current_audit_file = self._get_audit_file_path(today)
            self._initialize_audit_file()

        # Write event to CSV
        with open(self.current_audit_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(event.to_csv_row())

        self.metrics["disk_writes"] += 1

    async def _read_events_from_file(
        self,
        audit_file: Path,
        start_date: datetime,
        end_date: datetime,
        filters: Optional[Dict[str, Any]],
        limit: int,
    ) -> List[AuditEvent]:
        """Read events from audit file with filtering"""
        events = []

        try:
            df = pd.read_csv(audit_file)

            # Convert timestamp strings to datetime
            df["timestamp"] = pd.to_datetime(df["timestamp"])

            # Filter by date range
            mask = (df["timestamp"] >= start_date) & (df["timestamp"] <= end_date)
            df_filtered = df[mask]

            # Apply additional filters
            if filters:
                for key, value in filters.items():
                    if key in df_filtered.columns:
                        if key == "data":
                            # Special handling for JSON field
                            df_filtered = df_filtered[
                                df_filtered[key].apply(
                                    lambda x: self._filter_json_field(x, value)
                                )
                            ]
                        else:
                            df_filtered = df_filtered[df_filtered[key] == value]

            # Convert to AuditEvent objects
            for _, row in df_filtered.iterrows():
                if len(events) >= limit:
                    break

                try:
                    event = AuditEvent(
                        event_id=row["event_id"],
                        event_type=AuditEventType(row["event_type"]),
                        severity=AuditSeverity(row["severity"]),
                        timestamp=row["timestamp"].to_pydatetime(),
                        source=row["source"],
                        action=row["action"],
                        description=row["description"],
                        data=json.loads(row["data"]),
                        user_context=(
                            json.loads(row["user_context"])
                            if pd.notna(row["user_context"])
                            else None
                        ),
                        ip_address=(
                            row["ip_address"] if pd.notna(row["ip_address"]) else None
                        ),
                        session_id=(
                            row["session_id"] if pd.notna(row["session_id"]) else None
                        ),
                        correlation_id=(
                            row["correlation_id"]
                            if pd.notna(row["correlation_id"])
                            else None
                        ),
                        parent_event=(
                            row["parent_event"]
                            if pd.notna(row["parent_event"])
                            else None
                        ),
                        checksum=row["checksum"],
                    )
                    events.append(event)
                except Exception as e:
                    print(f"Failed to parse audit event: {e}")

        except Exception as e:
            print(f"Failed to read audit file {audit_file}: {e}")

        return events

    def _filter_json_field(self, json_str: str, filter_value: Any) -> bool:
        """Filter JSON field"""
        try:
            data = json.loads(json_str)

            if isinstance(filter_value, dict):
                # Check if all filter key-value pairs exist in data
                for key, value in filter_value.items():
                    if key not in data or data[key] != value:
                        return False
                return True
            else:
                # Check if filter value exists anywhere in data
                return any(filter_value in str(v) for v in data.values())

        except json.JSONDecodeError:
            return False

    def _should_filter_event(
        self, event_type: AuditEventType, severity: AuditSeverity, source: str
    ) -> bool:
        """Check if event should be filtered out"""
        # Check severity filter
        min_severity = self.event_filters.get("min_severity", AuditSeverity.DEBUG)
        severity_levels = {
            AuditSeverity.DEBUG: 0,
            AuditSeverity.INFO: 1,
            AuditSeverity.WARNING: 2,
            AuditSeverity.ERROR: 3,
            AuditSeverity.CRITICAL: 4,
        }

        if severity_levels[severity] < severity_levels[min_severity]:
            return True

        # Check source filter
        excluded_sources = self.event_filters.get("excluded_sources", [])
        if source in excluded_sources:
            return True

        # Check event type filter
        excluded_event_types = self.event_filters.get("excluded_event_types", [])
        if event_type in excluded_event_types:
            return True

        return False

    async def _check_alerts(self, event: AuditEvent):
        """Check if event triggers any alerts"""
        # Check high severity events
        if event.severity in [AuditSeverity.ERROR, AuditSeverity.CRITICAL]:
            # Count high severity events in last hour
            one_hour_ago = datetime.now() - timedelta(hours=1)
            recent_events = await self.query_events(
                one_hour_ago, datetime.now(), filters={"severity": event.severity.value}
            )

            if len(recent_events) > self.alert_thresholds["high_severity_per_hour"]:
                await self._trigger_alert(
                    "high_severity_rate",
                    f"High {event.severity.value} event rate: {len(recent_events)} events in last hour",
                )

    async def _trigger_alert(self, alert_type: str, message: str):
        """Trigger an alert"""
        alert_event = AuditEvent(
            event_id=f"alert_{alert_type}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
            event_type=AuditEventType.SYSTEM_EVENT,
            severity=AuditSeverity.WARNING,
            source="audit_logger",
            action="alert",
            description=message,
            data={"alert_type": alert_type},
        )

        # Log alert
        await self._write_event_directly(alert_event)

        # Notify alert handlers
        for handler in self.alert_handlers:
            try:
                await handler(alert_event)
            except Exception as e:
                print(f"Error in alert handler: {e}")

    def _check_compliance_status(self, events: List[AuditEvent]) -> Dict[str, Any]:
        """Check compliance status based on audit events"""
        compliance_rules = {
            "trade_trail_complete": self._check_trade_trail_complete(events),
            "risk_monitoring_active": self._check_risk_monitoring_active(events),
            "compliance_checks_performed": self._check_compliance_checks_performed(
                events
            ),
            "no_unauthorized_changes": self._check_no_unauthorized_changes(events),
            "data_integrity_maintained": self._check_data_integrity_maintained(events),
        }

        all_compliant = all(compliance_rules.values())

        return {
            "overall_compliant": all_compliant,
            "rule_compliance": compliance_rules,
            "non_compliant_rules": [
                rule for rule, compliant in compliance_rules.items() if not compliant
            ],
        }

    def _check_trade_trail_complete(self, events: List[AuditEvent]) -> bool:
        """Check if trade audit trail is complete"""
        trade_events = [
            e for e in events if e.event_type == AuditEventType.TRADE_EXECUTION
        ]

        if not trade_events:
            return True

        # Check that each trade has necessary supporting events
        for trade in trade_events:
            trade_id = trade.data.get("trade_id")
            if trade_id:
                # Look for related risk and compliance events
                risk_events = [
                    e
                    for e in events
                    if e.event_type == AuditEventType.RISK_VIOLATION
                    and e.data.get("trade_id") == trade_id
                ]

                compliance_events = [
                    e
                    for e in events
                    if e.event_type == AuditEventType.COMPLIANCE_CHECK
                    and e.data.get("trade_id") == trade_id
                ]

                if not risk_events and not compliance_events:
                    return False

        return True

    def _check_risk_monitoring_active(self, events: List[AuditEvent]) -> bool:
        """Check if risk monitoring is active"""
        # Look for risk events in last 24 hours
        twenty_four_hours_ago = datetime.now() - timedelta(hours=24)
        recent_risk_events = [
            e
            for e in events
            if e.event_type == AuditEventType.RISK_VIOLATION
            and e.timestamp >= twenty_four_hours_ago
        ]

        return len(recent_risk_events) > 0

    def _check_compliance_checks_performed(self, events: List[AuditEvent]) -> bool:
        """Check if compliance checks are being performed"""
        # Look for compliance events in last 24 hours
        twenty_four_hours_ago = datetime.now() - timedelta(hours=24)
        recent_compliance_events = [
            e
            for e in events
            if e.event_type == AuditEventType.COMPLIANCE_CHECK
            and e.timestamp >= twenty_four_hours_ago
        ]

        return len(recent_compliance_events) > 0

    def _check_no_unauthorized_changes(self, events: List[AuditEvent]) -> bool:
        """Check for unauthorized changes"""
        unauthorized_events = [
            e
            for e in events
            if e.severity in [AuditSeverity.ERROR, AuditSeverity.CRITICAL]
            and "unauthorized" in e.description.lower()
        ]

        return len(unauthorized_events) == 0

    def _check_data_integrity_maintained(self, events: List[AuditEvent]) -> bool:
        """Check data integrity"""
        integrity_events = [
            e
            for e in events
            if "checksum" in e.data or "integrity" in e.description.lower()
        ]

        # Check if any integrity events indicate problems
        for event in integrity_events:
            if event.severity in [AuditSeverity.ERROR, AuditSeverity.CRITICAL]:
                return False

        return True

    async def _detect_anomalies(self, events: List[AuditEvent]) -> List[Dict[str, Any]]:
        """Detect anomalies in audit events"""
        anomalies = []

        # Group events by hour
        hourly_counts = {}
        for event in events:
            hour_key = event.timestamp.strftime("%Y-%m-%d %H:00")
            hourly_counts[hour_key] = hourly_counts.get(hour_key, 0) + 1

        # Detect unusual activity patterns
        if hourly_counts:
            avg_events_per_hour = sum(hourly_counts.values()) / len(hourly_counts)

            for hour, count in hourly_counts.items():
                if count > avg_events_per_hour * 3:  # 3x average is anomalous
                    anomalies.append(
                        {
                            "type": "unusual_activity",
                            "hour": hour,
                            "event_count": count,
                            "average_count": avg_events_per_hour,
                            "description": f"Unusually high activity at {hour}",
                        }
                    )

        return anomalies

    def _update_metrics(self, execution_time: timedelta):
        """Update performance metrics"""
        current_avg = self.metrics["avg_write_time"]
        total_writes = self.metrics["disk_writes"]

        if total_writes == 0:
            self.metrics["avg_write_time"] = execution_time
        else:
            self.metrics["avg_write_time"] = (
                current_avg * total_writes + execution_time
            ) / (total_writes + 1)

    def add_alert_handler(self, handler: callable):
        """Add alert handler"""
        self.alert_handlers.append(handler)

    def remove_alert_handler(self, handler: callable):
        """Remove alert handler"""
        if handler in self.alert_handlers:
            self.alert_handlers.remove(handler)

    def get_audit_logger_stats(self) -> Dict[str, Any]:
        """Get audit logger statistics"""
        # Calculate compressed size
        compressed_size = 0
        for audit_file in self.audit_dir.glob("*.csv"):
            compressed_size += audit_file.stat().st_size

        self.metrics["compressed_size_mb"] = compressed_size / (1024 * 1024)

        return {
            "metrics": {
                **self.metrics,
                "avg_write_time_seconds": self.metrics[
                    "avg_write_time"
                ].total_seconds(),
                "buffer_usage": len(self.audit_buffer) / self.buffer_size,
            },
            "storage": {
                "audit_dir": str(self.audit_dir),
                "current_file": str(self.current_audit_file),
                "file_count": len(list(self.audit_dir.glob("*.csv"))),
                "total_size_mb": self.metrics["compressed_size_mb"],
            },
            "configuration": {
                "buffer_size": self.buffer_size,
                "buffer_flush_interval": self.buffer_flush_interval,
                "retention_days": self.retention_days,
            },
            "alert_handlers": len(self.alert_handlers),
            "timestamp": datetime.now().isoformat(),
        }
