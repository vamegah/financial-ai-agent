# projects/04_agentic_alpha/src/compliance/audit_trail.py
"""
Audit trail system for comprehensive trading activity tracking
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import json
import csv
import sqlite3
from pathlib import Path
from pydantic import BaseModel, Field, validator
import hashlib


class AuditEventType(str, Enum):
    """Types of audit events"""

    TRADE_EXECUTION = "trade_execution"
    ORDER_PLACEMENT = "order_placement"
    ORDER_MODIFICATION = "order_modification"
    ORDER_CANCELLATION = "order_cancellation"
    PORTFOLIO_CHANGE = "portfolio_change"
    RISK_LIMIT_BREACH = "risk_limit_breach"
    COMPLIANCE_VIOLATION = "compliance_violation"
    AGENT_ACTION = "agent_action"
    SYSTEM_EVENT = "system_event"
    USER_ACTION = "user_action"
    DATA_ACCESS = "data_access"
    CONFIGURATION_CHANGE = "configuration_change"


class AuditEvent(BaseModel):
    """Audit event model"""

    event_id: str = Field(
        default_factory=lambda: hashlib.sha256(
            str(datetime.now().timestamp()).encode()
        ).hexdigest()[:16]
    )
    event_type: AuditEventType
    timestamp: datetime = Field(default_factory=datetime.now)
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    agent_id: Optional[str] = None
    component: str  # Which component generated the event
    action: str
    description: str
    data_before: Optional[Dict[str, Any]] = None
    data_after: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    signature: Optional[str] = None  # For integrity verification

    @validator("signature", always=True)
    def calculate_signature(cls, v, values):
        """Calculate cryptographic signature for event integrity"""
        data = {
            "event_id": values.get("event_id"),
            "event_type": values.get("event_type"),
            "timestamp": (
                values.get("timestamp").isoformat() if values.get("timestamp") else None
            ),
            "action": values.get("action"),
            "data_hash": hashlib.sha256(
                json.dumps(values.get("data_after", {})).encode()
            ).hexdigest(),
        }
        data_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()


class AuditQuery(BaseModel):
    """Query for audit trail"""

    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    event_types: Optional[List[AuditEventType]] = None
    user_ids: Optional[List[str]] = None
    agent_ids: Optional[List[str]] = None
    components: Optional[List[str]] = None
    actions: Optional[List[str]] = None
    limit: int = 1000
    offset: int = 0


class AuditReport(BaseModel):
    """Audit report"""

    report_id: str
    query: AuditQuery
    events: List[AuditEvent]
    summary: Dict[str, Any]
    generated_at: datetime = Field(default_factory=datetime.now)
    report_hash: str

    @validator("report_hash", always=True)
    def calculate_report_hash(cls, v, values):
        """Calculate report hash for integrity"""
        events_data = [e.dict() for e in values.get("events", [])]
        data = {
            "report_id": values.get("report_id"),
            "query": values.get("query").dict() if values.get("query") else {},
            "events": events_data,
            "generated_at": values.get("generated_at").isoformat(),
        }
        data_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()


class AuditTrail:
    """
    Comprehensive audit trail system for regulatory compliance
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Database setup
        self.db_path = Path(config.get("audit_db_path", "./data/audit_logs/audit.db"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # File-based backup
        self.log_dir = Path(config.get("log_dir", "./data/audit_logs"))
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Retention policy
        self.retention_days = config.get(
            "retention_days", 365 * 7
        )  # 7 years by default

        # Initialize database
        self._init_database()

        # Event buffer for performance
        self.event_buffer: List[AuditEvent] = []
        self.buffer_size = config.get("buffer_size", 100)
        self.flush_interval = timedelta(
            seconds=config.get("flush_interval_seconds", 30)
        )
        self.last_flush = datetime.now()

        # Statistics
        self.stats = {
            "total_events": 0,
            "events_by_type": {},
            "events_by_component": {},
            "last_event_time": None,
        }

    def _init_database(self):
        """Initialize audit database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Create events table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                event_id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                user_id TEXT,
                session_id TEXT,
                agent_id TEXT,
                component TEXT NOT NULL,
                action TEXT NOT NULL,
                description TEXT NOT NULL,
                data_before TEXT,
                data_after TEXT,
                metadata TEXT NOT NULL,
                signature TEXT NOT NULL,
                indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """
        )

        # Create indexes for common queries
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_event_type ON audit_events(event_type)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_timestamp ON audit_events(timestamp)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_user_id ON audit_events(user_id)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_agent_id ON audit_events(agent_id)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_component ON audit_events(component)"
        )
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_action ON audit_events(action)")

        conn.commit()
        conn.close()

    def log_event(self, event: AuditEvent) -> str:
        """
        Log an audit event
        """
        # Add to buffer
        self.event_buffer.append(event)

        # Update statistics
        self._update_stats(event)

        # Flush if buffer is full or time interval passed
        if (
            len(self.event_buffer) >= self.buffer_size
            or (datetime.now() - self.last_flush) >= self.flush_interval
        ):
            self._flush_buffer()

        return event.event_id

    def log_trade_execution(
        self,
        order: Dict[str, Any],
        execution_result: Dict[str, Any],
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> str:
        """
        Log trade execution event
        """
        event = AuditEvent(
            event_type=AuditEventType.TRADE_EXECUTION,
            user_id=user_id,
            agent_id=agent_id,
            component="execution_engine",
            action="execute_trade",
            description=f"Trade executed: {order.get('symbol')} {order.get('side')} {order.get('quantity')}",
            data_before={"order": order},
            data_after={"execution_result": execution_result},
            metadata={
                "symbol": order.get("symbol"),
                "side": order.get("side"),
                "quantity": order.get("quantity"),
                "order_type": order.get("order_type"),
                "execution_price": execution_result.get("avg_price"),
                "total_cost": execution_result.get("total_cost"),
                "slippage": execution_result.get("slippage"),
            },
        )

        return self.log_event(event)

    def log_order_placement(
        self,
        order: Dict[str, Any],
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> str:
        """
        Log order placement event
        """
        event = AuditEvent(
            event_type=AuditEventType.ORDER_PLACEMENT,
            user_id=user_id,
            agent_id=agent_id,
            component="order_manager",
            action="place_order",
            description=f"Order placed: {order.get('symbol')} {order.get('side')} {order.get('quantity')}",
            data_after={"order": order},
            metadata={
                "symbol": order.get("symbol"),
                "side": order.get("side"),
                "quantity": order.get("quantity"),
                "order_type": order.get("order_type"),
                "limit_price": order.get("limit_price"),
                "stop_price": order.get("stop_price"),
            },
        )

        return self.log_event(event)

    def log_order_modification(
        self,
        original_order: Dict[str, Any],
        modified_order: Dict[str, Any],
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> str:
        """
        Log order modification event
        """
        event = AuditEvent(
            event_type=AuditEventType.ORDER_MODIFICATION,
            user_id=user_id,
            agent_id=agent_id,
            component="order_manager",
            action="modify_order",
            description=f"Order modified: {original_order.get('order_id')}",
            data_before={"original_order": original_order},
            data_after={"modified_order": modified_order},
            metadata={
                "order_id": original_order.get("order_id"),
                "changes": self._calculate_changes(original_order, modified_order),
            },
        )

        return self.log_event(event)

    def log_order_cancellation(
        self,
        order: Dict[str, Any],
        reason: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> str:
        """
        Log order cancellation event
        """
        event = AuditEvent(
            event_type=AuditEventType.ORDER_CANCELLATION,
            user_id=user_id,
            agent_id=agent_id,
            component="order_manager",
            action="cancel_order",
            description=f"Order cancelled: {order.get('order_id')} - {reason}",
            data_before={"order": order},
            metadata={
                "order_id": order.get("order_id"),
                "symbol": order.get("symbol"),
                "quantity": order.get("quantity"),
                "filled_quantity": order.get("filled_quantity", 0),
                "reason": reason,
            },
        )

        return self.log_event(event)

    def log_risk_limit_breach(
        self,
        limit_type: str,
        current_value: float,
        limit_value: float,
        portfolio_id: str,
        agent_id: Optional[str] = None,
    ) -> str:
        """
        Log risk limit breach event
        """
        breach_pct = (current_value - limit_value) / limit_value * 100

        event = AuditEvent(
            event_type=AuditEventType.RISK_LIMIT_BREACH,
            agent_id=agent_id,
            component="risk_engine",
            action="limit_breach",
            description=f"Risk limit breached: {limit_type} ({current_value:.2f} > {limit_value:.2f})",
            data_after={
                "limit_type": limit_type,
                "current_value": current_value,
                "limit_value": limit_value,
                "breach_percentage": breach_pct,
                "portfolio_id": portfolio_id,
            },
            metadata={
                "limit_type": limit_type,
                "current_value": current_value,
                "limit_value": limit_value,
                "breach_percentage": breach_pct,
                "portfolio_id": portfolio_id,
                "severity": (
                    "high"
                    if breach_pct > 20
                    else "medium"
                    if breach_pct > 10
                    else "low"
                ),
            },
        )

        return self.log_event(event)

    def log_compliance_violation(
        self,
        violation: Dict[str, Any],
        trade_data: Dict[str, Any],
        agent_id: Optional[str] = None,
    ) -> str:
        """
        Log compliance violation event
        """
        event = AuditEvent(
            event_type=AuditEventType.COMPLIANCE_VIOLATION,
            agent_id=agent_id,
            component="compliance_engine",
            action="violation_detected",
            description=f"Compliance violation: {violation.get('rule_id')}",
            data_before={"trade_data": trade_data},
            data_after={"violation": violation},
            metadata={
                "rule_id": violation.get("rule_id"),
                "regulation": violation.get("regulation"),
                "severity": violation.get("severity", "medium"),
                "action_required": violation.get("action_required", True),
                "trade_id": trade_data.get("trade_id"),
                "symbol": trade_data.get("symbol"),
            },
        )

        return self.log_event(event)

    def log_agent_action(
        self,
        agent_id: str,
        action: str,
        inputs: Dict[str, Any],
        outputs: Dict[str, Any],
        metadata: Dict[str, Any] = None,
    ) -> str:
        """
        Log agent action event
        """
        event = AuditEvent(
            event_type=AuditEventType.AGENT_ACTION,
            agent_id=agent_id,
            component="agent_system",
            action=action,
            description=f"Agent action: {agent_id} - {action}",
            data_before={"inputs": inputs},
            data_after={"outputs": outputs},
            metadata=metadata or {},
        )

        return self.log_event(event)

    def query_events(self, query: AuditQuery) -> List[AuditEvent]:
        """
        Query audit events
        """
        # Flush buffer first to ensure all events are in database
        if self.event_buffer:
            self._flush_buffer()

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Build query
        sql = "SELECT * FROM audit_events WHERE 1=1"
        params = []

        if query.start_time:
            sql += " AND timestamp >= ?"
            params.append(query.start_time.isoformat())

        if query.end_time:
            sql += " AND timestamp <= ?"
            params.append(query.end_time.isoformat())

        if query.event_types:
            placeholders = ",".join(["?"] * len(query.event_types))
            sql += f" AND event_type IN ({placeholders})"
            params.extend([et.value for et in query.event_types])

        if query.user_ids:
            placeholders = ",".join(["?"] * len(query.user_ids))
            sql += f" AND user_id IN ({placeholders})"
            params.extend(query.user_ids)

        if query.agent_ids:
            placeholders = ",".join(["?"] * len(query.agent_ids))
            sql += f" AND agent_id IN ({placeholders})"
            params.extend(query.agent_ids)

        if query.components:
            placeholders = ",".join(["?"] * len(query.components))
            sql += f" AND component IN ({placeholders})"
            params.extend(query.components)

        if query.actions:
            placeholders = ",".join(["?"] * len(query.actions))
            sql += f" AND action IN ({placeholders})"
            params.extend(query.actions)

        # Add ordering and limits
        sql += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        params.extend([query.limit, query.offset])

        # Execute query
        cursor.execute(sql, params)
        rows = cursor.fetchall()

        # Convert to AuditEvent objects
        events = []
        for row in rows:
            event = AuditEvent(
                event_id=row["event_id"],
                event_type=AuditEventType(row["event_type"]),
                timestamp=datetime.fromisoformat(row["timestamp"]),
                user_id=row["user_id"],
                session_id=row["session_id"],
                agent_id=row["agent_id"],
                component=row["component"],
                action=row["action"],
                description=row["description"],
                data_before=(
                    json.loads(row["data_before"]) if row["data_before"] else None
                ),
                data_after=json.loads(row["data_after"]) if row["data_after"] else None,
                metadata=json.loads(row["metadata"]),
                signature=row["signature"],
            )
            events.append(event)

        conn.close()

        return events

    def generate_report(self, query: AuditQuery, report_name: str) -> AuditReport:
        """
        Generate audit report
        """
        events = self.query_events(query)

        # Calculate summary statistics
        summary = self._calculate_report_summary(events, query)

        report = AuditReport(
            report_id=f"audit_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            query=query,
            events=events,
            summary=summary,
        )

        # Save report to file
        self._save_report_to_file(report, report_name)

        return report

    def export_events(self, query: AuditQuery, format: str = "csv") -> str:
        """
        Export events in specified format
        """
        events = self.query_events(query)

        if format.lower() == "csv":
            return self._export_to_csv(events, query)
        elif format.lower() == "json":
            return self._export_to_json(events, query)
        else:
            raise ValueError(f"Unsupported format: {format}")

    def verify_integrity(
        self, start_time: datetime, end_time: datetime
    ) -> Dict[str, Any]:
        """
        Verify integrity of audit trail for given time period
        """
        query = AuditQuery(start_time=start_time, end_time=end_time)
        events = self.query_events(query)

        integrity_issues = []

        for event in events:
            # Recalculate signature
            recalculated = AuditEvent(**event.dict())

            if event.signature != recalculated.signature:
                integrity_issues.append(
                    {
                        "event_id": event.event_id,
                        "timestamp": event.timestamp,
                        "original_signature": event.signature,
                        "recalculated_signature": recalculated.signature,
                        "issue": "signature_mismatch",
                    }
                )

        # Check for gaps in sequence (if using sequential IDs)
        time_gaps = self._check_time_gaps(events)

        result = {
            "time_period": {
                "start": start_time.isoformat(),
                "end": end_time.isoformat(),
            },
            "total_events": len(events),
            "integrity_issues": integrity_issues,
            "time_gaps": time_gaps,
            "is_valid": len(integrity_issues) == 0,
            "verification_time": datetime.now().isoformat(),
        }

        return result

    def cleanup_old_events(self) -> Dict[str, Any]:
        """
        Cleanup events older than retention period
        """
        cutoff_date = datetime.now() - timedelta(days=self.retention_days)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Count events to be deleted
        cursor.execute(
            "SELECT COUNT(*) FROM audit_events WHERE timestamp < ?",
            (cutoff_date.isoformat(),),
        )
        count = cursor.fetchone()[0]

        if count > 0:
            # Archive old events first
            self._archive_old_events(cutoff_date)

            # Delete from main table
            cursor.execute(
                "DELETE FROM audit_events WHERE timestamp < ?",
                (cutoff_date.isoformat(),),
            )
            deleted = cursor.rowcount

            conn.commit()

            # Vacuum to reclaim space
            cursor.execute("VACUUM")
        else:
            deleted = 0

        conn.close()

        return {
            "cutoff_date": cutoff_date.isoformat(),
            "events_deleted": deleted,
            "retention_days": self.retention_days,
            "cleanup_time": datetime.now().isoformat(),
        }

    def _flush_buffer(self):
        """Flush event buffer to database"""
        if not self.event_buffer:
            return

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        for event in self.event_buffer:
            cursor.execute(
                """
                INSERT INTO audit_events 
                (event_id, event_type, timestamp, user_id, session_id, agent_id, 
                 component, action, description, data_before, data_after, metadata, signature)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    event.event_id,
                    event.event_type.value,
                    event.timestamp.isoformat(),
                    event.user_id,
                    event.session_id,
                    event.agent_id,
                    event.component,
                    event.action,
                    event.description,
                    json.dumps(event.data_before) if event.data_before else None,
                    json.dumps(event.data_after) if event.data_after else None,
                    json.dumps(event.metadata),
                    event.signature,
                ),
            )

        conn.commit()
        conn.close()

        # Also write to CSV file for backup
        self._write_to_csv_file(self.event_buffer)

        # Clear buffer
        self.event_buffer.clear()
        self.last_flush = datetime.now()

    def _write_to_csv_file(self, events: List[AuditEvent]):
        """Write events to CSV file for backup"""
        date_str = datetime.now().strftime("%Y%m%d")
        csv_file = self.log_dir / f"audit_events_{date_str}.csv"

        file_exists = csv_file.exists()

        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)

            # Write header if file doesn't exist
            if not file_exists:
                writer.writerow(
                    [
                        "event_id",
                        "event_type",
                        "timestamp",
                        "user_id",
                        "session_id",
                        "agent_id",
                        "component",
                        "action",
                        "description",
                        "data_before",
                        "data_after",
                        "metadata",
                        "signature",
                    ]
                )

            # Write events
            for event in events:
                writer.writerow(
                    [
                        event.event_id,
                        event.event_type.value,
                        event.timestamp.isoformat(),
                        event.user_id or "",
                        event.session_id or "",
                        event.agent_id or "",
                        event.component,
                        event.action,
                        event.description,
                        json.dumps(event.data_before) if event.data_before else "",
                        json.dumps(event.data_after) if event.data_after else "",
                        json.dumps(event.metadata),
                        event.signature,
                    ]
                )

    def _update_stats(self, event: AuditEvent):
        """Update statistics"""
        self.stats["total_events"] += 1
        self.stats["last_event_time"] = event.timestamp

        # Update event type counts
        event_type = event.event_type.value
        self.stats["events_by_type"][event_type] = (
            self.stats["events_by_type"].get(event_type, 0) + 1
        )

        # Update component counts
        component = event.component
        self.stats["events_by_component"][component] = (
            self.stats["events_by_component"].get(component, 0) + 1
        )

    def _calculate_changes(
        self, original: Dict[str, Any], modified: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate changes between two dictionaries"""
        changes = {}

        for key in set(original.keys()) | set(modified.keys()):
            orig_val = original.get(key)
            mod_val = modified.get(key)

            if orig_val != mod_val:
                changes[key] = {"from": orig_val, "to": mod_val}

        return changes

    def _calculate_report_summary(
        self, events: List[AuditEvent], query: AuditQuery
    ) -> Dict[str, Any]:
        """Calculate summary statistics for report"""
        if not events:
            return {"total_events": 0}

        # Count by event type
        events_by_type = {}
        for event in events:
            event_type = event.event_type.value
            events_by_type[event_type] = events_by_type.get(event_type, 0) + 1

        # Count by component
        events_by_component = {}
        for event in events:
            component = event.component
            events_by_component[component] = events_by_component.get(component, 0) + 1

        # Time range
        timestamps = [event.timestamp for event in events]
        min_time = min(timestamps)
        max_time = max(timestamps)

        # User/agent activity
        users = set(event.user_id for event in events if event.user_id)
        agents = set(event.agent_id for event in events if event.agent_id)

        summary = {
            "total_events": len(events),
            "time_range": {
                "start": min_time.isoformat(),
                "end": max_time.isoformat(),
                "duration_hours": (max_time - min_time).total_seconds() / 3600,
            },
            "events_by_type": events_by_type,
            "events_by_component": events_by_component,
            "unique_users": len(users),
            "unique_agents": len(agents),
            "query_parameters": query.dict(),
        }

        return summary

    def _save_report_to_file(self, report: AuditReport, report_name: str):
        """Save report to file"""
        report_dir = self.log_dir / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)

        # Save as JSON
        json_file = (
            report_dir
            / f"{report_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(json_file, "w") as f:
            json.dump(report.dict(), f, indent=2, default=str)

        # Save as CSV
        csv_file = (
            report_dir / f"{report_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)

            # Write summary
            writer.writerow(["Report Summary"])
            writer.writerow(["Report ID", report.report_id])
            writer.writerow(["Generated At", report.generated_at.isoformat()])
            writer.writerow(["Total Events", report.summary["total_events"]])
            writer.writerow([])

            # Write events
            writer.writerow(["Events"])
            writer.writerow(
                [
                    "Event ID",
                    "Event Type",
                    "Timestamp",
                    "User ID",
                    "Agent ID",
                    "Component",
                    "Action",
                    "Description",
                    "Metadata",
                ]
            )

            for event in report.events:
                writer.writerow(
                    [
                        event.event_id,
                        event.event_type.value,
                        event.timestamp.isoformat(),
                        event.user_id or "",
                        event.agent_id or "",
                        event.component,
                        event.action,
                        event.description,
                        json.dumps(event.metadata),
                    ]
                )

    def _export_to_csv(self, events: List[AuditEvent], query: AuditQuery) -> str:
        """Export events to CSV format"""
        import io

        output = io.StringIO()
        writer = csv.writer(output)

        # Write header
        writer.writerow(
            [
                "event_id",
                "event_type",
                "timestamp",
                "user_id",
                "agent_id",
                "component",
                "action",
                "description",
                "metadata",
                "signature",
            ]
        )

        # Write events
        for event in events:
            writer.writerow(
                [
                    event.event_id,
                    event.event_type.value,
                    event.timestamp.isoformat(),
                    event.user_id or "",
                    event.agent_id or "",
                    event.component,
                    event.action,
                    event.description,
                    json.dumps(event.metadata),
                    event.signature,
                ]
            )

        return output.getvalue()

    def _export_to_json(self, events: List[AuditEvent], query: AuditQuery) -> str:
        """Export events to JSON format"""
        export_data = {
            "query": query.dict(),
            "total_events": len(events),
            "export_time": datetime.now().isoformat(),
            "events": [event.dict() for event in events],
        }

        return json.dumps(export_data, indent=2, default=str)

    def _check_time_gaps(self, events: List[AuditEvent]) -> List[Dict[str, Any]]:
        """Check for gaps in event timestamps"""
        if len(events) < 2:
            return []

        # Sort by timestamp
        sorted_events = sorted(events, key=lambda x: x.timestamp)

        gaps = []
        for i in range(len(sorted_events) - 1):
            current = sorted_events[i].timestamp
            next_event = sorted_events[i + 1].timestamp

            gap = (next_event - current).total_seconds()

            # Consider gaps > 5 minutes as significant
            if gap > 300:  # 5 minutes in seconds
                gaps.append(
                    {
                        "gap_start": current.isoformat(),
                        "gap_end": next_event.isoformat(),
                        "gap_seconds": gap,
                        "gap_minutes": gap / 60,
                    }
                )

        return gaps

    def _archive_old_events(self, cutoff_date: datetime):
        """Archive old events before deleting"""
        # This is a simplified version - in production would use proper archiving
        archive_file = self.log_dir / f"archive_{cutoff_date.strftime('%Y%m%d')}.csv"

        # Query old events
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM audit_events WHERE timestamp < ?", (cutoff_date.isoformat(),)
        )
        old_events = cursor.fetchall()

        if old_events:
            # Write to archive file
            with open(archive_file, "w", newline="") as f:
                writer = csv.writer(f)

                # Write header
                writer.writerow(
                    [
                        "event_id",
                        "event_type",
                        "timestamp",
                        "user_id",
                        "session_id",
                        "agent_id",
                        "component",
                        "action",
                        "description",
                        "data_before",
                        "data_after",
                        "metadata",
                        "signature",
                        "indexed_at",
                    ]
                )

                # Write events
                for row in old_events:
                    writer.writerow(
                        [
                            row["event_id"],
                            row["event_type"],
                            row["timestamp"],
                            row["user_id"] or "",
                            row["session_id"] or "",
                            row["agent_id"] or "",
                            row["component"],
                            row["action"],
                            row["description"],
                            row["data_before"] or "",
                            row["data_after"] or "",
                            row["metadata"],
                            row["signature"],
                            row["indexed_at"],
                        ]
                    )

        conn.close()

    def get_audit_trail_stats(self) -> Dict[str, Any]:
        """Get audit trail statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get total events count
        cursor.execute("SELECT COUNT(*) FROM audit_events")
        total_db_events = cursor.fetchone()[0]

        # Get oldest and newest events
        cursor.execute("SELECT MIN(timestamp), MAX(timestamp) FROM audit_events")
        min_max = cursor.fetchone()

        conn.close()

        # Combine with buffer stats
        total_events = total_db_events + len(self.event_buffer)

        stats = {
            **self.stats,
            "total_events_in_db": total_db_events,
            "events_in_buffer": len(self.event_buffer),
            "total_events_overall": total_events,
            "oldest_event": min_max[0] if min_max and min_max[0] else None,
            "newest_event": min_max[1] if min_max and min_max[1] else None,
            "database_size_mb": self.db_path.stat().st_size / (1024 * 1024),
            "flush_interval_seconds": self.flush_interval.total_seconds(),
            "buffer_size": self.buffer_size,
            "last_flush": self.last_flush.isoformat() if self.last_flush else None,
        }

        return stats
