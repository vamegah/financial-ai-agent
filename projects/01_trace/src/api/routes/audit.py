"""
Audit and compliance API endpoints.
"""

from fastapi import APIRouter, Depends, HTTPException, status, Query
from fastapi.responses import JSONResponse
from typing import Dict, Any, List, Optional
import logging
from datetime import datetime, timedelta
import json

from src.core.dependencies import get_db, get_cache
from src.utils.security import verify_api_key, require_role
from src.models.compliance_models import ComplianceReport, ComplianceStatus

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/audit", tags=["audit"])


@router.get("/transactions", summary="Get audit trail for transactions")
async def get_transaction_audit_trail(
    api_key: str = Depends(verify_api_key),
    transaction_id: Optional[str] = None,
    customer_id: Optional[str] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """
    Get audit trail for transactions.

    - **transaction_id**: Filter by transaction ID
    - **customer_id**: Filter by customer ID
    - **start_date**: Start date for filtering
    - **end_date**: End date for filtering
    - **limit**: Maximum number of results
    - **offset**: Pagination offset
    """

    try:
        db = get_db()

        # Build query
        query_params = []
        query_conditions = []

        if transaction_id:
            query_conditions.append("transaction_id = %s")
            query_params.append(transaction_id)

        if customer_id:
            query_conditions.append("(sender_id = %s OR recipient_id = %s)")
            query_params.extend([customer_id, customer_id])

        if start_date:
            query_conditions.append("timestamp >= %s")
            query_params.append(start_date)

        if end_date:
            query_conditions.append("timestamp <= %s")
            query_params.append(end_date)

        # Build WHERE clause
        where_clause = ""
        if query_conditions:
            where_clause = "WHERE " + " AND ".join(query_conditions)

        # Get total count
        count_query = f"""
            SELECT COUNT(*) as total
            FROM audit_transactions
            {where_clause}
        """

        # Get audit records
        records_query = f"""
            SELECT 
                audit_id,
                transaction_id,
                event_type,
                event_data,
                user_id,
                user_role,
                ip_address,
                user_agent,
                timestamp,
                status
            FROM audit_transactions
            {where_clause}
            ORDER BY timestamp DESC
            LIMIT %s OFFSET %s
        """

        query_params.extend([limit, offset])

        # Execute queries (simplified - in production would use actual DB)
        total_count = 100  # Mock
        records = []  # Mock records

        # Transform records
        audit_records = []
        for record in records:
            audit_records.append(
                {
                    "audit_id": record[0],
                    "transaction_id": record[1],
                    "event_type": record[2],
                    "event_data": json.loads(record[3]) if record[3] else {},
                    "user_id": record[4],
                    "user_role": record[5],
                    "ip_address": record[6],
                    "user_agent": record[7],
                    "timestamp": record[8].isoformat() if record[8] else None,
                    "status": record[9],
                }
            )

        return {
            "total_count": total_count,
            "limit": limit,
            "offset": offset,
            "records": audit_records,
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Failed to get audit trail: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get audit trail: {str(e)}",
        )


@router.get("/compliance", summary="Get compliance reports")
async def get_compliance_reports(
    api_key: str = Depends(verify_api_key),
    report_type: Optional[str] = None,
    status: Optional[str] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """
    Get compliance reports.

    - **report_type**: Type of compliance report
    - **status**: Filter by compliance status
    - **start_date**: Start date for filtering
    - **end_date**: End date for filtering
    - **limit**: Maximum number of results
    - **offset**: Pagination offset
    """

    try:
        # Mock compliance reports
        reports = []

        for i in range(min(limit, 10)):  # Mock 10 reports
            report = ComplianceReport(
                transaction_id=f"TX_{i:08d}",
                overall_status=(
                    ComplianceStatus.PASS
                    if i % 3 == 0
                    else (
                        ComplianceStatus.WARNING
                        if i % 3 == 1
                        else ComplianceStatus.FAIL
                    )
                ),
                checks=[
                    {
                        "regulation": "aml",
                        "status": "pass",
                        "requirements": [
                            "Customer due diligence",
                            "Transaction monitoring",
                        ],
                        "findings": ["No suspicious activity detected"],
                        "evidence": ["Transaction patterns normal"],
                        "rule_violations": [],
                    }
                ],
                recommendations=["Continue monitoring"],
                required_documentation=[],
                regulator_notifications=[],
            )

            reports.append(report.dict())

        return {
            "total_reports": 100,  # Mock
            "limit": limit,
            "offset": offset,
            "reports": reports,
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Failed to get compliance reports: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get compliance reports: {str(e)}",
        )


@router.get("/alerts", summary="Get risk alerts")
async def get_risk_alerts(
    api_key: str = Depends(verify_api_key),
    alert_level: Optional[str] = None,
    resolved: Optional[bool] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """
    Get risk alerts.

    - **alert_level**: Filter by alert level
    - **resolved**: Filter by resolved status
    - **start_date**: Start date for filtering
    - **end_date**: End date for filtering
    - **limit**: Maximum number of results
    - **offset**: Pagination offset
    """

    try:
        # Mock alerts
        alerts = []

        alert_levels = ["low", "medium", "high", "critical"]

        for i in range(min(limit, 15)):  # Mock 15 alerts
            level = alert_levels[i % 4]

            if alert_level and level != alert_level:
                continue

            alert = {
                "alert_id": f"ALERT_{i:08d}",
                "transaction_id": f"TX_{i:08d}",
                "alert_level": level,
                "alert_type": ["fraud", "sanctions", "aml"][i % 3],
                "description": f"Suspicious activity detected in transaction TX_{i:08d}",
                "risk_score": 0.3 + (i * 0.05),
                "created_at": (datetime.utcnow() - timedelta(hours=i)).isoformat(),
                "updated_at": (datetime.utcnow() - timedelta(hours=i // 2)).isoformat(),
                "resolved": i % 3 == 0,
                "resolved_by": "analyst_1" if i % 3 == 0 else None,
                "resolution_notes": "False positive" if i % 3 == 0 else None,
                "escalated": i % 5 == 0,
                "evidence": {
                    "amount": 1000 + (i * 100),
                    "countries": ["US", "GB" if i % 2 == 0 else "CY"],
                    "patterns": ["Rapid movement", "Round amounts"],
                },
            }

            if resolved is not None and alert["resolved"] != resolved:
                continue

            alerts.append(alert)

        return {
            "total_alerts": len(alerts),
            "limit": limit,
            "offset": offset,
            "alerts": alerts,
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Failed to get risk alerts: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get risk alerts: {str(e)}",
        )


@router.post("/alerts/{alert_id}/resolve", summary="Resolve risk alert")
async def resolve_risk_alert(
    alert_id: str,
    resolution_data: Dict[str, Any],
    api_key: str = Depends(verify_api_key),
    user: Dict[str, Any] = Depends(require_role(["analyst", "supervisor", "admin"])),
):
    """
    Resolve a risk alert.

    - **alert_id**: Alert identifier
    - **resolution_data**: Resolution information
    """

    try:
        # In production, this would update the alert in database
        resolution_notes = resolution_data.get("resolution_notes", "")
        is_false_positive = resolution_data.get("is_false_positive", False)

        # Log resolution
        audit_log = {
            "alert_id": alert_id,
            "resolved_by": user.get("user_id"),
            "resolved_at": datetime.utcnow().isoformat(),
            "resolution_notes": resolution_notes,
            "is_false_positive": is_false_positive,
            "action": "resolve",
        }

        # Store audit log (simplified)
        cache = get_cache()
        log_key = f"audit:alert_resolution:{alert_id}"
        cache.setex(log_key, 86400, json.dumps(audit_log))  # 24 hours

        return {
            "alert_id": alert_id,
            "status": "resolved",
            "resolved_by": user.get("user_id"),
            "resolved_at": datetime.utcnow().isoformat(),
            "audit_log": audit_log,
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Failed to resolve alert: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to resolve alert: {str(e)}",
        )


@router.get("/exports/{export_type}", summary="Export audit data")
async def export_audit_data(
    export_type: str,
    api_key: str = Depends(verify_api_key),
    user: Dict[str, Any] = Depends(
        require_role(["auditor", "admin", "compliance_officer"])
    ),
    format: str = Query("json", regex="^(json|csv|xlsx)$"),
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
):
    """
    Export audit data.

    - **export_type**: Type of data to export
    - **format**: Export format (json, csv, xlsx)
    - **start_date**: Start date for export
    - **end_date**: End date for export
    """

    try:
        valid_exports = ["transactions", "alerts", "compliance", "all"]

        if export_type not in valid_exports:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid export type. Must be one of: {valid_exports}",
            )

        # Generate export data (mock)
        export_data = self._generate_export_data(export_type, start_date, end_date)

        # Log export
        export_log = {
            "export_type": export_type,
            "format": format,
            "exported_by": user.get("user_id"),
            "exported_at": datetime.utcnow().isoformat(),
            "record_count": len(export_data.get("records", [])),
            "date_range": {
                "start": start_date.isoformat() if start_date else None,
                "end": end_date.isoformat() if end_date else None,
            },
        }

        # Store export log
        cache = get_cache()
        log_key = f"audit:export:{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        cache.setex(log_key, 604800, json.dumps(export_log))  # 7 days

        if format == "json":
            return JSONResponse(
                content=export_data,
                media_type="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="audit_export_{export_type}_{datetime.utcnow().strftime("%Y%m%d")}.json"'
                },
            )
        elif format == "csv":
            # Convert to CSV (simplified)
            csv_content = self._convert_to_csv(export_data)
            return JSONResponse(
                content={"message": "CSV export would be generated"},
                media_type="application/json",
            )
        else:  # xlsx
            return JSONResponse(
                content={"message": "Excel export would be generated"},
                media_type="application/json",
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to export audit data: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Export failed: {str(e)}",
        )


def _generate_export_data(
    self, export_type: str, start_date: Optional[datetime], end_date: Optional[datetime]
) -> Dict[str, Any]:
    """Generate export data (mock implementation)"""

    # Mock data generation
    if export_type == "transactions":
        records = []
        for i in range(100):
            records.append(
                {
                    "transaction_id": f"TX_{i:08d}",
                    "timestamp": (datetime.utcnow() - timedelta(days=i)).isoformat(),
                    "amount": 1000 + (i * 100),
                    "currency": "USD",
                    "risk_score": 0.1 + (i * 0.01),
                    "status": "completed",
                }
            )
    elif export_type == "alerts":
        records = []
        for i in range(50):
            records.append(
                {
                    "alert_id": f"ALERT_{i:08d}",
                    "created_at": (datetime.utcnow() - timedelta(hours=i)).isoformat(),
                    "alert_level": ["low", "medium", "high", "critical"][i % 4],
                    "resolved": i % 2 == 0,
                }
            )
    elif export_type == "compliance":
        records = []
        for i in range(30):
            records.append(
                {
                    "report_id": f"COMP_{i:08d}",
                    "date": (datetime.utcnow() - timedelta(days=i)).isoformat(),
                    "status": ["pass", "warning", "fail"][i % 3],
                    "violations": i % 5 == 0,
                }
            )
    else:  # all
        records = {"transactions": [], "alerts": [], "compliance": []}

    return {
        "export_type": export_type,
        "generated_at": datetime.utcnow().isoformat(),
        "date_range": {
            "start": start_date.isoformat() if start_date else None,
            "end": end_date.isoformat() if end_date else None,
        },
        "records": records,
    }


def _convert_to_csv(self, data: Dict[str, Any]) -> str:
    """Convert data to CSV format (simplified)"""
    # Implementation would convert data to CSV
    return "CSV data would be generated here"
