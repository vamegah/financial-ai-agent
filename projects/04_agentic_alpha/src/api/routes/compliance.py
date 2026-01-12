"""
Compliance API Routes for Agentic Alpha
Endpoints for regulatory compliance checks, audit trails, and reporting.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import pandas as pd
import json
import uuid
import tempfile
import logging

from ...compliance.rule_engine import RuleEngine, ComplianceRule
from ...compliance.regulatory_checker import RegulatoryChecker
from ...compliance.audit_trail import AuditTrail, AuditEvent
from ...compliance.reporting_engine import ReportingEngine
from ...core.trading_framework import TradingFramework
from ...state_management.state_manager import StateManager
from ...models.compliance_models import (
    ComplianceCheckRequest,
    ComplianceReport,
    RegulatoryViolation,
    TradeSurveillanceAlert,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# Dependencies
def get_rule_engine():
    from ...compliance.rule_engine import RuleEngine

    return RuleEngine()


def get_regulatory_checker():
    from ...compliance.regulatory_checker import RegulatoryChecker

    return RegulatoryChecker()


def get_audit_trail():
    from ...compliance.audit_trail import AuditTrail

    return AuditTrail()


def get_reporting_engine():
    from ...compliance.reporting_engine import ReportingEngine

    return ReportingEngine()


def get_trading_framework():
    from ...api.main import get_trading_framework

    return get_trading_framework()


def get_state_manager():
    from ...api.main import get_state_manager

    return get_state_manager()


@router.post("/check/trade")
async def check_trade_compliance(
    trade_data: Dict[str, Any],
    rule_engine: RuleEngine = Depends(get_rule_engine),
    regulatory_checker: RegulatoryChecker = Depends(get_regulatory_checker),
):
    """
    Check a trade for compliance violations
    """
    try:
        # Validate trade data
        required_fields = ["symbol", "quantity", "price", "side", "account_id"]
        for field in required_fields:
            if field not in trade_data:
                raise HTTPException(
                    status_code=400, detail=f"Missing required field: {field}"
                )

        # Run rule engine checks
        rule_violations = rule_engine.check_trade(trade_data)

        # Run regulatory checks
        regulatory_violations = regulatory_checker.check_trade_compliance(trade_data)

        # Combine results
        all_violations = rule_violations + regulatory_violations

        # Determine overall status
        if all_violations:
            status = "REJECTED"
            severity = max(v.get("severity", 0) for v in all_violations)
        else:
            status = "APPROVED"
            severity = 0

        return {
            "timestamp": datetime.now(),
            "trade_id": trade_data.get("trade_id", str(uuid.uuid4())),
            "status": status,
            "severity_level": severity,
            "violations": all_violations,
            "details": {
                "rules_checked": len(rule_engine.rules),
                "regulations_checked": regulatory_checker.get_regulation_count(),
                "check_duration_ms": 0,  # Would track actual duration
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/check/order")
async def check_order_compliance(
    order_data: Dict[str, Any], rule_engine: RuleEngine = Depends(get_rule_engine)
):
    """
    Check an order for compliance before execution
    """
    try:
        # Generate order ID if not provided
        if "order_id" not in order_data:
            order_data["order_id"] = f"ORD-{uuid.uuid4().hex[:8].upper()}"

        # Check order against rules
        violations = rule_engine.check_order(order_data)

        # Check for wash sales (simplified)
        wash_sale_check = await _check_wash_sale(order_data)
        if wash_sale_check.get("is_wash_sale"):
            violations.append(wash_sale_check)

        # Determine status
        if violations:
            status = "BLOCKED"
            action = "reject"
        else:
            status = "APPROVED"
            action = "proceed"

        return {
            "timestamp": datetime.now(),
            "order_id": order_data["order_id"],
            "status": status,
            "action": action,
            "violations": violations,
            "recommendations": _generate_compliance_recommendations(violations),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/audit/trades")
async def get_trade_audit_trail(
    start_date: datetime = Query(..., description="Start date for audit"),
    end_date: datetime = Query(..., description="End date for audit"),
    account_id: Optional[str] = Query(None, description="Filter by account"),
    symbol: Optional[str] = Query(None, description="Filter by symbol"),
    audit_trail: AuditTrail = Depends(get_audit_trail),
):
    """
    Get audit trail for trades within date range
    """
    try:
        # Validate date range
        if end_date < start_date:
            raise HTTPException(
                status_code=400, detail="End date must be after start date"
            )

        # Get audit events
        events = audit_trail.query_events(
            event_type="trade",
            start_time=start_date,
            end_time=end_date,
            account_id=account_id,
            symbol=symbol,
        )

        # Convert to dict for JSON response
        event_dicts = [event.to_dict() for event in events]

        # Calculate statistics
        total_trades = len(event_dicts)
        total_volume = sum(e.get("details", {}).get("quantity", 0) for e in event_dicts)
        total_value = sum(e.get("details", {}).get("value", 0) for e in event_dicts)

        # Check for anomalies
        anomalies = audit_trail.detect_anomalies(events)

        return {
            "timestamp": datetime.now(),
            "date_range": {
                "start": start_date.isoformat(),
                "end": end_date.isoformat(),
            },
            "filters": {"account_id": account_id, "symbol": symbol},
            "statistics": {
                "total_trades": total_trades,
                "total_volume": total_volume,
                "total_value": total_value,
                "average_trade_size": total_value / total_trades
                if total_trades > 0
                else 0,
            },
            "anomalies_detected": len(anomalies),
            "anomalies": anomalies,
            "audit_events": event_dicts[:1000],  # Limit response size
            "export_available": total_trades > 1000,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/audit/orders")
async def get_order_audit_trail(
    order_id: Optional[str] = Query(None, description="Filter by order ID"),
    status: Optional[str] = Query(None, description="Filter by order status"),
    limit: int = Query(100, ge=1, le=1000),
    audit_trail: AuditTrail = Depends(get_audit_trail),
):
    """
    Get audit trail for orders
    """
    try:
        # Get order events
        events = audit_trail.query_events(
            event_type="order", order_id=order_id, status=status, limit=limit
        )

        # Group by order for easier analysis
        orders = {}
        for event in events:
            oid = event.details.get("order_id")
            if oid not in orders:
                orders[oid] = {"order_id": oid, "timeline": [], "status_changes": []}
            orders[oid]["timeline"].append(event.to_dict())

            # Track status changes
            if "status" in event.details:
                orders[oid]["status_changes"].append(
                    {"timestamp": event.timestamp, "status": event.details["status"]}
                )

        return {
            "timestamp": datetime.now(),
            "total_orders": len(orders),
            "orders": list(orders.values()),
            "compliance_issues": audit_trail.check_compliance_issues(events),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/surveillance/analyze")
async def analyze_trade_surveillance(
    background_tasks: BackgroundTasks,
    start_date: datetime = Query(..., description="Start date for analysis"),
    end_date: datetime = Query(..., description="End date for analysis"),
    trading_framework: TradingFramework = Depends(get_trading_framework),
    audit_trail: AuditTrail = Depends(get_audit_trail),
):
    """
    Analyze trades for surveillance patterns (insider trading, market manipulation)
    """
    try:
        analysis_id = f"SUR-{uuid.uuid4().hex[:8].upper()}"

        # Get trades for period
        trades = await trading_framework.get_trade_history(
            start_date=start_date, end_date=end_date
        )

        # Run surveillance analysis in background
        background_tasks.add_task(
            _run_surveillance_analysis, analysis_id, trades, audit_trail
        )

        return {
            "analysis_id": analysis_id,
            "status": "initiated",
            "timestamp": datetime.now(),
            "date_range": {
                "start": start_date.isoformat(),
                "end": end_date.isoformat(),
            },
            "message": "Surveillance analysis initiated. Check back for results.",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/surveillance/results/{analysis_id}")
async def get_surveillance_results(
    analysis_id: str, state_manager: StateManager = Depends(get_state_manager)
):
    """
    Get results of surveillance analysis
    """
    try:
        # Retrieve analysis results from state
        results = await state_manager.get_surveillance_results(analysis_id)

        if not results:
            raise HTTPException(
                status_code=404,
                detail=f"Analysis {analysis_id} not found or not complete",
            )

        return {
            "analysis_id": analysis_id,
            "timestamp": datetime.now(),
            "status": "completed",
            "results": results,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/regulations/check")
async def check_regulatory_compliance(
    regulation_type: Optional[str] = Query(
        None, description="Regulation type (SEC, FINRA, MiFID, etc.)"
    ),
    trading_framework: TradingFramework = Depends(get_trading_framework),
    regulatory_checker: RegulatoryChecker = Depends(get_regulatory_checker),
):
    """
    Check current trading activity against regulations
    """
    try:
        # Get recent trades and orders
        recent_trades = await trading_framework.get_trade_history(
            start_date=datetime.now() - timedelta(days=7)
        )

        recent_orders = await trading_framework.list_orders(
            start_date=datetime.now() - timedelta(days=1)
        )

        # Check regulatory compliance
        violations = []

        # Check for pattern day trading (SEC Rule 4210)
        pdt_violations = regulatory_checker.check_pattern_day_trading(recent_trades)
        violations.extend(pdt_violations)

        # Check for short sale compliance (SEC Rule 201)
        short_sale_violations = regulatory_checker.check_short_sale_compliance(
            recent_trades
        )
        violations.extend(short_sale_violations)

        # Check for market manipulation
        manipulation_violations = regulatory_checker.check_market_manipulation(
            recent_trades
        )
        violations.extend(manipulation_violations)

        # Check for best execution (SEC Rule 606)
        best_exec_violations = regulatory_checker.check_best_execution(recent_trades)
        violations.extend(best_exec_violations)

        return {
            "timestamp": datetime.now(),
            "regulation_type": regulation_type or "all",
            "period_analyzed": "7 days",
            "trades_analyzed": len(recent_trades),
            "orders_analyzed": len(recent_orders),
            "violations_found": len(violations),
            "violations_by_severity": _group_violations_by_severity(violations),
            "detailed_violations": violations[:50],  # Limit response size
            "compliance_status": "compliant" if not violations else "non_compliant",
            "required_actions": _determine_required_actions(violations),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/rules/add")
async def add_compliance_rule(
    rule_data: Dict[str, Any], rule_engine: RuleEngine = Depends(get_rule_engine)
):
    """
    Add a new compliance rule
    """
    try:
        # Validate rule data
        required_fields = ["name", "condition", "action", "severity"]
        for field in required_fields:
            if field not in rule_data:
                raise HTTPException(
                    status_code=400, detail=f"Missing required field: {field}"
                )

        # Create rule
        rule = ComplianceRule(
            rule_id=f"RULE-{uuid.uuid4().hex[:8].upper()}",
            name=rule_data["name"],
            description=rule_data.get("description", ""),
            condition=rule_data["condition"],
            action=rule_data["action"],
            severity=rule_data["severity"],
            enabled=True,
            created_at=datetime.now(),
            created_by=rule_data.get("created_by", "api_user"),
        )

        # Add to rule engine
        rule_engine.add_rule(rule)

        return {
            "timestamp": datetime.now(),
            "rule_id": rule.rule_id,
            "status": "added",
            "rule_details": rule.dict(),
            "message": f"Rule '{rule.name}' added successfully",
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/rules")
async def list_compliance_rules(
    enabled_only: bool = Query(True, description="Show only enabled rules"),
    rule_engine: RuleEngine = Depends(get_rule_engine),
):
    """
    List all compliance rules
    """
    try:
        rules = rule_engine.list_rules(enabled_only=enabled_only)

        return {
            "timestamp": datetime.now(),
            "total_rules": len(rules),
            "enabled_rules": sum(1 for r in rules if r.enabled),
            "rules": [rule.dict() for rule in rules],
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/report/generate")
async def generate_compliance_report(
    report_type: str = Query(
        ..., description="Report type: daily, weekly, monthly, quarterly, annual"
    ),
    start_date: Optional[datetime] = Query(None, description="Custom start date"),
    end_date: Optional[datetime] = Query(None, description="Custom end date"),
    format: str = Query("json", description="Output format: json, csv, pdf"),
    reporting_engine: ReportingEngine = Depends(get_reporting_engine),
    trading_framework: TradingFramework = Depends(get_trading_framework),
):
    """
    Generate compliance report
    """
    try:
        # Determine date range based on report type
        end_date = end_date or datetime.now()

        if report_type == "daily":
            start_date = start_date or (end_date - timedelta(days=1))
        elif report_type == "weekly":
            start_date = start_date or (end_date - timedelta(weeks=1))
        elif report_type == "monthly":
            start_date = start_date or (end_date - timedelta(days=30))
        elif report_type == "quarterly":
            start_date = start_date or (end_date - timedelta(days=90))
        elif report_type == "annual":
            start_date = start_date or (end_date - timedelta(days=365))
        else:
            raise HTTPException(
                status_code=400, detail=f"Invalid report type: {report_type}"
            )

        # Get data for report
        trades = await trading_framework.get_trade_history(
            start_date=start_date, end_date=end_date
        )

        orders = await trading_framework.list_orders(
            start_date=start_date, end_date=end_date
        )

        # Generate report
        report_id = f"REP-{uuid.uuid4().hex[:8].upper()}"
        report = reporting_engine.generate_report(
            report_id=report_id,
            report_type=report_type,
            start_date=start_date,
            end_date=end_date,
            trades=trades,
            orders=orders,
        )

        # Convert to requested format
        if format == "json":
            return JSONResponse(content=report)

        elif format == "csv":
            # Create CSV file
            csv_data = reporting_engine.convert_to_csv(report)

            # Save to temporary file
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".csv", delete=False
            ) as f:
                f.write(csv_data)
                temp_file = f.name

            return FileResponse(
                temp_file,
                media_type="text/csv",
                filename=f"compliance_report_{report_type}_{end_date.date()}.csv",
            )

        elif format == "pdf":
            # Generate PDF (would implement actual PDF generation)
            pdf_path = reporting_engine.generate_pdf_report(report)

            return FileResponse(
                pdf_path,
                media_type="application/pdf",
                filename=f"compliance_report_{report_type}_{end_date.date()}.pdf",
            )

        else:
            raise HTTPException(status_code=400, detail=f"Unsupported format: {format}")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/whitelist")
async def get_compliance_whitelist(
    entity_type: str = Query(
        "symbol", description="Entity type: symbol, account, country"
    ),
    state_manager: StateManager = Depends(get_state_manager),
):
    """
    Get compliance whitelist (approved entities)
    """
    try:
        whitelist = await state_manager.get_compliance_whitelist(entity_type)

        return {
            "timestamp": datetime.now(),
            "entity_type": entity_type,
            "total_entries": len(whitelist),
            "whitelist": whitelist,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/whitelist/add")
async def add_to_whitelist(
    entity_data: Dict[str, Any],
    state_manager: StateManager = Depends(get_state_manager),
):
    """
    Add entity to compliance whitelist
    """
    try:
        required_fields = ["entity_type", "entity_id", "reason"]
        for field in required_fields:
            if field not in entity_data:
                raise HTTPException(
                    status_code=400, detail=f"Missing required field: {field}"
                )

        # Add to whitelist
        await state_manager.add_to_whitelist(entity_data)

        return {
            "timestamp": datetime.now(),
            "status": "added",
            "entity": entity_data,
            "message": f"Entity {entity_data['entity_id']} added to whitelist",
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/blacklist")
async def get_compliance_blacklist(
    entity_type: Optional[str] = Query(None, description="Filter by entity type"),
    state_manager: StateManager = Depends(get_state_manager),
):
    """
    Get compliance blacklist (restricted entities)
    """
    try:
        blacklist = await state_manager.get_compliance_blacklist(entity_type)

        return {
            "timestamp": datetime.now(),
            "entity_type": entity_type or "all",
            "total_entries": len(blacklist),
            "blacklist": blacklist,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/blacklist/add")
async def add_to_blacklist(
    entity_data: Dict[str, Any],
    state_manager: StateManager = Depends(get_state_manager),
):
    """
    Add entity to compliance blacklist
    """
    try:
        required_fields = ["entity_type", "entity_id", "reason", "restriction_level"]
        for field in required_fields:
            if field not in entity_data:
                raise HTTPException(
                    status_code=400, detail=f"Missing required field: {field}"
                )

        # Add to blacklist
        await state_manager.add_to_blacklist(entity_data)

        return {
            "timestamp": datetime.now(),
            "status": "added",
            "entity": entity_data,
            "message": f"Entity {entity_data['entity_id']} added to blacklist",
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Helper functions
async def _check_wash_sale(order_data: Dict[str, Any]) -> Dict[str, Any]:
    """Check for wash sale violations"""
    # Simplified wash sale check
    # In production, would check actual transaction history
    symbol = order_data.get("symbol", "")
    side = order_data.get("side", "")

    if side.lower() == "sell":
        # Check if recently bought the same symbol
        # This is a simplified check
        return {
            "rule": "WASH_SALE_CHECK",
            "severity": 2,
            "description": "Potential wash sale detected",
            "details": {
                "symbol": symbol,
                "action": "Review recent purchase history",
                "regulation": "IRS Wash Sale Rule",
            },
        }

    return {"is_wash_sale": False}


def _generate_compliance_recommendations(violations: List[Dict[str, Any]]) -> List[str]:
    """Generate recommendations based on compliance violations"""
    recommendations = []

    for violation in violations:
        severity = violation.get("severity", 0)

        if severity >= 3:
            recommendations.append(
                f"CRITICAL: {violation.get('description', 'Unknown violation')}. "
                "Immediate action required."
            )
        elif severity >= 2:
            recommendations.append(
                f"WARNING: {violation.get('description', 'Unknown violation')}. "
                "Review before proceeding."
            )
        elif severity >= 1:
            recommendations.append(
                f"NOTE: {violation.get('description', 'Unknown violation')}. "
                "Monitor for patterns."
            )

    if not recommendations:
        recommendations.append("No compliance issues detected. Proceed as normal.")

    return recommendations


def _group_violations_by_severity(violations: List[Dict[str, Any]]) -> Dict[str, int]:
    """Group violations by severity level"""
    severity_groups = {"critical": 0, "high": 0, "medium": 0, "low": 0}

    for violation in violations:
        severity = violation.get("severity", 0)

        if severity >= 4:
            severity_groups["critical"] += 1
        elif severity >= 3:
            severity_groups["high"] += 1
        elif severity >= 2:
            severity_groups["medium"] += 1
        else:
            severity_groups["low"] += 1

    return severity_groups


def _determine_required_actions(violations: List[Dict[str, Any]]) -> List[str]:
    """Determine required actions based on violations"""
    actions = []

    critical_count = sum(1 for v in violations if v.get("severity", 0) >= 4)
    if critical_count > 0:
        actions.append(
            f"Immediate reporting required for {critical_count} critical violations"
        )
        actions.append("Temporary trading restrictions may apply")

    high_count = sum(1 for v in violations if v.get("severity", 0) == 3)
    if high_count > 0:
        actions.append(
            f"Management review required for {high_count} high severity violations"
        )

    # Check for specific regulation violations
    for violation in violations:
        regulation = violation.get("regulation", "")

        if "SEC" in regulation:
            actions.append("SEC filing may be required")
        if "FINRA" in regulation:
            actions.append("FINRA notification required")
        if "MiFID" in regulation:
            actions.append("MiFID II reporting required")

    if not actions:
        actions.append("No immediate actions required")

    return list(set(actions))  # Remove duplicates


async def _run_surveillance_analysis(
    analysis_id: str, trades: List[Dict[str, Any]], audit_trail: AuditTrail
):
    """Run surveillance analysis in background"""
    try:
        # Analyze for insider trading patterns
        insider_patterns = audit_trail.detect_insider_trading_patterns(trades)

        # Analyze for market manipulation
        manipulation_patterns = audit_trail.detect_market_manipulation(trades)

        # Analyze for unusual trading activity
        unusual_activity = audit_trail.detect_unusual_activity(trades)

        # Compile results
        results = {
            "analysis_id": analysis_id,
            "timestamp": datetime.now().isoformat(),
            "trades_analyzed": len(trades),
            "insider_trading_alerts": len(insider_patterns),
            "market_manipulation_alerts": len(manipulation_patterns),
            "unusual_activity_alerts": len(unusual_activity),
            "detailed_findings": {
                "insider_trading": insider_patterns,
                "market_manipulation": manipulation_patterns,
                "unusual_activity": unusual_activity,
            },
            "risk_assessment": _assess_surveillance_risk(
                insider_patterns, manipulation_patterns, unusual_activity
            ),
        }

        # Store results (in production, would save to database)
        logger.info(f"Surveillance analysis {analysis_id} completed")

    except Exception as e:
        logger.error(f"Surveillance analysis failed: {str(e)}")


def _assess_surveillance_risk(
    insider_patterns: List[Dict[str, Any]],
    manipulation_patterns: List[Dict[str, Any]],
    unusual_activity: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assess overall surveillance risk"""
    total_alerts = (
        len(insider_patterns) + len(manipulation_patterns) + len(unusual_activity)
    )

    if total_alerts == 0:
        risk_level = "LOW"
        recommendation = "No surveillance issues detected"
    elif total_alerts <= 3:
        risk_level = "MODERATE"
        recommendation = "Monitor for recurring patterns"
    elif total_alerts <= 10:
        risk_level = "HIGH"
        recommendation = "Investigate alerts and consider reporting"
    else:
        risk_level = "CRITICAL"
        recommendation = "Immediate investigation and regulatory reporting required"

    return {
        "risk_level": risk_level,
        "total_alerts": total_alerts,
        "alert_breakdown": {
            "insider_trading": len(insider_patterns),
            "market_manipulation": len(manipulation_patterns),
            "unusual_activity": len(unusual_activity),
        },
        "recommendation": recommendation,
    }
