# projects/04_agentic_alpha/src/compliance/reporting_engine.py
"""
Reporting engine for regulatory compliance reports
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import json
import csv
from pathlib import Path
from pydantic import BaseModel, Field, validator
import pandas as pd
import numpy as np
from jinja2 import Template
import pdfkit


class ReportType(str, Enum):
    """Types of compliance reports"""

    TRADE_BLOTTER = "trade_blotter"
    RISK_REPORT = "risk_report"
    COMPLIANCE_REPORT = "compliance_report"
    PORTFOLIO_REPORT = "portfolio_report"
    PERFORMANCE_REPORT = "performance_report"
    AUDIT_REPORT = "audit_report"
    REGULATORY_FILING = "regulatory_filing"
    EXCEPTION_REPORT = "exception_report"
    DAILY_SUMMARY = "daily_summary"
    MONTHLY_SUMMARY = "monthly_summary"


class ReportFormat(str, Enum):
    """Report formats"""

    PDF = "pdf"
    CSV = "csv"
    JSON = "json"
    HTML = "html"
    EXCEL = "excel"


class ReportSchedule(BaseModel):
    """Report schedule"""

    report_type: ReportType
    frequency: str  # daily, weekly, monthly, quarterly, annually
    delivery_time: str  # HH:MM in UTC
    recipients: List[str]
    formats: List[ReportFormat]
    parameters: Dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True

    @validator("delivery_time")
    def validate_delivery_time(cls, v):
        try:
            datetime.strptime(v, "%H:%M")
            return v
        except ValueError:
            raise ValueError("Delivery time must be in HH:MM format")


class GeneratedReport(BaseModel):
    """Generated report"""

    report_id: str
    report_type: ReportType
    generated_at: datetime = Field(default_factory=datetime.now)
    period_start: datetime
    period_end: datetime
    format: ReportFormat
    file_path: Optional[str] = None
    file_size_bytes: Optional[int] = None
    checksum: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ReportingEngine:
    """
    Engine for generating regulatory compliance reports
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Report templates directory
        self.templates_dir = Path(
            config.get("templates_dir", "./data/compliance_rules/templates")
        )
        self.templates_dir.mkdir(parents=True, exist_ok=True)

        # Output directory
        self.reports_dir = Path(config.get("reports_dir", "./data/audit_logs/reports"))
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        # Report schedules
        self.schedules: Dict[str, ReportSchedule] = {}
        self._load_schedules()

        # Report history
        self.report_history: List[GeneratedReport] = []
        self._load_report_history()

        # Regulatory requirements
        self.regulatory_requirements = self._load_regulatory_requirements()

        # Templates cache
        self.templates_cache: Dict[str, Template] = {}

    def _load_schedules(self):
        """Load report schedules from configuration"""
        schedules_config = self.config.get("report_schedules", [])

        for schedule_config in schedules_config:
            schedule = ReportSchedule(**schedule_config)
            schedule_key = f"{schedule.report_type.value}_{schedule.frequency}"
            self.schedules[schedule_key] = schedule

    def _load_report_history(self):
        """Load report history from file"""
        history_file = self.reports_dir / "report_history.json"

        if history_file.exists():
            with open(history_file, "r") as f:
                history_data = json.load(f)
                self.report_history = [GeneratedReport(**item) for item in history_data]

    def _load_regulatory_requirements(self) -> Dict[str, Any]:
        """Load regulatory requirements"""
        requirements_file = Path(
            self.config.get(
                "requirements_file",
                "./data/compliance_rules/regulatory_requirements.json",
            )
        )

        if requirements_file.exists():
            with open(requirements_file, "r") as f:
                return json.load(f)

        # Default requirements
        return {
            "SEC": {
                "reports": ["Form 13F", "Form 13H", "Form ADV"],
                "filing_deadlines": {
                    "Form 13F": "45 days after quarter end",
                    "Form 13H": "Annually",
                    "Form ADV": "Annually",
                },
            },
            "CFTC": {
                "reports": ["Form CPO-PQR", "Form CTA-PR"],
                "filing_deadlines": {
                    "Form CPO-PQR": "60 days after quarter end",
                    "Form CTA-PR": "45 days after quarter end",
                },
            },
            "FCA": {
                "reports": ["Transaction Reporting", "Best Execution Reporting"],
                "filing_deadlines": {
                    "Transaction Reporting": "T+1",
                    "Best Execution Reporting": "Annually",
                },
            },
        }

    def generate_report(
        self,
        report_type: ReportType,
        period_start: datetime,
        period_end: datetime,
        format: ReportFormat = ReportFormat.PDF,
        parameters: Dict[str, Any] = None,
    ) -> GeneratedReport:
        """
        Generate a compliance report
        """
        # Prepare data for report
        report_data = self._prepare_report_data(
            report_type, period_start, period_end, parameters or {}
        )

        # Generate report based on format
        if format == ReportFormat.PDF:
            file_path = self._generate_pdf_report(
                report_type, report_data, period_start, period_end
            )
        elif format == ReportFormat.CSV:
            file_path = self._generate_csv_report(
                report_type, report_data, period_start, period_end
            )
        elif format == ReportFormat.JSON:
            file_path = self._generate_json_report(
                report_type, report_data, period_start, period_end
            )
        elif format == ReportFormat.HTML:
            file_path = self._generate_html_report(
                report_type, report_data, period_start, period_end
            )
        elif format == ReportFormat.EXCEL:
            file_path = self._generate_excel_report(
                report_type, report_data, period_start, period_end
            )
        else:
            raise ValueError(f"Unsupported format: {format}")

        # Calculate checksum
        import hashlib

        with open(file_path, "rb") as f:
            checksum = hashlib.sha256(f.read()).hexdigest()

        # Create report record
        report = GeneratedReport(
            report_id=f"{report_type.value}_{period_start.strftime('%Y%m%d')}_{period_end.strftime('%Y%m%d')}",
            report_type=report_type,
            period_start=period_start,
            period_end=period_end,
            format=format,
            file_path=str(file_path),
            file_size_bytes=file_path.stat().st_size,
            checksum=checksum,
            metadata={
                "generation_time": datetime.now().isoformat(),
                "parameters": parameters or {},
                "data_points": len(report_data.get("data", [])),
                "regulatory_references": report_data.get("regulatory_references", []),
            },
        )

        # Save to history
        self.report_history.append(report)
        self._save_report_history()

        return report

    def generate_trade_blotter(
        self,
        period_start: datetime,
        period_end: datetime,
        portfolio_id: Optional[str] = None,
        format: ReportFormat = ReportFormat.PDF,
    ) -> GeneratedReport:
        """
        Generate trade blotter report
        """
        parameters = {
            "portfolio_id": portfolio_id,
            "include_cancelled": True,
            "include_failed": False,
            "group_by_symbol": True,
        }

        return self.generate_report(
            ReportType.TRADE_BLOTTER, period_start, period_end, format, parameters
        )

    def generate_risk_report(
        self,
        portfolio_id: str,
        as_of_date: datetime,
        format: ReportFormat = ReportFormat.PDF,
    ) -> GeneratedReport:
        """
        Generate risk report for portfolio
        """
        period_start = as_of_date - timedelta(days=30)  # 30-day lookback
        period_end = as_of_date

        parameters = {
            "portfolio_id": portfolio_id,
            "risk_metrics": ["VaR", "CVaR", "volatility", "beta", "sharpe_ratio"],
            "stress_scenarios": ["2008_crisis", "2020_covid", "interest_rate_shock"],
            "confidence_levels": [0.95, 0.99],
        }

        return self.generate_report(
            ReportType.RISK_REPORT, period_start, period_end, format, parameters
        )

    def generate_compliance_report(
        self,
        period_start: datetime,
        period_end: datetime,
        format: ReportFormat = ReportFormat.PDF,
    ) -> GeneratedReport:
        """
        Generate compliance report
        """
        parameters = {
            "include_violations": True,
            "include_warnings": True,
            "include_remediated": True,
            "group_by_regulation": True,
            "severity_threshold": "medium",
        }

        return self.generate_report(
            ReportType.COMPLIANCE_REPORT, period_start, period_end, format, parameters
        )

    def generate_regulatory_filing(
        self, filing_type: str, period_start: datetime, period_end: datetime
    ) -> GeneratedReport:
        """
        Generate regulatory filing (e.g., Form 13F)
        """
        # Map filing type to report type
        filing_map = {
            "Form 13F": ReportType.REGULATORY_FILING,
            "Form 13H": ReportType.REGULATORY_FILING,
            "Form ADV": ReportType.REGULATORY_FILING,
            "Form CPO-PQR": ReportType.REGULATORY_FILING,
        }

        report_type = filing_map.get(filing_type, ReportType.REGULATORY_FILING)

        parameters = {
            "filing_type": filing_type,
            "regulator": self._get_regulator_for_filing(filing_type),
            "filing_deadline": self._get_filing_deadline(filing_type, period_end),
            "required_fields": self._get_required_fields(filing_type),
        }

        return self.generate_report(
            report_type, period_start, period_end, ReportFormat.PDF, parameters
        )

    def schedule_report(self, schedule: ReportSchedule) -> str:
        """
        Schedule a recurring report
        """
        schedule_key = f"{schedule.report_type.value}_{schedule.frequency}"
        self.schedules[schedule_key] = schedule

        # Save schedules to file
        self._save_schedules()

        return schedule_key

    def process_scheduled_reports(self) -> List[GeneratedReport]:
        """
        Process all due scheduled reports
        """
        generated_reports = []
        current_time = datetime.now()

        for schedule_key, schedule in self.schedules.items():
            if not schedule.enabled:
                continue

            # Check if report is due
            if self._is_report_due(schedule, current_time):
                # Generate report
                period_start, period_end = self._get_report_period(
                    schedule.frequency, current_time
                )

                try:
                    report = self.generate_report(
                        schedule.report_type,
                        period_start,
                        period_end,
                        schedule.formats[0] if schedule.formats else ReportFormat.PDF,
                        schedule.parameters,
                    )
                    generated_reports.append(report)

                    # Generate additional formats if specified
                    for format in schedule.formats[1:]:
                        additional_report = self.generate_report(
                            schedule.report_type,
                            period_start,
                            period_end,
                            format,
                            schedule.parameters,
                        )
                        generated_reports.append(additional_report)

                    # Update last run time
                    schedule.parameters["last_run"] = current_time.isoformat()

                except Exception as e:
                    print(f"Failed to generate scheduled report {schedule_key}: {e}")

        return generated_reports

    def get_report_status(self, report_id: str) -> Optional[Dict[str, Any]]:
        """
        Get status of a generated report
        """
        for report in self.report_history:
            if report.report_id == report_id:
                # Check if file exists
                file_exists = (
                    Path(report.file_path).exists() if report.file_path else False
                )

                status = {
                    "report_id": report.report_id,
                    "report_type": report.report_type.value,
                    "generated_at": report.generated_at.isoformat(),
                    "period_start": report.period_start.isoformat(),
                    "period_end": report.period_end.isoformat(),
                    "format": report.format.value,
                    "file_exists": file_exists,
                    "file_size_mb": (
                        report.file_size_bytes / (1024 * 1024)
                        if report.file_size_bytes
                        else 0
                    ),
                    "checksum_valid": (
                        self._verify_checksum(report) if file_exists else False
                    ),
                    "metadata": report.metadata,
                }

                return status

        return None

    def list_available_reports(
        self,
        report_type: Optional[ReportType] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """
        List available reports
        """
        filtered_reports = self.report_history

        if report_type:
            filtered_reports = [
                r for r in filtered_reports if r.report_type == report_type
            ]

        if start_date:
            filtered_reports = [
                r for r in filtered_reports if r.generated_at >= start_date
            ]

        if end_date:
            filtered_reports = [
                r for r in filtered_reports if r.generated_at <= end_date
            ]

        # Sort by generation time (newest first)
        filtered_reports.sort(key=lambda x: x.generated_at, reverse=True)

        return [
            {
                "report_id": r.report_id,
                "report_type": r.report_type.value,
                "generated_at": r.generated_at.isoformat(),
                "period_start": r.period_start.isoformat(),
                "period_end": r.period_end.isoformat(),
                "format": r.format.value,
                "file_path": r.file_path,
                "file_size_mb": (
                    r.file_size_bytes / (1024 * 1024) if r.file_size_bytes else 0
                ),
            }
            for r in filtered_reports
        ]

    def _prepare_report_data(
        self,
        report_type: ReportType,
        period_start: datetime,
        period_end: datetime,
        parameters: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Prepare data for report generation"""

        # This would normally fetch data from databases/APIs
        # For now, we'll create mock data

        if report_type == ReportType.TRADE_BLOTTER:
            data = self._prepare_trade_blotter_data(
                period_start, period_end, parameters
            )
        elif report_type == ReportType.RISK_REPORT:
            data = self._prepare_risk_report_data(period_start, period_end, parameters)
        elif report_type == ReportType.COMPLIANCE_REPORT:
            data = self._prepare_compliance_report_data(
                period_start, period_end, parameters
            )
        elif report_type == ReportType.PORTFOLIO_REPORT:
            data = self._prepare_portfolio_report_data(
                period_start, period_end, parameters
            )
        elif report_type == ReportType.REGULATORY_FILING:
            data = self._prepare_regulatory_filing_data(
                period_start, period_end, parameters
            )
        else:
            data = {"message": f"Report type {report_type} not implemented"}

        # Add common metadata
        data.update(
            {
                "report_type": report_type.value,
                "period_start": period_start.isoformat(),
                "period_end": period_end.isoformat(),
                "generation_time": datetime.now().isoformat(),
                "parameters": parameters,
                "regulatory_references": self._get_regulatory_references(report_type),
            }
        )

        return data

    def _prepare_trade_blotter_data(
        self, period_start: datetime, period_end: datetime, parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Prepare trade blotter data"""
        # Mock trade data
        trades = [
            {
                "trade_id": f"TRD{1000 + i}",
                "timestamp": (period_start + timedelta(hours=i)).isoformat(),
                "symbol": ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA"][i % 5],
                "side": ["BUY", "SELL"][i % 2],
                "quantity": 100 * (i + 1),
                "price": 150 + (i * 10),
                "order_type": ["MARKET", "LIMIT"][i % 2],
                "status": ["FILLED", "PARTIALLY_FILLED"][i % 2],
                "execution_venue": ["NASDAQ", "NYSE"][i % 2],
                "commission": 0.01 * (100 * (i + 1)) * (150 + (i * 10)),
                "slippage": 0.001 * (150 + (i * 10)),
                "total_cost": 100 * (i + 1) * (150 + (i * 10)) * 1.01,
            }
            for i in range(20)
        ]

        # Filter by portfolio if specified
        portfolio_id = parameters.get("portfolio_id")
        if portfolio_id:
            trades = [
                t for t in trades if True
            ]  # In production, would filter by portfolio

        # Calculate summary
        total_trades = len(trades)
        total_volume = sum(t["quantity"] for t in trades)
        total_value = sum(t["total_cost"] for t in trades)
        avg_trade_size = total_value / total_trades if total_trades > 0 else 0

        return {
            "trades": trades,
            "summary": {
                "total_trades": total_trades,
                "total_volume": total_volume,
                "total_value": total_value,
                "avg_trade_size": avg_trade_size,
                "period_start": period_start.isoformat(),
                "period_end": period_end.isoformat(),
            },
            "grouped_by_symbol": self._group_trades_by_symbol(trades),
        }

    def _prepare_risk_report_data(
        self, period_start: datetime, period_end: datetime, parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Prepare risk report data"""
        portfolio_id = parameters.get("portfolio_id", "default")

        # Mock risk metrics
        risk_metrics = {
            "portfolio_id": portfolio_id,
            "as_of_date": period_end.isoformat(),
            "total_value": 1000000.0,
            "var_95_1d": 25000.0,
            "var_99_1d": 35000.0,
            "cvar_95_1d": 30000.0,
            "cvar_99_1d": 42000.0,
            "volatility_annual": 0.18,
            "beta": 1.2,
            "sharpe_ratio": 1.5,
            "max_drawdown": 0.15,
            "concentration_risk": 0.25,
        }

        # Stress test results
        stress_tests = [
            {
                "scenario": "2008 Financial Crisis",
                "portfolio_loss": -0.35,
                "market_loss": -0.50,
                "recovery_days": 250,
            },
            {
                "scenario": "2020 COVID Crash",
                "portfolio_loss": -0.28,
                "market_loss": -0.34,
                "recovery_days": 180,
            },
            {
                "scenario": "Interest Rate Shock (+2%)",
                "portfolio_loss": -0.15,
                "market_loss": -0.10,
                "recovery_days": 90,
            },
        ]

        # Risk limits and breaches
        risk_limits = {
            "var_95_limit": 30000.0,
            "var_99_limit": 45000.0,
            "max_drawdown_limit": 0.20,
            "concentration_limit": 0.30,
        }

        breaches = []
        if risk_metrics["var_95_1d"] > risk_limits["var_95_limit"]:
            breaches.append(
                {
                    "metric": "VaR 95%",
                    "current": risk_metrics["var_95_1d"],
                    "limit": risk_limits["var_95_limit"],
                    "breach_pct": (
                        risk_metrics["var_95_1d"] - risk_limits["var_95_limit"]
                    )
                    / risk_limits["var_95_limit"]
                    * 100,
                }
            )

        return {
            "portfolio_id": portfolio_id,
            "risk_metrics": risk_metrics,
            "stress_tests": stress_tests,
            "risk_limits": risk_limits,
            "breaches": breaches,
            "period_start": period_start.isoformat(),
            "period_end": period_end.isoformat(),
        }

    def _prepare_compliance_report_data(
        self, period_start: datetime, period_end: datetime, parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Prepare compliance report data"""

        # Mock compliance violations
        violations = [
            {
                "violation_id": f"CMP{100 + i}",
                "timestamp": (period_start + timedelta(days=i)).isoformat(),
                "rule_id": f"RULE_{['A', 'B', 'C'][i % 3]}",
                "regulation": ["SEC", "CFTC", "FCA"][i % 3],
                "description": f"Compliance violation {i+1}",
                "severity": ["low", "medium", "high"][i % 3],
                "status": ["open", "remediated", "escalated"][i % 3],
                "affected_trades": [f"TRD{1000 + j}" for j in range(i, i + 3)],
                "action_required": i % 2 == 0,
                "remediation_plan": f"Remediation plan {i+1}" if i % 2 == 0 else None,
            }
            for i in range(10)
        ]

        # Filter by severity if specified
        severity_threshold = parameters.get("severity_threshold")
        if severity_threshold:
            severity_map = {"low": 1, "medium": 2, "high": 3}
            threshold_level = severity_map.get(severity_threshold, 1)
            violations = [
                v
                for v in violations
                if severity_map.get(v["severity"], 1) >= threshold_level
            ]

        # Calculate statistics
        total_violations = len(violations)
        by_severity = {}
        by_regulation = {}
        by_status = {}

        for violation in violations:
            by_severity[violation["severity"]] = (
                by_severity.get(violation["severity"], 0) + 1
            )
            by_regulation[violation["regulation"]] = (
                by_regulation.get(violation["regulation"], 0) + 1
            )
            by_status[violation["status"]] = by_status.get(violation["status"], 0) + 1

        return {
            "violations": violations,
            "statistics": {
                "total_violations": total_violations,
                "by_severity": by_severity,
                "by_regulation": by_regulation,
                "by_status": by_status,
            },
            "period_start": period_start.isoformat(),
            "period_end": period_end.isoformat(),
        }

    def _prepare_regulatory_filing_data(
        self, period_start: datetime, period_end: datetime, parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Prepare regulatory filing data"""
        filing_type = parameters.get("filing_type", "Form 13F")
        regulator = parameters.get("regulator", "SEC")

        # Mock filing data
        holdings = [
            {
                "issuer": [
                    "Apple Inc.",
                    "Microsoft Corp.",
                    "Amazon.com Inc.",
                    "Alphabet Inc.",
                    "Tesla Inc.",
                ][i % 5],
                "symbol": ["AAPL", "MSFT", "AMZN", "GOOGL", "TSLA"][i % 5],
                "cusip": f"037833100{i}",
                "shares": 1000 * (i + 1),
                "market_value": 150000 * (i + 1),
                "percent_of_portfolio": (i + 1) * 5.0,
            }
            for i in range(10)
        ]

        filing_info = {
            "filing_type": filing_type,
            "regulator": regulator,
            "filing_date": datetime.now().isoformat(),
            "reporting_period": f"{period_start.strftime('%Y-%m-%d')} to {period_end.strftime('%Y-%m-%d')}",
            "filer_name": "Agentic Alpha Trading System",
            "filer_identifier": "AA-2024-001",
            "total_holdings": len(holdings),
            "total_market_value": sum(h["market_value"] for h in holdings),
            "signatory": "AI Trading Supervisor",
            "contact_info": "compliance@agenticalpha.com",
        }

        return {
            "filing_info": filing_info,
            "holdings": holdings,
            "required_fields": parameters.get("required_fields", []),
            "filing_deadline": parameters.get("filing_deadline"),
            "period_start": period_start.isoformat(),
            "period_end": period_end.isoformat(),
        }

    def _generate_pdf_report(
        self,
        report_type: ReportType,
        data: Dict[str, Any],
        period_start: datetime,
        period_end: datetime,
    ) -> Path:
        """Generate PDF report"""
        # Load template
        template = self._get_template(report_type, "pdf")

        # Render template
        html_content = template.render(data=data)

        # Generate PDF
        output_file = (
            self.reports_dir
            / f"{report_type.value}_{period_start.strftime('%Y%m%d')}_{period_end.strftime('%Y%m%d')}.pdf"
        )

        try:
            pdfkit.from_string(html_content, str(output_file))
        except Exception as e:
            # Fallback to HTML if PDF generation fails
            print(f"PDF generation failed: {e}, falling back to HTML")
            output_file = self._generate_html_report(
                report_type, data, period_start, period_end
            )

        return output_file

    def _generate_csv_report(
        self,
        report_type: ReportType,
        data: Dict[str, Any],
        period_start: datetime,
        period_end: datetime,
    ) -> Path:
        """Generate CSV report"""
        output_file = (
            self.reports_dir
            / f"{report_type.value}_{period_start.strftime('%Y%m%d')}_{period_end.strftime('%Y%m%d')}.csv"
        )

        with open(output_file, "w", newline="") as f:
            writer = csv.writer(f)

            # Write metadata
            writer.writerow(["Report Type", report_type.value])
            writer.writerow(["Period Start", period_start.isoformat()])
            writer.writerow(["Period End", period_end.isoformat()])
            writer.writerow(["Generated At", datetime.now().isoformat()])
            writer.writerow([])

            # Write data based on report type
            if report_type == ReportType.TRADE_BLOTTER and "trades" in data:
                writer.writerow(["Trade Blotter"])
                writer.writerow(
                    [
                        "Trade ID",
                        "Timestamp",
                        "Symbol",
                        "Side",
                        "Quantity",
                        "Price",
                        "Order Type",
                        "Status",
                        "Venue",
                        "Commission",
                        "Slippage",
                        "Total Cost",
                    ]
                )

                for trade in data["trades"]:
                    writer.writerow(
                        [
                            trade["trade_id"],
                            trade["timestamp"],
                            trade["symbol"],
                            trade["side"],
                            trade["quantity"],
                            trade["price"],
                            trade["order_type"],
                            trade["status"],
                            trade["execution_venue"],
                            trade["commission"],
                            trade["slippage"],
                            trade["total_cost"],
                        ]
                    )

            elif report_type == ReportType.COMPLIANCE_REPORT and "violations" in data:
                writer.writerow(["Compliance Violations"])
                writer.writerow(
                    [
                        "Violation ID",
                        "Timestamp",
                        "Rule ID",
                        "Regulation",
                        "Description",
                        "Severity",
                        "Status",
                        "Action Required",
                    ]
                )

                for violation in data["violations"]:
                    writer.writerow(
                        [
                            violation["violation_id"],
                            violation["timestamp"],
                            violation["rule_id"],
                            violation["regulation"],
                            violation["description"],
                            violation["severity"],
                            violation["status"],
                            violation["action_required"],
                        ]
                    )

        return output_file

    def _generate_json_report(
        self,
        report_type: ReportType,
        data: Dict[str, Any],
        period_start: datetime,
        period_end: datetime,
    ) -> Path:
        """Generate JSON report"""
        output_file = (
            self.reports_dir
            / f"{report_type.value}_{period_start.strftime('%Y%m%d')}_{period_end.strftime('%Y%m%d')}.json"
        )

        with open(output_file, "w") as f:
            json.dump(data, f, indent=2, default=str)

        return output_file

    def _generate_html_report(
        self,
        report_type: ReportType,
        data: Dict[str, Any],
        period_start: datetime,
        period_end: datetime,
    ) -> Path:
        """Generate HTML report"""
        template = self._get_template(report_type, "html")

        html_content = template.render(data=data)

        output_file = (
            self.reports_dir
            / f"{report_type.value}_{period_start.strftime('%Y%m%d')}_{period_end.strftime('%Y%m%d')}.html"
        )

        with open(output_file, "w") as f:
            f.write(html_content)

        return output_file

    def _generate_excel_report(
        self,
        report_type: ReportType,
        data: Dict[str, Any],
        period_start: datetime,
        period_end: datetime,
    ) -> Path:
        """Generate Excel report"""
        output_file = (
            self.reports_dir
            / f"{report_type.value}_{period_start.strftime('%Y%m%d')}_{period_end.strftime('%Y%m%d')}.xlsx"
        )

        # Create Excel writer
        with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
            # Write different sheets based on report type
            if report_type == ReportType.TRADE_BLOTTER and "trades" in data:
                df = pd.DataFrame(data["trades"])
                df.to_excel(writer, sheet_name="Trades", index=False)

                # Write summary
                summary_df = pd.DataFrame([data["summary"]])
                summary_df.to_excel(writer, sheet_name="Summary", index=False)

            elif report_type == ReportType.COMPLIANCE_REPORT and "violations" in data:
                df = pd.DataFrame(data["violations"])
                df.to_excel(writer, sheet_name="Violations", index=False)

                # Write statistics
                stats_df = pd.DataFrame([data["statistics"]])
                stats_df.to_excel(writer, sheet_name="Statistics", index=False)

        return output_file

    def _get_template(self, report_type: ReportType, format: str) -> Template:
        """Get template for report"""
        template_key = f"{report_type.value}_{format}"

        if template_key in self.templates_cache:
            return self.templates_cache[template_key]

        # Look for template file
        template_file = self.templates_dir / f"{report_type.value}_{format}.jinja2"

        if not template_file.exists():
            # Use default template
            template_content = self._get_default_template(report_type, format)
        else:
            with open(template_file, "r") as f:
                template_content = f.read()

        template = Template(template_content)
        self.templates_cache[template_key] = template

        return template

    def _get_default_template(self, report_type: ReportType, format: str) -> str:
        """Get default template for report"""
        if format == "html":
            return self._get_default_html_template(report_type)
        elif format == "pdf":
            return self._get_default_pdf_template(report_type)
        else:
            return "{{ data|tojson }}"

    def _get_default_html_template(self, report_type: ReportType) -> str:
        """Get default HTML template"""
        if report_type == ReportType.TRADE_BLOTTER:
            return """
<!DOCTYPE html>
<html>
<head>
    <title>Trade Blotter Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        h1 { color: #333; }
        table { border-collapse: collapse; width: 100%; margin-top: 20px; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f2f2f2; }
        .summary { background-color: #f9f9f9; padding: 15px; margin: 20px 0; }
    </style>
</head>
<body>
    <h1>Trade Blotter Report</h1>
    <div class="summary">
        <h3>Summary</h3>
        <p>Period: {{ data.period_start }} to {{ data.period_end }}</p>
        <p>Total Trades: {{ data.summary.total_trades }}</p>
        <p>Total Volume: {{ data.summary.total_volume }}</p>
        <p>Total Value: ${{ "%.2f"|format(data.summary.total_value) }}</p>
    </div>
    
    <h3>Trade Details</h3>
    <table>
        <tr>
            <th>Trade ID</th>
            <th>Timestamp</th>
            <th>Symbol</th>
            <th>Side</th>
            <th>Quantity</th>
            <th>Price</th>
            <th>Order Type</th>
            <th>Status</th>
            <th>Venue</th>
            <th>Total Cost</th>
        </tr>
        {% for trade in data.trades %}
        <tr>
            <td>{{ trade.trade_id }}</td>
            <td>{{ trade.timestamp }}</td>
            <td>{{ trade.symbol }}</td>
            <td>{{ trade.side }}</td>
            <td>{{ trade.quantity }}</td>
            <td>${{ "%.2f"|format(trade.price) }}</td>
            <td>{{ trade.order_type }}</td>
            <td>{{ trade.status }}</td>
            <td>{{ trade.execution_venue }}</td>
            <td>${{ "%.2f"|format(trade.total_cost) }}</td>
        </tr>
        {% endfor %}
    </table>
    
    <p>Generated at: {{ data.generation_time }}</p>
</body>
</html>
            """
        else:
            return """
<!DOCTYPE html>
<html>
<head>
    <title>{{ data.report_type|title }} Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        h1 { color: #333; }
        .data { margin-top: 20px; }
        pre { background-color: #f5f5f5; padding: 10px; }
    </style>
</head>
<body>
    <h1>{{ data.report_type|title }} Report</h1>
    <p>Period: {{ data.period_start }} to {{ data.period_end }}</p>
    
    <div class="data">
        <pre>{{ data|tojson(indent=2) }}</pre>
    </div>
    
    <p>Generated at: {{ data.generation_time }}</p>
</body>
</html>
            """

    def _get_default_pdf_template(self, report_type: ReportType) -> str:
        """Get default PDF template (same as HTML for now)"""
        return self._get_default_html_template(report_type)

    def _is_report_due(self, schedule: ReportSchedule, current_time: datetime) -> bool:
        """Check if a scheduled report is due"""
        last_run_str = schedule.parameters.get("last_run")
        if not last_run_str:
            return True

        try:
            last_run = datetime.fromisoformat(last_run_str)
        except ValueError:
            return True

        # Check based on frequency
        if schedule.frequency == "daily":
            return (current_time - last_run).days >= 1
        elif schedule.frequency == "weekly":
            return (current_time - last_run).days >= 7
        elif schedule.frequency == "monthly":
            return (
                current_time.month != last_run.month
                or current_time.year != last_run.year
            )
        elif schedule.frequency == "quarterly":
            current_quarter = (current_time.month - 1) // 3 + 1
            last_quarter = (last_run.month - 1) // 3 + 1
            return current_quarter != last_quarter or current_time.year != last_run.year
        elif schedule.frequency == "annually":
            return current_time.year != last_run.year

        return False

    def _get_report_period(
        self, frequency: str, current_time: datetime
    ) -> Tuple[datetime, datetime]:
        """Get report period based on frequency"""
        if frequency == "daily":
            period_start = current_time - timedelta(days=1)
            period_end = current_time
        elif frequency == "weekly":
            period_start = current_time - timedelta(days=7)
            period_end = current_time
        elif frequency == "monthly":
            # First day of previous month
            if current_time.month == 1:
                period_start = datetime(current_time.year - 1, 12, 1)
            else:
                period_start = datetime(current_time.year, current_time.month - 1, 1)

            # Last day of previous month
            period_end = datetime(current_time.year, current_time.month, 1) - timedelta(
                days=1
            )
        elif frequency == "quarterly":
            current_quarter = (current_time.month - 1) // 3 + 1
            if current_quarter == 1:
                period_start = datetime(current_time.year - 1, 10, 1)
                period_end = datetime(current_time.year - 1, 12, 31)
            else:
                quarter_start_month = (current_quarter - 2) * 3 + 10
                if quarter_start_month > 12:
                    quarter_start_month -= 12
                    year = current_time.year - 1
                else:
                    year = current_time.year

                period_start = datetime(year, quarter_start_month, 1)
                period_end = period_start + timedelta(days=89)  # Approximately 3 months
        elif frequency == "annually":
            period_start = datetime(current_time.year - 1, 1, 1)
            period_end = datetime(current_time.year - 1, 12, 31)
        else:
            period_start = current_time - timedelta(days=1)
            period_end = current_time

        return period_start, period_end

    def _get_regulator_for_filing(self, filing_type: str) -> str:
        """Get regulator for filing type"""
        filing_regulator_map = {
            "Form 13F": "SEC",
            "Form 13H": "SEC",
            "Form ADV": "SEC",
            "Form CPO-PQR": "CFTC",
            "Form CTA-PR": "CFTC",
            "Transaction Reporting": "FCA",
            "Best Execution Reporting": "FCA",
        }

        return filing_regulator_map.get(filing_type, "Unknown")

    def _get_filing_deadline(self, filing_type: str, period_end: datetime) -> str:
        """Get filing deadline for filing type"""
        deadlines = self.regulatory_requirements.get("SEC", {}).get(
            "filing_deadlines", {}
        )
        return deadlines.get(filing_type, "Unknown")

    def _get_required_fields(self, filing_type: str) -> List[str]:
        """Get required fields for filing type"""
        # This would normally come from regulatory specifications
        common_fields = [
            "filer_name",
            "filer_identifier",
            "reporting_period",
            "total_value",
        ]

        if filing_type == "Form 13F":
            return common_fields + [
                "issuer",
                "symbol",
                "cusip",
                "shares",
                "market_value",
            ]
        elif filing_type == "Form CPO-PQR":
            return common_fields + ["net_asset_value", "leverage", "liquidity"]
        else:
            return common_fields

    def _get_regulatory_references(self, report_type: ReportType) -> List[str]:
        """Get regulatory references for report type"""
        references = {
            ReportType.TRADE_BLOTTER: ["SEC Rule 17a-4", "CFTC Regulation 1.31"],
            ReportType.RISK_REPORT: ["Basel III", "Dodd-Frank Act", "EMIR"],
            ReportType.COMPLIANCE_REPORT: ["SEC Regulation SCI", "MiFID II", "MAR"],
            ReportType.REGULATORY_FILING: [
                "Securities Act of 1933",
                "Investment Company Act of 1940",
            ],
        }

        return references.get(report_type, [])

    def _group_trades_by_symbol(
        self, trades: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Group trades by symbol"""
        grouped = {}

        for trade in trades:
            symbol = trade["symbol"]
            if symbol not in grouped:
                grouped[symbol] = []
            grouped[symbol].append(trade)

        return grouped

    def _verify_checksum(self, report: GeneratedReport) -> bool:
        """Verify report checksum"""
        if not report.file_path or not report.checksum:
            return False

        import hashlib

        try:
            with open(report.file_path, "rb") as f:
                current_checksum = hashlib.sha256(f.read()).hexdigest()
                return current_checksum == report.checksum
        except Exception:
            return False

    def _save_report_history(self):
        """Save report history to file"""
        history_file = self.reports_dir / "report_history.json"

        history_data = [report.dict() for report in self.report_history]

        with open(history_file, "w") as f:
            json.dump(history_data, f, indent=2, default=str)

    def _save_schedules(self):
        """Save schedules to file"""
        schedules_file = self.reports_dir / "report_schedules.json"

        schedules_data = [schedule.dict() for schedule in self.schedules.values()]

        with open(schedules_file, "w") as f:
            json.dump(schedules_data, f, indent=2, default=str)

    def get_reporting_engine_stats(self) -> Dict[str, Any]:
        """Get reporting engine statistics"""
        return {
            "total_reports_generated": len(self.report_history),
            "scheduled_reports": len(self.schedules),
            "active_schedules": sum(1 for s in self.schedules.values() if s.enabled),
            "reports_by_type": self._get_reports_by_type(),
            "reports_by_format": self._get_reports_by_format(),
            "last_report_time": (
                max(r.generated_at for r in self.report_history).isoformat()
                if self.report_history
                else None
            ),
            "templates_available": len(
                [f for f in self.templates_dir.glob("*.jinja2")]
            ),
            "regulatory_requirements_loaded": len(self.regulatory_requirements),
        }

    def _get_reports_by_type(self) -> Dict[str, int]:
        """Count reports by type"""
        counts = {}
        for report in self.report_history:
            report_type = report.report_type.value
            counts[report_type] = counts.get(report_type, 0) + 1
        return counts

    def _get_reports_by_format(self) -> Dict[str, int]:
        """Count reports by format"""
        counts = {}
        for report in self.report_history:
            report_format = report.format.value
            counts[report_format] = counts.get(report_format, 0) + 1
        return counts
