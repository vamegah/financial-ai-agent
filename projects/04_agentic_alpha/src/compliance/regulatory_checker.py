# projects/04_agentic_alpha/src/compliance/regulatory_checker.py
"""
Regulatory Checker for verifying compliance with financial regulations
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import aiohttp


class RegulationType(str, Enum):
    """Types of financial regulations"""

    SEC = "sec"  # US Securities and Exchange Commission
    FINRA = "finra"  # Financial Industry Regulatory Authority
    CFTC = "cftc"  # Commodity Futures Trading Commission
    NFA = "nfa"  # National Futures Association
    FCA = "fca"  # UK Financial Conduct Authority
    ESMA = "esma"  # European Securities and Markets Authority
    MAS = "mas"  # Monetary Authority of Singapore
    SFC = "sfc"  # Hong Kong Securities and Futures Commission


class RegulatoryRequirement(BaseModel):
    """Regulatory requirement definition"""

    requirement_id: str
    regulation: RegulationType
    rule_reference: str
    description: str
    jurisdiction: str
    effective_date: datetime
    compliance_deadline: Optional[datetime] = None
    requirements: List[str]
    documentation_required: List[str]
    reporting_frequency: Optional[
        str
    ] = None  # "daily", "weekly", "monthly", "quarterly", "annual"
    severity: str = "mandatory"  # "mandatory", "recommended", "advisory"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ComplianceCheckResult(BaseModel):
    """Result of regulatory compliance check"""

    check_id: str
    requirement_id: str
    compliant: bool
    findings: List[Dict[str, Any]]
    missing_documentation: List[str]
    warnings: List[str]
    recommendations: List[str]
    check_date: datetime = Field(default_factory=datetime.now)
    next_check_due: Optional[datetime] = None


class RegulatoryChecker:
    """
    Checks compliance with financial regulations
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Regulatory requirements storage
        self.requirements: Dict[str, RegulatoryRequirement] = {}

        # Compliance check history
        self.check_history: List[ComplianceCheckResult] = []

        # External API clients
        self.api_clients: Dict[str, Any] = {}
        self._initialize_api_clients()

        # Jurisdiction mapping
        self.jurisdiction_regulations = {
            "US": [
                RegulationType.SEC,
                RegulationType.FINRA,
                RegulationType.CFTC,
                RegulationType.NFA,
            ],
            "UK": [RegulationType.FCA],
            "EU": [RegulationType.ESMA],
            "SG": [RegulationType.MAS],
            "HK": [RegulationType.SFC],
        }

        # Performance metrics
        self.metrics = {
            "total_checks": 0,
            "compliant_checks": 0,
            "non_compliant_checks": 0,
            "avg_check_time": timedelta(0),
            "regulation_coverage": {},
        }

        # Load default requirements
        self._load_default_requirements()

    async def check_trade_compliance(
        self,
        trade_data: Dict[str, Any],
        portfolio_data: Optional[Dict[str, Any]] = None,
    ) -> List[ComplianceCheckResult]:
        """
        Check trade compliance with regulations
        """
        start_time = datetime.now()

        try:
            # Determine applicable regulations
            jurisdiction = trade_data.get("jurisdiction", "US")
            applicable_regulations = self.jurisdiction_regulations.get(jurisdiction, [])

            # Get requirements for these regulations
            requirements = self._get_requirements_for_regulations(
                applicable_regulations
            )

            # Check each requirement
            check_results = []
            for requirement in requirements:
                result = await self._check_requirement(
                    requirement, trade_data, portfolio_data
                )
                check_results.append(result)

                # Update metrics
                self._update_check_metrics(result.compliant)

            # Log check
            self.check_history.extend(check_results)
            self.metrics["total_checks"] += 1

            # Update average check time
            check_time = datetime.now() - start_time
            self._update_check_time_metrics(check_time)

            return check_results

        except Exception as e:
            # Create error result
            error_result = ComplianceCheckResult(
                check_id=f"error_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                requirement_id="system_error",
                compliant=False,
                findings=[{"error": str(e), "type": "system_error"}],
                missing_documentation=[],
                warnings=[f"Compliance check error: {str(e)}"],
                recommendations=["Review system configuration", "Contact support"],
            )

            return [error_result]

    async def check_portfolio_compliance(
        self, portfolio_data: Dict[str, Any], include_reporting: bool = True
    ) -> List[ComplianceCheckResult]:
        """
        Check portfolio-level compliance
        """
        try:
            # Get portfolio jurisdiction
            jurisdiction = portfolio_data.get("jurisdiction", "US")
            applicable_regulations = self.jurisdiction_regulations.get(jurisdiction, [])

            # Filter for portfolio requirements
            portfolio_requirements = [
                req
                for req in self.requirements.values()
                if req.regulation in applicable_regulations
                and "portfolio" in req.metadata.get("scope", [])
            ]

            # Check each requirement
            check_results = []
            for requirement in portfolio_requirements:
                result = await self._check_portfolio_requirement(
                    requirement, portfolio_data
                )
                check_results.append(result)

                # Update metrics
                self._update_check_metrics(result.compliant)

            # Check reporting requirements if requested
            if include_reporting:
                reporting_results = await self._check_reporting_requirements(
                    portfolio_data
                )
                check_results.extend(reporting_results)

            return check_results

        except Exception as e:
            error_result = ComplianceCheckResult(
                check_id=f"portfolio_error_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                requirement_id="portfolio_system_error",
                compliant=False,
                findings=[{"error": str(e), "type": "portfolio_check_error"}],
                missing_documentation=[],
                warnings=[f"Portfolio compliance check error: {str(e)}"],
                recommendations=["Verify portfolio data", "Check system configuration"],
            )

            return [error_result]

    async def check_entity_compliance(
        self, entity_data: Dict[str, Any]
    ) -> List[ComplianceCheckResult]:
        """
        Check entity-level compliance (broker, fund, etc.)
        """
        try:
            # Get entity type and jurisdiction
            entity_type = entity_data.get("entity_type", "broker")
            jurisdiction = entity_data.get("jurisdiction", "US")

            # Get applicable regulations
            applicable_regulations = self.jurisdiction_regulations.get(jurisdiction, [])

            # Filter for entity requirements
            entity_requirements = [
                req
                for req in self.requirements.values()
                if req.regulation in applicable_regulations
                and entity_type in req.metadata.get("entity_types", [])
            ]

            # Check each requirement
            check_results = []
            for requirement in entity_requirements:
                result = await self._check_entity_requirement(requirement, entity_data)
                check_results.append(result)

                # Update metrics
                self._update_check_metrics(result.compliant)

            return check_results

        except Exception as e:
            error_result = ComplianceCheckResult(
                check_id=f"entity_error_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                requirement_id="entity_system_error",
                compliant=False,
                findings=[{"error": str(e), "type": "entity_check_error"}],
                missing_documentation=[],
                warnings=[f"Entity compliance check error: {str(e)}"],
                recommendations=["Verify entity data", "Contact compliance officer"],
            )

            return [error_result]

    async def generate_compliance_report(
        self, start_date: datetime, end_date: datetime, report_type: str = "summary"
    ) -> Dict[str, Any]:
        """
        Generate compliance report for a period
        """
        try:
            # Filter checks in date range
            relevant_checks = [
                check
                for check in self.check_history
                if start_date <= check.check_date <= end_date
            ]

            # Generate report based on type
            if report_type == "summary":
                report = self._generate_summary_report(
                    relevant_checks, start_date, end_date
                )
            elif report_type == "detailed":
                report = self._generate_detailed_report(
                    relevant_checks, start_date, end_date
                )
            elif report_type == "regulatory":
                report = self._generate_regulatory_report(
                    relevant_checks, start_date, end_date
                )
            else:
                report = self._generate_summary_report(
                    relevant_checks, start_date, end_date
                )

            # Add metadata
            report["metadata"] = {
                "report_type": report_type,
                "period": {
                    "start": start_date.isoformat(),
                    "end": end_date.isoformat(),
                },
                "generated_at": datetime.now().isoformat(),
                "total_checks_analyzed": len(relevant_checks),
            }

            return report

        except Exception as e:
            return {
                "error": str(e),
                "report_type": report_type,
                "period": {
                    "start": start_date.isoformat(),
                    "end": end_date.isoformat(),
                },
                "generated_at": datetime.now().isoformat(),
            }

    async def validate_regulatory_documents(
        self, documents: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Validate regulatory documents
        """
        validation_results = {
            "valid_documents": [],
            "invalid_documents": [],
            "missing_documents": [],
            "expired_documents": [],
        }

        # Get required documents from requirements
        required_docs = set()
        for requirement in self.requirements.values():
            required_docs.update(requirement.documentation_required)

        # Check each document
        for doc in documents:
            doc_type = doc.get("type")
            expiry_date = doc.get("expiry_date")

            # Check if document type is required
            if doc_type not in required_docs:
                validation_results["invalid_documents"].append(
                    {
                        "document": doc,
                        "reason": f"Document type '{doc_type}' not required",
                    }
                )
                continue

            # Check expiry
            if expiry_date:
                expiry = (
                    datetime.fromisoformat(expiry_date)
                    if isinstance(expiry_date, str)
                    else expiry_date
                )
                if expiry < datetime.now():
                    validation_results["expired_documents"].append(
                        {
                            "document": doc,
                            "expiry_date": expiry_date,
                            "reason": "Document expired",
                        }
                    )
                    continue

            # Basic validation passed
            validation_results["valid_documents"].append(doc)

        # Check for missing documents
        provided_doc_types = {doc.get("type") for doc in documents}
        missing_doc_types = required_docs - provided_doc_types

        for missing_type in missing_doc_types:
            validation_results["missing_documents"].append(
                {
                    "document_type": missing_type,
                    "reason": "Required document not provided",
                }
            )

        return validation_results

    async def check_regulatory_updates(self) -> List[Dict[str, Any]]:
        """
        Check for regulatory updates from external sources
        """
        updates = []

        # Check each regulation for updates
        for regulation in RegulationType:
            try:
                regulation_updates = await self._fetch_regulatory_updates(regulation)
                updates.extend(regulation_updates)
            except Exception as e:
                updates.append(
                    {
                        "regulation": regulation.value,
                        "status": "error",
                        "error": str(e),
                        "timestamp": datetime.now().isoformat(),
                    }
                )

        # Process updates
        if updates:
            await self._process_regulatory_updates(updates)

        return updates

    async def _check_requirement(
        self,
        requirement: RegulatoryRequirement,
        trade_data: Dict[str, Any],
        portfolio_data: Optional[Dict[str, Any]],
    ) -> ComplianceCheckResult:
        """Check a single regulatory requirement"""

        findings = []
        missing_docs = []
        warnings = []
        recommendations = []

        # Check each requirement item
        for req_item in requirement.requirements:
            check_result = await self._check_requirement_item(
                req_item, requirement, trade_data, portfolio_data
            )

            if check_result["compliant"]:
                findings.append(
                    {
                        "requirement": req_item,
                        "status": "compliant",
                        "details": check_result.get("details"),
                    }
                )
            else:
                findings.append(
                    {
                        "requirement": req_item,
                        "status": "non_compliant",
                        "details": check_result.get("details"),
                        "violation": check_result.get("violation"),
                    }
                )

                # Add warning
                warnings.append(f"Requirement not met: {req_item}")

                # Add recommendation if available
                if check_result.get("recommendation"):
                    recommendations.append(check_result["recommendation"])

        # Check documentation
        if requirement.documentation_required:
            doc_check = await self._check_documentation(requirement, trade_data)
            missing_docs = doc_check.get("missing", [])

            if missing_docs:
                warnings.append(f"Missing documentation: {', '.join(missing_docs)}")
                recommendations.append("Provide required documentation")

        # Determine overall compliance
        compliant = (
            all(f["status"] == "compliant" for f in findings) and not missing_docs
        )

        # Calculate next check due date
        next_check_due = None
        if requirement.reporting_frequency:
            next_check_due = self._calculate_next_check_date(
                requirement.reporting_frequency
            )

        return ComplianceCheckResult(
            check_id=f"{requirement.requirement_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            requirement_id=requirement.requirement_id,
            compliant=compliant,
            findings=findings,
            missing_documentation=missing_docs,
            warnings=warnings,
            recommendations=recommendations,
            next_check_due=next_check_due,
        )

    async def _check_requirement_item(
        self,
        requirement_item: str,
        requirement: RegulatoryRequirement,
        trade_data: Dict[str, Any],
        portfolio_data: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Check a single requirement item"""

        # Map requirement items to check functions
        check_functions = {
            "trade_reporting": self._check_trade_reporting,
            "best_execution": self._check_best_execution,
            "market_abuse": self._check_market_abuse,
            "conflict_of_interest": self._check_conflict_of_interest,
            "record_keeping": self._check_record_keeping,
            "client_money": self._check_client_money,
            "capital_adequacy": self._check_capital_adequacy,
            "risk_management": self._check_risk_management,
        }

        # Get check function
        check_func = check_functions.get(requirement_item.lower())

        if check_func:
            return await check_func(requirement, trade_data, portfolio_data)
        else:
            # Default check
            return {
                "compliant": True,
                "details": f"No specific check for requirement: {requirement_item}",
            }

    async def _check_trade_reporting(
        self,
        requirement: RegulatoryRequirement,
        trade_data: Dict[str, Any],
        portfolio_data: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Check trade reporting requirements"""

        # Check if trade needs to be reported
        reportable = trade_data.get("reportable", False)
        reported = trade_data.get("reported", False)

        if reportable and not reported:
            return {
                "compliant": False,
                "violation": "Trade not reported",
                "details": f"Trade {trade_data.get('trade_id')} requires regulatory reporting",
                "recommendation": "Submit trade report to regulator",
            }

        return {"compliant": True, "details": "Trade reporting requirements met"}

    async def _check_best_execution(
        self,
        requirement: RegulatoryRequirement,
        trade_data: Dict[str, Any],
        portfolio_data: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Check best execution requirements"""

        # Check execution quality
        execution_quality = trade_data.get("execution_quality", {})
        price_improvement = execution_quality.get("price_improvement", 0)
        market_impact = execution_quality.get("market_impact", 0)

        # Simple best execution check
        if (
            price_improvement < 0 and abs(price_improvement) > 0.01
        ):  # 1% negative improvement
            return {
                "compliant": False,
                "violation": "Poor execution quality",
                "details": f"Price improvement: {price_improvement:.2%}, Market impact: {market_impact:.2%}",
                "recommendation": "Review execution strategy and venue selection",
            }

        return {
            "compliant": True,
            "details": f"Execution quality acceptable: Price improvement {price_improvement:.2%}",
        }

    async def _check_market_abuse(
        self,
        requirement: RegulatoryRequirement,
        trade_data: Dict[str, Any],
        portfolio_data: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Check for market abuse"""

        # Check for suspicious patterns
        suspicious_patterns = [
            "unusual_volume",
            "price_spike",
            "after_hours_trading",
            "pre_market_trading",
        ]

        detected_patterns = []
        for pattern in suspicious_patterns:
            if trade_data.get(pattern, False):
                detected_patterns.append(pattern)

        if detected_patterns:
            return {
                "compliant": False,
                "violation": "Potential market abuse detected",
                "details": f"Suspicious patterns: {', '.join(detected_patterns)}",
                "recommendation": "Review trade for market abuse compliance",
            }

        return {"compliant": True, "details": "No market abuse patterns detected"}

    async def _check_documentation(
        self, requirement: RegulatoryRequirement, trade_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check required documentation"""

        # Get available documentation
        available_docs = trade_data.get("documentation", [])
        available_doc_types = {doc.get("type") for doc in available_docs}

        # Find missing documentation
        missing = []
        for required_doc in requirement.documentation_required:
            if required_doc not in available_doc_types:
                missing.append(required_doc)

        return {"missing": missing, "available": list(available_doc_types)}

    def _get_requirements_for_regulations(
        self, regulations: List[RegulationType]
    ) -> List[RegulatoryRequirement]:
        """Get requirements for specific regulations"""
        requirements = []

        for requirement in self.requirements.values():
            if requirement.regulation in regulations:
                requirements.append(requirement)

        return requirements

    def _update_check_metrics(self, compliant: bool):
        """Update check metrics"""
        if compliant:
            self.metrics["compliant_checks"] += 1
        else:
            self.metrics["non_compliant_checks"] += 1

    def _update_check_time_metrics(self, check_time: timedelta):
        """Update check time metrics"""
        current_avg = self.metrics["avg_check_time"]
        total_checks = self.metrics["total_checks"]

        if total_checks == 0:
            self.metrics["avg_check_time"] = check_time
        else:
            self.metrics["avg_check_time"] = (
                current_avg * (total_checks - 1) + check_time
            ) / total_checks

    def _calculate_next_check_date(self, frequency: str) -> datetime:
        """Calculate next check due date based on frequency"""
        now = datetime.now()

        if frequency == "daily":
            return now + timedelta(days=1)
        elif frequency == "weekly":
            return now + timedelta(weeks=1)
        elif frequency == "monthly":
            return now.replace(day=28) + timedelta(days=4)  # Next month
        elif frequency == "quarterly":
            return now + timedelta(days=90)
        elif frequency == "annual":
            return now + timedelta(days=365)
        else:
            return now + timedelta(days=30)  # Default monthly

    def _generate_summary_report(
        self,
        checks: List[ComplianceCheckResult],
        start_date: datetime,
        end_date: datetime,
    ) -> Dict[str, Any]:
        """Generate summary compliance report"""

        # Calculate statistics
        total_checks = len(checks)
        compliant_checks = sum(1 for check in checks if check.compliant)
        compliance_rate = compliant_checks / total_checks if total_checks > 0 else 0

        # Group by requirement
        requirements_summary = {}
        for check in checks:
            req_id = check.requirement_id
            if req_id not in requirements_summary:
                requirements_summary[req_id] = {
                    "total": 0,
                    "compliant": 0,
                    "findings": [],
                }

            requirements_summary[req_id]["total"] += 1
            if check.compliant:
                requirements_summary[req_id]["compliant"] += 1
            requirements_summary[req_id]["findings"].extend(check.findings)

        # Calculate requirement compliance rates
        for req_id, stats in requirements_summary.items():
            stats["compliance_rate"] = (
                stats["compliant"] / stats["total"] if stats["total"] > 0 else 0
            )

        # Identify common issues
        common_issues = self._identify_common_issues(checks)

        return {
            "report_type": "summary",
            "period": {"start": start_date.isoformat(), "end": end_date.isoformat()},
            "statistics": {
                "total_checks": total_checks,
                "compliant_checks": compliant_checks,
                "compliance_rate": compliance_rate,
                "non_compliant_checks": total_checks - compliant_checks,
            },
            "requirements_summary": requirements_summary,
            "common_issues": common_issues,
            "recommendations": self._generate_report_recommendations(checks),
        }

    def _identify_common_issues(
        self, checks: List[ComplianceCheckResult]
    ) -> List[Dict[str, Any]]:
        """Identify common compliance issues"""
        issue_counts = {}

        for check in checks:
            if not check.compliant:
                for finding in check.findings:
                    if finding["status"] == "non_compliant":
                        issue = finding.get("violation", "Unknown violation")
                        issue_counts[issue] = issue_counts.get(issue, 0) + 1

        # Sort by frequency
        common_issues = [
            {"issue": issue, "count": count}
            for issue, count in sorted(
                issue_counts.items(), key=lambda x: x[1], reverse=True
            )
        ][
            :10
        ]  # Top 10 issues

        return common_issues

    def _generate_report_recommendations(
        self, checks: List[ComplianceCheckResult]
    ) -> List[str]:
        """Generate recommendations from check results"""
        recommendations = set()

        for check in checks:
            if not check.compliant:
                for rec in check.recommendations:
                    recommendations.add(rec)

        return list(recommendations)

    def _initialize_api_clients(self):
        """Initialize API clients for regulatory data"""
        # In production, this would initialize clients for regulatory APIs
        # For now, create mock clients
        self.api_clients = {
            "sec": {"base_url": "https://api.sec.gov", "api_key": None},
            "finra": {"base_url": "https://api.finra.org", "api_key": None},
            "fca": {"base_url": "https://api.fca.org.uk", "api_key": None},
        }

    async def _fetch_regulatory_updates(
        self, regulation: RegulationType
    ) -> List[Dict[str, Any]]:
        """Fetch regulatory updates from external source"""
        # Mock implementation
        # In production, would call actual regulatory APIs

        updates = []

        # Mock updates based on regulation type
        if regulation == RegulationType.SEC:
            updates.append(
                {
                    "regulation": "SEC",
                    "update_type": "rule_change",
                    "title": "SEC Rule 15c3-5 Amendment",
                    "description": "Updated market access rule requirements",
                    "effective_date": (datetime.now() + timedelta(days=30)).isoformat(),
                    "impact": "high",
                    "url": "https://www.sec.gov/rules/final/2024/34-xxxxxx.pdf",
                }
            )

        return updates

    async def _process_regulatory_updates(self, updates: List[Dict[str, Any]]):
        """Process regulatory updates and update requirements"""
        for update in updates:
            # Check if update requires changes to requirements
            if update.get("impact") in ["high", "critical"]:
                # In production, would parse update and modify requirements
                # For now, log the update
                print(f"Regulatory update received: {update}")

    def _load_default_requirements(self):
        """Load default regulatory requirements"""

        # SEC Requirements
        sec_trade_reporting = RegulatoryRequirement(
            requirement_id="sec_rule_613",
            regulation=RegulationType.SEC,
            rule_reference="Rule 613 (CAT)",
            description="Consolidated Audit Trail reporting requirements",
            jurisdiction="US",
            effective_date=datetime(2020, 7, 1),
            requirements=["trade_reporting", "record_keeping"],
            documentation_required=["trade_confirmation", "execution_report"],
            reporting_frequency="daily",
            severity="mandatory",
            metadata={
                "scope": ["trade"],
                "threshold": 0,  # All trades
                "entity_types": ["broker", "exchange"],
            },
        )

        # FINRA Requirements
        finra_best_execution = RegulatoryRequirement(
            requirement_id="finra_rule_5310",
            regulation=RegulationType.FINRA,
            rule_reference="Rule 5310 (Best Execution)",
            description="Best execution and interpositioning requirements",
            jurisdiction="US",
            effective_date=datetime(2018, 1, 1),
            requirements=["best_execution", "conflict_of_interest"],
            documentation_required=["best_execution_policy", "conflict_disclosure"],
            reporting_frequency="quarterly",
            severity="mandatory",
            metadata={
                "scope": ["trade", "portfolio"],
                "threshold": 10000,  # $10,000 minimum
                "entity_types": ["broker", "advisor"],
            },
        )

        # FCA Requirements
        fca_market_abuse = RegulatoryRequirement(
            requirement_id="fca_market_abuse_regulation",
            regulation=RegulationType.FCA,
            rule_reference="MAR Article 12",
            description="Market Abuse Regulation - Suspicious Transaction Reporting",
            jurisdiction="UK",
            effective_date=datetime(2016, 7, 3),
            requirements=["market_abuse", "suspicious_transaction_reporting"],
            documentation_required=["str_report", "internal_policies"],
            reporting_frequency="as_required",
            severity="mandatory",
            metadata={
                "scope": ["trade", "portfolio"],
                "threshold": 0,
                "entity_types": ["investment_firm", "market_operator"],
            },
        )

        # Add default requirements
        self.requirements[sec_trade_reporting.requirement_id] = sec_trade_reporting
        self.requirements[finra_best_execution.requirement_id] = finra_best_execution
        self.requirements[fca_market_abuse.requirement_id] = fca_market_abuse

    def get_regulatory_checker_state(self) -> Dict[str, Any]:
        """Get current regulatory checker state"""
        return {
            "total_requirements": len(self.requirements),
            "check_history_count": len(self.check_history),
            "metrics": {
                **self.metrics,
                "avg_check_time_seconds": self.metrics[
                    "avg_check_time"
                ].total_seconds(),
                "compliance_rate": (
                    self.metrics["compliant_checks"] / self.metrics["total_checks"]
                    if self.metrics["total_checks"] > 0
                    else 0
                ),
            },
            "jurisdiction_coverage": {
                jurisdiction: len(regulations)
                for jurisdiction, regulations in self.jurisdiction_regulations.items()
            },
            "api_clients": list(self.api_clients.keys()),
            "timestamp": datetime.now().isoformat(),
        }
