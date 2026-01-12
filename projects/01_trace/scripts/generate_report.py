#!/usr/bin/env python3
"""
Script to generate reports from TRACE analysis results.
"""

from src.utils.logging_config import setup_logging
from src.utils.file_handlers import JSONHandler, CSVHandler, DataFrameHandler
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timedelta, timezone
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def setup_argparse():
    """Setup command line argument parser"""
    parser = argparse.ArgumentParser(
        description="Generate reports from TRACE analysis results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --input results.json --format html --output report.html
  %(prog)s --directory results/ --type daily --date 2024-01-15
  %(prog)s --aggregate --period monthly --charts --output-dir reports/
        """,
    )

    # Input options
    input_group = parser.add_argument_group("Input Options")
    input_group.add_argument("--input", type=str, help="Input file or directory")
    input_group.add_argument(
        "--directory", type=str, help="Directory containing result files"
    )
    input_group.add_argument(
        "--pattern", type=str, default="*.json", help="File pattern to match"
    )

    # Report type
    type_group = parser.add_argument_group("Report Type")
    type_group.add_argument(
        "--type",
        choices=[
            "summary",
            "detailed",
            "risk",
            "compliance",
            "performance",
            "daily",
            "weekly",
            "monthly",
        ],
        default="summary",
        help="Type of report to generate",
    )
    type_group.add_argument(
        "--aggregate", action="store_true", help="Aggregate multiple result files"
    )
    type_group.add_argument(
        "--period",
        choices=["daily", "weekly", "monthly", "quarterly", "yearly"],
        default="daily",
        help="Aggregation period",
    )

    # Filter options
    filter_group = parser.add_argument_group("Filter Options")
    filter_group.add_argument("--date", type=str, help="Specific date (YYYY-MM-DD)")
    filter_group.add_argument(
        "--start-date", type=str, help="Start date for range (YYYY-MM-DD)"
    )
    filter_group.add_argument(
        "--end-date", type=str, help="End date for range (YYYY-MM-DD)"
    )
    filter_group.add_argument(
        "--risk-level",
        choices=["low", "medium", "high", "critical"],
        help="Filter by risk level",
    )
    filter_group.add_argument(
        "--decision",
        choices=["approve", "review", "block", "escalate"],
        help="Filter by decision",
    )

    # Output options
    output_group = parser.add_argument_group("Output Options")
    output_group.add_argument("--output", type=str, help="Output file path")
    output_group.add_argument(
        "--output-dir", type=str, default="reports", help="Output directory"
    )
    output_group.add_argument(
        "--format",
        choices=["html", "pdf", "csv", "json", "md", "console"],
        default="html",
        help="Output format",
    )
    output_group.add_argument(
        "--charts", action="store_true", help="Include charts in report"
    )
    output_group.add_argument("--verbose", action="store_true", help="Verbose output")

    return parser


def load_results(
    input_path: str, pattern: str = "*.json", verbose: bool = False
) -> list:
    """Load results from file or directory"""

    input_path = Path(input_path)

    if input_path.is_dir():
        # Load all matching files in directory
        result_files = list(input_path.glob(pattern))
        results = []

        for file in result_files:
            try:
                data = JSONHandler.load(file)

                # Handle both single result and list of results
                if isinstance(data, dict):
                    if "results" in data:
                        # File contains multiple results
                        results.extend(data["results"])
                    else:
                        # Single result
                        results.append(data)
                elif isinstance(data, list):
                    results.extend(data)

                if verbose:
                    print(
                        f"Loaded {len(data) if isinstance(data, list) else 1} results from {file}"
                    )

            except Exception as e:
                print(f"Error loading {file}: {str(e)}")

        return results

    else:
        # Load single file
        try:
            data = JSONHandler.load(input_path)

            if isinstance(data, dict) and "results" in data:
                return data["results"]
            elif isinstance(data, list):
                return data
            else:
                return [data]

        except Exception as e:
            print(f"Error loading {input_path}: {str(e)}")
            return []


def filter_results(results: list, args) -> list:
    """Filter results based on criteria"""

    filtered = []

    for result in results:
        # Skip if not a valid result
        if not isinstance(result, dict):
            continue

        # Filter by date
        if args.date or args.start_date or args.end_date:
            timestamp = result.get("timestamp") or result.get("result", {}).get(
                "timestamp"
            )
            if not timestamp:
                continue

            try:
                result_date = datetime.fromisoformat(
                    timestamp.replace("Z", "+00:00")
                ).date()

                if args.date:
                    filter_date = datetime.strptime(args.date, "%Y-%m-%d").date()
                    if result_date != filter_date:
                        continue

                if args.start_date:
                    start_date = datetime.strptime(args.start_date, "%Y-%m-%d").date()
                    if result_date < start_date:
                        continue

                if args.end_date:
                    end_date = datetime.strptime(args.end_date, "%Y-%m-%d").date()
                    if result_date > end_date:
                        continue

            except (ValueError, TypeError):
                continue

        # Filter by risk level
        if args.risk_level:
            risk_level = (
                result.get("result", {}).get("risk_assessment", {}).get("risk_level")
            )
            if risk_level != args.risk_level:
                continue

        # Filter by decision
        if args.decision:
            decision = (
                result.get("result", {}).get("final_decision", {}).get("decision")
            )
            if decision != args.decision:
                continue

        filtered.append(result)

    return filtered


def aggregate_results(results: list, period: str = "daily") -> dict:
    """Aggregate results by period"""

    aggregated = {}

    for result in results:
        timestamp = result.get("timestamp") or result.get("result", {}).get("timestamp")
        if not timestamp:
            continue

        try:
            dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

            if period == "daily":
                key = dt.strftime("%Y-%m-%d")
            elif period == "weekly":
                # Week starting Monday
                week_start = dt - timedelta(days=dt.weekday())
                key = week_start.strftime("%Y-%W")
            elif period == "monthly":
                key = dt.strftime("%Y-%m")
            elif period == "quarterly":
                quarter = (dt.month - 1) // 3 + 1
                key = f"{dt.year}-Q{quarter}"
            elif period == "yearly":
                key = dt.strftime("%Y")
            else:
                key = "all"

            if key not in aggregated:
                aggregated[key] = {
                    "period": key,
                    "count": 0,
                    "results": [],
                    "risk_scores": [],
                    "decisions": {},
                    "total_amount": 0,
                }

            aggregated[key]["count"] += 1
            aggregated[key]["results"].append(result)

            # Extract risk score
            risk_score = (
                result.get("result", {})
                .get("risk_assessment", {})
                .get("overall_risk_score")
            )
            if risk_score is not None:
                aggregated[key]["risk_scores"].append(risk_score)

            # Extract decision
            decision = (
                result.get("result", {}).get("final_decision", {}).get("decision")
            )
            if decision:
                aggregated[key]["decisions"][decision] = (
                    aggregated[key]["decisions"].get(decision, 0) + 1
                )

            # Extract amount (if available in transaction data)
            transaction = result.get("transaction") or result.get("result", {}).get(
                "transaction", {}
            )
            amount = transaction.get("amount", 0)
            if amount:
                aggregated[key]["total_amount"] += amount

        except (ValueError, TypeError):
            continue

    # Calculate statistics for each period
    for key, data in aggregated.items():
        if data["risk_scores"]:
            data["avg_risk_score"] = sum(data["risk_scores"]) / len(data["risk_scores"])
            data["min_risk_score"] = min(data["risk_scores"])
            data["max_risk_score"] = max(data["risk_scores"])
        else:
            data["avg_risk_score"] = 0
            data["min_risk_score"] = 0
            data["max_risk_score"] = 0

        # Calculate decision percentages
        total_decisions = sum(data["decisions"].values())
        if total_decisions > 0:
            data["decision_percentages"] = {
                decision: count / total_decisions * 100
                for decision, count in data["decisions"].items()
            }

    return aggregated


def generate_summary_report(results: list, args) -> dict:
    """Generate summary report"""

    print("Generating summary report...")

    # Basic statistics
    total_transactions = len(results)
    successful = sum(1 for r in results if "error" not in r)
    errors = total_transactions - successful

    # Risk statistics
    risk_scores = []
    decisions = {}
    risk_levels = {}

    for result in results:
        if "error" not in result:
            risk_score = (
                result.get("result", {})
                .get("risk_assessment", {})
                .get("overall_risk_score")
            )
            if risk_score is not None:
                risk_scores.append(risk_score)

            risk_level = (
                result.get("result", {}).get("risk_assessment", {}).get("risk_level")
            )
            if risk_level:
                risk_levels[risk_level] = risk_levels.get(risk_level, 0) + 1

            decision = (
                result.get("result", {}).get("final_decision", {}).get("decision")
            )
            if decision:
                decisions[decision] = decisions.get(decision, 0) + 1

    # Calculate statistics
    if risk_scores:
        avg_risk = sum(risk_scores) / len(risk_scores)
        min_risk = min(risk_scores)
        max_risk = max(risk_scores)

        # Risk distribution
        high_risk = sum(1 for score in risk_scores if score > 0.7)
        medium_risk = sum(1 for score in risk_scores if 0.4 <= score <= 0.7)
        low_risk = sum(1 for score in risk_scores if score < 0.4)
    else:
        avg_risk = min_risk = max_risk = 0
        high_risk = medium_risk = low_risk = 0

    # Compliance statistics
    compliant = 0
    non_compliant = 0

    for result in results:
        if "error" not in result:
            compliance = result.get("result", {}).get("regulatory_compliance", {})
            if compliance:
                is_compliant = all(
                    v for k, v in compliance.items() if isinstance(v, bool)
                )
                if is_compliant:
                    compliant += 1
                else:
                    non_compliant += 1

    report = {
        "report_type": "summary",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "time_period": {"start": args.start_date, "end": args.end_date},
        "summary": {
            "total_transactions": total_transactions,
            "successful_analysis": successful,
            "errors": errors,
            "success_rate": (
                successful / total_transactions * 100 if total_transactions > 0 else 0
            ),
        },
        "risk_statistics": {
            "average_score": avg_risk,
            "minimum_score": min_risk,
            "maximum_score": max_risk,
            "distribution": {"high": high_risk, "medium": medium_risk, "low": low_risk},
            "level_distribution": risk_levels,
        },
        "decision_distribution": decisions,
        "compliance": {
            "compliant": compliant,
            "non_compliant": non_compliant,
            "compliance_rate": (
                compliant / (compliant + non_compliant) * 100
                if (compliant + non_compliant) > 0
                else 0
            ),
        },
        "recommendations": generate_recommendations(results),
    }

    return report


def generate_detailed_report(results: list, args) -> dict:
    """Generate detailed report"""

    print("Generating detailed report...")

    report = {
        "report_type": "detailed",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "time_period": {"start": args.start_date, "end": args.end_date},
        "total_results": len(results),
        "results": [],
    }

    for i, result in enumerate(results):
        detailed_result = {
            "index": i + 1,
            "transaction_id": result.get("transaction_id"),
            "timestamp": result.get("timestamp")
            or result.get("result", {}).get("timestamp"),
            "status": "success" if "error" not in result else "error",
        }

        if "error" not in result:
            result_data = result.get("result", {})

            detailed_result.update(
                {
                    "risk_assessment": result_data.get("risk_assessment", {}),
                    "final_decision": result_data.get("final_decision", {}),
                    "regulatory_compliance": result_data.get(
                        "regulatory_compliance", {}
                    ),
                    "analysis_id": result_data.get("workflow_id"),
                    "processing_time": result_data.get("execution_summary", {}).get(
                        "total_execution_time"
                    ),
                }
            )
        else:
            detailed_result["error"] = result["error"]

        report["results"].append(detailed_result)

    return report


def generate_risk_report(results: list, args) -> dict:
    """Generate risk-focused report"""

    print("Generating risk report...")

    # Filter successful results
    successful_results = [r for r in results if "error" not in r]

    # Extract risk data
    risk_data = []

    for result in successful_results:
        risk_assessment = result.get("result", {}).get("risk_assessment", {})
        transaction = result.get("transaction") or result.get("result", {}).get(
            "transaction", {}
        )
        final_decision = result.get("result", {}).get("final_decision", {})

        risk_entry = {
            "transaction_id": result.get("transaction_id"),
            "timestamp": result.get("timestamp")
            or result.get("result", {}).get("timestamp"),
            "risk_score": risk_assessment.get("overall_risk_score"),
            "risk_level": risk_assessment.get("risk_level"),
            "decision": final_decision.get("decision"),
            "amount": transaction.get("amount"),
            "currency": transaction.get("currency"),
            "sender_country": transaction.get("sender_country"),
            "recipient_country": transaction.get("recipient_country"),
            "transaction_type": transaction.get("type"),
        }

        # Add risk indicators
        indicators = risk_assessment.get("indicators", [])
        for indicator in indicators:
            category = indicator.get("category", "unknown")
            score = indicator.get("score", 0)
            risk_entry[f"indicator_{category}"] = score

        risk_data.append(risk_entry)

    # Convert to DataFrame for analysis
    df = pd.DataFrame(risk_data)

    # Calculate risk statistics
    if not df.empty:
        risk_stats = {
            "total_risky_transactions": len(df[df["risk_score"] > 0.7]),
            "high_risk_by_country": df[df["risk_score"] > 0.7]
            .groupby("recipient_country")
            .size()
            .to_dict(),
            "risk_trends": calculate_risk_trends(df),
            "top_risk_indicators": identify_top_risk_indicators(df),
            "false_positive_rate": calculate_false_positive_rate(df),
        }
    else:
        risk_stats = {}

    report = {
        "report_type": "risk",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_transactions_analyzed": len(successful_results),
            "high_risk_transactions": (
                len(df[df["risk_score"] > 0.7]) if not df.empty else 0
            ),
            "average_risk_score": df["risk_score"].mean() if not df.empty else 0,
        },
        "risk_statistics": risk_stats,
        "risk_data": risk_data,
        "recommendations": generate_risk_recommendations(df),
    }

    return report


def generate_compliance_report(results: list, args) -> dict:
    """Generate compliance report"""

    print("Generating compliance report...")

    successful_results = [r for r in results if "error" not in r]

    compliance_data = []
    violations = []

    for result in successful_results:
        compliance = result.get("result", {}).get("regulatory_compliance", {})
        transaction = result.get("transaction") or result.get("result", {}).get(
            "transaction", {}
        )

        compliance_entry = {
            "transaction_id": result.get("transaction_id"),
            "timestamp": result.get("timestamp")
            or result.get("result", {}).get("timestamp"),
            "aml_compliant": compliance.get("aml_compliant"),
            "kyc_verified": compliance.get("kyc_verified"),
            "sanctions_cleared": compliance.get("sanctions_cleared"),
            "amount": transaction.get("amount"),
            "countries": f"{transaction.get('sender_country')} → {transaction.get('recipient_country')}",
        }

        compliance_data.append(compliance_entry)

        # Check for violations
        if not compliance.get("aml_compliant", True):
            violations.append(
                {
                    "transaction_id": result.get("transaction_id"),
                    "type": "AML",
                    "reason": "Failed AML compliance check",
                    "amount": transaction.get("amount"),
                    "countries": f"{transaction.get('sender_country')} → {transaction.get('recipient_country')}",
                }
            )

        if not compliance.get("sanctions_cleared", True):
            violations.append(
                {
                    "transaction_id": result.get("transaction_id"),
                    "type": "Sanctions",
                    "reason": "Failed sanctions screening",
                    "countries": f"{transaction.get('sender_country')} → {transaction.get('recipient_country')}",
                }
            )

    # Calculate compliance statistics
    df = pd.DataFrame(compliance_data)

    if not df.empty:
        compliance_stats = {
            "total_compliant": len(df[df["aml_compliant"] & df["sanctions_cleared"]]),
            "aml_compliance_rate": df["aml_compliant"].mean() * 100,
            "sanctions_compliance_rate": df["sanctions_cleared"].mean() * 100,
            "overall_compliance_rate": (
                df["aml_compliant"] & df["sanctions_cleared"]
            ).mean()
            * 100,
        }
    else:
        compliance_stats = {}

    report = {
        "report_type": "compliance",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_transactions": len(successful_results),
            "violations": len(violations),
            "compliance_rate": compliance_stats.get("overall_compliance_rate", 0),
        },
        "compliance_statistics": compliance_stats,
        "violations": violations,
        "regulatory_requirements": [
            "AML (Anti-Money Laundering) compliance",
            "KYC (Know Your Customer) verification",
            "Sanctions screening",
            "Transaction monitoring",
            "Suspicious Activity Reporting (SAR)",
        ],
        "recommendations": generate_compliance_recommendations(violations),
    }

    return report


def generate_performance_report(results: list, args) -> dict:
    """Generate performance report"""

    print("Generating performance report...")

    successful_results = [r for r in results if "error" not in r]

    performance_data = []

    for result in successful_results:
        execution_summary = result.get("result", {}).get("execution_summary", {})

        performance_entry = {
            "transaction_id": result.get("transaction_id"),
            "timestamp": result.get("timestamp")
            or result.get("result", {}).get("timestamp"),
            "total_execution_time": execution_summary.get("total_execution_time"),
            "successful_nodes": execution_summary.get("successful", 0),
            "total_nodes": execution_summary.get("total_nodes", 0),
            "workflow_duration": execution_summary.get("workflow_duration"),
        }

        performance_data.append(performance_entry)

    # Calculate performance statistics
    df = pd.DataFrame(performance_data)

    if not df.empty:
        performance_stats = {
            "avg_execution_time": df["total_execution_time"].mean(),
            "min_execution_time": df["total_execution_time"].min(),
            "max_execution_time": df["total_execution_time"].max(),
            "throughput": (
                len(df) / df["total_execution_time"].sum()
                if df["total_execution_time"].sum() > 0
                else 0
            ),
            "success_rate": (
                df["successful_nodes"].sum() / (df["total_nodes"].sum())
                if df["total_nodes"].sum() > 0
                else 0
            ),
        }

        # Time series analysis
        df["timestamp_dt"] = pd.to_datetime(df["timestamp"])
        df["hour"] = df["timestamp_dt"].dt.hour

        hourly_performance = (
            df.groupby("hour").agg({"total_execution_time": ["mean", "count"]}).round(3)
        )

        performance_stats["hourly_performance"] = hourly_performance.to_dict()

    else:
        performance_stats = {}

    report = {
        "report_type": "performance",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_transactions": len(successful_results),
            "avg_processing_time": performance_stats.get("avg_execution_time", 0),
            "throughput": performance_stats.get("throughput", 0),
        },
        "performance_statistics": performance_stats,
        "bottlenecks": identify_performance_bottlenecks(results),
        "recommendations": generate_performance_recommendations(performance_stats),
    }

    return report


def generate_recommendations(results: list) -> list:
    """Generate recommendations based on analysis"""

    recommendations = []

    # Count high-risk transactions
    high_risk_count = 0
    for result in results:
        if "error" not in result:
            risk_score = (
                result.get("result", {})
                .get("risk_assessment", {})
                .get("overall_risk_score", 0)
            )
            if risk_score > 0.7:
                high_risk_count += 1

    if high_risk_count > 0:
        recommendations.append(
            f"Review {high_risk_count} high-risk transactions flagged by the system"
        )

    # Check for compliance issues
    compliance_issues = 0
    for result in results:
        if "error" not in result:
            compliance = result.get("result", {}).get("regulatory_compliance", {})
            if compliance and not all(
                v for k, v in compliance.items() if isinstance(v, bool)
            ):
                compliance_issues += 1

    if compliance_issues > 0:
        recommendations.append(f"Address {compliance_issues} compliance violations")

    # Check error rate
    error_count = sum(1 for r in results if "error" in r)
    if error_count > 0:
        error_rate = error_count / len(results) * 100
        recommendations.append(
            f"Investigate {error_count} failed analyses ({error_rate:.1f}% error rate)"
        )

    # Default recommendations
    if not recommendations:
        recommendations.append(
            "All transactions processed successfully with acceptable risk levels"
        )
        recommendations.append("Continue monitoring transaction patterns for anomalies")
        recommendations.append(
            "Review system performance metrics for optimization opportunities"
        )

    return recommendations


def generate_risk_recommendations(df: pd.DataFrame) -> list:
    """Generate risk-specific recommendations"""

    recommendations = []

    if df.empty:
        return ["No risk data available for analysis"]

    # High-risk transactions
    high_risk = df[df["risk_score"] > 0.7]
    if len(high_risk) > 0:
        recommendations.append(
            f"Immediate review required for {len(high_risk)} high-risk transactions"
        )

        # Check for high-risk countries
        top_high_risk_countries = high_risk["recipient_country"].value_counts().head(3)
        for country, count in top_high_risk_countries.items():
            recommendations.append(f"  • {count} high-risk transactions to {country}")

    # Risk trends
    if "timestamp" in df.columns:
        df["date"] = pd.to_datetime(df["timestamp"]).dt.date
        daily_risk = df.groupby("date")["risk_score"].mean()

        if len(daily_risk) > 1:
            risk_trend = (daily_risk.iloc[-1] - daily_risk.iloc[0]) / len(daily_risk)
            if risk_trend > 0.01:
                recommendations.append(
                    "Increasing risk trend detected - enhance monitoring"
                )
            elif risk_trend < -0.01:
                recommendations.append(
                    "Decreasing risk trend - consider adjusting thresholds"
                )

    # Risk concentrations
    if len(df) > 0:
        avg_risk = df["risk_score"].mean()
        if avg_risk > 0.6:
            recommendations.append(
                f"High average risk score ({avg_risk:.3f}) - consider stricter controls"
            )
        elif avg_risk < 0.3:
            recommendations.append(
                f"Low average risk score ({avg_risk:.3f}) - consider optimizing detection thresholds"
            )

    return recommendations


def generate_compliance_recommendations(violations: list) -> list:
    """Generate compliance-specific recommendations"""

    recommendations = []

    if not violations:
        recommendations.append("No compliance violations detected")
        recommendations.append("Maintain current compliance monitoring procedures")
        return recommendations

    # Group violations by type
    violation_types = {}
    for violation in violations:
        v_type = violation.get("type", "Unknown")
        violation_types[v_type] = violation_types.get(v_type, 0) + 1

    for v_type, count in violation_types.items():
        recommendations.append(f"Address {count} {v_type} violation(s)")

    # Specific recommendations based on violation types
    if "AML" in violation_types:
        recommendations.append("Enhance AML transaction monitoring rules")
        recommendations.append("Review customer risk scoring methodology")

    if "Sanctions" in violation_types:
        recommendations.append("Update sanctions screening lists")
        recommendations.append("Enhance entity matching algorithms")

    recommendations.append("Conduct compliance training for relevant staff")
    recommendations.append("Review and update compliance policies and procedures")

    return recommendations


def generate_performance_recommendations(performance_stats: dict) -> list:
    """Generate performance-specific recommendations"""

    recommendations = []

    avg_execution_time = performance_stats.get("avg_execution_time", 0)
    throughput = performance_stats.get("throughput", 0)

    if avg_execution_time > 10:
        recommendations.append(
            f"High average execution time ({avg_execution_time:.1f}s) - optimize workflow"
        )
        recommendations.append("Consider parallel processing for time-consuming tasks")

    if throughput < 1:
        recommendations.append(
            f"Low throughput ({throughput:.1f} transactions/second) - investigate bottlenecks"
        )

    recommendations.append("Monitor system resource usage during peak loads")
    recommendations.append("Implement caching for frequently accessed data")
    recommendations.append("Review database query performance and indexes")

    return recommendations


def calculate_risk_trends(df: pd.DataFrame) -> dict:
    """Calculate risk trends from data"""

    if df.empty or "timestamp" not in df.columns:
        return {}

    try:
        df["date"] = pd.to_datetime(df["timestamp"]).dt.date
        daily_risk = df.groupby("date")["risk_score"].mean()

        if len(daily_risk) < 2:
            return {}

        # Calculate trend
        x = range(len(daily_risk))
        y = daily_risk.values

        # Simple linear regression for trend
        from scipy import stats

        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        return {
            "slope": slope,
            "intercept": intercept,
            "r_squared": r_value**2,
            "trend": (
                "increasing"
                if slope > 0.001
                else "decreasing"
                if slope < -0.001
                else "stable"
            ),
            "confidence": 1 - p_value,
        }

    except Exception:
        return {}


def identify_top_risk_indicators(df: pd.DataFrame) -> list:
    """Identify top risk indicators"""

    if df.empty:
        return []

    # Find indicator columns
    indicator_cols = [col for col in df.columns if col.startswith("indicator_")]

    if not indicator_cols:
        return []

    # Calculate average scores for each indicator
    indicator_scores = {}
    for col in indicator_cols:
        category = col.replace("indicator_", "")
        avg_score = df[col].mean()
        if avg_score > 0:
            indicator_scores[category] = avg_score

    # Sort by score
    sorted_indicators = sorted(
        indicator_scores.items(), key=lambda x: x[1], reverse=True
    )

    return [
        {"category": category, "average_score": score}
        for category, score in sorted_indicators[:5]
    ]


def calculate_false_positive_rate(df: pd.DataFrame) -> float:
    """Calculate estimated false positive rate"""

    if df.empty:
        return 0.0

    # This is a simplified calculation
    # In production, would use actual false positive data

    # Assume lower risk scores with "block" decision might be false positives
    potential_fp = df[(df["risk_score"] < 0.4) & (df["decision"] == "block")]

    if len(df) == 0:
        return 0.0

    return len(potential_fp) / len(df)


def identify_performance_bottlenecks(results: list) -> list:
    """Identify performance bottlenecks"""

    bottlenecks = []

    # Analyze execution times across results
    execution_times = []
    for result in results:
        if "error" not in result:
            exec_time = (
                result.get("result", {})
                .get("execution_summary", {})
                .get("total_execution_time")
            )
            if exec_time:
                execution_times.append(exec_time)

    if execution_times:
        avg_time = sum(execution_times) / len(execution_times)
        max_time = max(execution_times)

        if max_time > avg_time * 3:
            bottlenecks.append(
                f"High variance in execution times (max: {max_time:.1f}s, avg: {avg_time:.1f}s)"
            )

        if avg_time > 5:
            bottlenecks.append(f"High average execution time ({avg_time:.1f}s)")

    # Check for common issues
    error_count = sum(1 for r in results if "error" in r)
    if error_count > len(results) * 0.1:  # More than 10% errors
        bottlenecks.append(f"High error rate ({error_count}/{len(results)} errors)")

    return bottlenecks


def save_report(report: dict, args):
    """Save report to file"""

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report_type = args.type

    if args.output:
        output_file = Path(args.output)
    else:
        output_file = (
            output_dir / f"trace_report_{report_type}_{timestamp}.{args.format}"
        )

    print(f"Saving report to {output_file}...")

    if args.format == "json":
        JSONHandler.save(report, output_file, indent=2)

    elif args.format == "csv":
        # Flatten report for CSV
        csv_data = flatten_report_for_csv(report)
        CSVHandler.save(csv_data, output_file)

    elif args.format == "html":
        html_content = generate_html_report(report, args)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(html_content)

    elif args.format == "md":
        md_content = generate_markdown_report(report)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(md_content)

    elif args.format == "console":
        print_report_to_console(report)
        return

    elif args.format == "pdf":
        # PDF generation would require additional libraries
        print("PDF generation not implemented in this version")
        return

    print(f"Report saved successfully: {output_file}")

    # Generate charts if requested
    if args.charts and args.format in ["html", "pdf"]:
        generate_charts(report, output_dir, timestamp)


def flatten_report_for_csv(report: dict) -> list:
    """Flatten report for CSV export"""

    csv_data = []

    # Extract summary data
    summary = report.get("summary", {})

    if isinstance(summary, dict):
        csv_data.append({"section": "summary", **summary})

    # Extract risk statistics
    risk_stats = report.get("risk_statistics", {})
    if isinstance(risk_stats, dict):
        csv_data.append({"section": "risk_statistics", **risk_stats})

    # Extract compliance data
    compliance = report.get("compliance", {})
    if isinstance(compliance, dict):
        csv_data.append({"section": "compliance", **compliance})

    # Extract detailed results if available
    results = report.get("results", [])
    for i, result in enumerate(results):
        if isinstance(result, dict):
            csv_data.append({"section": f"result_{i+1}", **result})

    return csv_data


def generate_html_report(report: dict, args) -> str:
    """Generate HTML report"""

    report_type = report.get("report_type", "unknown")
    generated_at = report.get("generated_at", datetime.now(timezone.utc).isoformat())

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TRACE Report - {report_type.title()}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #1a237e 0%, #283593 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .header h1 {{
            margin: 0;
            font-size: 2.5em;
        }}
        .header .subtitle {{
            font-size: 1.2em;
            opacity: 0.9;
            margin-top: 10px;
        }}
        .section {{
            background: white;
            padding: 25px;
            margin-bottom: 25px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        }}
        .section h2 {{
            color: #1a237e;
            border-bottom: 2px solid #e8eaf6;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .stat-card {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            border-left: 4px solid #1a237e;
        }}
        .stat-card .value {{
            font-size: 2em;
            font-weight: bold;
            color: #1a237e;
        }}
        .stat-card .label {{
            font-size: 0.9em;
            color: #666;
            margin-top: 5px;
        }}
        .table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }}
        .table th {{
            background: #e8eaf6;
            padding: 12px;
            text-align: left;
            font-weight: 600;
            color: #1a237e;
        }}
        .table td {{
            padding: 12px;
            border-bottom: 1px solid #e0e0e0;
        }}
        .table tr:hover {{
            background: #f5f5f5;
        }}
        .risk-high {{
            color: #d32f2f;
            font-weight: bold;
        }}
        .risk-medium {{
            color: #f57c00;
            font-weight: bold;
        }}
        .risk-low {{
            color: #388e3c;
            font-weight: bold;
        }}
        .recommendation {{
            background: #e8f5e8;
            border-left: 4px solid #4caf50;
            padding: 15px;
            margin: 10px 0;
            border-radius: 4px;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            color: #666;
            font-size: 0.9em;
        }}
        @media print {{
            body {{
                background: white;
            }}
            .section {{
                box-shadow: none;
                border: 1px solid #ddd;
            }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>TRACE Engine Analysis Report</h1>
        <div class="subtitle">
            {report_type.replace('_', ' ').title()} Report • Generated: {datetime.fromisoformat(generated_at).strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
"""

    # Add summary section
    summary = report.get("summary", {})
    if summary:
        html += f"""
    <div class="section">
        <h2>Executive Summary</h2>
        <div class="stat-grid">
"""

        for key, value in summary.items():
            if isinstance(value, (int, float)):
                if "rate" in key.lower() or "percentage" in key.lower():
                    display_value = f"{value:.1f}%"
                elif "time" in key.lower():
                    display_value = f"{value:.1f}s"
                else:
                    display_value = f"{value:,}"
            else:
                display_value = str(value)

            label = key.replace("_", " ").title()
            html += f"""
            <div class="stat-card">
                <div class="value">{display_value}</div>
                <div class="label">{label}</div>
            </div>
"""

        html += """
        </div>
    </div>
"""

    # Add risk statistics if available
    risk_stats = report.get("risk_statistics", {})
    if risk_stats:
        html += """
    <div class="section">
        <h2>Risk Analysis</h2>
"""

        if "distribution" in risk_stats:
            dist = risk_stats["distribution"]
            html += """
        <h3>Risk Distribution</h3>
        <div class="stat-grid">
"""

            for level, count in dist.items():
                html += f"""
            <div class="stat-card">
                <div class="value risk-{level}">{count}</div>
                <div class="label">{level.title()} Risk</div>
            </div>
"""

            html += """
        </div>
"""

        html += """
    </div>
"""

    # Add recommendations
    recommendations = report.get("recommendations", [])
    if recommendations:
        html += """
    <div class="section">
        <h2>Recommendations</h2>
"""

        for rec in recommendations:
            html += f"""
        <div class="recommendation">
            {rec}
        </div>
"""

        html += """
    </div>
"""

    # Add detailed results if available
    results = report.get("results", [])
    if results and len(results) <= 50:  # Only show if not too many
        html += """
    <div class="section">
        <h2>Detailed Results</h2>
        <table class="table">
            <thead>
                <tr>
                    <th>Transaction ID</th>
                    <th>Risk Score</th>
                    <th>Decision</th>
                    <th>Status</th>
                </tr>
            </thead>
            <tbody>
"""

        for result in results[:50]:  # Limit to 50 rows
            tx_id = result.get("transaction_id", "N/A")
            risk_score = result.get("risk_score") or result.get(
                "risk_assessment", {}
            ).get("overall_risk_score", 0)
            decision = result.get("decision") or result.get("final_decision", {}).get(
                "decision", "N/A"
            )
            status = result.get("status", "unknown")

            # Determine risk class
            if risk_score > 0.7:
                risk_class = "risk-high"
            elif risk_score > 0.4:
                risk_class = "risk-medium"
            else:
                risk_class = "risk-low"

            html += f"""
                <tr>
                    <td>{tx_id}</td>
                    <td class="{risk_class}">{risk_score:.3f if isinstance(risk_score, (int, float)) else risk_score}</td>
                    <td>{decision}</td>
                    <td>{status}</td>
                </tr>
"""

        html += """
            </tbody>
        </table>
"""

        if len(results) > 50:
            html += f"""
        <p><em>Showing 50 of {len(results)} results. Use detailed report for complete list.</em></p>
"""

        html += """
    </div>
"""

    # Footer
    html += f"""
    <div class="footer">
        <p>TRACE Engine v1.0 • Confidential Report • Generated on {datetime.fromisoformat(generated_at).strftime('%B %d, %Y at %H:%M:%S UTC')}</p>
        <p>For internal use only. Do not distribute.</p>
    </div>
</body>
</html>
"""

    return html


def generate_markdown_report(report: dict) -> str:
    """Generate Markdown report"""

    report_type = report.get("report_type", "unknown")
    generated_at = report.get("generated_at", datetime.now(timezone.utc).isoformat())

    md = f"""# TRACE Engine Analysis Report

**Report Type:** {report_type.replace('_', ' ').title()}  
**Generated:** {datetime.fromisoformat(generated_at).strftime('%Y-%m-%d %H:%M:%S')}  
**Confidential:** For internal use only

---

## Executive Summary

"""

    # Add summary
    summary = report.get("summary", {})
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            if "rate" in key.lower() or "percentage" in key.lower():
                display_value = f"{value:.1f}%"
            elif "time" in key.lower():
                display_value = f"{value:.1f}s"
            else:
                display_value = f"{value:,}"
        else:
            display_value = str(value)

        label = key.replace("_", " ").title()
        md += f"- **{label}:** {display_value}\n"

    md += "\n---\n\n## Risk Analysis\n\n"

    # Add risk statistics
    risk_stats = report.get("risk_statistics", {})
    if risk_stats:
        if "distribution" in risk_stats:
            md += "### Risk Distribution\n\n"
            dist = risk_stats["distribution"]
            for level, count in dist.items():
                md += f"- **{level.title()} Risk:** {count}\n"
            md += "\n"

        if "average_score" in risk_stats:
            md += f"- **Average Risk Score:** {risk_stats['average_score']:.3f}\n"

        if "trends" in risk_stats:
            trends = risk_stats["trends"]
            if "trend" in trends:
                md += f"- **Trend:** {trends['trend']}\n"

    md += "\n---\n\n## Recommendations\n\n"

    # Add recommendations
    recommendations = report.get("recommendations", [])
    for i, rec in enumerate(recommendations, 1):
        md += f"{i}. {rec}\n"

    # Add detailed results if available and not too many
    results = report.get("results", [])
    if results and len(results) <= 20:
        md += "\n---\n\n## Detailed Results\n\n"
        md += "| Transaction ID | Risk Score | Decision | Status |\n"
        md += "|---------------|------------|----------|--------|\n"

        for result in results[:20]:
            tx_id = result.get("transaction_id", "N/A")
            risk_score = result.get("risk_score") or result.get(
                "risk_assessment", {}
            ).get("overall_risk_score", 0)
            decision = result.get("decision") or result.get("final_decision", {}).get(
                "decision", "N/A"
            )
            status = result.get("status", "unknown")

            if isinstance(risk_score, (int, float)):
                risk_display = f"{risk_score:.3f}"
            else:
                risk_display = str(risk_score)

            md += f"| {tx_id} | {risk_display} | {decision} | {status} |\n"

        if len(results) > 20:
            md += f"\n*Showing 20 of {len(results)} results*\n"

    md += f"""

---

*Report generated by TRACE Engine v1.0*  
*Confidential - Do not distribute*
"""

    return md


def print_report_to_console(report: dict):
    """Print report to console"""

    print("\n" + "=" * 80)
    print("TRACE ENGINE ANALYSIS REPORT")
    print("=" * 80)

    report_type = report.get("report_type", "unknown")
    generated_at = report.get("generated_at", datetime.now(timezone.utc).isoformat())

    print(f"\nReport Type: {report_type.replace('_', ' ').title()}")
    print(
        f"Generated: {datetime.fromisoformat(generated_at).strftime('%Y-%m-%d %H:%M:%S')}"
    )
    print("\n" + "-" * 80)

    # Summary
    print("\nEXECUTIVE SUMMARY")
    print("-" * 40)

    summary = report.get("summary", {})
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            if "rate" in key.lower() or "percentage" in key.lower():
                display_value = f"{value:.1f}%"
            elif "time" in key.lower():
                display_value = f"{value:.1f}s"
            else:
                display_value = f"{value:,}"
        else:
            display_value = str(value)

        label = key.replace("_", " ").title()
        print(f"  {label}: {display_value}")

    # Risk Analysis
    risk_stats = report.get("risk_statistics", {})
    if risk_stats:
        print("\nRISK ANALYSIS")
        print("-" * 40)

        if "distribution" in risk_stats:
            print("  Risk Distribution:")
            dist = risk_stats["distribution"]
            for level, count in dist.items():
                print(f"    {level.title()}: {count}")

        if "average_score" in risk_stats:
            print(f"  Average Risk Score: {risk_stats['average_score']:.3f}")

    # Recommendations
    recommendations = report.get("recommendations", [])
    if recommendations:
        print("\nRECOMMENDATIONS")
        print("-" * 40)
        for i, rec in enumerate(recommendations, 1):
            print(f"  {i}. {rec}")

    print("\n" + "=" * 80)
    print("END OF REPORT")
    print("=" * 80)


def generate_charts(report: dict, output_dir: Path, timestamp: str):
    """Generate charts for report"""

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        # Setup
        sns.set_style("whitegrid")

        # Risk distribution chart
        risk_stats = report.get("risk_statistics", {})
        if "distribution" in risk_stats:
            dist = risk_stats["distribution"]

            fig, ax = plt.subplots(figsize=(10, 6))
            colors = [
                "#4CAF50" if k == "low" else "#FFC107" if k == "medium" else "#F44336"
                for k in dist.keys()
            ]

            bars = ax.bar(dist.keys(), dist.values(), color=colors, edgecolor="black")
            ax.set_title("Risk Distribution", fontsize=16, fontweight="bold")
            ax.set_xlabel("Risk Level", fontsize=12)
            ax.set_ylabel("Number of Transactions", fontsize=12)

            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.5,
                    f"{int(height)}",
                    ha="center",
                    va="bottom",
                )

            plt.tight_layout()
            chart_file = output_dir / f"risk_distribution_{timestamp}.png"
            plt.savefig(chart_file, dpi=300, bbox_inches="tight")
            plt.close()

            print(f"Chart saved: {chart_file}")

        # Decision distribution chart
        decisions = report.get("decision_distribution", {})
        if decisions:
            fig, ax = plt.subplots(figsize=(10, 6))

            colors = plt.cm.Set3(range(len(decisions)))
            wedges, texts, autotexts = ax.pie(
                decisions.values(),
                labels=decisions.keys(),
                autopct="%1.1f%%",
                colors=colors,
                startangle=90,
                wedgeprops={"edgecolor": "black"},
            )

            ax.set_title("Decision Distribution", fontsize=16, fontweight="bold")
            # Equal aspect ratio ensures pie is drawn as circle
            ax.axis("equal")

            plt.tight_layout()
            chart_file = output_dir / f"decision_distribution_{timestamp}.png"
            plt.savefig(chart_file, dpi=300, bbox_inches="tight")
            plt.close()

            print(f"Chart saved: {chart_file}")

    except ImportError:
        print("Matplotlib not installed. Skipping chart generation.")
    except Exception as e:
        print(f"Error generating charts: {str(e)}")


async def main():
    """Main function"""
    parser = setup_argparse()
    args = parser.parse_args()

    print("TRACE Engine - Report Generator")
    print("=" * 70)

    # Load results
    if args.input:
        results = load_results(args.input, args.pattern, args.verbose)
    elif args.directory:
        results = load_results(args.directory, args.pattern, args.verbose)
    else:
        print("Error: No input specified. Use --input or --directory")
        sys.exit(1)

    if not results:
        print("No results found to generate report")
        sys.exit(1)

    print(f"Loaded {len(results)} results")

    # Filter results
    filtered_results = filter_results(results, args)
    if args.verbose:
        print(f"Filtered to {len(filtered_results)} results")

    if not filtered_results:
        print("No results match the filter criteria")
        sys.exit(1)

    # Generate report
    report = {}

    if args.aggregate:
        aggregated = aggregate_results(filtered_results, args.period)

        if args.type == "summary":
            # Generate summary for each period
            report = {
                "report_type": "aggregated_summary",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "period": args.period,
                "aggregated_data": aggregated,
            }
        else:
            # Use first period for detailed report
            if aggregated:
                first_period = next(iter(aggregated.values()))
                filtered_results = first_period["results"]
            else:
                filtered_results = []

    if not args.aggregate or args.type != "summary":
        # Generate specific report type
        if args.type == "summary":
            report = generate_summary_report(filtered_results, args)
        elif args.type == "detailed":
            report = generate_detailed_report(filtered_results, args)
        elif args.type == "risk":
            report = generate_risk_report(filtered_results, args)
        elif args.type == "compliance":
            report = generate_compliance_report(filtered_results, args)
        elif args.type == "performance":
            report = generate_performance_report(filtered_results, args)
        elif args.type in ["daily", "weekly", "monthly"]:
            # Time-based reports use aggregated data
            aggregated = aggregate_results(filtered_results, args.type)
            report = {
                "report_type": f"{args.type}_report",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "period": args.type,
                "aggregated_data": aggregated,
            }

    # Save report
    save_report(report, args)

    print("\nReport generation completed successfully!")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
