#!/usr/bin/env python3
"""
Script to run TRACE workflow from command line.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from datetime import datetime, timezone
from decimal import Decimal

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.transaction_models import Transaction, TransactionType, Currency
from src.workflows.orchestrator import TRACEOrchestrator
from src.workflows.chaining_workflow import FinancialChainingWorkflow
from src.workflows.parallel_workflow import FinancialParallelWorkflow
from src.agents.fraud_agent import FraudDetectionAgent
from src.agents.sanctions_agent import SanctionsScreeningAgent
from src.agents.compliance_agent import ComplianceAgent
from src.agents.risk_agent import RiskAggregationAgent
from src.utils.logging_config import setup_logging


def setup_argparse():
    """Setup command line argument parser"""
    parser = argparse.ArgumentParser(
        description="TRACE Engine - Transaction Risk Analysis & Compliance Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --transaction-file transactions.json
  %(prog)s --single '{"amount": 10000, "currency": "USD", ...}'
  %(prog)s --batch 10 --risk-level high --output results.json
  %(prog)s --workflow parallel --workers 4 --input input.json
        """,
    )

    # Input options
    input_group = parser.add_argument_group("Input Options")
    input_group.add_argument(
        "--transaction-file", type=str, help="JSON file containing transaction(s)"
    )
    input_group.add_argument(
        "--single", type=str, help="Single transaction as JSON string"
    )
    input_group.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Number of transactions to generate for batch processing",
    )
    input_group.add_argument(
        "--risk-level",
        choices=["low", "medium", "high"],
        default="medium",
        help="Risk level for generated transactions",
    )

    # Workflow options
    workflow_group = parser.add_argument_group("Workflow Options")
    workflow_group.add_argument(
        "--workflow",
        choices=["orchestrator", "chaining", "parallel"],
        default="orchestrator",
        help="Workflow type to use",
    )
    workflow_group.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel workers (for parallel workflow)",
    )
    workflow_group.add_argument(
        "--validate",
        action="store_true",
        help="Validate transactions before processing",
    )

    # Output options
    output_group = parser.add_argument_group("Output Options")
    output_group.add_argument(
        "--output", type=str, help="Output file for results (JSON)"
    )
    output_group.add_argument(
        "--format",
        choices=["json", "csv", "summary"],
        default="json",
        help="Output format",
    )
    output_group.add_argument("--verbose", action="store_true", help="Verbose output")

    # Configuration
    config_group = parser.add_argument_group("Configuration")
    config_group.add_argument(
        "--config", type=str, help="Configuration file (YAML/JSON)"
    )
    config_group.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )
    config_group.add_argument("--log-file", type=str, help="Log file path")

    return parser


def generate_transaction(
    transaction_id: str, risk_level: str = "medium"
) -> Transaction:
    """Generate a test transaction"""

    # Risk-based parameters
    risk_params = {
        "low": {
            "amount_range": (100, 10000),
            "sender_country": "US",
            "recipient_country": "US",
            "description": "Low risk transaction",
        },
        "medium": {
            "amount_range": (10000, 50000),
            "sender_country": "US",
            "recipient_country": "GB",
            "description": "Medium risk cross-border transaction",
        },
        "high": {
            "amount_range": (50000, 500000),
            "sender_country": "CY",
            "recipient_country": "RU",
            "description": "High risk international transaction",
        },
    }

    params = risk_params[risk_level]
    amount = Decimal(str(round(sum(params["amount_range"]) / 2, 2)))

    return Transaction(
        transaction_id=transaction_id,
        type=TransactionType.WIRE_TRANSFER,
        amount=amount,
        currency=Currency.USD,
        sender_id=f"CUST_S_{transaction_id}",
        sender_name=f"Sender {transaction_id}",
        sender_account=f"ACC_S_{transaction_id}",
        sender_country=params["sender_country"],
        recipient_id=f"CUST_R_{transaction_id}",
        recipient_name=f"Recipient {transaction_id}",
        recipient_account=f"ACC_R_{transaction_id}",
        recipient_country=params["recipient_country"],
        description=params["description"],
        metadata={
            "generated": True,
            "risk_level": risk_level,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def load_transactions_from_file(filepath: str) -> list:
    """Load transactions from JSON file"""
    with open(filepath, "r") as f:
        data = json.load(f)

    transactions = []

    # Handle single transaction or list
    if isinstance(data, dict):
        # Single transaction
        transactions.append(Transaction(**data))
    elif isinstance(data, list):
        # List of transactions
        for item in data:
            transactions.append(Transaction(**item))
    else:
        raise ValueError("Invalid transaction file format")

    return transactions


async def run_orchestrator_workflow(transactions: list, args) -> list:
    """Run full orchestrator workflow"""
    print(f"Running orchestrator workflow for {len(transactions)} transactions...")

    orchestrator = TRACEOrchestrator()
    results = []

    for i, transaction in enumerate(transactions, 1):
        if args.verbose:
            print(
                f"Processing transaction {i}/{len(transactions)}: {transaction.transaction_id}"
            )

        try:
            result = await orchestrator.process_transaction(transaction)
            results.append(
                {"transaction_id": transaction.transaction_id, "result": result}
            )

            if args.verbose:
                risk_score = result.get("risk_assessment", {}).get(
                    "overall_risk_score", 0
                )
                decision = result.get("final_decision", {}).get("decision", "unknown")
                print(f"  → Risk: {risk_score:.3f}, Decision: {decision}")

        except Exception as e:
            print(f"Error processing {transaction.transaction_id}: {str(e)}")
            results.append(
                {"transaction_id": transaction.transaction_id, "error": str(e)}
            )

    return results


async def run_chaining_workflow(transactions: list, args) -> list:
    """Run chaining workflow"""
    print(f"Running chaining workflow for {len(transactions)} transactions...")

    # Initialize agents
    fraud_agent = FraudDetectionAgent()
    sanctions_agent = SanctionsScreeningAgent()
    compliance_agent = ComplianceAgent()
    risk_agent = RiskAggregationAgent()

    # Create workflow
    workflow = FinancialChainingWorkflow.create_default_workflow(
        fraud_agent, sanctions_agent, compliance_agent, risk_agent
    )

    results = []

    for i, transaction in enumerate(transactions, 1):
        if args.verbose:
            print(
                f"Processing transaction {i}/{len(transactions)}: {transaction.transaction_id}"
            )

        try:
            result = await workflow.execute(transaction.dict())
            results.append(
                {"transaction_id": transaction.transaction_id, "result": result}
            )

            if args.verbose:
                status = result.get("workflow_status", "unknown")
                successful = len(result.get("successful_nodes", []))
                total = len(workflow.nodes)
                print(f"  → Status: {status}, Nodes: {successful}/{total}")

        except Exception as e:
            print(f"Error processing {transaction.transaction_id}: {str(e)}")
            results.append(
                {"transaction_id": transaction.transaction_id, "error": str(e)}
            )

    return results


async def run_parallel_workflow(transactions: list, args) -> list:
    """Run parallel workflow"""
    print(
        f"Running parallel workflow for {len(transactions)} transactions (workers: {args.workers})..."
    )

    # Initialize agents
    fraud_agent = FraudDetectionAgent()
    sanctions_agent = SanctionsScreeningAgent()
    compliance_agent = ComplianceAgent()

    # Create workflow
    workflow = FinancialParallelWorkflow.create_trace_workflow(
        fraud_agent=fraud_agent,
        sanctions_agent=sanctions_agent,
        compliance_agent=compliance_agent,
        max_workers=args.workers,
    )

    results = []

    for i, transaction in enumerate(transactions, 1):
        if args.verbose:
            print(
                f"Processing transaction {i}/{len(transactions)}: {transaction.transaction_id}"
            )

        try:
            result = FinancialParallelWorkflow.execute_with_transaction(
                workflow, transaction.dict()
            )
            results.append(
                {"transaction_id": transaction.transaction_id, "result": result}
            )

            if args.verbose:
                status = result.get("workflow_status", "unknown")
                successful = len(result.get("successful_tasks", []))
                total = len(workflow.tasks)
                duration = result.get("execution_metrics", {}).get(
                    "workflow_duration", 0
                )
                print(
                    f"  → Status: {status}, Tasks: {successful}/{total}, Time: {duration:.2f}s"
                )

        except Exception as e:
            print(f"Error processing {transaction.transaction_id}: {str(e)}")
            results.append(
                {"transaction_id": transaction.transaction_id, "error": str(e)}
            )

    return results


def save_results(results: list, args):
    """Save results to file"""

    if not args.output:
        # Print to console
        if args.format == "summary":
            print_summary(results)
        else:
            print(json.dumps(results, indent=2, default=str))
        return

    output_file = Path(args.output)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if args.format == "json":
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"Results saved to {output_file}")

    elif args.format == "csv":
        import csv

        # Extract summary data for CSV
        csv_data = []
        for result in results:
            if "error" in result:
                csv_data.append(
                    {
                        "transaction_id": result["transaction_id"],
                        "status": "error",
                        "error": result["error"],
                        "risk_score": None,
                        "decision": None,
                    }
                )
            else:
                risk_assessment = result.get("result", {}).get("risk_assessment", {})
                final_decision = result.get("result", {}).get("final_decision", {})

                csv_data.append(
                    {
                        "transaction_id": result["transaction_id"],
                        "status": "success",
                        "risk_score": risk_assessment.get("overall_risk_score"),
                        "risk_level": risk_assessment.get("risk_level"),
                        "decision": final_decision.get("decision"),
                        "confidence": final_decision.get("confidence"),
                    }
                )

        with open(output_file, "w", newline="") as f:
            if csv_data:
                writer = csv.DictWriter(f, fieldnames=csv_data[0].keys())
                writer.writeheader()
                writer.writerows(csv_data)

        print(f"CSV results saved to {output_file}")

    elif args.format == "summary":
        with open(output_file, "w") as f:
            f.write(generate_summary_text(results))
        print(f"Summary saved to {output_file}")


def print_summary(results: list):
    """Print summary of results"""
    print("\n" + "=" * 70)
    print("TRACE WORKFLOW RESULTS SUMMARY")
    print("=" * 70)

    successful = sum(1 for r in results if "error" not in r)
    errors = len(results) - successful

    print(f"\nProcessed: {len(results)} transactions")
    print(f"Successful: {successful}")
    print(f"Errors: {errors}")

    if successful > 0:
        # Risk score distribution
        risk_scores = []
        decisions = {}

        for result in results:
            if "error" not in result:
                risk = (
                    result.get("result", {})
                    .get("risk_assessment", {})
                    .get("overall_risk_score")
                )
                decision = (
                    result.get("result", {}).get("final_decision", {}).get("decision")
                )

                if risk is not None:
                    risk_scores.append(risk)

                if decision:
                    decisions[decision] = decisions.get(decision, 0) + 1

        if risk_scores:
            print(f"\nRisk Score Statistics:")
            print(f"  Average: {sum(risk_scores)/len(risk_scores):.3f}")
            print(f"  Minimum: {min(risk_scores):.3f}")
            print(f"  Maximum: {max(risk_scores):.3f}")

        if decisions:
            print(f"\nDecision Distribution:")
            for decision, count in decisions.items():
                percentage = count / successful * 100
                print(f"  {decision}: {count} ({percentage:.1f}%)")

        # High-risk transactions
        high_risk = sum(
            1
            for r in results
            if "error" not in r
            and r.get("result", {})
            .get("risk_assessment", {})
            .get("overall_risk_score", 0)
            > 0.7
        )

        if high_risk > 0:
            print(f"\n⚠️  High-risk transactions detected: {high_risk}")

    print("\n" + "=" * 70)


def generate_summary_text(results: list) -> str:
    """Generate summary text"""
    summary_lines = []

    summary_lines.append("=" * 70)
    summary_lines.append("TRACE WORKFLOW RESULTS SUMMARY")
    summary_lines.append("=" * 70)
    summary_lines.append(
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}"
    )
    summary_lines.append("")

    successful = sum(1 for r in results if "error" not in r)
    errors = len(results) - successful

    summary_lines.append(f"Processed: {len(results)} transactions")
    summary_lines.append(f"Successful: {successful}")
    summary_lines.append(f"Errors: {errors}")

    if successful > 0:
        # Collect statistics
        risk_scores = []
        decisions = {}

        for result in results:
            if "error" not in result:
                risk = (
                    result.get("result", {})
                    .get("risk_assessment", {})
                    .get("overall_risk_score")
                )
                decision = (
                    result.get("result", {}).get("final_decision", {}).get("decision")
                )

                if risk is not None:
                    risk_scores.append(risk)

                if decision:
                    decisions[decision] = decisions.get(decision, 0) + 1

        if risk_scores:
            summary_lines.append("")
            summary_lines.append("Risk Score Statistics:")
            summary_lines.append(f"  Average: {sum(risk_scores)/len(risk_scores):.3f}")
            summary_lines.append(f"  Minimum: {min(risk_scores):.3f}")
            summary_lines.append(f"  Maximum: {max(risk_scores):.3f}")

        if decisions:
            summary_lines.append("")
            summary_lines.append("Decision Distribution:")
            for decision, count in sorted(decisions.items()):
                percentage = count / successful * 100
                summary_lines.append(f"  {decision}: {count} ({percentage:.1f}%)")

        # High-risk transactions
        high_risk = sum(
            1
            for r in results
            if "error" not in r
            and r.get("result", {})
            .get("risk_assessment", {})
            .get("overall_risk_score", 0)
            > 0.7
        )

        if high_risk > 0:
            summary_lines.append("")
            summary_lines.append(f"⚠️  High-risk transactions detected: {high_risk}")
            summary_lines.append("")
            summary_lines.append("High-risk transactions:")
            for result in results:
                if (
                    "error" not in result
                    and result.get("result", {})
                    .get("risk_assessment", {})
                    .get("overall_risk_score", 0)
                    > 0.7
                ):
                    tx_id = result["transaction_id"]
                    risk = (
                        result.get("result", {})
                        .get("risk_assessment", {})
                        .get("overall_risk_score", 0)
                    )
                    decision = (
                        result.get("result", {})
                        .get("final_decision", {})
                        .get("decision", "unknown")
                    )
                    summary_lines.append(
                        f"  {tx_id}: Risk={risk:.3f}, Decision={decision}"
                    )

    if errors > 0:
        summary_lines.append("")
        summary_lines.append("Errors:")
        for result in results:
            if "error" in result:
                summary_lines.append(f"  {result['transaction_id']}: {result['error']}")

    summary_lines.append("")
    summary_lines.append("=" * 70)

    return "\n".join(summary_lines)


async def main():
    """Main function"""
    parser = setup_argparse()
    args = parser.parse_args()

    # Setup logging
    setup_logging(log_level=args.log_level)

    print("TRACE Engine - Transaction Risk Analysis & Compliance Engine")
    print("=" * 70)

    # Load or generate transactions
    transactions = []

    if args.transaction_file:
        # Load from file
        try:
            transactions = load_transactions_from_file(args.transaction_file)
            print(
                f"Loaded {len(transactions)} transactions from {args.transaction_file}"
            )
        except Exception as e:
            print(f"Error loading transactions: {str(e)}")
            sys.exit(1)

    elif args.single:
        # Parse single transaction
        try:
            tx_data = json.loads(args.single)
            transaction = Transaction(**tx_data)
            transactions.append(transaction)
            print(f"Parsed single transaction: {transaction.transaction_id}")
        except Exception as e:
            print(f"Error parsing transaction: {str(e)}")
            sys.exit(1)

    else:
        # Generate transactions
        if args.batch > 0:
            for i in range(args.batch):
                tx_id = f"GEN_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{i:04d}"
                transaction = generate_transaction(tx_id, args.risk_level)
                transactions.append(transaction)
            print(f"Generated {len(transactions)} {args.risk_level}-risk transactions")
        else:
            print(
                "No transactions specified. Use --transaction-file, --single, or --batch"
            )
            sys.exit(1)

    if not transactions:
        print("No transactions to process")
        sys.exit(1)

    # Run workflow
    start_time = datetime.now(timezone.utc)

    try:
        if args.workflow == "orchestrator":
            results = await run_orchestrator_workflow(transactions, args)
        elif args.workflow == "chaining":
            results = await run_chaining_workflow(transactions, args)
        elif args.workflow == "parallel":
            results = await run_parallel_workflow(transactions, args)
        else:
            print(f"Unknown workflow type: {args.workflow}")
            sys.exit(1)

        # Calculate processing time
        processing_time = (datetime.now(timezone.utc) - start_time).total_seconds()

        # Save results
        save_results(results, args)

        # Print processing time
        print(f"\nTotal processing time: {processing_time:.2f} seconds")
        print(
            f"Average per transaction: {processing_time/len(transactions):.2f} seconds"
        )

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Error running workflow: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
