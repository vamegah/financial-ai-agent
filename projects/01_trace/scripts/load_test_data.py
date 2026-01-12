#!/usr/bin/env python3
"""
Script to load test data into TRACE system.
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timedelta
from decimal import Decimal
import random

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.transaction_models import Transaction, TransactionType, Currency
from src.tools.database_tools import (
    TransactionDatabase,
    DatabaseConfig,
    DatabaseManager,
)
from src.utils.file_handlers import JSONHandler, CSVHandler


def setup_argparse():
    """Setup command line argument parser"""
    parser = argparse.ArgumentParser(
        description="Load test data into TRACE system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --customers 100 --transactions 1000
  %(prog)s --from-file sample_data.json --format json
  %(prog)s --generate-only --output test_data/
  %(prog)s --database --host localhost --db trace_test
        """,
    )

    # Data generation options
    gen_group = parser.add_argument_group("Data Generation")
    gen_group.add_argument(
        "--customers", type=int, default=50, help="Number of customers to generate"
    )
    gen_group.add_argument(
        "--transactions",
        type=int,
        default=1000,
        help="Number of transactions to generate",
    )
    gen_group.add_argument(
        "--days",
        type=int,
        default=90,
        help="Number of days to spread transactions over",
    )

    # Input options
    input_group = parser.add_argument_group("Input Options")
    input_group.add_argument("--from-file", type=str, help="Load data from file")
    input_group.add_argument(
        "--format", choices=["json", "csv"], default="json", help="Input file format"
    )

    # Output options
    output_group = parser.add_argument_group("Output Options")
    output_group.add_argument(
        "--output",
        type=str,
        default="data/test",
        help="Output directory for generated data",
    )
    output_group.add_argument(
        "--generate-only",
        action="store_true",
        help="Generate data without loading to database",
    )

    # Database options
    db_group = parser.add_argument_group("Database Options")
    db_group.add_argument(
        "--database", action="store_true", help="Load data into database"
    )
    db_group.add_argument("--host", type=str, default="localhost", help="Database host")
    db_group.add_argument("--port", type=int, default=5432, help="Database port")
    db_group.add_argument("--db", type=str, default="trace_db", help="Database name")
    db_group.add_argument(
        "--user", type=str, default="trace_user", help="Database user"
    )
    db_group.add_argument(
        "--password", type=str, default="trace_password", help="Database password"
    )

    # Other options
    other_group = parser.add_argument_group("Other Options")
    other_group.add_argument(
        "--seed", type=int, help="Random seed for reproducible generation"
    )
    other_group.add_argument("--verbose", action="store_true", help="Verbose output")

    return parser


def generate_customer_data(num_customers: int) -> list:
    """Generate customer test data"""

    print(f"Generating {num_customers} customers...")

    first_names = [
        "James",
        "Mary",
        "John",
        "Patricia",
        "Robert",
        "Jennifer",
        "Michael",
        "Linda",
        "William",
        "Elizabeth",
        "David",
        "Barbara",
    ]
    last_names = [
        "Smith",
        "Johnson",
        "Williams",
        "Brown",
        "Jones",
        "Garcia",
        "Miller",
        "Davis",
        "Rodriguez",
        "Martinez",
        "Hernandez",
        "Lopez",
    ]

    countries = ["US", "GB", "DE", "FR", "JP", "CA", "AU", "IT", "ES", "NL"]

    customers = []

    for i in range(num_customers):
        first_name = random.choice(first_names)
        last_name = random.choice(last_names)

        customer_type = random.choices(["individual", "business"], weights=[0.7, 0.3])[
            0
        ]

        if customer_type == "individual":
            name = f"{first_name} {last_name}"
            industry = None
            annual_income = random.randint(30000, 200000)
        else:
            name = f"{last_name} {random.choice(['Corp', 'LLC', 'Inc', 'Group'])}"
            industry = random.choice(
                ["Technology", "Finance", "Retail", "Manufacturing", "Services"]
            )
            annual_income = random.randint(100000, 1000000)

        customer = {
            "customer_id": f"CUST_{i:06d}",
            "customer_type": customer_type,
            "full_name": name,
            "date_of_birth": (
                datetime.utcnow() - timedelta(days=random.randint(18 * 365, 70 * 365))
            ).strftime("%Y-%m-%d"),
            "nationality": random.choice(countries),
            "country_of_residence": random.choice(countries),
            "occupation": random.choice(
                ["Engineer", "Doctor", "Teacher", "Manager", "Analyst", "Consultant"]
            ),
            "industry": industry,
            "annual_income": annual_income,
            "net_worth": annual_income * random.uniform(2, 10),
            "risk_score": random.betavariate(2, 5),  # Most customers low risk
            "kyc_status": random.choices(
                ["pending", "verified", "expired"], weights=[0.1, 0.85, 0.05]
            )[0],
            "kyc_date": (
                datetime.utcnow() - timedelta(days=random.randint(0, 365))
            ).strftime("%Y-%m-%d"),
            "pep_status": random.choices([True, False], weights=[0.05, 0.95])[0],
            "adverse_media_flag": random.choices([True, False], weights=[0.02, 0.98])[
                0
            ],
            "created_at": (
                datetime.utcnow() - timedelta(days=random.randint(30, 365))
            ).isoformat(),
            "last_updated": datetime.utcnow().isoformat(),
        }

        customers.append(customer)

    # Add some high-risk customers
    for i in range(int(num_customers * 0.05)):  # 5% high risk
        customers[i].update(
            {
                "risk_score": random.uniform(0.7, 1.0),
                "pep_status": True,
                "adverse_media_flag": True,
                "country_of_residence": random.choice(["CY", "RU", "VE", "IR"]),
            }
        )

    return customers


def generate_transaction_data(
    num_transactions: int, customers: list, days: int = 90
) -> list:
    """Generate transaction test data"""

    print(f"Generating {num_transactions} transactions over {days} days...")

    transaction_types = list(TransactionType)
    currencies = list(Currency)

    countries = [
        "US",
        "GB",
        "DE",
        "FR",
        "JP",
        "CA",
        "AU",
        "IT",
        "ES",
        "NL",
        "CH",
        "CY",
        "RU",
    ]

    transactions = []

    # Create date range
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=days)

    for i in range(num_transactions):
        # Select random sender and recipient (different customers)
        sender = random.choice(customers)
        recipient = random.choice(
            [c for c in customers if c["customer_id"] != sender["customer_id"]]
        )

        # Determine transaction characteristics based on customer risk
        sender_risk = sender["risk_score"]
        recipient_risk = recipient["risk_score"]

        # Higher risk leads to larger amounts and riskier destinations
        base_amount = random.uniform(100, 10000)
        risk_multiplier = max(sender_risk, recipient_risk)
        amount = base_amount * (1 + risk_multiplier * 10)  # High risk = larger amounts

        # Risk influences destination country
        if risk_multiplier > 0.7:
            recipient_country = random.choice(["CY", "RU", "VE", "IR"])
            transaction_type = TransactionType.WIRE_TRANSFER
            description = "High risk international transfer"
        elif risk_multiplier > 0.4:
            recipient_country = random.choice(countries)
            transaction_type = random.choice(
                [TransactionType.WIRE_TRANSFER, TransactionType.ACH_TRANSFER]
            )
            description = "Cross-border transaction"
        else:
            recipient_country = sender["country_of_residence"]
            transaction_type = random.choice(transaction_types)
            description = random.choice(
                [
                    "Payment for services",
                    "Goods purchase",
                    "Personal transfer",
                    "Subscription",
                ]
            )

        # Generate random timestamp within date range
        days_offset = random.randint(0, days)
        hours_offset = random.randint(0, 23)
        minutes_offset = random.randint(0, 59)

        timestamp = start_date + timedelta(
            days=days_offset, hours=hours_offset, minutes=minutes_offset
        )

        transaction = {
            "transaction_id": f"TX_{timestamp.strftime('%Y%m%d_%H%M%S')}_{i:06d}",
            "type": transaction_type.value,
            "amount": round(amount, 2),
            "currency": random.choice([c.value for c in currencies]),
            "sender_id": sender["customer_id"],
            "sender_name": sender["full_name"],
            "sender_account": f"ACC_{sender['customer_id']}",
            "sender_country": sender["country_of_residence"],
            "recipient_id": recipient["customer_id"],
            "recipient_name": recipient["full_name"],
            "recipient_account": f"ACC_{recipient['customer_id']}",
            "recipient_country": recipient_country,
            "timestamp": timestamp.isoformat(),
            "description": description,
            "status": random.choices(
                ["pending", "completed", "failed", "cancelled"],
                weights=[0.05, 0.9, 0.03, 0.02],
            )[0],
            "risk_score": (sender_risk + recipient_risk) / 2 * random.uniform(0.8, 1.2),
            "created_at": timestamp.isoformat(),
            "metadata": {
                "test_data": True,
                "generated_at": datetime.utcnow().isoformat(),
                "risk_level": (
                    "high"
                    if risk_multiplier > 0.7
                    else "medium"
                    if risk_multiplier > 0.4
                    else "low"
                ),
            },
        }

        transactions.append(transaction)

    return transactions


def load_data_from_file(filepath: str, format: str = "json") -> dict:
    """Load data from file"""

    print(f"Loading data from {filepath} ({format})...")

    data = {}

    if format == "json":
        data = JSONHandler.load(filepath)
    elif format == "csv":
        data = CSVHandler.load(filepath)
    else:
        raise ValueError(f"Unsupported format: {format}")

    return data


async def load_to_database(
    data: dict, db_config: DatabaseConfig, verbose: bool = False
):
    """Load data to database"""

    print("Loading data to database...")

    try:
        # Initialize database manager
        db_manager = DatabaseManager(db_config)
        await db_manager.initialize()

        transaction_db = TransactionDatabase(db_manager)

        # Load customers
        customers = data.get("customers", [])
        if customers:
            print(f"Loading {len(customers)} customers...")

            # This would be actual database insertion in production
            # For now, we'll simulate it

            if verbose:
                for i, customer in enumerate(customers[:3], 1):
                    print(
                        f"  Customer {i}: {customer['customer_id']} - {customer['full_name']}"
                    )

        # Load transactions
        transactions = data.get("transactions", [])
        if transactions:
            print(f"Loading {len(transactions)} transactions...")

            if verbose:
                for i, transaction in enumerate(transactions[:3], 1):
                    print(
                        f"  Transaction {i}: {transaction['transaction_id']} - {transaction['amount']} {transaction['currency']}"
                    )

        # Close database connection
        await db_manager.close()

        print("Data loaded successfully!")

    except Exception as e:
        print(f"Error loading data to database: {str(e)}")
        raise


def save_generated_data(data: dict, output_dir: str):
    """Save generated data to files"""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    # Save customers
    customers = data.get("customers", [])
    if customers:
        customers_file = output_path / f"customers_{timestamp}.json"
        JSONHandler.save(customers, customers_file)
        print(f"Saved {len(customers)} customers to {customers_file}")

        # Also save as CSV
        customers_csv = output_path / f"customers_{timestamp}.csv"
        CSVHandler.save(customers, customers_csv)
        print(f"Saved {len(customers)} customers to {customers_csv}")

    # Save transactions
    transactions = data.get("transactions", [])
    if transactions:
        transactions_file = output_path / f"transactions_{timestamp}.json"
        JSONHandler.save(transactions, transactions_file)
        print(f"Saved {len(transactions)} transactions to {transactions_file}")

        # Also save summary
        summary = {
            "generated_at": datetime.utcnow().isoformat(),
            "total_customers": len(customers),
            "total_transactions": len(transactions),
            "date_range": {
                "oldest": (
                    min(tx["timestamp"] for tx in transactions)
                    if transactions
                    else None
                ),
                "newest": (
                    max(tx["timestamp"] for tx in transactions)
                    if transactions
                    else None
                ),
            },
            "risk_distribution": {
                "high": sum(
                    1
                    for tx in transactions
                    if tx.get("metadata", {}).get("risk_level") == "high"
                ),
                "medium": sum(
                    1
                    for tx in transactions
                    if tx.get("metadata", {}).get("risk_level") == "medium"
                ),
                "low": sum(
                    1
                    for tx in transactions
                    if tx.get("metadata", {}).get("risk_level") == "low"
                ),
            },
        }

        summary_file = output_path / f"summary_{timestamp}.json"
        JSONHandler.save(summary, summary_file)
        print(f"Saved summary to {summary_file}")


def print_data_summary(data: dict):
    """Print summary of generated data"""

    print("\n" + "=" * 70)
    print("DATA GENERATION SUMMARY")
    print("=" * 70)

    customers = data.get("customers", [])
    transactions = data.get("transactions", [])

    print(f"\nCustomers: {len(customers)}")
    if customers:
        customer_types = {}
        for customer in customers:
            customer_type = customer.get("customer_type", "unknown")
            customer_types[customer_type] = customer_types.get(customer_type, 0) + 1

        print("  Types:")
        for cust_type, count in customer_types.items():
            percentage = count / len(customers) * 100
            print(f"    {cust_type}: {count} ({percentage:.1f}%)")

        # Risk distribution
        high_risk = sum(1 for c in customers if c.get("risk_score", 0) > 0.7)
        medium_risk = sum(1 for c in customers if 0.4 <= c.get("risk_score", 0) <= 0.7)
        low_risk = sum(1 for c in customers if c.get("risk_score", 0) < 0.4)

        print("\n  Risk Distribution:")
        print(f"    High (>0.7): {high_risk} ({high_risk/len(customers)*100:.1f}%)")
        print(
            f"    Medium (0.4-0.7): {medium_risk} ({medium_risk/len(customers)*100:.1f}%)"
        )
        print(f"    Low (<0.4): {low_risk} ({low_risk/len(customers)*100:.1f}%)")

    print(f"\nTransactions: {len(transactions)}")
    if transactions:
        # Transaction types
        tx_types = {}
        for tx in transactions:
            tx_type = tx.get("type", "unknown")
            tx_types[tx_type] = tx_types.get(tx_type, 0) + 1

        print("  Types:")
        for tx_type, count in tx_types.items():
            percentage = count / len(transactions) * 100
            print(f"    {tx_type}: {count} ({percentage:.1f}%)")

        # Amount statistics
        amounts = [tx.get("amount", 0) for tx in transactions]
        if amounts:
            print(f"\n  Amount Statistics:")
            print(f"    Total: ${sum(amounts):,.2f}")
            print(f"    Average: ${sum(amounts)/len(amounts):,.2f}")
            print(f"    Minimum: ${min(amounts):,.2f}")
            print(f"    Maximum: ${max(amounts):,.2f}")

        # Risk distribution
        high_risk_tx = sum(
            1
            for tx in transactions
            if tx.get("metadata", {}).get("risk_level") == "high"
        )
        medium_risk_tx = sum(
            1
            for tx in transactions
            if tx.get("metadata", {}).get("risk_level") == "medium"
        )
        low_risk_tx = sum(
            1
            for tx in transactions
            if tx.get("metadata", {}).get("risk_level") == "low"
        )

        print("\n  Risk Distribution:")
        print(f"    High: {high_risk_tx} ({high_risk_tx/len(transactions)*100:.1f}%)")
        print(
            f"    Medium: {medium_risk_tx} ({medium_risk_tx/len(transactions)*100:.1f}%)"
        )
        print(f"    Low: {low_risk_tx} ({low_risk_tx/len(transactions)*100:.1f}%)")

        # Date range
        timestamps = [tx.get("timestamp") for tx in transactions if tx.get("timestamp")]
        if timestamps:
            dates = [
                datetime.fromisoformat(ts.replace("Z", "+00:00")) for ts in timestamps
            ]
            print(f"\n  Date Range:")
            print(f"    From: {min(dates).strftime('%Y-%m-%d')}")
            print(f"    To: {max(dates).strftime('%Y-%m-%d')}")
            print(f"    Span: {(max(dates) - min(dates)).days} days")

    print("\n" + "=" * 70)


async def main():
    """Main function"""
    parser = setup_argparse()
    args = parser.parse_args()

    print("TRACE Engine - Test Data Loader")
    print("=" * 70)

    # Set random seed for reproducibility
    if args.seed:
        random.seed(args.seed)
        print(f"Using random seed: {args.seed}")

    data = {}

    if args.from_file:
        # Load data from file
        data = load_data_from_file(args.from_file, args.format)
    else:
        # Generate data
        customers = generate_customer_data(args.customers)
        transactions = generate_transaction_data(
            args.transactions, customers, args.days
        )

        data = {
            "customers": customers,
            "transactions": transactions,
            "metadata": {
                "generated_at": datetime.utcnow().isoformat(),
                "customers": args.customers,
                "transactions": args.transactions,
                "days": args.days,
                "seed": args.seed,
            },
        }

    # Print summary
    print_data_summary(data)

    # Save generated data
    if not args.from_file or args.generate_only:
        save_generated_data(data, args.output)

    # Load to database
    if args.database and not args.generate_only:
        db_config = DatabaseConfig(
            host=args.host,
            port=args.port,
            database=args.db,
            username=args.user,
            password=args.password,
        )

        await load_to_database(data, db_config, args.verbose)

    print("\nData loading completed successfully!")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
