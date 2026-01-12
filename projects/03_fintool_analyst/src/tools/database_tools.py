# src/tools/database_tools.py
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import asyncio
import json
import re

import sqlalchemy
from sqlalchemy import (
    create_engine,
    text,
    MetaData,
    Table,
    Column,
    Integer,
    String,
    Float,
    DateTime,
)
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.exc import SQLAlchemyError
import pandas as pd

import openai
from pydantic import BaseModel, validator

from src.core.structured_outputs import StructuredOutput, PydanticOutput
from src.utils.data_processors import SQLProcessor

# Define SQLAlchemy base
Base = declarative_base()


@dataclass
class DatabaseSchema:
    """Database schema information"""

    tables: Dict[str, List[Dict[str, str]]]
    relationships: List[Dict[str, str]]
    constraints: Dict[str, List[str]]


class FinancialDatabase(Base):
    """Base financial database model"""

    __abstract__ = True
    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)


class PortfolioModel(FinancialDatabase):
    """Portfolio database model"""

    __tablename__ = "portfolios"

    portfolio_id = Column(String(50), unique=True, nullable=False)
    user_id = Column(String(50), nullable=False)
    name = Column(String(100), nullable=False)
    strategy = Column(String(50))
    risk_tolerance = Column(String(20))
    initial_cash = Column(Float, default=0.0)
    current_value = Column(Float, default=0.0)
    created_date = Column(DateTime, default=datetime.now)
    last_rebalanced = Column(DateTime)
    is_active = Column(Integer, default=1)


class HoldingModel(FinancialDatabase):
    """Portfolio holdings model"""

    __tablename__ = "holdings"

    holding_id = Column(String(50), unique=True, nullable=False)
    portfolio_id = Column(String(50), nullable=False)
    ticker = Column(String(20), nullable=False)
    asset_class = Column(String(50))
    sector = Column(String(50))
    quantity = Column(Float, nullable=False)
    average_cost = Column(Float, nullable=False)
    purchase_date = Column(DateTime)
    last_updated = Column(DateTime, default=datetime.now)
    is_active = Column(Integer, default=1)


class TransactionModel(FinancialDatabase):
    """Transaction history model"""

    __tablename__ = "transactions"

    transaction_id = Column(String(50), unique=True, nullable=False)
    portfolio_id = Column(String(50), nullable=False)
    ticker = Column(String(20), nullable=False)
    transaction_type = Column(String(20))  # buy, sell, dividend, etc.
    quantity = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    total_amount = Column(Float, nullable=False)
    transaction_date = Column(DateTime, nullable=False)
    commission = Column(Float, default=0.0)
    notes = Column(String(500))


class AnalysisResultModel(FinancialDatabase):
    """Analysis results storage"""

    __tablename__ = "analysis_results"

    analysis_id = Column(String(50), unique=True, nullable=False)
    user_id = Column(String(50), nullable=False)
    analysis_type = Column(String(50), nullable=False)
    target_entity = Column(String(100))  # ticker, portfolio_id, etc.
    results_json = Column(sqlalchemy.JSON)
    confidence_score = Column(Float)
    generated_at = Column(DateTime, default=datetime.now)
    expires_at = Column(DateTime)


class DatabaseManager:
    """Main database management class"""

    def __init__(self, database_url: str, echo: bool = False):
        self.database_url = database_url
        self.engine = create_engine(database_url, echo=echo)
        self.SessionLocal = sessionmaker(bind=self.engine)
        self.metadata = MetaData()

        # Initialize SQL processor
        self.sql_processor = SQLProcessor()

        # Load schema
        self.schema = self._load_schema()

    def _load_schema(self) -> DatabaseSchema:
        """Load database schema"""
        self.metadata.reflect(bind=self.engine)

        tables = {}
        relationships = []
        constraints = {}

        for table_name, table in self.metadata.tables.items():
            columns = []
            for column in table.columns:
                columns.append(
                    {
                        "name": column.name,
                        "type": str(column.type),
                        "nullable": column.nullable,
                        "primary_key": column.primary_key,
                    }
                )

            tables[table_name] = columns

            # Extract foreign key relationships
            for fk in table.foreign_keys:
                relationships.append(
                    {
                        "from_table": table_name,
                        "from_column": fk.parent.name,
                        "to_table": fk.column.table.name,
                        "to_column": fk.column.name,
                    }
                )

            # Extract constraints
            table_constraints = []
            for constraint in table.constraints:
                table_constraints.append(str(constraint))

            if table_constraints:
                constraints[table_name] = table_constraints

        return DatabaseSchema(
            tables=tables, relationships=relationships, constraints=constraints
        )

    def get_session(self):
        """Get database session"""
        return self.SessionLocal()

    async def execute_safe_sql(
        self, sql_query: str, parameters: Optional[Dict] = None, max_rows: int = 1000
    ) -> Tuple[bool, Any, Optional[str]]:
        """Execute SQL query with safety checks"""

        # Validate SQL query
        is_safe, error = self.sql_processor.validate_sql(sql_query)

        if not is_safe:
            return False, None, error

        try:
            with self.get_session() as session:
                # Execute query
                result = session.execute(text(sql_query), parameters or {})

                # If it's a SELECT, fetch results
                if sql_query.strip().upper().startswith("SELECT"):
                    rows = result.fetchall()

                    # Limit rows
                    if len(rows) > max_rows:
                        rows = rows[:max_rows]
                        warning = f"Results limited to {max_rows} rows"
                    else:
                        warning = None

                    # Convert to list of dicts
                    columns = result.keys()
                    results = [dict(zip(columns, row)) for row in rows]

                    return True, results, warning
                else:
                    # For non-SELECT queries, commit and return affected rows
                    session.commit()
                    return True, result.rowcount, None

        except SQLAlchemyError as e:
            return False, None, str(e)

    async def natural_language_to_sql(
        self, nl_query: str, context: Optional[Dict] = None
    ) -> Tuple[str, Dict[str, Any]]:
        """Convert natural language query to SQL"""

        # Prepare schema information for LLM
        schema_info = self._prepare_schema_for_llm()

        prompt = f"""
        Convert this natural language financial query to SQL:
        
        Query: {nl_query}
        
        Database Schema:
        {json.dumps(schema_info, indent=2)}
        
        Context: {json.dumps(context or {}, indent=2)}
        
        Rules:
        1. Only generate SELECT queries (no INSERT, UPDATE, DELETE)
        2. Use proper table aliases
        3. Include only necessary columns
        4. Add appropriate WHERE clauses for filtering
        5. Use parameterized queries for user inputs
        6. Add LIMIT clause if appropriate
        7. Return as JSON with "sql" and "parameters" fields
        
        Important: The query must be safe and only access allowed tables.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model="gpt-4",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a SQL query generation expert for financial databases.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=500,
                response_format={"type": "json_object"},
            )

            result = json.loads(response.choices[0].message.content)

            # Validate generated SQL
            sql = result.get("sql", "")
            parameters = result.get("parameters", {})

            is_valid, error = self.sql_processor.validate_sql(sql)
            if not is_valid:
                raise ValueError(f"Generated SQL is not valid: {error}")

            return sql, parameters

        except Exception as e:
            # Fallback to simple pattern matching
            return self._simple_nl_to_sql(nl_query, context)

    async def query_with_natural_language(
        self, nl_query: str, context: Optional[Dict] = None, max_retries: int = 2
    ) -> Dict[str, Any]:
        """Execute natural language query with retry logic"""

        retry_count = 0
        last_error = None

        while retry_count <= max_retries:
            try:
                # Generate SQL
                sql, parameters = await self.natural_language_to_sql(nl_query, context)

                # Execute SQL
                success, results, error = await self.execute_safe_sql(sql, parameters)

                if success:
                    # Format results
                    formatted_results = await self._format_query_results(
                        results, nl_query, sql
                    )

                    return {
                        "success": True,
                        "query": nl_query,
                        "sql_generated": sql,
                        "parameters": parameters,
                        "results": formatted_results,
                        "row_count": (
                            len(results) if isinstance(results, list) else results
                        ),
                        "executed_at": datetime.now().isoformat(),
                    }
                else:
                    last_error = error

                    # If SQL execution failed, try to generate better SQL
                    context = context or {}
                    context["last_error"] = error
                    context["attempt"] = retry_count + 1

            except Exception as e:
                last_error = str(e)

            retry_count += 1

        # All retries failed
        return {
            "success": False,
            "query": nl_query,
            "error": last_error,
            "suggestion": self._generate_error_suggestion(last_error),
            "executed_at": datetime.now().isoformat(),
        }

    async def store_analysis_results(
        self,
        analysis_id: str,
        user_id: str,
        analysis_type: str,
        target_entity: str,
        results: Dict[str, Any],
        confidence_score: Optional[float] = None,
        ttl_hours: Optional[int] = 24,
    ) -> bool:
        """Store analysis results in database"""

        try:
            with self.get_session() as session:
                # Check if analysis already exists
                existing = (
                    session.query(AnalysisResultModel)
                    .filter_by(analysis_id=analysis_id)
                    .first()
                )

                if existing:
                    # Update existing record
                    existing.results_json = results
                    existing.confidence_score = confidence_score
                    existing.updated_at = datetime.now()
                    if ttl_hours:
                        existing.expires_at = datetime.now() + timedelta(
                            hours=ttl_hours
                        )
                else:
                    # Create new record
                    expires_at = None
                    if ttl_hours:
                        expires_at = datetime.now() + timedelta(hours=ttl_hours)

                    new_result = AnalysisResultModel(
                        analysis_id=analysis_id,
                        user_id=user_id,
                        analysis_type=analysis_type,
                        target_entity=target_entity,
                        results_json=results,
                        confidence_score=confidence_score,
                        expires_at=expires_at,
                    )
                    session.add(new_result)

                session.commit()
                return True

        except Exception as e:
            print(f"Error storing analysis results: {e}")
            return False

    async def retrieve_analysis_results(
        self,
        user_id: str,
        analysis_type: Optional[str] = None,
        target_entity: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Retrieve stored analysis results"""

        try:
            with self.get_session() as session:
                query = session.query(AnalysisResultModel).filter_by(user_id=user_id)

                if analysis_type:
                    query = query.filter_by(analysis_type=analysis_type)

                if target_entity:
                    query = query.filter_by(target_entity=target_entity)

                # Filter out expired results
                query = query.filter(
                    (AnalysisResultModel.expires_at.is_(None))
                    | (AnalysisResultModel.expires_at > datetime.now())
                )

                results = (
                    query.order_by(AnalysisResultModel.generated_at.desc())
                    .limit(limit)
                    .all()
                )

                return [
                    {
                        "analysis_id": r.analysis_id,
                        "analysis_type": r.analysis_type,
                        "target_entity": r.target_entity,
                        "results": r.results_json,
                        "confidence_score": r.confidence_score,
                        "generated_at": r.generated_at.isoformat(),
                        "expires_at": (
                            r.expires_at.isoformat() if r.expires_at else None
                        ),
                    }
                    for r in results
                ]

        except Exception as e:
            print(f"Error retrieving analysis results: {e}")
            return []

    async def get_portfolio_data(
        self,
        portfolio_id: str,
        include_holdings: bool = True,
        include_transactions: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Get portfolio data with related information"""

        try:
            with self.get_session() as session:
                # Get portfolio
                portfolio = (
                    session.query(PortfolioModel)
                    .filter_by(portfolio_id=portfolio_id, is_active=1)
                    .first()
                )

                if not portfolio:
                    return None

                result = {
                    "portfolio_id": portfolio.portfolio_id,
                    "name": portfolio.name,
                    "strategy": portfolio.strategy,
                    "risk_tolerance": portfolio.risk_tolerance,
                    "initial_cash": portfolio.initial_cash,
                    "current_value": portfolio.current_value,
                    "created_date": portfolio.created_date.isoformat(),
                    "last_rebalanced": (
                        portfolio.last_rebalanced.isoformat()
                        if portfolio.last_rebalanced
                        else None
                    ),
                }

                # Get holdings if requested
                if include_holdings:
                    holdings = (
                        session.query(HoldingModel)
                        .filter_by(portfolio_id=portfolio_id, is_active=1)
                        .all()
                    )

                    result["holdings"] = [
                        {
                            "holding_id": h.holding_id,
                            "ticker": h.ticker,
                            "asset_class": h.asset_class,
                            "sector": h.sector,
                            "quantity": h.quantity,
                            "average_cost": h.average_cost,
                            "purchase_date": (
                                h.purchase_date.isoformat() if h.purchase_date else None
                            ),
                            "last_updated": (
                                h.last_updated.isoformat() if h.last_updated else None
                            ),
                        }
                        for h in holdings
                    ]

                # Get transactions if requested
                if include_transactions:
                    transactions = (
                        session.query(TransactionModel)
                        .filter_by(portfolio_id=portfolio_id)
                        .order_by(TransactionModel.transaction_date.desc())
                        .limit(50)
                        .all()
                    )

                    result["recent_transactions"] = [
                        {
                            "transaction_id": t.transaction_id,
                            "ticker": t.ticker,
                            "transaction_type": t.transaction_type,
                            "quantity": t.quantity,
                            "price": t.price,
                            "total_amount": t.total_amount,
                            "transaction_date": t.transaction_date.isoformat(),
                            "commission": t.commission,
                            "notes": t.notes,
                        }
                        for t in transactions
                    ]

                return result

        except Exception as e:
            print(f"Error getting portfolio data: {e}")
            return None

    async def update_portfolio_value(self, portfolio_id: str, new_value: float) -> bool:
        """Update portfolio current value"""

        try:
            with self.get_session() as session:
                portfolio = (
                    session.query(PortfolioModel)
                    .filter_by(portfolio_id=portfolio_id)
                    .first()
                )

                if portfolio:
                    portfolio.current_value = new_value
                    portfolio.updated_at = datetime.now()
                    session.commit()
                    return True
                else:
                    return False

        except Exception as e:
            print(f"Error updating portfolio value: {e}")
            return False

    async def add_transaction(
        self, transaction_data: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """Add a new transaction to the database"""

        try:
            with self.get_session() as session:
                # Validate required fields
                required_fields = [
                    "transaction_id",
                    "portfolio_id",
                    "ticker",
                    "quantity",
                    "price",
                    "total_amount",
                    "transaction_date",
                ]

                for field in required_fields:
                    if field not in transaction_data:
                        return False, f"Missing required field: {field}"

                # Create transaction
                transaction = TransactionModel(**transaction_data)
                session.add(transaction)

                # Update holding if it's a buy/sell
                if transaction_data.get("transaction_type") in ["buy", "sell"]:
                    await self._update_holding_from_transaction(
                        transaction_data, session
                    )

                session.commit()
                return True, None

        except Exception as e:
            return False, str(e)

    async def _update_holding_from_transaction(
        self, transaction_data: Dict[str, Any], session
    ) -> bool:
        """Update holding based on transaction"""

        try:
            portfolio_id = transaction_data["portfolio_id"]
            ticker = transaction_data["ticker"]
            transaction_type = transaction_data["transaction_type"]
            quantity = transaction_data["quantity"]
            price = transaction_data["price"]
            total_amount = transaction_data["total_amount"]

            # Find existing holding
            holding = (
                session.query(HoldingModel)
                .filter_by(portfolio_id=portfolio_id, ticker=ticker, is_active=1)
                .first()
            )

            if transaction_type == "buy":
                if holding:
                    # Update existing holding
                    new_quantity = holding.quantity + quantity
                    new_avg_cost = (
                        (holding.quantity * holding.average_cost) + total_amount
                    ) / new_quantity

                    holding.quantity = new_quantity
                    holding.average_cost = new_avg_cost
                    holding.last_updated = datetime.now()
                else:
                    # Create new holding
                    new_holding = HoldingModel(
                        holding_id=f"holding_{portfolio_id}_{ticker}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                        portfolio_id=portfolio_id,
                        ticker=ticker,
                        quantity=quantity,
                        average_cost=price,
                        purchase_date=datetime.now(),
                        last_updated=datetime.now(),
                    )
                    session.add(new_holding)

            elif transaction_type == "sell":
                if holding:
                    if holding.quantity >= quantity:
                        # Reduce holding
                        holding.quantity -= quantity
                        holding.last_updated = datetime.now()

                        # If quantity reaches 0, deactivate holding
                        if holding.quantity == 0:
                            holding.is_active = 0
                    else:
                        raise ValueError(
                            f"Insufficient quantity to sell. Holding: {holding.quantity}, Sell: {quantity}"
                        )
                else:
                    raise ValueError(
                        f"No holding found for ticker {ticker} in portfolio {portfolio_id}"
                    )

            return True

        except Exception as e:
            raise e

    async def get_database_stats(self) -> Dict[str, Any]:
        """Get database statistics"""

        try:
            with self.get_session() as session:
                stats = {}

                # Table row counts
                for table_name in [
                    "portfolios",
                    "holdings",
                    "transactions",
                    "analysis_results",
                ]:
                    count = session.execute(
                        text(f"SELECT COUNT(*) FROM {table_name}")
                    ).scalar()
                    stats[f"{table_name}_count"] = count

                # Portfolio statistics
                portfolio_stats = session.execute(
                    text(
                        """
                    SELECT 
                        COUNT(*) as total_portfolios,
                        SUM(current_value) as total_value,
                        AVG(current_value) as avg_value,
                        COUNT(DISTINCT user_id) as unique_users
                    FROM portfolios
                    WHERE is_active = 1
                """
                    )
                ).fetchone()

                if portfolio_stats:
                    stats["portfolio_stats"] = dict(portfolio_stats)

                # Recent activity
                recent_transactions = session.execute(
                    text(
                        """
                    SELECT COUNT(*) as transaction_count,
                           DATE(transaction_date) as transaction_date
                    FROM transactions
                    WHERE transaction_date >= DATE('now', '-7 days')
                    GROUP BY DATE(transaction_date)
                    ORDER BY transaction_date DESC
                """
                    )
                ).fetchall()

                stats["recent_activity"] = [dict(row) for row in recent_transactions]

                return stats

        except Exception as e:
            print(f"Error getting database stats: {e}")
            return {}

    async def backup_database(self, backup_path: str) -> bool:
        """Create database backup"""
        try:
            # This would be database-specific
            # For SQLite, simple file copy
            import shutil
            import os

            if self.database_url.startswith("sqlite:///"):
                db_path = self.database_url.replace("sqlite:///", "")
                if os.path.exists(db_path):
                    shutil.copy2(db_path, backup_path)
                    return True

            return False

        except Exception as e:
            print(f"Error backing up database: {e}")
            return False

    # Helper methods

    def _prepare_schema_for_llm(self) -> Dict[str, Any]:
        """Prepare schema information for LLM consumption"""

        schema_info = {
            "tables": {},
            "relationships": self.schema.relationships[:10],  # Limit relationships
            "sample_queries": self._get_sample_queries(),
        }

        # Format table information
        for table_name, columns in self.schema.tables.items():
            schema_info["tables"][table_name] = [
                {
                    "name": col["name"],
                    "type": col["type"],
                    "description": self._get_column_description(
                        table_name, col["name"]
                    ),
                }
                for col in columns[:20]  # Limit columns per table
            ]

        return schema_info

    def _get_column_description(self, table_name: str, column_name: str) -> str:
        """Get description for a column"""
        # Simplified - in production would come from documentation or schema comments
        descriptions = {
            "portfolios": {
                "portfolio_id": "Unique portfolio identifier",
                "user_id": "User who owns the portfolio",
                "name": "Portfolio name",
                "strategy": "Investment strategy (growth, income, etc.)",
                "risk_tolerance": "Risk tolerance level (conservative, moderate, aggressive)",
            },
            "holdings": {
                "ticker": "Stock ticker symbol",
                "quantity": "Number of shares/units held",
                "average_cost": "Average purchase price per unit",
            },
            "transactions": {
                "transaction_type": "Type of transaction (buy, sell, dividend, etc.)",
                "price": "Transaction price per unit",
                "total_amount": "Total transaction amount",
            },
        }

        if table_name in descriptions and column_name in descriptions[table_name]:
            return descriptions[table_name][column_name]

        return f"Column {column_name} in table {table_name}"

    def _get_sample_queries(self) -> List[str]:
        """Get sample SQL queries for guidance"""
        return [
            "SELECT * FROM portfolios WHERE user_id = :user_id",
            "SELECT ticker, SUM(quantity) as total_shares FROM holdings GROUP BY ticker",
            "SELECT portfolio_id, COUNT(*) as holding_count FROM holdings GROUP BY portfolio_id",
            "SELECT * FROM transactions WHERE transaction_date >= :start_date ORDER BY transaction_date DESC",
            "SELECT analysis_type, COUNT(*) as count FROM analysis_results GROUP BY analysis_type",
        ]

    def _simple_nl_to_sql(
        self, nl_query: str, context: Optional[Dict]
    ) -> Tuple[str, Dict[str, Any]]:
        """Simple pattern-based NL to SQL conversion (fallback)"""

        nl_query_lower = nl_query.lower()
        parameters = {}

        # Simple pattern matching
        if "portfolio" in nl_query_lower and "user" in nl_query_lower:
            # Extract user ID
            user_id = self._extract_user_id(nl_query)
            if user_id:
                sql = "SELECT * FROM portfolios WHERE user_id = :user_id AND is_active = 1"
                parameters = {"user_id": user_id}
            else:
                sql = "SELECT * FROM portfolios WHERE is_active = 1 LIMIT 10"

        elif "holdings" in nl_query_lower and "portfolio" in nl_query_lower:
            # Extract portfolio ID
            portfolio_id = self._extract_portfolio_id(nl_query)
            if portfolio_id:
                sql = "SELECT * FROM holdings WHERE portfolio_id = :portfolio_id AND is_active = 1"
                parameters = {"portfolio_id": portfolio_id}
            else:
                sql = "SELECT * FROM holdings WHERE is_active = 1 LIMIT 10"

        elif "transactions" in nl_query_lower:
            sql = "SELECT * FROM transactions ORDER BY transaction_date DESC LIMIT 20"

        elif "analysis" in nl_query_lower or "results" in nl_query_lower:
            sql = "SELECT * FROM analysis_results ORDER BY generated_at DESC LIMIT 10"

        else:
            # Default: get portfolio count
            sql = (
                "SELECT COUNT(*) as portfolio_count FROM portfolios WHERE is_active = 1"
            )

        return sql, parameters

    def _extract_user_id(self, query: str) -> Optional[str]:
        """Extract user ID from query"""
        # Simple pattern matching
        patterns = [r"user\s+(\w+)", r"userid[=:\s]+(\w+)", r"for\s+user\s+(\w+)"]

        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return match.group(1)

        return None

    def _extract_portfolio_id(self, query: str) -> Optional[str]:
        """Extract portfolio ID from query"""
        patterns = [
            r"portfolio\s+(\w+)",
            r"portfolioid[=:\s]+(\w+)",
            r"for\s+portfolio\s+(\w+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return match.group(1)

        return None

    async def _format_query_results(
        self, results: Any, original_query: str, sql_used: str
    ) -> Dict[str, Any]:
        """Format query results for presentation"""

        if not results:
            return {"message": "No results found", "data": []}

        if isinstance(results, list):
            # Format list of dicts
            if len(results) == 0:
                return {"message": "No matching records found", "data": []}

            # Generate summary
            summary = await self._generate_results_summary(results, original_query)

            return {
                "summary": summary,
                "data": results,
                "count": len(results),
                "columns": list(results[0].keys()) if results else [],
            }

        else:
            # Single result (e.g., row count)
            return {"result": results, "message": "Query executed successfully"}

    async def _generate_results_summary(
        self, results: List[Dict], original_query: str
    ) -> str:
        """Generate natural language summary of results"""

        if len(results) == 1:
            # Single result summary
            result = results[0]
            key_values = ", ".join([f"{k}: {v}" for k, v in list(result.items())[:3]])
            return f"Found 1 result: {key_values}"

        elif len(results) > 1:
            # Multiple results summary
            if "portfolio_id" in results[0]:
                # Portfolio summary
                unique_portfolios = len(set(r.get("portfolio_id") for r in results))
                return f"Found {len(results)} holdings across {unique_portfolios} portfolios"

            elif "ticker" in results[0]:
                # Holdings summary
                unique_tickers = len(set(r.get("ticker") for r in results))
                total_quantity = sum(r.get("quantity", 0) for r in results)
                return f"Found {len(results)} holdings for {unique_tickers} tickers, total quantity: {total_quantity:.2f}"

            else:
                return f"Found {len(results)} records"

        return "No summary available"

    def _generate_error_suggestion(self, error: str) -> str:
        """Generate user-friendly error suggestions"""

        error_lower = error.lower()

        if "no such table" in error_lower:
            return "The requested table doesn't exist. Available tables: portfolios, holdings, transactions, analysis_results"

        elif "no such column" in error_lower:
            return "One of the columns in your query doesn't exist. Try describing what you want in simpler terms."

        elif "syntax error" in error_lower:
            return "There was a syntax error in the generated query. Try rephrasing your request."

        elif "permission denied" in error_lower:
            return (
                "You don't have permission to access that data. Try a different query."
            )

        else:
            return "There was an error processing your query. Try rephrasing or asking for something simpler."


class PortfolioDatabase(DatabaseManager):
    """Specialized database manager for portfolio operations"""

    async def create_portfolio(
        self,
        user_id: str,
        portfolio_name: str,
        strategy: str = "balanced",
        risk_tolerance: str = "moderate",
        initial_cash: float = 100000.0,
    ) -> Optional[str]:
        """Create a new portfolio"""

        portfolio_id = f"portfolio_{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        try:
            with self.get_session() as session:
                portfolio = PortfolioModel(
                    portfolio_id=portfolio_id,
                    user_id=user_id,
                    name=portfolio_name,
                    strategy=strategy,
                    risk_tolerance=risk_tolerance,
                    initial_cash=initial_cash,
                    current_value=initial_cash,
                    created_date=datetime.now(),
                )

                session.add(portfolio)
                session.commit()

                return portfolio_id

        except Exception as e:
            print(f"Error creating portfolio: {e}")
            return None

    async def get_portfolio_holdings(self, portfolio_id: str) -> List[Dict[str, Any]]:
        """Get holdings for a portfolio"""

        try:
            with self.get_session() as session:
                holdings = (
                    session.query(HoldingModel)
                    .filter_by(portfolio_id=portfolio_id, is_active=1)
                    .all()
                )

                return [
                    {
                        "holding_id": h.holding_id,
                        "ticker": h.ticker,
                        "asset_class": h.asset_class,
                        "sector": h.sector,
                        "quantity": h.quantity,
                        "average_cost": h.average_cost,
                        "purchase_date": (
                            h.purchase_date.isoformat() if h.purchase_date else None
                        ),
                        "current_value": 0.0,  # Will be populated with current prices
                    }
                    for h in holdings
                ]

        except Exception as e:
            print(f"Error getting portfolio holdings: {e}")
            return []

    async def get_portfolio_performance(
        self,
        portfolio_id: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Get portfolio performance metrics"""

        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=365)  # Default to 1 year

        try:
            with self.get_session() as session:
                # Get transactions in date range
                transactions = (
                    session.query(TransactionModel)
                    .filter(
                        TransactionModel.portfolio_id == portfolio_id,
                        TransactionModel.transaction_date.between(start_date, end_date),
                    )
                    .order_by(TransactionModel.transaction_date)
                    .all()
                )

                # Calculate performance metrics
                total_invested = 0.0
                total_withdrawn = 0.0
                current_value = 0.0

                for txn in transactions:
                    if txn.transaction_type == "buy":
                        total_invested += txn.total_amount
                    elif txn.transaction_type == "sell":
                        total_withdrawn += txn.total_amount

                # Get current portfolio value
                portfolio = (
                    session.query(PortfolioModel)
                    .filter_by(portfolio_id=portfolio_id)
                    .first()
                )

                if portfolio:
                    current_value = portfolio.current_value

                # Calculate returns
                net_invested = total_invested - total_withdrawn
                if net_invested > 0:
                    total_return = ((current_value - net_invested) / net_invested) * 100
                else:
                    total_return = 0.0

                return {
                    "portfolio_id": portfolio_id,
                    "period": {
                        "start": start_date.isoformat(),
                        "end": end_date.isoformat(),
                    },
                    "total_invested": total_invested,
                    "total_withdrawn": total_withdrawn,
                    "net_invested": net_invested,
                    "current_value": current_value,
                    "total_return_percent": total_return,
                    "transaction_count": len(transactions),
                }

        except Exception as e:
            print(f"Error getting portfolio performance: {e}")
            return {}

    async def rebalance_portfolio(
        self,
        portfolio_id: str,
        target_allocation: Dict[str, float],
        execution_date: datetime = None,
    ) -> Tuple[bool, Optional[str], List[Dict]]:
        """Execute portfolio rebalancing"""

        if execution_date is None:
            execution_date = datetime.now()

        try:
            # Get current holdings
            current_holdings = await self.get_portfolio_holdings(portfolio_id)

            if not current_holdings:
                return False, "No holdings found in portfolio", []

            # Get current portfolio value
            portfolio_value = await self._get_portfolio_value(portfolio_id)

            if portfolio_value <= 0:
                return False, "Portfolio has no value", []

            # Calculate target values
            target_values = {}
            for ticker, target_pct in target_allocation.items():
                target_values[ticker] = portfolio_value * target_pct

            # Calculate current values (simplified - would use current prices)
            current_values = {}
            for holding in current_holdings:
                # Simplified: assume price = average_cost
                current_values[holding["ticker"]] = (
                    holding["quantity"] * holding["average_cost"]
                )

            # Generate rebalancing transactions
            transactions = []
            for ticker, target_value in target_values.items():
                current_value = current_values.get(ticker, 0)

                if target_value > current_value:
                    # Need to buy
                    buy_amount = target_value - current_value
                    # Simplified: assume buy at average cost if holding exists, else at current price
                    buy_price = (
                        current_holdings[0]["average_cost"]
                        if current_holdings
                        else 100.0
                    )
                    buy_quantity = buy_amount / buy_price

                    transactions.append(
                        {
                            "transaction_type": "buy",
                            "ticker": ticker,
                            "quantity": buy_quantity,
                            "price": buy_price,
                            "total_amount": buy_amount,
                            "notes": f"Rebalancing to target allocation",
                        }
                    )

                elif target_value < current_value:
                    # Need to sell
                    sell_amount = current_value - target_value
                    sell_price = current_holdings[0]["average_cost"]  # Simplified
                    sell_quantity = sell_amount / sell_price

                    transactions.append(
                        {
                            "transaction_type": "sell",
                            "ticker": ticker,
                            "quantity": sell_quantity,
                            "price": sell_price,
                            "total_amount": sell_amount,
                            "notes": f"Rebalancing to target allocation",
                        }
                    )

            # Execute transactions
            executed_transactions = []
            for txn in transactions:
                txn_data = {
                    "transaction_id": f"rebalance_{portfolio_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                    "portfolio_id": portfolio_id,
                    "transaction_date": execution_date,
                    **txn,
                }

                success, error = await self.add_transaction(txn_data)
                if success:
                    executed_transactions.append(txn_data)
                else:
                    print(f"Failed to execute transaction: {error}")

            # Update portfolio last rebalanced date
            await self._update_portfolio_rebalanced_date(portfolio_id, execution_date)

            return (
                True,
                f"Rebalancing executed with {len(executed_transactions)} transactions",
                executed_transactions,
            )

        except Exception as e:
            return False, str(e), []

    async def _get_portfolio_value(self, portfolio_id: str) -> float:
        """Get current portfolio value"""
        try:
            with self.get_session() as session:
                portfolio = (
                    session.query(PortfolioModel)
                    .filter_by(portfolio_id=portfolio_id)
                    .first()
                )

                if portfolio:
                    return portfolio.current_value
                else:
                    return 0.0

        except Exception:
            return 0.0

    async def _update_portfolio_rebalanced_date(
        self, portfolio_id: str, rebalance_date: datetime
    ):
        """Update portfolio last rebalanced date"""
        try:
            with self.get_session() as session:
                portfolio = (
                    session.query(PortfolioModel)
                    .filter_by(portfolio_id=portfolio_id)
                    .first()
                )

                if portfolio:
                    portfolio.last_rebalanced = rebalance_date
                    session.commit()

        except Exception as e:
            print(f"Error updating rebalance date: {e}")
