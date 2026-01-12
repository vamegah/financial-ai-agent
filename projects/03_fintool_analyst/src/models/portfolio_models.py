# src/models/portfolio_models.py
from pydantic import BaseModel, Field, validator
from typing import List, Dict, Optional, Any
from datetime import datetime, date
from decimal import Decimal
from enum import Enum
from .financial_models import AssetClass, Currency


class TransactionType(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    DIVIDEND = "DIVIDEND"
    DEPOSIT = "DEPOSIT"
    WITHDRAWAL = "WITHDRAWAL"
    FEE = "FEE"


class Position(BaseModel):
    """Portfolio position"""

    symbol: str
    asset_class: AssetClass
    quantity: float
    average_cost: float
    current_price: Optional[float] = None
    currency: Currency = Currency.USD

    # Calculated fields
    @property
    def cost_basis(self) -> float:
        return self.quantity * self.average_cost

    @property
    def market_value(self) -> float:
        if self.current_price is None:
            return self.cost_basis
        return self.quantity * self.current_price

    @property
    def unrealized_pnl(self) -> float:
        return self.market_value - self.cost_basis

    @property
    def unrealized_pnl_percentage(self) -> float:
        if self.cost_basis == 0:
            return 0.0
        return (self.unrealized_pnl / self.cost_basis) * 100

    class Config:
        json_schema_extra = {
            "example": {
                "symbol": "AAPL",
                "asset_class": "Equity",
                "quantity": 100.0,
                "average_cost": 150.0,
                "current_price": 180.0,
            }
        }


class Transaction(BaseModel):
    """Portfolio transaction"""

    transaction_id: str
    date: datetime
    type: TransactionType
    symbol: str
    quantity: float
    price: float
    currency: Currency = Currency.USD
    fees: float = 0.0
    notes: Optional[str] = None

    @validator("quantity")
    def validate_quantity(cls, v):
        if v <= 0:
            raise ValueError("Quantity must be positive")
        return v

    @property
    def total_amount(self) -> float:
        return (self.quantity * self.price) + self.fees

    @property
    def is_buy(self) -> bool:
        return self.type in [TransactionType.BUY, TransactionType.DEPOSIT]

    @property
    def is_sell(self) -> bool:
        return self.type in [TransactionType.SELL, TransactionType.WITHDRAWAL]


class Portfolio(BaseModel):
    """Investment portfolio"""

    portfolio_id: str
    name: str
    description: Optional[str] = None
    owner: str
    currency: Currency = Currency.USD
    created_date: datetime = Field(default_factory=datetime.now)
    last_updated: datetime = Field(default_factory=datetime.now)

    # Positions
    positions: List[Position] = Field(default_factory=list)
    transactions: List[Transaction] = Field(default_factory=list)

    # Settings
    target_allocation: Dict[AssetClass, float] = Field(default_factory=dict)
    risk_tolerance: str = "medium"  # "low", "medium", "high"
    investment_horizon: str = "long_term"  # "short", "medium", "long"

    # Calculated properties
    @property
    def total_cost(self) -> float:
        return sum(pos.cost_basis for pos in self.positions)

    @property
    def total_value(self) -> float:
        return sum(pos.market_value for pos in self.positions)

    @property
    def total_pnl(self) -> float:
        return self.total_value - self.total_cost

    @property
    def total_pnl_percentage(self) -> float:
        if self.total_cost == 0:
            return 0.0
        return (self.total_pnl / self.total_cost) * 100

    @property
    def cash_balance(self) -> float:
        cash_positions = [p for p in self.positions if p.asset_class == AssetClass.CASH]
        return sum(p.market_value for p in cash_positions)

    def get_position(self, symbol: str) -> Optional[Position]:
        """Get position by symbol"""
        for position in self.positions:
            if position.symbol == symbol:
                return position
        return None

    def get_allocation_by_asset_class(self) -> Dict[str, float]:
        """Get allocation by asset class"""
        total = self.total_value
        if total == 0:
            return {}

        allocation = {}
        for position in self.positions:
            asset_class = position.asset_class.value
            allocation[asset_class] = (
                allocation.get(asset_class, 0) + position.market_value
            )

        # Convert to percentages
        return {k: (v / total * 100) for k, v in allocation.items()}

    def add_transaction(self, transaction: Transaction) -> None:
        """Add a transaction to the portfolio"""
        self.transactions.append(transaction)
        self.last_updated = datetime.now()

        # Update position based on transaction
        if transaction.type in [TransactionType.BUY, TransactionType.SELL]:
            self._update_position_from_transaction(transaction)

    def _update_position_from_transaction(self, transaction: Transaction) -> None:
        """Update position based on transaction"""
        existing = self.get_position(transaction.symbol)

        if transaction.type == TransactionType.BUY:
            if existing:
                # Update average cost
                total_quantity = existing.quantity + transaction.quantity
                total_cost = existing.cost_basis + transaction.total_amount
                existing.average_cost = total_cost / total_quantity
                existing.quantity = total_quantity
            else:
                # Create new position
                new_position = Position(
                    symbol=transaction.symbol,
                    asset_class=AssetClass.EQUITY,  # Default, should be determined
                    quantity=transaction.quantity,
                    average_cost=transaction.price,
                )
                self.positions.append(new_position)

        elif transaction.type == TransactionType.SELL:
            if not existing or existing.quantity < transaction.quantity:
                raise ValueError(f"Insufficient {transaction.symbol} to sell")

            if existing.quantity == transaction.quantity:
                # Remove position
                self.positions.remove(existing)
            else:
                # Reduce quantity (FIFO cost basis)
                existing.quantity -= transaction.quantity


class PortfolioMetrics(BaseModel):
    """Portfolio performance metrics"""

    portfolio_id: str
    calculation_date: datetime

    # Returns
    daily_return: float
    weekly_return: float
    monthly_return: float
    ytd_return: float
    annual_return: Optional[float] = None

    # Risk Metrics
    volatility: float  # Annualized
    sharpe_ratio: Optional[float] = None
    sortino_ratio: Optional[float] = None
    max_drawdown: float
    value_at_risk_95: float
    beta: Optional[float] = None  # Market beta

    # Composition
    sector_allocation: Dict[str, float]
    asset_allocation: Dict[str, float]
    top_holdings: List[Dict[str, Any]]
    concentration_ratio: float  # Herfindahl-Hirschman Index

    # Efficiency
    turnover_ratio: Optional[float] = None
    expense_ratio: Optional[float] = None

    class Config:
        json_schema_extra = {
            "example": {
                "portfolio_id": "port-001",
                "calculation_date": "2024-01-15T00:00:00",
                "daily_return": 0.012,
                "volatility": 0.18,
                "sharpe_ratio": 1.2,
                "max_drawdown": -0.15,
            }
        }
