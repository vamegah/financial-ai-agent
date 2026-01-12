# src/models/order_models.py
"""
Order and execution models for trading system.
"""

from datetime import datetime
from typing import Dict, List, Optional, Any
from decimal import Decimal
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict, validator, field_validator
import uuid


class OrderType(str, Enum):
    """Order type enumeration."""

    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"
    TRAILING_STOP = "trailing_stop"
    ICEBERG = "iceberg"
    TWAP = "twap"
    VWAP = "vwap"


class OrderSide(str, Enum):
    """Order side enumeration."""

    BUY = "buy"
    SELL = "sell"
    SHORT = "short"
    COVER = "cover"


class OrderStatus(str, Enum):
    """Order status enumeration."""

    PENDING = "pending"
    SUBMITTED = "submitted"
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class TimeInForce(str, Enum):
    """Time in force enumeration."""

    DAY = "day"
    GTC = "gtc"  # Good Till Cancelled
    IOC = "ioc"  # Immediate or Cancel
    FOK = "fok"  # Fill or Kill
    GTD = "gtd"  # Good Till Date


class Order(BaseModel):
    """Trading order model."""

    order_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.now)
    portfolio_id: str
    account_id: str
    symbol: str
    asset_class: str

    # Order details
    order_type: OrderType
    side: OrderSide
    quantity: Decimal
    price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None
    limit_price: Optional[Decimal] = None

    # Order parameters
    time_in_force: TimeInForce = Field(default=TimeInForce.DAY)
    expire_time: Optional[datetime] = None
    is_post_only: bool = Field(default=False)
    is_hidden: bool = Field(default=False)

    # Advanced order types
    iceberg_display_size: Optional[Decimal] = None
    trailing_stop_offset: Optional[Decimal] = None
    trailing_stop_offset_type: str = Field(default="percentage")

    # Execution parameters
    strategy_id: Optional[str] = None
    parent_order_id: Optional[str] = None
    child_orders: List[str] = Field(default_factory=list)

    # Status tracking
    status: OrderStatus = Field(default=OrderStatus.PENDING)
    filled_quantity: Decimal = Field(default=Decimal("0.0"))
    average_fill_price: Optional[Decimal] = None
    fees: Decimal = Field(default=Decimal("0.0"))

    # Audit trail
    created_by: str
    approved_by: Optional[str] = None
    approved_at: Optional[datetime] = None
    submitted_at: Optional[datetime] = None
    last_updated: datetime = Field(default_factory=datetime.now)

    # Metadata
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("quantity")
    @classmethod
    def validate_quantity(cls, v: Decimal) -> Decimal:
        if v <= 0:
            raise ValueError("Quantity must be positive")
        return v

    @field_validator("price", "stop_price", "limit_price")
    @classmethod
    def validate_prices(cls, v: Optional[Decimal], info) -> Optional[Decimal]:
        if v is not None and v <= 0:
            raise ValueError("Price must be positive")
        return v

    def calculate_notional(self, use_price: Optional[Decimal] = None) -> Decimal:
        """Calculate order notional value."""
        price = use_price or self.price or Decimal("0.0")
        return self.quantity * price

    def update_status(self, new_status: OrderStatus) -> None:
        """Update order status with timestamp."""
        self.status = new_status
        self.last_updated = datetime.now()

    model_config = ConfigDict(json_encoders={Decimal: str})


class ExecutionReport(BaseModel):
    """Order execution report."""

    execution_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    order_id: str
    timestamp: datetime
    symbol: str

    # Execution details
    executed_quantity: Decimal
    executed_price: Decimal
    execution_venue: str
    execution_id_external: Optional[str] = None

    # Fees and commissions
    commission: Decimal = Field(default=Decimal("0.0"))
    commission_currency: str = Field(default="USD")
    fees: Decimal = Field(default=Decimal("0.0"))

    # Market impact
    bid_price_at_execution: Optional[Decimal] = None
    ask_price_at_execution: Optional[Decimal] = None
    market_impact_cost: Optional[Decimal] = None
    timing_cost: Optional[Decimal] = None

    # Status
    is_complete: bool = Field(default=True)
    rejection_reason: Optional[str] = None

    # Metadata
    latency_ms: Optional[int] = None
    slippage: Optional[Decimal] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def notional_value(self) -> Decimal:
        return self.executed_quantity * self.executed_price

    @property
    def total_cost(self) -> Decimal:
        return self.notional_value + self.commission + self.fees

    model_config = ConfigDict(json_encoders={Decimal: str})


class OrderBook(BaseModel):
    """Order book for advanced order management."""

    book_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    portfolio_id: str
    timestamp: datetime = Field(default_factory=datetime.now)

    # Orders by status
    pending_orders: Dict[str, Order] = Field(default_factory=dict)
    active_orders: Dict[str, Order] = Field(default_factory=dict)
    completed_orders: Dict[str, Order] = Field(default_factory=dict)
    cancelled_orders: Dict[str, Order] = Field(default_factory=dict)

    # Execution tracking
    executions: Dict[str, ExecutionReport] = Field(default_factory=dict)

    # Performance metrics
    total_orders: int = Field(default=0)
    filled_orders: int = Field(default=0)
    cancelled_orders_count: int = Field(default=0)
    rejected_orders_count: int = Field(default=0)

    # Aggregate metrics
    total_notional: Decimal = Field(default=Decimal("0.0"))
    total_commission: Decimal = Field(default=Decimal("0.0"))
    total_slippage: Decimal = Field(default=Decimal("0.0"))

    def add_order(self, order: Order) -> str:
        """Add order to the book."""
        self.pending_orders[order.order_id] = order
        self.total_orders += 1
        return order.order_id

    def update_order_status(
        self,
        order_id: str,
        new_status: OrderStatus,
        execution_report: Optional[ExecutionReport] = None,
    ) -> bool:
        """Update order status and move between categories."""
        # Find order in all categories
        order = None
        source_dict = None

        for order_dict in [
            self.pending_orders,
            self.active_orders,
            self.completed_orders,
            self.cancelled_orders,
        ]:
            if order_id in order_dict:
                order = order_dict[order_id]
                source_dict = order_dict
                break

        if not order:
            return False

        # Remove from source
        del source_dict[order_id]

        # Update order
        order.update_status(new_status)

        # Add to target category
        if new_status == OrderStatus.SUBMITTED:
            self.active_orders[order_id] = order
        elif new_status == OrderStatus.FILLED:
            self.completed_orders[order_id] = order
            self.filled_orders += 1
            if execution_report:
                self.executions[execution_report.execution_id] = execution_report
                self.total_notional += execution_report.notional_value
                self.total_commission += execution_report.commission
                if execution_report.slippage:
                    self.total_slippage += execution_report.slippage
        elif new_status == OrderStatus.CANCELLED:
            self.cancelled_orders[order_id] = order
            self.cancelled_orders_count += 1
        elif new_status == OrderStatus.REJECTED:
            self.rejected_orders_count += 1

        return True

    model_config = ConfigDict(json_encoders={Decimal: str})
