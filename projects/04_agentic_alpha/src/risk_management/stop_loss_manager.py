"""
Advanced Stop Loss Manager for Multi-Agent Trading System
Implements trailing stops, volatility stops, and dynamic stop loss adjustment.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pydantic import BaseModel, Field, validator
import warnings

warnings.filterwarnings("ignore")


class StopLossType(str, Enum):
    """Stop loss types"""

    FIXED_PERCENTAGE = "fixed_percentage"
    TRAILING = "trailing"
    VOLATILITY = "volatility"
    ATR_BASED = "atr_based"
    MOVING_AVERAGE = "moving_average"
    PARABOLIC_SAR = "parabolic_sar"
    BOLLINGER_BAND = "bollinger_band"


class StopLossTrigger(BaseModel):
    """Stop loss trigger event"""

    symbol: str
    position_id: str
    trigger_price: float
    current_price: float
    loss_percentage: float
    stop_loss_type: StopLossType
    trigger_time: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @validator("loss_percentage")
    def validate_loss_percentage(cls, v):
        if v < 0:
            raise ValueError("Loss percentage should be positive")
        return v


class StopLossConfig(BaseModel):
    """Stop loss configuration"""

    stop_loss_type: StopLossType
    initial_stop: float = Field(ge=0.01, le=0.2)  # 1-20%
    trailing_activation: Optional[float] = None  # Activation threshold
    volatility_multiplier: Optional[float] = None  # For volatility stops
    atr_period: Optional[int] = None  # For ATR stops
    moving_average_period: Optional[int] = None  # For MA stops
    max_stop_adjustment: float = Field(
        default=0.5, ge=0.1, le=2.0
    )  # Max adjustment multiplier
    enabled: bool = True


@dataclass
class PositionInfo:
    """Position information for stop loss management"""

    symbol: str
    position_id: str
    entry_price: float
    current_price: float
    position_size: float
    entry_time: datetime
    volatility: Optional[float] = None
    atr: Optional[float] = None
    moving_averages: Optional[Dict[str, float]] = None
    bollinger_bands: Optional[Dict[str, float]] = None


class TrailingStop:
    """Trailing stop loss calculator"""

    def __init__(
        self, activation_percentage: float = 0.05, trail_percentage: float = 0.02
    ):
        """
        Args:
            activation_percentage: Price must move this much before trailing activates
            trail_percentage: Trailing distance from peak
        """
        self.activation_percentage = activation_percentage
        self.trail_percentage = trail_percentage
        self.peak_price: Dict[str, float] = {}
        self.stop_price: Dict[str, float] = {}

    def calculate_stop(
        self, symbol: str, current_price: float, entry_price: float
    ) -> float:
        """
        Calculate trailing stop price

        Args:
            symbol: Asset symbol
            current_price: Current market price
            entry_price: Entry price

        Returns:
            Stop loss price
        """
        if symbol not in self.peak_price:
            self.peak_price[symbol] = entry_price
            self.stop_price[symbol] = entry_price * (1 - self.trail_percentage)

        # Update peak price
        if current_price > self.peak_price[symbol]:
            self.peak_price[symbol] = current_price

        # Check if activation threshold reached
        price_move = (current_price - entry_price) / entry_price
        if price_move >= self.activation_percentage:
            # Trailing stop is active
            stop_price = self.peak_price[symbol] * (1 - self.trail_percentage)
            if stop_price > self.stop_price[symbol]:
                self.stop_price[symbol] = stop_price

        return self.stop_price[symbol]

    def reset(self, symbol: str):
        """Reset trailing stop for symbol"""
        if symbol in self.peak_price:
            del self.peak_price[symbol]
        if symbol in self.stop_price:
            del self.stop_price[symbol]


class VolatilityStop:
    """Volatility-based stop loss calculator"""

    def __init__(self, volatility_multiplier: float = 2.0, lookback_period: int = 20):
        """
        Args:
            volatility_multiplier: Multiplier for volatility
            lookback_period: Period for volatility calculation
        """
        self.volatility_multiplier = volatility_multiplier
        self.lookback_period = lookback_period
        self.volatility_cache: Dict[str, pd.Series] = {}

    def calculate_stop(
        self, symbol: str, current_price: float, price_history: pd.Series
    ) -> float:
        """
        Calculate volatility-based stop

        Args:
            symbol: Asset symbol
            current_price: Current price
            price_history: Historical price series

        Returns:
            Stop loss price
        """
        # Calculate volatility if not cached
        if (
            symbol not in self.volatility_cache
            or len(self.volatility_cache[symbol]) < self.lookback_period
        ):
            if len(price_history) >= self.lookback_period:
                returns = price_history.pct_change().dropna()
                volatility = returns.std() * np.sqrt(252)  # Annualized
                self.volatility_cache[symbol] = pd.Series(
                    [volatility] * len(price_history), index=price_history.index
                )
            else:
                # Insufficient data, use default
                volatility = 0.2  # 20% annual volatility
                self.volatility_cache[symbol] = pd.Series(
                    [volatility] * len(price_history), index=price_history.index
                )

        # Get latest volatility
        latest_volatility = self.volatility_cache[symbol].iloc[-1]

        # Calculate daily volatility
        daily_volatility = latest_volatility / np.sqrt(252)

        # Calculate stop distance
        stop_distance = daily_volatility * self.volatility_multiplier

        # Calculate stop price
        stop_price = current_price * (1 - stop_distance)

        return stop_price

    def update_volatility(self, symbol: str, new_price: float):
        """Update volatility calculation with new price"""
        if symbol in self.volatility_cache:
            # Simplified update - in production would recalculate
            pass


class StopLossManager:
    """Advanced stop loss management system"""

    def __init__(self, default_config: Optional[StopLossConfig] = None):
        """
        Args:
            default_config: Default stop loss configuration
        """
        self.default_config = default_config or StopLossConfig(
            stop_loss_type=StopLossType.TRAILING,
            initial_stop=0.05,  # 5% initial stop
            trailing_activation=0.03,  # 3% activation
            max_stop_adjustment=1.5,
        )

        self.trailing_stop = TrailingStop()
        self.volatility_stop = VolatilityStop()

        # Active stops tracking
        self.active_stops: Dict[str, Dict[str, Any]] = {}
        self.triggered_stops: List[StopLossTrigger] = []

        # Statistics
        self.stats = {
            "total_triggers": 0,
            "total_loss_prevented": 0.0,
            "average_trigger_loss": 0.0,
        }

    def set_stop_loss(
        self, position: PositionInfo, config: Optional[StopLossConfig] = None
    ) -> float:
        """
        Set stop loss for a position

        Args:
            position: Position information
            config: Stop loss configuration

        Returns:
            Stop loss price
        """
        config = config or self.default_config

        if not config.enabled:
            return 0.0

        # Calculate initial stop based on type
        if config.stop_loss_type == StopLossType.FIXED_PERCENTAGE:
            stop_price = position.entry_price * (1 - config.initial_stop)

        elif config.stop_loss_type == StopLossType.TRAILING:
            self.trailing_stop.activation_percentage = (
                config.trailing_activation or 0.05
            )
            self.trailing_stop.trail_percentage = config.initial_stop
            stop_price = self.trailing_stop.calculate_stop(
                position.symbol, position.current_price, position.entry_price
            )

        elif config.stop_loss_type == StopLossType.VOLATILITY:
            # Need price history for volatility calculation
            if position.volatility is not None:
                daily_volatility = position.volatility / np.sqrt(252)
                multiplier = config.volatility_multiplier or 2.0
                stop_distance = daily_volatility * multiplier
                stop_price = position.current_price * (1 - stop_distance)
            else:
                # Fallback to fixed percentage
                stop_price = position.entry_price * (1 - config.initial_stop)

        elif config.stop_loss_type == StopLossType.ATR_BASED:
            if position.atr is not None:
                multiplier = config.volatility_multiplier or 1.5
                stop_distance = position.atr * multiplier
                stop_price = position.current_price - stop_distance
            else:
                stop_price = position.entry_price * (1 - config.initial_stop)

        elif config.stop_loss_type == StopLossType.MOVING_AVERAGE:
            if position.moving_averages:
                # Use the fastest moving average as stop
                fastest_period = min(position.moving_averages.keys())
                stop_price = position.moving_averages[fastest_period]
            else:
                stop_price = position.entry_price * (1 - config.initial_stop)

        elif config.stop_loss_type == StopLossType.BOLLINGER_BAND:
            if position.bollinger_bands:
                stop_price = position.bollinger_bands.get(
                    "lower", position.entry_price * (1 - config.initial_stop)
                )
            else:
                stop_price = position.entry_price * (1 - config.initial_stop)

        else:
            # Default to fixed percentage
            stop_price = position.entry_price * (1 - config.initial_stop)

        # Store active stop
        self.active_stops[position.position_id] = {
            "symbol": position.symbol,
            "stop_price": stop_price,
            "config": config,
            "position": position,
            "created_at": datetime.now(),
            "updated_at": datetime.now(),
        }

        return stop_price

    def check_stops(self, market_prices: Dict[str, float]) -> List[StopLossTrigger]:
        """
        Check all active stops against current market prices

        Args:
            market_prices: Dictionary of current market prices

        Returns:
            List of triggered stops
        """
        triggered = []
        positions_to_remove = []

        for position_id, stop_info in self.active_stops.items():
            symbol = stop_info["symbol"]
            current_price = market_prices.get(symbol)

            if current_price is None:
                continue

            stop_price = stop_info["stop_price"]
            position = stop_info["position"]

            # Check if stop is triggered
            if current_price <= stop_price:
                # Calculate loss
                loss_percentage = (
                    position.entry_price - current_price
                ) / position.entry_price

                # Create trigger event
                trigger = StopLossTrigger(
                    symbol=symbol,
                    position_id=position_id,
                    trigger_price=stop_price,
                    current_price=current_price,
                    loss_percentage=loss_percentage,
                    stop_loss_type=stop_info["config"].stop_loss_type,
                    metadata={
                        "entry_price": position.entry_price,
                        "position_size": position.position_size,
                        "loss_amount": (position.entry_price - current_price)
                        * position.position_size,
                    },
                )

                triggered.append(trigger)
                positions_to_remove.append(position_id)

                # Update statistics
                self.stats["total_triggers"] += 1
                loss_amount = (
                    position.entry_price - current_price
                ) * position.position_size
                self.stats["total_loss_prevented"] += loss_amount

        # Remove triggered stops
        for position_id in positions_to_remove:
            del self.active_stops[position_id]

        # Update average trigger loss
        if triggered:
            total_loss = sum(t.loss_percentage for t in triggered)
            self.stats["average_trigger_loss"] = total_loss / len(triggered)

        self.triggered_stops.extend(triggered)
        return triggered

    def adjust_stop_loss(
        self, position_id: str, new_price: float, market_conditions: Dict[str, Any]
    ) -> Optional[float]:
        """
        Adjust stop loss based on market conditions

        Args:
            position_id: Position identifier
            new_price: New market price
            market_conditions: Current market conditions

        Returns:
            New stop price if adjusted, None otherwise
        """
        if position_id not in self.active_stops:
            return None

        stop_info = self.active_stops[position_id]
        config = stop_info["config"]
        position = stop_info["position"]

        # Don't adjust stop below entry (for long positions)
        if new_price <= position.entry_price:
            return stop_info["stop_price"]

        # Calculate profit percentage
        profit_percentage = (new_price - position.entry_price) / position.entry_price

        # Determine adjustment based on config and market conditions
        adjustment_factor = 1.0

        if market_conditions.get("volatility_regime") == "high":
            # Be more conservative in high volatility
            adjustment_factor *= 0.8
        elif market_conditions.get("trend_strength", 0) > 0.7:
            # Be more aggressive in strong trends
            adjustment_factor *= 1.2

        # Apply maximum adjustment limit
        max_adjustment = config.max_stop_adjustment
        adjustment_factor = min(adjustment_factor, max_adjustment)

        # Calculate new stop based on profit
        if profit_percentage > 0.1:  # 10% profit
            # Move stop to breakeven + small profit
            new_stop = position.entry_price * 1.02  # 2% above entry
        elif profit_percentage > 0.2:  # 20% profit
            # Trail more aggressively
            new_stop = new_price * 0.9  # 10% below current
        else:
            # Use original stop logic
            if config.stop_loss_type == StopLossType.TRAILING:
                new_stop = self.trailing_stop.calculate_stop(
                    position.symbol, new_price, position.entry_price
                )
            else:
                # Keep original stop
                new_stop = stop_info["stop_price"]

        # Apply adjustment factor
        if new_stop > stop_info["stop_price"]:
            # Only move stop up (for long positions)
            adjusted_stop = stop_info["stop_price"] + (
                (new_stop - stop_info["stop_price"]) * adjustment_factor
            )

            # Ensure stop is not above current price
            adjusted_stop = min(adjusted_stop, new_price * 0.99)

            # Update active stop
            self.active_stops[position_id]["stop_price"] = adjusted_stop
            self.active_stops[position_id]["updated_at"] = datetime.now()

            return adjusted_stop

        return stop_info["stop_price"]

    def calculate_breakeven_stop(
        self, entry_price: float, commission_rate: float = 0.001
    ) -> float:
        """
        Calculate breakeven stop price

        Args:
            entry_price: Entry price
            commission_rate: Trading commission rate

        Returns:
            Breakeven stop price
        """
        # Account for round-trip commission
        commission_adjustment = 1 + (2 * commission_rate)
        return entry_price * commission_adjustment

    def get_stop_loss_statistics(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        """
        Get stop loss statistics

        Args:
            symbol: Optional symbol filter

        Returns:
            Statistics dictionary
        """
        if symbol:
            symbol_stops = [s for s in self.triggered_stops if s.symbol == symbol]
            count = len(symbol_stops)
            if count > 0:
                avg_loss = sum(s.loss_percentage for s in symbol_stops) / count
                total_loss = sum(
                    (s.metadata.get("loss_amount", 0) for s in symbol_stops)
                )
            else:
                avg_loss = 0.0
                total_loss = 0.0
        else:
            count = self.stats["total_triggers"]
            avg_loss = self.stats["average_trigger_loss"]
            total_loss = self.stats["total_loss_prevented"]

        active_count = len(self.active_stops)

        return {
            "total_triggers": count,
            "average_loss_percentage": avg_loss,
            "total_loss_prevented": total_loss,
            "active_stops": active_count,
            "effectiveness_ratio": self._calculate_effectiveness_ratio(),
        }

    def _calculate_effectiveness_ratio(self) -> float:
        """Calculate stop loss effectiveness ratio"""
        if not self.triggered_stops:
            return 0.0

        # Calculate how many stops prevented catastrophic losses
        catastrophic_threshold = 0.1  # 10% loss
        catastrophic_stops = [
            s
            for s in self.triggered_stops
            if s.loss_percentage > catastrophic_threshold
        ]

        if len(self.triggered_stops) > 0:
            effectiveness = len(catastrophic_stops) / len(self.triggered_stops)
        else:
            effectiveness = 0.0

        return effectiveness

    def optimize_stop_parameters(
        self, historical_data: pd.DataFrame, symbol: str
    ) -> Dict[str, Any]:
        """
        Optimize stop loss parameters using historical data

        Args:
            historical_data: Historical price data
            symbol: Asset symbol

        Returns:
            Optimized parameters
        """
        # Simplified optimization - in production would use more sophisticated methods
        returns = historical_data["close"].pct_change().dropna()
        volatility = returns.std() * np.sqrt(252)

        # Calculate optimal parameters based on volatility
        if volatility < 0.15:  # Low volatility
            optimal_stop = 0.03  # 3% stop
            trailing_activation = 0.02  # 2% activation
        elif volatility < 0.30:  # Medium volatility
            optimal_stop = 0.05  # 5% stop
            trailing_activation = 0.03  # 3% activation
        else:  # High volatility
            optimal_stop = 0.08  # 8% stop
            trailing_activation = 0.05  # 5% activation

        return {
            "optimal_stop_percentage": optimal_stop,
            "trailing_activation": trailing_activation,
            "volatility_multiplier": 2.0,
            "recommended_type": (
                StopLossType.TRAILING
                if volatility > 0.2
                else StopLossType.FIXED_PERCENTAGE
            ),
        }

    def clear_stops(self, symbol: Optional[str] = None):
        """Clear all stops or stops for specific symbol"""
        if symbol:
            # Remove stops for specific symbol
            to_remove = []
            for position_id, stop_info in self.active_stops.items():
                if stop_info["symbol"] == symbol:
                    to_remove.append(position_id)

            for position_id in to_remove:
                del self.active_stops[position_id]
        else:
            # Clear all stops
            self.active_stops.clear()
