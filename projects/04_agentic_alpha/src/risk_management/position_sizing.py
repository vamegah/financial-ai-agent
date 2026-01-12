"""
Advanced Position Sizing Engine for Multi-Agent Trading System
Implements Kelly Criterion, Risk Parity, and other position sizing methodologies.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field, validator
import warnings

warnings.filterwarnings("ignore")


class PositionSizingMethod(str, Enum):
    """Position sizing methodologies"""

    KELLY = "kelly_criterion"
    FRACTIONAL_KELLY = "fractional_kelly"
    RISK_PARITY = "risk_parity"
    VOLATILITY_TARGETING = "volatility_targeting"
    FIXED_FRACTIONAL = "fixed_fractional"
    OPTIMAL_F = "optimal_f"
    EQUAL_WEIGHT = "equal_weight"


class PositionSizingResult(BaseModel):
    """Position sizing calculation results"""

    method: PositionSizingMethod
    total_capital: float
    position_sizes: Dict[str, float]
    position_values: Dict[str, float]
    weights: Dict[str, float]
    portfolio_risk: float
    expected_return: float
    kelly_fraction: Optional[float] = None
    calculation_time: datetime = Field(default_factory=datetime.now)

    @validator("position_values")
    def validate_position_values(cls, v, values):
        total_capital = values.get("total_capital", 0)
        if total_capital > 0:
            total_allocated = sum(v.values())
            if (
                abs(total_allocated - total_capital) > 0.01
            ):  # Allow small rounding errors
                raise ValueError(
                    f"Position values sum ({total_allocated}) doesn't match capital ({total_capital})"
                )
        return v


@dataclass
class AssetMetrics:
    """Metrics for individual assets"""

    symbol: str
    expected_return: float
    volatility: float
    win_rate: float
    avg_win: float
    avg_loss: float
    sharpe_ratio: float
    correlation_matrix: Optional[pd.DataFrame] = None


class KellyCriterion:
    """Kelly Criterion position sizing calculator"""

    def __init__(self, fractional_kelly: float = 0.5):
        """
        Args:
            fractional_kelly: Fraction of full Kelly to use (0-1)
        """
        self.fractional_kelly = fractional_kelly

    def calculate_kelly_fraction(
        self, win_probability: float, win_loss_ratio: float
    ) -> float:
        """
        Calculate Kelly fraction for binary outcome

        Args:
            win_probability: Probability of winning (0-1)
            win_loss_ratio: Win amount / Loss amount

        Returns:
            Kelly fraction (0-1)
        """
        if win_probability <= 0 or win_probability >= 1:
            return 0.0

        q = 1 - win_probability
        b = win_loss_ratio

        # Kelly formula: f* = (bp - q) / b
        kelly_fraction = (b * win_probability - q) / b

        # Apply fractional Kelly
        return max(0, min(kelly_fraction * self.fractional_kelly, 1))

    def calculate_continuous_kelly(
        self, expected_return: float, volatility: float, risk_free_rate: float = 0.02
    ) -> float:
        """
        Calculate Kelly fraction for continuous returns

        Args:
            expected_return: Expected annual return
            volatility: Annual volatility
            risk_free_rate: Risk-free rate

        Returns:
            Kelly fraction
        """
        # Kelly for continuous returns: f* = (μ - r) / σ²
        excess_return = expected_return - risk_free_rate

        if volatility == 0:
            return 0.0

        kelly_fraction = excess_return / (volatility**2)

        # Apply fractional Kelly and bound between 0 and 1
        return max(0, min(kelly_fraction * self.fractional_kelly, 1))


class RiskParity:
    """Risk Parity position sizing calculator"""

    def __init__(self, target_volatility: float = 0.10):
        """
        Args:
            target_volatility: Target annual portfolio volatility (e.g., 0.10 for 10%)
        """
        self.target_volatility = target_volatility

    def calculate_risk_contributions(
        self, covariance_matrix: pd.DataFrame, weights: np.ndarray
    ) -> np.ndarray:
        """
        Calculate risk contributions for each asset

        Args:
            covariance_matrix: Covariance matrix of returns
            weights: Portfolio weights

        Returns:
            Risk contributions array
        """
        # Portfolio volatility
        portfolio_variance = weights.T @ covariance_matrix.values @ weights
        portfolio_volatility = np.sqrt(portfolio_variance)

        if portfolio_volatility == 0:
            return np.zeros_like(weights)

        # Marginal contributions to risk
        marginal_contributions = (
            covariance_matrix.values @ weights
        ) / portfolio_volatility

        # Total risk contributions
        risk_contributions = weights * marginal_contributions

        return risk_contributions

    def optimize_weights(
        self,
        covariance_matrix: pd.DataFrame,
        initial_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Optimize weights for equal risk contribution

        Args:
            covariance_matrix: Covariance matrix
            initial_weights: Initial guess for weights

        Returns:
            Optimized weights array
        """
        n_assets = len(covariance_matrix)

        if initial_weights is None:
            initial_weights = np.ones(n_assets) / n_assets

        # Define objective: minimize squared differences in risk contributions
        def objective(weights):
            # Normalize weights
            weights = weights / weights.sum()

            # Calculate risk contributions
            risk_contributions = self.calculate_risk_contributions(
                covariance_matrix, weights
            )

            # Target equal risk contributions
            target_contribution = 1 / n_assets

            # Calculate sum of squared errors
            error = np.sum((risk_contributions - target_contribution) ** 2)

            return error

        # Constraints: weights sum to 1
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]

        # Bounds: weights between 0 and 1
        bounds = [(0, 1) for _ in range(n_assets)]

        # Optimize
        from scipy.optimize import minimize

        result = minimize(
            objective,
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )

        optimal_weights = result.x / result.x.sum()
        return optimal_weights


class PositionSizingEngine:
    """Advanced position sizing engine with multiple methodologies"""

    def __init__(
        self,
        total_capital: float,
        max_position_size: float = 0.2,
        min_position_size: float = 0.01,
    ):
        """
        Args:
            total_capital: Total available capital
            max_position_size: Maximum position size as fraction of capital
            min_position_size: Minimum position size as fraction of capital
        """
        self.total_capital = total_capital
        self.max_position_size = max_position_size
        self.min_position_size = min_position_size
        self.kelly_calculator = KellyCriterion(fractional_kelly=0.5)
        self.risk_parity = RiskParity(target_volatility=0.10)

    def calculate_position_sizes(
        self,
        assets: List[AssetMetrics],
        method: PositionSizingMethod,
        correlation_matrix: Optional[pd.DataFrame] = None,
    ) -> PositionSizingResult:
        """
        Calculate position sizes using specified method

        Args:
            assets: List of asset metrics
            method: Position sizing method
            correlation_matrix: Correlation matrix between assets

        Returns:
            PositionSizingResult with calculated sizes
        """
        if method == PositionSizingMethod.KELLY:
            return self._calculate_kelly_sizes(assets)
        elif method == PositionSizingMethod.FRACTIONAL_KELLY:
            return self._calculate_fractional_kelly_sizes(assets)
        elif method == PositionSizingMethod.RISK_PARITY:
            return self._calculate_risk_parity_sizes(assets, correlation_matrix)
        elif method == PositionSizingMethod.VOLATILITY_TARGETING:
            return self._calculate_volatility_targeting_sizes(assets)
        elif method == PositionSizingMethod.FIXED_FRACTIONAL:
            return self._calculate_fixed_fractional_sizes(assets)
        elif method == PositionSizingMethod.OPTIMAL_F:
            return self._calculate_optimal_f_sizes(assets)
        elif method == PositionSizingMethod.EQUAL_WEIGHT:
            return self._calculate_equal_weight_sizes(assets)
        else:
            raise ValueError(f"Unknown method: {method}")

    def _calculate_kelly_sizes(
        self, assets: List[AssetMetrics]
    ) -> PositionSizingResult:
        """Calculate position sizes using full Kelly criterion"""
        position_sizes = {}
        position_values = {}
        weights = {}

        for asset in assets:
            # Calculate Kelly fraction
            kelly_fraction = self.kelly_calculator.calculate_continuous_kelly(
                asset.expected_return, asset.volatility
            )

            # Apply bounds
            kelly_fraction = max(
                self.min_position_size, min(kelly_fraction, self.max_position_size)
            )

            # Calculate position value
            position_value = kelly_fraction * self.total_capital

            position_sizes[asset.symbol] = kelly_fraction
            position_values[asset.symbol] = position_value
            weights[asset.symbol] = kelly_fraction

        # Normalize weights if they sum > 1
        total_weight = sum(weights.values())
        if total_weight > 1:
            for symbol in weights:
                weights[symbol] /= total_weight
                position_sizes[symbol] = weights[symbol]
                position_values[symbol] = weights[symbol] * self.total_capital

        # Calculate portfolio metrics
        portfolio_risk = self._calculate_portfolio_risk(assets, weights)
        expected_return = sum(
            w * asset.expected_return for w, asset in zip(weights.values(), assets)
        )

        return PositionSizingResult(
            method=PositionSizingMethod.KELLY,
            total_capital=self.total_capital,
            position_sizes=position_sizes,
            position_values=position_values,
            weights=weights,
            portfolio_risk=portfolio_risk,
            expected_return=expected_return,
            kelly_fraction=1.0,
        )

    def _calculate_fractional_kelly_sizes(
        self, assets: List[AssetMetrics]
    ) -> PositionSizingResult:
        """Calculate position sizes using fractional Kelly criterion"""
        result = self._calculate_kelly_sizes(assets)
        result.method = PositionSizingMethod.FRACTIONAL_KELLY
        result.kelly_fraction = self.kelly_calculator.fractional_kelly

        # Scale down sizes
        for symbol in result.position_sizes:
            result.position_sizes[symbol] *= self.kelly_calculator.fractional_kelly
            result.position_values[symbol] *= self.kelly_calculator.fractional_kelly
            result.weights[symbol] *= self.kelly_calculator.fractional_kelly

        return result

    def _calculate_risk_parity_sizes(
        self, assets: List[AssetMetrics], correlation_matrix: Optional[pd.DataFrame]
    ) -> PositionSizingResult:
        """Calculate position sizes using risk parity"""
        # Create covariance matrix
        n_assets = len(assets)
        volatilities = np.array([asset.volatility for asset in assets])

        if correlation_matrix is None:
            # Assume zero correlation if not provided
            correlation_matrix = pd.DataFrame(
                np.eye(n_assets),
                index=[a.symbol for a in assets],
                columns=[a.symbol for a in assets],
            )

        # Create covariance matrix
        covariance_matrix = pd.DataFrame(
            correlation_matrix.values * np.outer(volatilities, volatilities),
            index=correlation_matrix.index,
            columns=correlation_matrix.columns,
        )

        # Optimize weights
        optimal_weights = self.risk_parity.optimize_weights(covariance_matrix)

        # Apply position limits
        optimal_weights = np.clip(
            optimal_weights, self.min_position_size, self.max_position_size
        )
        optimal_weights = optimal_weights / optimal_weights.sum()  # Re-normalize

        # Calculate results
        position_sizes = {}
        position_values = {}
        weights = {}

        for i, asset in enumerate(assets):
            weight = optimal_weights[i]
            position_sizes[asset.symbol] = weight
            position_values[asset.symbol] = weight * self.total_capital
            weights[asset.symbol] = weight

        # Calculate portfolio metrics
        portfolio_risk = self._calculate_portfolio_risk(assets, weights)
        expected_return = sum(
            w * asset.expected_return for w, asset in zip(weights.values(), assets)
        )

        return PositionSizingResult(
            method=PositionSizingMethod.RISK_PARITY,
            total_capital=self.total_capital,
            position_sizes=position_sizes,
            position_values=position_values,
            weights=weights,
            portfolio_risk=portfolio_risk,
            expected_return=expected_return,
        )

    def _calculate_volatility_targeting_sizes(
        self, assets: List[AssetMetrics]
    ) -> PositionSizingResult:
        """Calculate position sizes targeting specific volatility"""
        position_sizes = {}
        position_values = {}
        weights = {}

        target_volatility = self.risk_parity.target_volatility

        for asset in assets:
            # Size inversely proportional to volatility
            if asset.volatility > 0:
                weight = (target_volatility / asset.volatility) / len(assets)
            else:
                weight = self.max_position_size

            # Apply bounds
            weight = max(self.min_position_size, min(weight, self.max_position_size))

            position_sizes[asset.symbol] = weight
            position_values[asset.symbol] = weight * self.total_capital
            weights[asset.symbol] = weight

        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight > 0:
            for symbol in weights:
                weights[symbol] /= total_weight
                position_sizes[symbol] = weights[symbol]
                position_values[symbol] = weights[symbol] * self.total_capital

        # Calculate portfolio metrics
        portfolio_risk = self._calculate_portfolio_risk(assets, weights)
        expected_return = sum(
            w * asset.expected_return for w, asset in zip(weights.values(), assets)
        )

        return PositionSizingResult(
            method=PositionSizingMethod.VOLATILITY_TARGETING,
            total_capital=self.total_capital,
            position_sizes=position_sizes,
            position_values=position_values,
            weights=weights,
            portfolio_risk=portfolio_risk,
            expected_return=expected_return,
        )

    def _calculate_fixed_fractional_sizes(
        self, assets: List[AssetMetrics]
    ) -> PositionSizingResult:
        """Calculate position sizes using fixed fractional method"""
        position_sizes = {}
        position_values = {}
        weights = {}

        fixed_fraction = self.max_position_size / len(assets)

        for asset in assets:
            weight = fixed_fraction
            position_sizes[asset.symbol] = weight
            position_values[asset.symbol] = weight * self.total_capital
            weights[asset.symbol] = weight

        # Calculate portfolio metrics
        portfolio_risk = self._calculate_portfolio_risk(assets, weights)
        expected_return = sum(
            w * asset.expected_return for w, asset in zip(weights.values(), assets)
        )

        return PositionSizingResult(
            method=PositionSizingMethod.FIXED_FRACTIONAL,
            total_capital=self.total_capital,
            position_sizes=position_sizes,
            position_values=position_values,
            weights=weights,
            portfolio_risk=portfolio_risk,
            expected_return=expected_return,
        )

    def _calculate_optimal_f_sizes(
        self, assets: List[AssetMetrics]
    ) -> PositionSizingResult:
        """Calculate position sizes using Optimal F (Vince's method)"""
        position_sizes = {}
        position_values = {}
        weights = {}

        for asset in assets:
            # Simplified Optimal F calculation
            if asset.avg_loss != 0:
                # Use win rate and average win/loss
                optimal_f = asset.win_rate - (
                    (1 - asset.win_rate) / (asset.avg_win / abs(asset.avg_loss))
                )
            else:
                optimal_f = 0.1  # Default

            # Apply bounds
            optimal_f = max(
                self.min_position_size, min(optimal_f, self.max_position_size)
            )

            position_sizes[asset.symbol] = optimal_f
            position_values[asset.symbol] = optimal_f * self.total_capital
            weights[asset.symbol] = optimal_f

        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight > 0:
            for symbol in weights:
                weights[symbol] /= total_weight
                position_sizes[symbol] = weights[symbol]
                position_values[symbol] = weights[symbol] * self.total_capital

        # Calculate portfolio metrics
        portfolio_risk = self._calculate_portfolio_risk(assets, weights)
        expected_return = sum(
            w * asset.expected_return for w, asset in zip(weights.values(), assets)
        )

        return PositionSizingResult(
            method=PositionSizingMethod.OPTIMAL_F,
            total_capital=self.total_capital,
            position_sizes=position_sizes,
            position_values=position_values,
            weights=weights,
            portfolio_risk=portfolio_risk,
            expected_return=expected_return,
        )

    def _calculate_equal_weight_sizes(
        self, assets: List[AssetMetrics]
    ) -> PositionSizingResult:
        """Calculate equal weight position sizes"""
        position_sizes = {}
        position_values = {}
        weights = {}

        equal_weight = 1.0 / len(assets)

        for asset in assets:
            weight = equal_weight
            position_sizes[asset.symbol] = weight
            position_values[asset.symbol] = weight * self.total_capital
            weights[asset.symbol] = weight

        # Calculate portfolio metrics
        portfolio_risk = self._calculate_portfolio_risk(assets, weights)
        expected_return = sum(
            w * asset.expected_return for w, asset in zip(weights.values(), assets)
        )

        return PositionSizingResult(
            method=PositionSizingMethod.EQUAL_WEIGHT,
            total_capital=self.total_capital,
            position_sizes=position_sizes,
            position_values=position_values,
            weights=weights,
            portfolio_risk=portfolio_risk,
            expected_return=expected_return,
        )

    def _calculate_portfolio_risk(
        self, assets: List[AssetMetrics], weights: Dict[str, float]
    ) -> float:
        """Calculate portfolio risk (simplified)"""
        # Simplified calculation assuming zero correlation
        portfolio_variance = 0
        for asset in assets:
            weight = weights.get(asset.symbol, 0)
            portfolio_variance += (weight**2) * (asset.volatility**2)

        return np.sqrt(portfolio_variance)

    def calculate_dynamic_sizing(
        self, assets: List[AssetMetrics], market_regime: str, volatility_regime: str
    ) -> PositionSizingResult:
        """
        Calculate dynamic position sizing based on market conditions

        Args:
            assets: List of asset metrics
            market_regime: Current market regime (bull, bear, sideways)
            volatility_regime: Volatility regime (low, medium, high)

        Returns:
            Position sizing results adjusted for market conditions
        """
        # Select method based on regime
        if volatility_regime == "high":
            # Use more conservative sizing in high volatility
            method = PositionSizingMethod.FRACTIONAL_KELLY
            self.kelly_calculator.fractional_kelly = 0.25
        elif market_regime == "bear":
            # Use risk parity in bear markets
            method = PositionSizingMethod.RISK_PARITY
        elif volatility_regime == "low" and market_regime == "bull":
            # Use full Kelly in favorable conditions
            method = PositionSizingMethod.KELLY
            self.kelly_calculator.fractional_kelly = 0.75
        else:
            # Default to fractional Kelly
            method = PositionSizingMethod.FRACTIONAL_KELLY
            self.kelly_calculator.fractional_kelly = 0.5

        # Adjust position limits based on regime
        if volatility_regime == "high":
            self.max_position_size = 0.1  # Reduce max size
        elif market_regime == "bull":
            self.max_position_size = 0.25  # Increase in bull markets

        # Calculate position sizes
        return self.calculate_position_sizes(assets, method)

    def validate_position_sizes(
        self, position_sizes: Dict[str, float], current_positions: Dict[str, float]
    ) -> Tuple[bool, List[str]]:
        """
        Validate position sizes against constraints

        Args:
            position_sizes: Proposed position sizes
            current_positions: Current positions

        Returns:
            Tuple of (is_valid, list_of_violations)
        """
        violations = []

        # Check each position
        for symbol, size in position_sizes.items():
            # Check min size
            if size < self.min_position_size and size > 0:
                violations.append(
                    f"{symbol}: Below minimum size ({size:.2%} < {self.min_position_size:.2%})"
                )

            # Check max size
            if size > self.max_position_size:
                violations.append(
                    f"{symbol}: Above maximum size ({size:.2%} > {self.max_position_size:.2%})"
                )

            # Check for excessive change from current position
            current_size = current_positions.get(symbol, 0)
            if current_size > 0:
                change_pct = abs(size - current_size) / current_size
                if change_pct > 0.5:  # More than 50% change
                    violations.append(
                        f"{symbol}: Excessive position change ({change_pct:.1%})"
                    )

        # Check total allocation
        total_allocation = sum(position_sizes.values())
        if total_allocation > 1.0:
            violations.append(f"Total allocation exceeds 100% ({total_allocation:.1%})")

        return len(violations) == 0, violations
