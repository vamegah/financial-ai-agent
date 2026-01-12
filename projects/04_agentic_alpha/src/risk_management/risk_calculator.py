"""
Advanced Risk Calculator for Multi-Agent Trading System
Implements VaR, CVaR, and other risk metrics with real-time recalibration.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from pydantic import BaseModel, Field, validator
import scipy.stats as stats
from scipy.optimize import minimize
import warnings

warnings.filterwarnings("ignore")


class RiskMetric(str, Enum):
    """Risk metric types"""

    VAR = "value_at_risk"
    CVAR = "conditional_var"
    VOLATILITY = "volatility"
    BETA = "beta"
    SHARPE = "sharpe_ratio"
    SORTINO = "sortino_ratio"
    MAX_DRAWDOWN = "maximum_drawdown"
    CORRELATION = "correlation"


class ConfidenceLevel(str, Enum):
    """Confidence levels for risk calculations"""

    P95 = "95%"
    P99 = "99%"
    P99_5 = "99.5%"
    P99_9 = "99.9%"


class ValueAtRisk(BaseModel):
    """Value at Risk calculation results"""

    confidence_level: float = Field(ge=0.9, le=0.999)
    var_absolute: float
    var_relative: float  # Percentage
    method: str
    calculation_time: datetime = Field(default_factory=datetime.now)
    historical_period: int = Field(default=252)  # Trading days

    @validator("var_absolute")
    def validate_positive_var(cls, v):
        if v < 0:
            raise ValueError("VaR should be positive (loss amount)")
        return v


class ExpectedShortfall(BaseModel):
    """Expected Shortfall (CVaR) calculation results"""

    confidence_level: float
    es_absolute: float
    es_relative: float
    var_boundary: float
    calculation_time: datetime = Field(default_factory=datetime.now)


@dataclass
class PortfolioRiskMetrics:
    """Comprehensive portfolio risk metrics"""

    portfolio_value: float
    volatility_annual: float
    var_95_1d: float
    var_99_1d: float
    expected_shortfall_95: float
    beta_to_benchmark: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    current_drawdown: float
    correlation_matrix: Optional[pd.DataFrame] = None
    stress_test_results: Optional[Dict[str, float]] = None


class RiskCalculator:
    """Advanced risk calculation engine with multiple methodologies"""

    def __init__(self, risk_free_rate: float = 0.02, trading_days: int = 252):
        self.risk_free_rate = risk_free_rate
        self.trading_days = trading_days
        self.methodologies = {
            "historical": self._calculate_historical_var,
            "parametric": self._calculate_parametric_var,
            "monte_carlo": self._calculate_monte_carlo_var,
            "hybrid": self._calculate_hybrid_var,
        }

    def calculate_portfolio_var(
        self,
        returns: pd.Series,
        portfolio_value: float,
        confidence_level: float = 0.95,
        method: str = "historical",
        time_horizon: int = 1,
    ) -> ValueAtRisk:
        """
        Calculate Value at Risk for a portfolio

        Args:
            returns: Historical returns series
            portfolio_value: Current portfolio value
            confidence_level: Confidence level (0.95 for 95%)
            method: Calculation method (historical, parametric, monte_carlo, hybrid)
            time_horizon: Time horizon in days

        Returns:
            ValueAtRisk object with results
        """
        if method not in self.methodologies:
            raise ValueError(
                f"Unknown method: {method}. Choose from {list(self.methodologies.keys())}"
            )

        # Calculate returns
        if len(returns) < 30:
            warnings.warn("Insufficient data for reliable VaR calculation")

        # Apply chosen methodology
        var_calculator = self.methodologies[method]
        var_absolute, var_relative = var_calculator(
            returns, confidence_level, time_horizon, portfolio_value
        )

        return ValueAtRisk(
            confidence_level=confidence_level,
            var_absolute=var_absolute,
            var_relative=var_relative,
            method=method,
            historical_period=len(returns),
        )

    def _calculate_historical_var(
        self,
        returns: pd.Series,
        confidence_level: float,
        time_horizon: int,
        portfolio_value: float,
    ) -> Tuple[float, float]:
        """Calculate VaR using historical simulation"""
        # Scale returns to time horizon
        if time_horizon > 1:
            # Use square root of time rule for volatility scaling
            scaled_returns = returns * np.sqrt(time_horizon)
        else:
            scaled_returns = returns

        # Calculate percentile
        var_percentile = np.percentile(scaled_returns, (1 - confidence_level) * 100)

        # Convert to absolute values
        var_absolute = abs(var_percentile) * portfolio_value
        var_relative = abs(var_percentile) * 100  # Percentage

        return var_absolute, var_relative

    def _calculate_parametric_var(
        self,
        returns: pd.Series,
        confidence_level: float,
        time_horizon: int,
        portfolio_value: float,
    ) -> Tuple[float, float]:
        """Calculate VaR using parametric (variance-covariance) method"""
        # Calculate mean and standard deviation
        mean_return = returns.mean()
        std_return = returns.std()

        # Get Z-score for confidence level
        z_score = stats.norm.ppf(confidence_level)

        # Calculate VaR
        var_percentile = mean_return - z_score * std_return * np.sqrt(time_horizon)

        # Convert to absolute values
        var_absolute = abs(var_percentile) * portfolio_value
        var_relative = abs(var_percentile) * 100

        return var_absolute, var_relative

    def _calculate_monte_carlo_var(
        self,
        returns: pd.Series,
        confidence_level: float,
        time_horizon: int,
        portfolio_value: float,
        simulations: int = 10000,
    ) -> Tuple[float, float]:
        """Calculate VaR using Monte Carlo simulation"""
        # Fit distribution to returns
        mu, sigma = returns.mean(), returns.std()

        # Generate simulated returns
        simulated_returns = np.random.normal(mu, sigma, simulations)

        # Scale to time horizon
        simulated_returns *= np.sqrt(time_horizon)

        # Calculate VaR from simulated distribution
        var_percentile = np.percentile(simulated_returns, (1 - confidence_level) * 100)

        # Convert to absolute values
        var_absolute = abs(var_percentile) * portfolio_value
        var_relative = abs(var_percentile) * 100

        return var_absolute, var_relative

    def _calculate_hybrid_var(
        self,
        returns: pd.Series,
        confidence_level: float,
        time_horizon: int,
        portfolio_value: float,
    ) -> Tuple[float, float]:
        """Calculate VaR using hybrid approach (combination of methods)"""
        # Calculate using both historical and parametric methods
        hist_var = self._calculate_historical_var(
            returns, confidence_level, time_horizon, portfolio_value
        )
        param_var = self._calculate_parametric_var(
            returns, confidence_level, time_horizon, portfolio_value
        )

        # Weighted average (more weight to historical in high volatility regimes)
        volatility = returns.std()
        hist_weight = min(
            volatility * 10, 0.7
        )  # More weight to historical when volatile

        var_absolute = hist_weight * hist_var[0] + (1 - hist_weight) * param_var[0]
        var_relative = hist_weight * hist_var[1] + (1 - hist_weight) * param_var[1]

        return var_absolute, var_relative

    def calculate_expected_shortfall(
        self, returns: pd.Series, portfolio_value: float, confidence_level: float = 0.95
    ) -> ExpectedShortfall:
        """
        Calculate Expected Shortfall (CVaR)

        Args:
            returns: Historical returns series
            portfolio_value: Current portfolio value
            confidence_level: Confidence level

        Returns:
            ExpectedShortfall object with results
        """
        # First calculate VaR
        var_result = self.calculate_portfolio_var(
            returns, portfolio_value, confidence_level, method="historical"
        )

        # Get returns below VaR threshold
        var_threshold = -var_result.var_relative / 100  # Convert percentage to decimal
        tail_returns = returns[returns < var_threshold]

        if len(tail_returns) == 0:
            # If no returns below threshold, use worst returns
            tail_size = int(len(returns) * (1 - confidence_level))
            tail_returns = returns.nsmallest(max(tail_size, 1))

        # Calculate average of tail returns
        es_percentile = tail_returns.mean()

        # Convert to absolute values
        es_absolute = abs(es_percentile) * portfolio_value
        es_relative = abs(es_percentile) * 100

        return ExpectedShortfall(
            confidence_level=confidence_level,
            es_absolute=es_absolute,
            es_relative=es_relative,
            var_boundary=var_result.var_absolute,
        )

    def calculate_portfolio_metrics(
        self,
        portfolio_returns: pd.Series,
        benchmark_returns: pd.Series,
        portfolio_value: float,
    ) -> PortfolioRiskMetrics:
        """
        Calculate comprehensive portfolio risk metrics

        Args:
            portfolio_returns: Portfolio returns series
            benchmark_returns: Benchmark returns series
            portfolio_value: Current portfolio value

        Returns:
            PortfolioRiskMetrics with all calculated metrics
        """
        # Calculate basic metrics
        volatility = portfolio_returns.std() * np.sqrt(self.trading_days)

        # Calculate VaR
        var_95 = self.calculate_portfolio_var(portfolio_returns, portfolio_value, 0.95)
        var_99 = self.calculate_portfolio_var(portfolio_returns, portfolio_value, 0.99)

        # Calculate Expected Shortfall
        es_95 = self.calculate_expected_shortfall(
            portfolio_returns, portfolio_value, 0.95
        )

        # Calculate Beta
        covariance = np.cov(portfolio_returns, benchmark_returns)[0, 1]
        benchmark_variance = benchmark_returns.var()
        beta = covariance / benchmark_variance if benchmark_variance > 0 else 1.0

        # Calculate Sharpe and Sortino ratios
        excess_returns = portfolio_returns - (self.risk_free_rate / self.trading_days)
        sharpe = (
            np.sqrt(self.trading_days) * excess_returns.mean() / portfolio_returns.std()
        )

        # Sortino uses downside deviation
        downside_returns = portfolio_returns[portfolio_returns < 0]
        downside_deviation = (
            downside_returns.std() if len(downside_returns) > 0 else 0.001
        )
        sortino = (
            np.sqrt(self.trading_days) * excess_returns.mean() / downside_deviation
        )

        # Calculate drawdowns
        cumulative_returns = (1 + portfolio_returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min()
        current_drawdown = drawdown.iloc[-1]

        # Correlation matrix (if multiple assets)
        correlation_matrix = None
        if isinstance(portfolio_returns, pd.DataFrame):
            correlation_matrix = portfolio_returns.corr()

        return PortfolioRiskMetrics(
            portfolio_value=portfolio_value,
            volatility_annual=volatility,
            var_95_1d=var_95.var_absolute,
            var_99_1d=var_99.var_absolute,
            expected_shortfall_95=es_95.es_absolute,
            beta_to_benchmark=beta,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_drawdown,
            current_drawdown=current_drawdown,
            correlation_matrix=correlation_matrix,
        )

    def calculate_marginal_risk_contribution(
        self, asset_returns: pd.DataFrame, weights: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate marginal risk contribution of each asset

        Args:
            asset_returns: DataFrame of asset returns
            weights: Portfolio weights

        Returns:
            Dictionary of marginal risk contributions
        """
        # Calculate covariance matrix
        cov_matrix = asset_returns.cov() * self.trading_days

        # Calculate portfolio variance
        portfolio_variance = weights.T @ cov_matrix @ weights

        # Calculate marginal contributions
        marginal_contributions = {}
        total_risk = np.sqrt(portfolio_variance)

        for i, asset in enumerate(asset_returns.columns):
            # Marginal contribution to risk
            marginal_risk = (weights[i] * (cov_matrix.iloc[i] @ weights)) / total_risk
            marginal_contributions[asset] = float(marginal_risk)

        return marginal_contributions

    def calculate_risk_budget(
        self, asset_returns: pd.DataFrame, target_risk_contributions: Dict[str, float]
    ) -> np.ndarray:
        """
        Calculate optimal weights for risk budgeting

        Args:
            asset_returns: DataFrame of asset returns
            target_risk_contributions: Target risk contributions per asset

        Returns:
            Optimal weights array
        """
        n_assets = len(asset_returns.columns)

        # Define objective function: minimize squared error from target contributions
        def objective(weights):
            # Ensure weights sum to 1
            weights = weights / weights.sum()

            # Calculate current risk contributions
            current_contributions = self.calculate_marginal_risk_contribution(
                asset_returns, weights
            )

            # Calculate error
            error = 0
            for asset, target in target_risk_contributions.items():
                if asset in current_contributions:
                    error += (current_contributions[asset] - target) ** 2

            return error

        # Constraints: weights sum to 1
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]

        # Bounds: weights between 0 and 1
        bounds = [(0, 1) for _ in range(n_assets)]

        # Initial guess (equal weights)
        initial_weights = np.ones(n_assets) / n_assets

        # Optimize
        result = minimize(
            objective,
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )

        return result.x / result.x.sum()  # Normalize

    def calculate_liquidity_adjusted_var(
        self,
        returns: pd.Series,
        portfolio_value: float,
        liquidity_profile: Dict[str, float],
        confidence_level: float = 0.95,
    ) -> ValueAtRisk:
        """
        Calculate liquidity-adjusted VaR

        Args:
            returns: Historical returns
            portfolio_value: Portfolio value
            liquidity_profile: Liquidity metrics per position
            confidence_level: Confidence level

        Returns:
            Liquidity-adjusted VaR
        """
        # Calculate basic VaR
        basic_var = self.calculate_portfolio_var(
            returns, portfolio_value, confidence_level
        )

        # Calculate liquidity adjustment
        liquidity_adjustment = 0
        for asset, liquidity_metric in liquidity_profile.items():
            # Simple liquidity adjustment based on bid-ask spread impact
            # In production, this would be more sophisticated
            if liquidity_metric < 0.1:  # Illiquid
                liquidity_adjustment += 0.02  # 2% additional VaR
            elif liquidity_metric < 0.3:  # Moderately liquid
                liquidity_adjustment += 0.005  # 0.5% additional VaR

        # Apply adjustment
        adjusted_var = ValueAtRisk(
            confidence_level=confidence_level,
            var_absolute=basic_var.var_absolute * (1 + liquidity_adjustment),
            var_relative=basic_var.var_relative * (1 + liquidity_adjustment),
            method=f"liquidity_adjusted_{basic_var.method}",
            historical_period=basic_var.historical_period,
        )

        return adjusted_var
