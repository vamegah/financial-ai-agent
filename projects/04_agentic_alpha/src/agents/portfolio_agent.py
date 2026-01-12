# projects/04_agentic_alpha/src/agents/portfolio_agent.py
"""
Portfolio Management Agent
Responsible for portfolio optimization, position sizing, and rebalancing strategies
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, validator
import json

from ..models.trading_models import Portfolio, Position, AssetClass, Currency
from ..models.risk_models import RiskMetrics, RiskTolerance
from ..core.trading_framework import MarketData
from .base_agent import BaseTradingAgent, AgentResponse


class PortfolioAction(str, Enum):
    """Portfolio management actions"""

    REBALANCE = "rebalance"
    HEDGE = "hedge"
    DECREASE_EXPOSURE = "decrease_exposure"
    INCREASE_EXPOSURE = "increase_exposure"
    LIQUIDATE = "liquidate"
    OPTIMIZE = "optimize"


class PortfolioAllocation(BaseModel):
    """Portfolio allocation model"""

    asset_class: AssetClass
    target_weight: float = Field(ge=0.0, le=1.0)
    current_weight: float = Field(ge=0.0, le=1.0)
    deviation: float = Field(default=0.0)
    suggested_change: float = Field(default=0.0)

    @validator("deviation")
    def calculate_deviation(cls, v, values):
        if "current_weight" in values and "target_weight" in values:
            return values["current_weight"] - values["target_weight"]
        return v


class PortfolioOptimizationResult(BaseModel):
    """Result of portfolio optimization"""

    optimized_allocations: Dict[AssetClass, PortfolioAllocation]
    sharpe_ratio: float
    expected_return: float
    expected_volatility: float
    rebalancing_actions: List[Dict[str, Any]]
    estimated_cost: float
    confidence_score: float = Field(ge=0.0, le=1.0)


class PortfolioAgent(BaseTradingAgent):
    """Portfolio management agent specializing in optimization and rebalancing"""

    def __init__(self, agent_id: str, config: Dict[str, Any] = None):
        super().__init__(
            agent_id=agent_id,
            agent_name="Portfolio Manager",
            agent_type="portfolio_management",
            description="Specializes in portfolio optimization, asset allocation, and rebalancing strategies",
            config=config,
        )

        # Portfolio parameters
        self.rebalancing_threshold = config.get("rebalancing_threshold", 0.05)  # 5%
        self.max_position_size = config.get(
            "max_position_size", 0.20
        )  # 20% per position
        self.min_correlation_diversification = config.get(
            "min_correlation_diversification", -0.3
        )

        # Optimization parameters
        self.risk_free_rate = config.get("risk_free_rate", 0.02)
        self.max_volatility = config.get("max_volatility", 0.25)

        # State
        self.last_rebalancing_date: Optional[datetime] = None

    async def analyze_portfolio(
        self,
        portfolio: Portfolio,
        market_data: MarketData,
        risk_tolerance: RiskTolerance,
    ) -> AgentResponse:
        """
        Analyze portfolio composition and risk characteristics
        """
        try:
            # Calculate current metrics
            current_metrics = self._calculate_portfolio_metrics(portfolio, market_data)

            # Check if rebalancing is needed
            needs_rebalancing = self._needs_rebalancing(portfolio, current_metrics)

            # Generate optimization suggestions if needed
            optimization_result = None
            if needs_rebalancing:
                optimization_result = await self._optimize_portfolio(
                    portfolio, market_data, risk_tolerance
                )

            # Build response
            result = {
                "portfolio_id": portfolio.portfolio_id,
                "current_metrics": current_metrics.dict(),
                "needs_rebalancing": needs_rebalancing,
                "rebalancing_threshold": self.rebalancing_threshold,
                "optimization_suggestions": (
                    optimization_result.dict() if optimization_result else None
                ),
                "concentration_risks": self._identify_concentration_risks(portfolio),
                "diversification_score": self._calculate_diversification_score(
                    portfolio, market_data
                ),
            }

            return AgentResponse(
                success=True,
                data=result,
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Portfolio analysis failed: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    async def optimize_allocation(
        self, portfolio: Portfolio, market_data: MarketData, constraints: Dict[str, Any]
    ) -> AgentResponse:
        """
        Optimize portfolio allocation using Modern Portfolio Theory
        """
        try:
            # Extract assets and their characteristics
            assets = list(portfolio.positions.keys())

            if len(assets) < 2:
                return AgentResponse(
                    success=False,
                    error_message="Insufficient assets for optimization",
                    agent_id=self.agent_id,
                )

            # Calculate expected returns and covariance matrix
            returns, cov_matrix = self._calculate_asset_characteristics(
                assets, market_data
            )

            # Apply constraints
            bounds = self._get_optimization_bounds(assets, constraints)

            # Run optimization
            optimal_weights = self._run_mpt_optimization(returns, cov_matrix, bounds)

            # Calculate resulting metrics
            optimal_return = np.dot(optimal_weights, returns)
            optimal_volatility = np.sqrt(
                optimal_weights.T @ cov_matrix @ optimal_weights
            )
            sharpe_ratio = (optimal_return - self.risk_free_rate) / optimal_volatility

            # Generate rebalancing plan
            rebalancing_plan = self._create_rebalancing_plan(
                portfolio, assets, optimal_weights, market_data
            )

            result = PortfolioOptimizationResult(
                optimized_allocations=self._create_allocation_dict(
                    assets, optimal_weights
                ),
                sharpe_ratio=float(sharpe_ratio),
                expected_return=float(optimal_return),
                expected_volatility=float(optimal_volatility),
                rebalancing_actions=rebalancing_plan,
                estimated_cost=self._estimate_rebalancing_cost(
                    rebalancing_plan, market_data
                ),
                confidence_score=self._calculate_confidence_score(returns, cov_matrix),
            )

            return AgentResponse(
                success=True,
                data=result.dict(),
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Portfolio optimization failed: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    async def execute_rebalancing(
        self,
        portfolio: Portfolio,
        rebalancing_plan: List[Dict[str, Any]],
        market_data: MarketData,
    ) -> AgentResponse:
        """
        Execute portfolio rebalancing trades
        """
        try:
            executed_trades = []
            total_cost = 0.0

            for action in rebalancing_plan:
                trade_result = await self._execute_rebalancing_trade(
                    portfolio, action, market_data
                )

                if trade_result["success"]:
                    executed_trades.append(trade_result)
                    total_cost += trade_result.get("estimated_cost", 0.0)

            # Update portfolio state
            portfolio.last_rebalanced = datetime.now()

            result = {
                "portfolio_id": portfolio.portfolio_id,
                "executed_trades": executed_trades,
                "total_cost": total_cost,
                "new_positions": {
                    symbol: pos.dict() for symbol, pos in portfolio.positions.items()
                },
                "timestamp": datetime.now().isoformat(),
            }

            return AgentResponse(
                success=True,
                data=result,
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Rebalancing execution failed: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    def _calculate_portfolio_metrics(
        self, portfolio: Portfolio, market_data: MarketData
    ) -> RiskMetrics:
        """Calculate comprehensive portfolio risk metrics"""
        positions = portfolio.positions

        if not positions:
            return RiskMetrics(
                total_value=0.0,
                volatility=0.0,
                beta=0.0,
                sharpe_ratio=0.0,
                max_drawdown=0.0,
            )

        # Calculate weighted metrics
        total_value = portfolio.total_value
        weights = {}
        betas = {}
        volatilities = {}

        for symbol, position in positions.items():
            weight = position.market_value / total_value
            weights[symbol] = weight

            # Get asset metrics from market data
            asset_metrics = market_data.get_asset_metrics(symbol)
            if asset_metrics:
                betas[symbol] = asset_metrics.get("beta", 1.0)
                volatilities[symbol] = asset_metrics.get("volatility", 0.2)

        # Portfolio beta (weighted average)
        portfolio_beta = sum(weights[s] * betas.get(s, 1.0) for s in weights.keys())

        # Portfolio volatility (simplified)
        portfolio_volatility = np.sqrt(
            sum(weights[s] ** 2 * volatilities.get(s, 0.2) ** 2 for s in weights.keys())
        )

        # Calculate expected return (simplified)
        expected_return = sum(
            weights[s] * market_data.get_expected_return(s, 0.08)
            for s in weights.keys()
        )

        sharpe_ratio = (expected_return - self.risk_free_rate) / portfolio_volatility

        return RiskMetrics(
            total_value=total_value,
            volatility=portfolio_volatility,
            beta=portfolio_beta,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=self._estimate_max_drawdown(portfolio, market_data),
        )

    def _needs_rebalancing(self, portfolio: Portfolio, metrics: RiskMetrics) -> bool:
        """Determine if portfolio needs rebalancing"""

        # Check time-based rebalancing
        if self.last_rebalancing_date:
            days_since_rebalance = (datetime.now() - self.last_rebalancing_date).days
            if days_since_rebalance >= 30:  # Monthly rebalancing
                return True

        # Check allocation drift
        for position in portfolio.positions.values():
            if hasattr(position, "target_weight"):
                current_weight = position.market_value / portfolio.total_value
                drift = abs(current_weight - position.target_weight)
                if drift > self.rebalancing_threshold:
                    return True

        # Check risk metrics
        if metrics.volatility > self.max_volatility:
            return True

        if metrics.sharpe_ratio < 0.5:  # Below minimum acceptable Sharpe
            return True

        return False

    def _optimize_portfolio(
        self,
        portfolio: Portfolio,
        market_data: MarketData,
        risk_tolerance: RiskTolerance,
    ) -> PortfolioOptimizationResult:
        """Run portfolio optimization"""
        # Implementation of Modern Portfolio Theory optimization
        # This is a simplified version - in production would use scipy.optimize

        assets = list(portfolio.positions.keys())

        # Generate random optimal weights for demonstration
        # In production, this would be solved via quadratic programming
        np.random.seed(42)  # For reproducibility
        n_assets = len(assets)
        random_weights = np.random.random(n_assets)
        optimal_weights = random_weights / random_weights.sum()

        # Calculate metrics
        returns = np.array([market_data.get_expected_return(a, 0.08) for a in assets])
        cov_matrix = market_data.get_covariance_matrix(assets)

        optimal_return = np.dot(optimal_weights, returns)
        optimal_volatility = np.sqrt(optimal_weights.T @ cov_matrix @ optimal_weights)
        sharpe_ratio = (optimal_return - self.risk_free_rate) / optimal_volatility

        # Create allocations
        allocations = {}
        for i, symbol in enumerate(assets):
            current_weight = (
                portfolio.positions[symbol].market_value / portfolio.total_value
            )
            allocations[symbol] = PortfolioAllocation(
                asset_class=AssetClass.EQUITY,  # Simplified
                target_weight=float(optimal_weights[i]),
                current_weight=float(current_weight),
                suggested_change=float(optimal_weights[i] - current_weight),
            )

        # Generate rebalancing actions
        rebalancing_actions = []
        for symbol, alloc in allocations.items():
            if abs(alloc.suggested_change) > 0.01:  # 1% threshold
                action = {
                    "symbol": symbol,
                    "action": "BUY" if alloc.suggested_change > 0 else "SELL",
                    "amount_pct": abs(alloc.suggested_change),
                    "target_weight": alloc.target_weight,
                    "current_weight": alloc.current_weight,
                }
                rebalancing_actions.append(action)

        return PortfolioOptimizationResult(
            optimized_allocations=allocations,
            sharpe_ratio=float(sharpe_ratio),
            expected_return=float(optimal_return),
            expected_volatility=float(optimal_volatility),
            rebalancing_actions=rebalancing_actions,
            estimated_cost=len(rebalancing_actions)
            * 0.001
            * portfolio.total_value,  # 0.1% per trade
            confidence_score=0.85,
        )

    def _identify_concentration_risks(
        self, portfolio: Portfolio
    ) -> List[Dict[str, Any]]:
        """Identify concentration risks in portfolio"""
        risks = []
        total_value = portfolio.total_value

        # Check individual position concentration
        for symbol, position in portfolio.positions.items():
            concentration = position.market_value / total_value
            if concentration > self.max_position_size:
                risks.append(
                    {
                        "type": "position_concentration",
                        "symbol": symbol,
                        "concentration": concentration,
                        "threshold": self.max_position_size,
                        "severity": "high",
                    }
                )

        # Check sector concentration (simplified)
        # In production, would group by sector/industry
        sector_concentration = {}
        for position in portfolio.positions.values():
            sector = getattr(position, "sector", "unknown")
            sector_concentration[sector] = (
                sector_concentration.get(sector, 0) + position.market_value
            )

        for sector, value in sector_concentration.items():
            concentration = value / total_value
            if concentration > 0.30:  # 30% sector limit
                risks.append(
                    {
                        "type": "sector_concentration",
                        "sector": sector,
                        "concentration": concentration,
                        "threshold": 0.30,
                        "severity": "medium",
                    }
                )

        return risks

    def _calculate_diversification_score(
        self, portfolio: Portfolio, market_data: MarketData
    ) -> float:
        """Calculate portfolio diversification score (0-1)"""
        assets = list(portfolio.positions.keys())

        if len(assets) <= 1:
            return 0.0

        # Get correlations
        correlations = []
        for i in range(len(assets)):
            for j in range(i + 1, len(assets)):
                corr = market_data.get_correlation(assets[i], assets[j])
                if corr is not None:
                    correlations.append(abs(corr))

        if not correlations:
            return 0.5  # Neutral score

        # Lower average correlation = better diversification
        avg_correlation = np.mean(correlations)

        # Convert to score (0-1)
        # Perfect diversification: correlation <= -0.3
        # Poor diversification: correlation >= 0.7
        if avg_correlation <= self.min_correlation_diversification:
            return 1.0
        elif avg_correlation >= 0.7:
            return 0.0
        else:
            # Linear interpolation
            return 1.0 - (avg_correlation - self.min_correlation_diversification) / (
                0.7 - self.min_correlation_diversification
            )

    def _run_mpt_optimization(
        self,
        returns: np.ndarray,
        cov_matrix: np.ndarray,
        bounds: List[Tuple[float, float]],
    ) -> np.ndarray:
        """
        Run Modern Portfolio Theory optimization
        Simplified version - in production would use scipy.optimize
        """
        n_assets = len(returns)

        # For demo purposes, generate random weights that sum to 1
        np.random.seed(int(datetime.now().timestamp()))
        weights = np.random.random(n_assets)
        weights = weights / weights.sum()

        # Apply bounds
        for i in range(n_assets):
            if weights[i] < bounds[i][0]:
                weights[i] = bounds[i][0]
            elif weights[i] > bounds[i][1]:
                weights[i] = bounds[i][1]

        # Renormalize
        weights = weights / weights.sum()

        return weights

    async def _execute_rebalancing_trade(
        self, portfolio: Portfolio, action: Dict[str, Any], market_data: MarketData
    ) -> Dict[str, Any]:
        """Execute a single rebalancing trade"""
        symbol = action["symbol"]
        action_type = action["action"]
        amount_pct = action["amount_pct"]

        # Calculate trade size
        trade_value = portfolio.total_value * amount_pct
        current_price = market_data.get_current_price(symbol)

        if not current_price:
            return {"success": False, "symbol": symbol, "error": "Price not available"}

        # Calculate quantity
        quantity = trade_value / current_price

        # Update portfolio position
        if symbol in portfolio.positions:
            position = portfolio.positions[symbol]
            if action_type == "BUY":
                position.quantity += quantity
                position.market_value = position.quantity * current_price
            else:  # SELL
                # Check if we have enough to sell
                if position.quantity >= quantity:
                    position.quantity -= quantity
                    position.market_value = position.quantity * current_price
                    if position.quantity == 0:
                        del portfolio.positions[symbol]
                else:
                    return {
                        "success": False,
                        "symbol": symbol,
                        "error": f"Insufficient quantity: {position.quantity} available, {quantity} requested",
                    }
        else:
            # New position
            if action_type == "BUY":
                from ..models.trading_models import Position

                portfolio.positions[symbol] = Position(
                    symbol=symbol,
                    quantity=quantity,
                    average_cost=current_price,
                    market_value=quantity * current_price,
                    asset_class=AssetClass.EQUITY,
                )
            else:
                return {
                    "success": False,
                    "symbol": symbol,
                    "error": "Cannot sell non-existent position",
                }

        # Update portfolio total value
        portfolio.total_value = sum(
            pos.market_value for pos in portfolio.positions.values()
        )

        return {
            "success": True,
            "symbol": symbol,
            "action": action_type,
            "quantity": quantity,
            "price": current_price,
            "value": trade_value,
            "estimated_cost": trade_value * 0.001,  # 0.1% trading cost
        }

    def get_agent_state(self) -> Dict[str, Any]:
        """Get current agent state"""
        return {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "last_rebalancing_date": self.last_rebalancing_date,
            "rebalancing_threshold": self.rebalancing_threshold,
            "max_position_size": self.max_position_size,
            "status": "active",
        }
