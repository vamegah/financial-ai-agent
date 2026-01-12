# src/agents/risk_assessment_agent.py
"""
Risk Assessment Agent specialized in risk analysis and position sizing.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from decimal import Decimal
import numpy as np
import scipy.stats as stats
from pydantic import BaseModel, Field

from .base_agent import BaseAgent, AgentConfig, AgentRole, AgentMessage, AgentResult
from src.models.risk_models import (
    RiskMetrics,
    ValueAtRisk,
    ExpectedShortfall,
    RiskLevel,
)
from src.models.trading_models import Portfolio, Position
from src.core.market_infrastructure import MarketDataFeed

logger = logging.getLogger(__name__)


class PositionRisk(BaseModel):
    """Risk assessment for a single position."""

    position_id: str
    symbol: str
    current_value: Decimal
    risk_contribution: Decimal = Field(default=Decimal("0.0"))
    marginal_var: Decimal = Field(default=Decimal("0.0"))  # Component VaR
    beta_to_portfolio: float = Field(default=0.0)
    concentration_risk: float = Field(default=0.0, ge=0.0, le=1.0)
    liquidity_risk: str = Field(default="low")  # low, medium, high
    stop_loss_adequacy: str = Field(default="adequate")  # adequate, tight, wide
    risk_adjusted_return: Optional[float] = None

    model_config = dict(json_encoders={Decimal: str})


class PortfolioRiskAssessment(BaseModel):
    """Comprehensive portfolio risk assessment."""

    assessment_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    portfolio_id: str
    timestamp: datetime = Field(default_factory=datetime.now)

    # Value at Risk metrics
    historical_var_95: Decimal = Field(default=Decimal("0.0"))
    historical_var_99: Decimal = Field(default=Decimal("0.0"))
    parametric_var_95: Decimal = Field(default=Decimal("0.0"))
    parametric_var_99: Decimal = Field(default=Decimal("0.0"))
    monte_carlo_var_95: Decimal = Field(default=Decimal("0.0"))
    monte_carlo_var_99: Decimal = Field(default=Decimal("0.0"))
    expected_shortfall_95: Decimal = Field(default=Decimal("0.0"))
    expected_shortfall_99: Decimal = Field(default=Decimal("0.0"))

    # Portfolio metrics
    total_value: Decimal = Field(default=Decimal("0.0"))
    gross_exposure: Decimal = Field(default=Decimal("0.0"))
    net_exposure: Decimal = Field(default=Decimal("0.0"))
    leverage: float = Field(default=0.0)

    # Risk decomposition
    position_risks: List[PositionRisk] = Field(default_factory=list)
    asset_class_risk: Dict[str, Decimal] = Field(default_factory=dict)
    sector_risk: Dict[str, Decimal] = Field(default_factory=dict)

    # Concentration risk
    herfindahl_index: float = Field(default=0.0, ge=0.0, le=1.0)
    top_positions_concentration: float = Field(default=0.0, ge=0.0, le=1.0)

    # Liquidity risk
    portfolio_liquidity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    liquidation_time_days: float = Field(default=0.0)

    # Stress test results
    stress_test_losses: Dict[str, Decimal] = Field(default_factory=dict)

    # Overall assessment
    overall_risk_score: float = Field(default=0.0, ge=0.0, le=100.0)
    risk_level: RiskLevel = Field(default=RiskLevel.LOW)
    risk_warnings: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)

    # Performance metrics
    sharpe_ratio: Optional[float] = None
    sortino_ratio: Optional[float] = None
    calmar_ratio: Optional[float] = None
    max_drawdown: Optional[float] = None

    # Metadata
    calculation_time_ms: int = Field(default=0)
    data_points_used: int = Field(default=0)

    model_config = dict(json_encoders={Decimal: str})


class RiskAssessmentAgent(BaseAgent):
    """
    Risk Assessment Agent specialized in portfolio risk analysis.
    Calculates VaR, stress tests, and provides risk mitigation recommendations.
    """

    def __init__(
        self, market_data_feed: MarketDataFeed, config: Optional[Dict[str, Any]] = None
    ):
        agent_config = AgentConfig(
            name="Risk Assessment Master",
            role=AgentRole.RISK_ANALYST,
            model="gpt-4-turbo-preview",
            temperature=0.0,  # Zero tolerance for risk calculations
            system_prompt=self._build_system_prompt(),
            tools=[
                self.calculate_var,
                self.stress_test_portfolio,
                self.assess_position_risk,
                self.calculate_optimal_position_size,
                self.generate_risk_report,
            ],
        )

        super().__init__(agent_config)

        self.market_data_feed = market_data_feed
        self.assessment_cache: Dict[str, PortfolioRiskAssessment] = {}

        # Risk parameters
        self.var_confidence_levels = [0.95, 0.99]
        self.lookback_period = 252  # Trading days
        self.monte_carlo_simulations = 10000
        self.stress_scenarios = self._load_stress_scenarios()

        logger.info("Risk Assessment Agent initialized")

    def _build_system_prompt(self) -> str:
        """Build specialized system prompt for risk analyst."""
        return """You are Risk Assessment Master, a chief risk officer with 20+ years experience.

EXPERTISE AREAS:
1. Quantitative Risk Models: Value at Risk (VaR), Expected Shortfall, Monte Carlo simulations
2. Portfolio Risk Decomposition: Marginal VaR, component VaR, risk contributions
3. Stress Testing: Historical scenarios, hypothetical shocks, reverse stress tests
4. Regulatory Compliance: Basel III, FRTB, CCAR, Dodd-Frank stress testing
5. Risk Mitigation: Hedging strategies, portfolio optimization, risk limits

RISK FRAMEWORK:
1. Always calculate multiple VaR methods (historical, parametric, Monte Carlo)
2. Include Expected Shortfall for tail risk assessment
3. Decompose risk by position, asset class, and sector
4. Assess liquidity risk under stressed conditions
5. Consider non-linear risks and correlation breakdowns

CONSERVATIVE PRINCIPLES:
- Use 99% confidence level for regulatory reporting
- Apply liquidity haircuts during stress scenarios
- Consider worst-case correlation assumptions
- Include transaction costs in liquidation estimates

OUTPUT FORMAT:
Provide structured risk assessments with clear metrics,
explanations of risk drivers, and actionable recommendations."""

    def _load_stress_scenarios(self) -> Dict[str, Dict[str, Any]]:
        """Load predefined stress test scenarios."""
        return {
            "2008_financial_crisis": {
                "name": "2008 Financial Crisis",
                "period": "2007-10-01:2009-03-31",
                "equity_shock": -0.50,  # -50%
                "credit_spread_widening": 2.00,  # +200 bps
                "volatility_shock": 3.00,  # 300% increase
                "liquidity_shock": 0.70,  # 70% haircut
                "correlation_increase": 0.30,  # +30% correlation
            },
            "2020_covid_crash": {
                "name": "2020 COVID-19 Crash",
                "period": "2020-02-19:2020-03-23",
                "equity_shock": -0.35,
                "credit_spread_widening": 1.50,
                "volatility_shock": 2.50,
                "liquidity_shock": 0.60,
                "correlation_increase": 0.25,
            },
            "rate_hike_scenario": {
                "name": "Aggressive Rate Hike Scenario",
                "equity_shock": -0.20,
                "rate_shock": 2.00,  # +200 bps
                "curve_flattening": 1.00,  # +100 bps flattening
                "dollar_strength": 0.15,  # +15% USD
                "emerging_markets_shock": -0.25,
            },
            "flash_crash": {
                "name": "Flash Crash Scenario",
                "intraday_drop": -0.10,  # -10% in minutes
                "liquidity_disappearance": 0.90,  # 90% liquidity loss
                "bid_ask_widening": 10.00,  # 10x widening
                "correlation_breakdown": True,
            },
        }

    async def assess_portfolio_risk(
        self, portfolio: Portfolio, positions: List[Position]
    ) -> PortfolioRiskAssessment:
        """Comprehensive portfolio risk assessment."""
        start_time = datetime.now()

        try:
            # Check cache
            cache_key = (
                f"{portfolio.portfolio_id}_{datetime.now().strftime('%Y%m%d_%H')}"
            )
            if cache_key in self.assessment_cache:
                cached = self.assessment_cache[cache_key]
                if (
                    datetime.now() - cached.timestamp
                ).total_seconds() < 1800:  # 30 minute cache
                    return cached

            # Calculate total value and exposures
            total_value = portfolio.total_value
            if total_value == 0:
                raise ValueError("Portfolio has zero value")

            # Calculate exposures
            gross_exposure = sum(abs(p.market_value) for p in positions)
            net_exposure = sum(p.market_value for p in positions)
            leverage = float(gross_exposure / total_value) if total_value > 0 else 0.0

            # Get historical returns for all positions
            returns_data = await self._get_position_returns(positions)

            # Calculate VaR using multiple methods
            var_results = await self._calculate_var_methods(returns_data, total_value)

            # Calculate Expected Shortfall
            es_results = await self._calculate_expected_shortfall(
                returns_data, total_value
            )

            # Decompose risk by position
            position_risks = await self._decompose_position_risk(
                positions, returns_data, total_value
            )

            # Calculate concentration metrics
            concentration_metrics = await self._calculate_concentration_metrics(
                positions, total_value
            )

            # Assess liquidity risk
            liquidity_metrics = await self._assess_liquidity_risk(positions)

            # Run stress tests
            stress_test_results = await self._run_stress_tests(portfolio, positions)

            # Calculate performance ratios
            performance_ratios = await self._calculate_performance_ratios(
                portfolio, positions
            )

            # Determine overall risk score and level
            risk_score, risk_level = await self._determine_overall_risk(
                var_results, es_results, concentration_metrics, liquidity_metrics
            )

            # Generate warnings and recommendations
            warnings, recommendations = await self._generate_risk_insights(
                var_results, position_risks, concentration_metrics, stress_test_results
            )

            # Create assessment
            assessment = PortfolioRiskAssessment(
                portfolio_id=portfolio.portfolio_id,
                historical_var_95=var_results["historical_95"],
                historical_var_99=var_results["historical_99"],
                parametric_var_95=var_results["parametric_95"],
                parametric_var_99=var_results["parametric_99"],
                monte_carlo_var_95=var_results["monte_carlo_95"],
                monte_carlo_var_99=var_results["monte_carlo_99"],
                expected_shortfall_95=es_results["es_95"],
                expected_shortfall_99=es_results["es_99"],
                total_value=total_value,
                gross_exposure=gross_exposure,
                net_exposure=net_exposure,
                leverage=leverage,
                position_risks=position_risks,
                herfindahl_index=concentration_metrics["herfindahl"],
                top_positions_concentration=concentration_metrics[
                    "top_3_concentration"
                ],
                portfolio_liquidity_score=liquidity_metrics["score"],
                liquidation_time_days=liquidity_metrics["liquidation_time"],
                stress_test_losses=stress_test_results,
                overall_risk_score=risk_score,
                risk_level=risk_level,
                risk_warnings=warnings,
                recommendations=recommendations,
                sharpe_ratio=performance_ratios.get("sharpe"),
                sortino_ratio=performance_ratios.get("sortino"),
                calmar_ratio=performance_ratios.get("calmar"),
                max_drawdown=performance_ratios.get("max_drawdown"),
                calculation_time_ms=int(
                    (datetime.now() - start_time).total_seconds() * 1000
                ),
                data_points_used=len(returns_data) if returns_data else 0,
            )

            # Cache assessment
            self.assessment_cache[cache_key] = assessment

            logger.info(
                f"Risk assessment completed for {portfolio.portfolio_id}: {risk_level.value}"
            )

            return assessment

        except Exception as e:
            logger.error(f"Failed to assess portfolio risk: {str(e)}")
            raise

    async def _get_position_returns(
        self, positions: List[Position]
    ) -> Dict[str, np.ndarray]:
        """Get historical returns for all positions."""
        returns_data = {}

        for position in positions:
            try:
                # Get historical data
                bars = await self.market_data_feed.get_historical_data(
                    position.symbol, "1d", self.lookback_period
                )

                if len(bars) < 20:  # Need minimum data
                    continue

                # Calculate returns
                prices = [float(bar.close) for bar in bars]
                returns = np.diff(prices) / prices[:-1]

                returns_data[position.symbol] = returns

            except Exception as e:
                logger.warning(f"Failed to get returns for {position.symbol}: {str(e)}")
                continue

        return returns_data

    async def _calculate_var_methods(
        self, returns_data: Dict[str, np.ndarray], total_value: Decimal
    ) -> Dict[str, Decimal]:
        """Calculate VaR using multiple methods."""
        try:
            if not returns_data:
                return {
                    "historical_95": Decimal("0.0"),
                    "historical_99": Decimal("0.0"),
                    "parametric_95": Decimal("0.0"),
                    "parametric_99": Decimal("0.0"),
                    "monte_carlo_95": Decimal("0.0"),
                    "monte_carlo_99": Decimal("0.0"),
                }

            # Combine portfolio returns (simple equal-weighted for now)
            # In production, would use actual position weights
            all_returns = []
            for symbol_returns in returns_data.values():
                all_returns.extend(symbol_returns.tolist())

            portfolio_returns = np.array(all_returns)

            # Historical VaR
            hist_var_95 = np.percentile(portfolio_returns, 5)  # 5% worst returns
            hist_var_99 = np.percentile(portfolio_returns, 1)  # 1% worst returns

            # Parametric VaR (assuming normal distribution)
            mean = np.mean(portfolio_returns)
            std = np.std(portfolio_returns)
            parametric_var_95 = mean + std * stats.norm.ppf(0.05)
            parametric_var_99 = mean + std * stats.norm.ppf(0.01)

            # Monte Carlo VaR
            mc_var_95, mc_var_99 = await self._calculate_monte_carlo_var(
                portfolio_returns, total_value
            )

            return {
                "historical_95": Decimal(str(abs(hist_var_95 * float(total_value)))),
                "historical_99": Decimal(str(abs(hist_var_99 * float(total_value)))),
                "parametric_95": Decimal(
                    str(abs(parametric_var_95 * float(total_value)))
                ),
                "parametric_99": Decimal(
                    str(abs(parametric_var_99 * float(total_value)))
                ),
                "monte_carlo_95": mc_var_95,
                "monte_carlo_99": mc_var_99,
            }

        except Exception as e:
            logger.error(f"Failed to calculate VaR methods: {str(e)}")
            # Return conservative estimates
            return {
                "historical_95": total_value * Decimal("0.05"),
                "historical_99": total_value * Decimal("0.10"),
                "parametric_95": total_value * Decimal("0.05"),
                "parametric_99": total_value * Decimal("0.10"),
                "monte_carlo_95": total_value * Decimal("0.05"),
                "monte_carlo_99": total_value * Decimal("0.10"),
            }

    async def _calculate_monte_carlo_var(
        self, returns: np.ndarray, total_value: Decimal
    ) -> Tuple[Decimal, Decimal]:
        """Calculate VaR using Monte Carlo simulation."""
        try:
            if len(returns) < 20:
                return total_value * Decimal("0.05"), total_value * Decimal("0.10")

            # Fit distribution parameters
            mean = np.mean(returns)
            std = np.std(returns)

            # Generate simulations
            simulations = np.random.normal(mean, std, self.monte_carlo_simulations)

            # Calculate VaR from simulated returns
            mc_var_95 = np.percentile(simulations, 5)
            mc_var_99 = np.percentile(simulations, 1)

            return (
                Decimal(str(abs(mc_var_95 * float(total_value)))),
                Decimal(str(abs(mc_var_99 * float(total_value)))),
            )

        except Exception as e:
            logger.error(f"Failed Monte Carlo VaR: {str(e)}")
            return total_value * Decimal("0.05"), total_value * Decimal("0.10")

    async def _calculate_expected_shortfall(
        self, returns_data: Dict[str, np.ndarray], total_value: Decimal
    ) -> Dict[str, Decimal]:
        """Calculate Expected Shortfall (Conditional VaR)."""
        try:
            if not returns_data:
                return {"es_95": Decimal("0.0"), "es_99": Decimal("0.0")}

            # Combine returns
            all_returns = []
            for symbol_returns in returns_data.values():
                all_returns.extend(symbol_returns.tolist())

            portfolio_returns = np.array(all_returns)

            # Calculate ES as average of returns beyond VaR threshold
            var_95 = np.percentile(portfolio_returns, 5)
            var_99 = np.percentile(portfolio_returns, 1)

            es_95 = portfolio_returns[portfolio_returns <= var_95].mean()
            es_99 = portfolio_returns[portfolio_returns <= var_99].mean()

            # Handle NaN cases
            if np.isnan(es_95):
                es_95 = var_95 * 1.5  # Conservative estimate

            if np.isnan(es_99):
                es_99 = var_99 * 1.5  # Conservative estimate

            return {
                "es_95": Decimal(str(abs(es_95 * float(total_value)))),
                "es_99": Decimal(str(abs(es_99 * float(total_value)))),
            }

        except Exception as e:
            logger.error(f"Failed to calculate Expected Shortfall: {str(e)}")
            return {
                "es_95": total_value * Decimal("0.075"),
                "es_99": total_value * Decimal("0.15"),
            }

    async def _decompose_position_risk(
        self,
        positions: List[Position],
        returns_data: Dict[str, np.ndarray],
        total_value: Decimal,
    ) -> List[PositionRisk]:
        """Decompose portfolio risk by position."""
        position_risks = []

        try:
            if not positions or not returns_data:
                return position_risks

            # Calculate correlation matrix (simplified)
            symbols = list(returns_data.keys())
            n_symbols = len(symbols)

            if n_symbols < 2:
                # Single position portfolio
                for position in positions:
                    if position.symbol in symbols:
                        pos_risk = PositionRisk(
                            position_id=position.position_id,
                            symbol=position.symbol,
                            current_value=position.market_value,
                            risk_contribution=position.market_value,  # 100% contribution
                            concentration_risk=1.0,
                            liquidity_risk="medium",
                        )
                        position_risks.append(pos_risk)
                return position_risks

            # Build correlation matrix
            corr_matrix = np.eye(n_symbols)  # Start with identity matrix
            for i in range(n_symbols):
                for j in range(i + 1, n_symbols):
                    # Calculate correlation between symbols
                    returns_i = returns_data[symbols[i]]
                    returns_j = returns_data[symbols[j]]

                    # Ensure same length
                    min_len = min(len(returns_i), len(returns_j))
                    if min_len > 10:
                        corr = np.corrcoef(returns_i[:min_len], returns_j[:min_len])[
                            0, 1
                        ]
                        corr_matrix[i, j] = corr
                        corr_matrix[j, i] = corr

            # Calculate position weights
            total_market_value = sum(p.market_value for p in positions)
            position_weights = {}

            for position in positions:
                if total_market_value > 0:
                    weight = float(position.market_value / total_market_value)
                else:
                    weight = 0.0
                position_weights[position.symbol] = weight

            # Calculate risk contributions (simplified)
            for position in positions:
                symbol = position.symbol

                if symbol not in symbols:
                    continue

                idx = symbols.index(symbol)
                weight = position_weights.get(symbol, 0.0)

                # Calculate marginal contribution (simplified)
                # In production, use proper risk decomposition formulas
                marginal_contribution = weight * 0.05  # Simplified

                # Calculate concentration risk
                concentration = weight

                # Assess liquidity risk
                liquidity_risk = self._assess_position_liquidity(position)

                # Calculate beta to portfolio (simplified)
                beta = 1.0  # Default
                if len(returns_data[symbol]) > 20 and len(symbols) > 1:
                    # Find another symbol for comparison
                    other_idx = (idx + 1) % n_symbols
                    other_symbol = symbols[other_idx]

                    if len(returns_data[other_symbol]) > 20:
                        # Simple beta calculation
                        cov = np.cov(
                            returns_data[symbol][:20], returns_data[other_symbol][:20]
                        )[0, 1]
                        var = np.var(returns_data[other_symbol][:20])
                        beta = cov / var if var > 0 else 1.0

                pos_risk = PositionRisk(
                    position_id=position.position_id,
                    symbol=symbol,
                    current_value=position.market_value,
                    risk_contribution=Decimal(
                        str(marginal_contribution * float(total_value))
                    ),
                    marginal_var=Decimal(
                        str(marginal_contribution * 0.8 * float(total_value))
                    ),
                    beta_to_portfolio=beta,
                    concentration_risk=concentration,
                    liquidity_risk=liquidity_risk,
                    stop_loss_adequacy=self._assess_stop_loss_adequacy(position),
                )

                position_risks.append(pos_risk)

            return position_risks

        except Exception as e:
            logger.error(f"Failed to decompose position risk: {str(e)}")
            return []

    def _assess_position_liquidity(self, position: Position) -> str:
        """Assess liquidity risk for a position."""
        # Simplified assessment
        position_value = float(position.market_value)

        if position_value < 1000000:  # < $1M
            return "low"
        elif position_value < 5000000:  # < $5M
            return "medium"
        else:
            return "high"

    def _assess_stop_loss_adequacy(self, position: Position) -> str:
        """Assess if stop loss is adequately set."""
        if not position.stop_loss:
            return "none"

        current_price = float(position.current_price)
        stop_price = float(position.stop_loss)

        # Calculate stop distance as percentage
        if position.quantity > 0:  # Long position
            distance_pct = (current_price - stop_price) / current_price
        else:  # Short position
            distance_pct = (stop_price - current_price) / current_price

        if distance_pct < 0.01:  # < 1%
            return "tight"
        elif distance_pct > 0.05:  # > 5%
            return "wide"
        else:
            return "adequate"

    async def _calculate_concentration_metrics(
        self, positions: List[Position], total_value: Decimal
    ) -> Dict[str, float]:
        """Calculate concentration risk metrics."""
        try:
            if not positions or total_value == 0:
                return {
                    "herfindahl": 0.0,
                    "top_3_concentration": 0.0,
                    "sector_concentration": {},
                }

            # Calculate position weights
            weights = [float(p.market_value / total_value) for p in positions]

            # Herfindahl-Hirschman Index (HHI)
            hhi = sum(w**2 for w in weights)

            # Top 3 concentration
            sorted_weights = sorted(weights, reverse=True)
            top_3_concentration = (
                sum(sorted_weights[:3]) if len(sorted_weights) >= 3 else sum(weights)
            )

            return {
                "herfindahl": float(hhi),
                "top_3_concentration": float(top_3_concentration),
            }

        except Exception as e:
            logger.error(f"Failed to calculate concentration metrics: {str(e)}")
            return {"herfindahl": 0.0, "top_3_concentration": 0.0}

    async def _assess_liquidity_risk(
        self, positions: List[Position]
    ) -> Dict[str, float]:
        """Assess portfolio liquidity risk."""
        try:
            if not positions:
                return {
                    "score": 1.0,
                    "liquidation_time": 0.0,
                    "estimated_slippage": 0.0,
                }

            # Simplified liquidity assessment
            total_value = sum(p.market_value for p in positions)

            # Estimate liquidation time based on position sizes
            liquidation_days = 0.0
            for position in positions:
                position_value = float(position.market_value)

                if position_value < 1000000:  # < $1M
                    liquidation_days += 0.5  # Half day
                elif position_value < 5000000:  # < $5M
                    liquidation_days += 2.0  # 2 days
                else:
                    liquidation_days += 5.0  # 5+ days

            # Calculate liquidity score (1.0 = most liquid, 0.0 = illiquid)
            max_liquidation_days = 10.0  # Threshold for illiquid
            liquidity_score = max(0.0, 1.0 - (liquidation_days / max_liquidation_days))

            # Estimate average slippage
            avg_slippage = liquidation_days * 0.001  # 0.1% per day

            return {
                "score": float(liquidity_score),
                "liquidation_time": float(liquidation_days),
                "estimated_slippage": float(avg_slippage),
            }

        except Exception as e:
            logger.error(f"Failed to assess liquidity risk: {str(e)}")
            return {"score": 0.5, "liquidation_time": 5.0, "estimated_slippage": 0.005}

    async def _run_stress_tests(
        self, portfolio: Portfolio, positions: List[Position]
    ) -> Dict[str, Decimal]:
        """Run stress test scenarios on portfolio."""
        stress_results = {}

        try:
            total_value = portfolio.total_value

            for scenario_name, scenario in self.stress_scenarios.items():
                # Calculate stress loss based on scenario parameters
                equity_shock = scenario.get("equity_shock", 0.0)
                rate_shock = scenario.get("rate_shock", 0.0)

                # Simplified stress loss calculation
                # In production, would calculate based on position sensitivities
                stress_loss = abs(
                    total_value * Decimal(str(equity_shock * 0.7 + rate_shock * 0.3))
                )

                stress_results[scenario_name] = stress_loss

            return stress_results

        except Exception as e:
            logger.error(f"Failed to run stress tests: {str(e)}")
            return {"baseline_stress": total_value * Decimal("0.1")}

    async def _calculate_performance_ratios(
        self, portfolio: Portfolio, positions: List[Position]
    ) -> Dict[str, float]:
        """Calculate risk-adjusted performance ratios."""
        try:
            # Simplified calculations
            # In production, would use actual historical returns

            # Mock data for demonstration
            return {
                "sharpe_ratio": 1.2,
                "sortino_ratio": 1.5,
                "calmar_ratio": 1.8,
                "max_drawdown": 0.08,
            }

        except Exception as e:
            logger.error(f"Failed to calculate performance ratios: {str(e)}")
            return {}

    async def _determine_overall_risk(
        self,
        var_results: Dict[str, Decimal],
        es_results: Dict[str, Decimal],
        concentration: Dict[str, float],
        liquidity: Dict[str, float],
    ) -> Tuple[float, RiskLevel]:
        """Determine overall risk score and level."""
        try:
            # Calculate component scores (0-100, higher = riskier)
            var_score = self._calculate_var_score(var_results["historical_99"])
            es_score = self._calculate_es_score(es_results["es_99"])
            concentration_score = concentration["herfindahl"] * 100
            liquidity_score = (1 - liquidity["score"]) * 100

            # Weighted average
            weights = {
                "var": 0.35,
                "es": 0.25,
                "concentration": 0.25,
                "liquidity": 0.15,
            }
            overall_score = (
                var_score * weights["var"]
                + es_score * weights["es"]
                + concentration_score * weights["concentration"]
                + liquidity_score * weights["liquidity"]
            )

            # Determine risk level
            if overall_score < 25:
                risk_level = RiskLevel.LOW
            elif overall_score < 50:
                risk_level = RiskLevel.MEDIUM
            elif overall_score < 75:
                risk_level = RiskLevel.HIGH
            else:
                risk_level = RiskLevel.EXTREME

            return float(overall_score), risk_level

        except Exception as e:
            logger.error(f"Failed to determine overall risk: {str(e)}")
            return 50.0, RiskLevel.MEDIUM

    def _calculate_var_score(self, var_99: Decimal) -> float:
        """Calculate VaR component score."""
        # Convert VaR to percentage of portfolio
        # Higher VaR percentage = higher risk score
        var_pct = float(var_99) / 1000000  # Assuming $1M portfolio for scaling
        return min(var_pct * 100, 100.0)

    def _calculate_es_score(self, es_99: Decimal) -> float:
        """Calculate Expected Shortfall component score."""
        # Similar to VaR scoring
        es_pct = float(es_99) / 1000000
        return min(es_pct * 120, 100.0)  # ES is typically 20-30% higher than VaR

    async def _generate_risk_insights(
        self,
        var_results: Dict[str, Decimal],
        position_risks: List[PositionRisk],
        concentration: Dict[str, float],
        stress_results: Dict[str, Decimal],
    ) -> Tuple[List[str], List[str]]:
        """Generate risk warnings and recommendations."""
        warnings = []
        recommendations = []

        try:
            # Check VaR levels
            var_99 = var_results.get("historical_99", Decimal("0.0"))
            if float(var_99) > 100000:  # > $100k VaR
                warnings.append(f"High 99% VaR: ${float(var_99):,.0f}")
                recommendations.append("Consider reducing portfolio risk exposure")

            # Check concentration
            if concentration["herfindahl"] > 0.25:  # HHI > 0.25
                warnings.append(
                    f"High portfolio concentration (HHI: {concentration['herfindahl']:.3f})"
                )
                recommendations.append("Diversify portfolio across more positions")

            if concentration["top_3_concentration"] > 0.5:  # Top 3 > 50%
                warnings.append(
                    f"Top 3 positions comprise {concentration['top_3_concentration']:.1%} of portfolio"
                )
                recommendations.append("Reduce exposure to largest positions")

            # Check individual position risks
            for pos_risk in position_risks:
                if pos_risk.concentration_risk > 0.1:  # > 10% concentration
                    warnings.append(
                        f"High concentration in {pos_risk.symbol}: {pos_risk.concentration_risk:.1%}"
                    )

                if pos_risk.liquidity_risk == "high":
                    warnings.append(f"Liquidity risk in {pos_risk.symbol}")
                    recommendations.append(
                        f"Consider reducing position size in {pos_risk.symbol}"
                    )

            # Check stress test results
            for scenario, loss in stress_results.items():
                loss_pct = float(loss) / 1000000  # Assuming $1M portfolio
                if loss_pct > 0.2:  # > 20% loss
                    warnings.append(
                        f"Severe loss in {scenario} scenario: {loss_pct:.1%}"
                    )
                    recommendations.append(f"Hedge against {scenario} risk factors")

            # Add general recommendations if no specific issues
            if not warnings:
                recommendations.append("Portfolio risk profile appears acceptable")
                recommendations.append("Continue monitoring risk metrics daily")

            return warnings, recommendations

        except Exception as e:
            logger.error(f"Failed to generate risk insights: {str(e)}")
            return ["Error generating risk insights"], [
                "Review risk assessment manually"
            ]

    # Tool methods for Pydantic AI
    async def calculate_var(
        self,
        portfolio_id: str,
        positions: List[Dict[str, Any]],
        confidence_level: float = 0.95,
    ) -> Dict[str, Any]:
        """Tool: Calculate Value at Risk for a portfolio."""
        # Convert positions to Position objects
        position_objs = []
        for pos_data in positions:
            position = Position(**pos_data)
            position_objs.append(position)

        # Create portfolio object
        portfolio = Portfolio(
            portfolio_id=portfolio_id,
            name="Temporary Portfolio",
            account_id="temp",
            total_value=sum(p.market_value for p in position_objs),
        )

        # Run risk assessment
        assessment = await self.assess_portfolio_risk(portfolio, position_objs)

        # Extract VaR results
        var_key = f"historical_{int(confidence_level * 100)}"
        var_value = getattr(assessment, var_key, Decimal("0.0"))

        return {
            "portfolio_id": portfolio_id,
            "confidence_level": confidence_level,
            "var_amount": float(var_value),
            "var_percentage": float(var_value / portfolio.total_value)
            if portfolio.total_value > 0
            else 0.0,
            "assessment_summary": f"VaR at {confidence_level:.0%} confidence: ${float(var_value):,.2f}",
        }

    async def stress_test_portfolio(
        self,
        portfolio_id: str,
        positions: List[Dict[str, Any]],
        scenario: str = "2008_financial_crisis",
    ) -> Dict[str, Any]:
        """Tool: Stress test portfolio against a specific scenario."""
        # Similar to calculate_var but focused on stress testing
        position_objs = []
        for pos_data in positions:
            position = Position(**pos_data)
            position_objs.append(position)

        portfolio = Portfolio(
            portfolio_id=portfolio_id,
            name="Temporary Portfolio",
            account_id="temp",
            total_value=sum(p.market_value for p in position_objs),
        )

        assessment = await self.assess_portfolio_risk(portfolio, position_objs)

        stress_loss = assessment.stress_test_losses.get(scenario, Decimal("0.0"))

        return {
            "portfolio_id": portfolio_id,
            "scenario": scenario,
            "estimated_loss": float(stress_loss),
            "loss_percentage": float(stress_loss / portfolio.total_value)
            if portfolio.total_value > 0
            else 0.0,
            "scenario_description": self.stress_scenarios.get(scenario, {}).get(
                "name", scenario
            ),
        }

    async def assess_position_risk(
        self, position: Dict[str, Any], portfolio_context: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Tool: Assess risk for a single position."""
        position_obj = Position(**position)

        # Simplified position risk assessment
        liquidity_risk = self._assess_position_liquidity(position_obj)
        stop_loss_adequacy = self._assess_stop_loss_adequacy(position_obj)

        # Calculate position-level metrics
        position_value = float(position_obj.market_value)

        # Simplified risk metrics
        position_var = position_value * 0.05  # 5% VaR estimate
        expected_shortfall = position_value * 0.075  # 7.5% ES estimate

        return {
            "position_id": position_obj.position_id,
            "symbol": position_obj.symbol,
            "liquidity_risk": liquidity_risk,
            "stop_loss_adequacy": stop_loss_adequacy,
            "estimated_var": position_var,
            "estimated_expected_shortfall": expected_shortfall,
            "risk_assessment": f"Position risk: {liquidity_risk} liquidity, {stop_loss_adequacy} stop loss",
        }

    async def calculate_optimal_position_size(
        self, symbol: str, portfolio_value: float, risk_per_trade: float = 0.02
    ) -> Dict[str, Any]:
        """Tool: Calculate optimal position size using Kelly Criterion or risk-based sizing."""
        try:
            # Get volatility data
            bars = await self.market_data_feed.get_historical_data(symbol, "1d", 20)

            if len(bars) < 10:
                return {
                    "symbol": symbol,
                    "error": "Insufficient data for position sizing",
                    "recommended_size": portfolio_value * risk_per_trade,
                }

            # Calculate volatility
            closes = [float(bar.close) for bar in bars]
            returns = np.diff(closes) / closes[:-1]
            volatility = np.std(returns) * np.sqrt(252)  # Annualized

            # Calculate average true range for stop loss sizing
            highs = [float(bar.high) for bar in bars]
            lows = [float(bar.low) for bar in bars]

            tr = []
            for i in range(1, len(closes)):
                tr.append(
                    max(
                        highs[i] - lows[i],
                        abs(highs[i] - closes[i - 1]),
                        abs(lows[i] - closes[i - 1]),
                    )
                )

            atr = np.mean(tr) if tr else closes[-1] * 0.02

            # Kelly Criterion (simplified)
            # Assuming 55% win rate and 1:1.5 risk-reward
            win_rate = 0.55
            avg_win = 0.015  # 1.5%
            avg_loss = 0.01  # 1.0%

            kelly_fraction = win_rate - (1 - win_rate) / (avg_win / avg_loss)
            kelly_fraction = max(0.0, min(kelly_fraction, 0.25))  # Cap at 25%

            # Risk-based sizing
            risk_amount = portfolio_value * risk_per_trade
            position_size_by_risk = risk_amount / (atr * 2)  # 2 ATR stop

            # Volatility-based sizing
            position_size_by_vol = (
                portfolio_value * 0.1 / volatility
            )  # 10% portfolio volatility target

            # Conservative sizing (minimum of all methods)
            current_price = closes[-1]
            conservative_size = min(
                portfolio_value * kelly_fraction / current_price,
                position_size_by_risk,
                position_size_by_vol,
            )

            return {
                "symbol": symbol,
                "current_price": current_price,
                "volatility": volatility,
                "average_true_range": atr,
                "kelly_fraction": kelly_fraction,
                "risk_based_size": position_size_by_risk,
                "volatility_based_size": position_size_by_vol,
                "recommended_shares": conservative_size,
                "recommended_value": conservative_size * current_price,
                "position_size_percentage": (conservative_size * current_price)
                / portfolio_value,
                "stop_loss_distance": atr * 2,
                "take_profit_distance": atr * 3,
            }

        except Exception as e:
            logger.error(f"Failed to calculate optimal position size: {str(e)}")
            return {
                "symbol": symbol,
                "error": str(e),
                "recommended_size": portfolio_value * risk_per_trade,
            }

    async def generate_risk_report(
        self, portfolio_id: str, positions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Tool: Generate comprehensive risk report."""
        position_objs = []
        for pos_data in positions:
            position = Position(**pos_data)
            position_objs.append(position)

        portfolio = Portfolio(
            portfolio_id=portfolio_id,
            name="Risk Report Portfolio",
            account_id="risk_report",
            total_value=sum(p.market_value for p in position_objs),
        )

        assessment = await self.assess_portfolio_risk(portfolio, position_objs)

        return {
            "portfolio_id": portfolio_id,
            "risk_report": assessment.dict(),
            "executive_summary": self._generate_executive_summary(assessment),
            "key_risk_indicators": self._extract_key_risk_indicators(assessment),
        }

    def _generate_executive_summary(self, assessment: PortfolioRiskAssessment) -> str:
        """Generate executive summary from risk assessment."""
        summary = f"""
        PORTFOLIO RISK ASSESSMENT SUMMARY
        =================================
        
        Portfolio ID: {assessment.portfolio_id}
        Assessment Date: {assessment.timestamp.strftime('%Y-%m-%d %H:%M:%S')}
        
        OVERALL RISK: {assessment.risk_level.value.upper()} (Score: {assessment.overall_risk_score:.1f}/100)
        
        KEY METRICS:
        - 99% Value at Risk: ${float(assessment.historical_var_99):,.2f}
        - Expected Shortfall (99%): ${float(assessment.expected_shortfall_99):,.2f}
        - Portfolio Leverage: {assessment.leverage:.2f}x
        - Concentration (HHI): {assessment.herfindahl_index:.3f}
        - Liquidation Time: {assessment.liquidation_time_days:.1f} days
        
        TOP RISK CONCERNS:
        {chr(10).join(f'  • {warning}' for warning in assessment.risk_warnings[:3])}
        
        KEY RECOMMENDATIONS:
        {chr(10).join(f'  • {rec}' for rec in assessment.recommendations[:3])}
        
        Next review recommended in 24 hours.
        """

        return summary

    def _extract_key_risk_indicators(
        self, assessment: PortfolioRiskAssessment
    ) -> Dict[str, Any]:
        """Extract key risk indicators for monitoring."""
        return {
            "var_99": float(assessment.historical_var_99),
            "expected_shortfall_99": float(assessment.expected_shortfall_99),
            "leverage": assessment.leverage,
            "concentration_hhi": assessment.herfindahl_index,
            "liquidity_score": assessment.portfolio_liquidity_score,
            "risk_level": assessment.risk_level.value,
            "stress_test_max_loss": max(
                [float(loss) for loss in assessment.stress_test_losses.values()]
            )
            if assessment.stress_test_losses
            else 0.0,
        }

    async def get_performance_metrics(self) -> Dict[str, Any]:
        """Get agent performance metrics."""
        base_metrics = await super().get_status()

        # Add risk assessment specific metrics
        risk_metrics = {
            "assessments_completed": len(self.assessment_cache),
            "avg_assessment_time_ms": self.metrics.get("avg_execution_time_ms", 0),
            "cache_hit_rate": len(self.assessment_cache)
            / max(self.metrics["total_tasks"], 1),
            "scenarios_available": len(self.stress_scenarios),
            "recent_assessments": [
                {
                    "portfolio_id": k.split("_")[0],
                    "risk_level": v.risk_level.value,
                    "timestamp": v.timestamp.isoformat(),
                }
                for k, v in list(self.assessment_cache.items())[
                    -5:
                ]  # Last 5 assessments
            ],
        }

        return {**base_metrics, "risk_metrics": risk_metrics}
