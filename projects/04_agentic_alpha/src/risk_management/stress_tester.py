"""
Advanced Stress Testing Engine for Multi-Agent Trading System
Implements historical scenario analysis, Monte Carlo simulation, and extreme event testing.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from pydantic import BaseModel, Field, validator
import warnings

warnings.filterwarnings("ignore")
from scipy import stats
import json


class StressTestScenario(str, Enum):
    """Stress test scenarios"""

    MARKET_CRASH_2008 = "2008_financial_crisis"
    COVID_CRASH = "covid_19_crash"
    DOTCOM_BUBBLE = "dotcom_bubble_burst"
    FLASH_CRASH = "flash_crash_2010"
    INTEREST_RATE_SHOCK = "interest_rate_shock"
    LIQUIDITY_CRISIS = "liquidity_crisis"
    CORRELATION_BREAKDOWN = "correlation_breakdown"
    CUSTOM_SCENARIO = "custom_scenario"


class StressTestResult(BaseModel):
    """Stress test results"""

    scenario: StressTestScenario
    portfolio_value_before: float
    portfolio_value_after: float
    loss_amount: float
    loss_percentage: float
    var_breach: bool
    var_breach_amount: float
    liquid_asset_ratio: float
    margin_call_risk: bool
    recovery_period_days: Optional[int] = None
    worst_day_loss: float
    peak_to_trough: float
    stress_test_time: datetime = Field(default_factory=datetime.now)
    additional_metrics: Dict[str, Any] = Field(default_factory=dict)


class ScenarioParameters(BaseModel):
    """Parameters for stress test scenarios"""

    scenario: StressTestScenario
    equity_drop: float = Field(ge=0.0, le=1.0)  # 0-100%
    duration_days: int = Field(ge=1, le=365)
    volatility_spike: float = Field(ge=1.0, le=10.0)  # Multiplier
    correlation_change: Optional[Dict[str, float]] = None
    liquidity_reduction: float = Field(default=0.5, ge=0.0, le=1.0)
    funding_cost_increase: float = Field(default=0.02, ge=0.0, le=0.2)


@dataclass
class PortfolioComposition:
    """Portfolio composition for stress testing"""

    assets: Dict[str, float]  # symbol -> weight
    asset_classes: Dict[str, float]  # class -> weight
    regions: Dict[str, float]  # region -> weight
    liquidity_profile: Dict[str, float]  # symbol -> liquidity score
    leverage: float = 1.0
    hedge_ratio: float = 0.0


class ScenarioAnalyzer:
    """Historical scenario analyzer"""

    def __init__(self):
        self.scenario_data = self._load_scenario_data()

    def _load_scenario_data(self) -> Dict[StressTestScenario, Dict[str, Any]]:
        """Load historical scenario data"""
        return {
            StressTestScenario.MARKET_CRASH_2008: {
                "equity_drop": 0.57,  # S&P 500 dropped 57% from peak to trough
                "duration": 517,  # Days from peak to trough
                "volatility_spike": 4.5,  # VIX peaked at 80
                "correlation_increase": 0.8,  # Correlation increased dramatically
                "recovery_period": 1461,  # ~4 years to recover
                "liquidity_reduction": 0.7,  # 70% liquidity reduction
                "description": "Global Financial Crisis 2007-2009",
            },
            StressTestScenario.COVID_CRASH: {
                "equity_drop": 0.34,  # S&P 500 dropped 34%
                "duration": 33,  # Fastest bear market in history
                "volatility_spike": 3.8,  # VIX peaked at 82
                "correlation_increase": 0.7,
                "recovery_period": 152,  # ~5 months to recover
                "liquidity_reduction": 0.6,
                "description": "COVID-19 Market Crash 2020",
            },
            StressTestScenario.DOTCOM_BUBBLE: {
                "equity_drop": 0.49,  # NASDAQ dropped 49%
                "duration": 929,  # ~2.5 years
                "volatility_spike": 3.2,
                "correlation_increase": 0.6,
                "recovery_period": 1825,  # ~5 years
                "liquidity_reduction": 0.5,
                "description": "Dot-com Bubble Burst 2000-2002",
            },
            StressTestScenario.FLASH_CRASH: {
                "equity_drop": 0.09,  # 9% intraday drop
                "duration": 0.042,  # 1 hour in trading days
                "volatility_spike": 10.0,  # Extreme intraday volatility
                "correlation_increase": 0.9,  # Everything correlated down
                "recovery_period": 0.083,  # 2 hours
                "liquidity_reduction": 0.9,  # 90% liquidity disappeared
                "description": "Flash Crash May 6, 2010",
            },
        }

    def apply_scenario(
        self,
        portfolio: PortfolioComposition,
        scenario: StressTestScenario,
        market_data: Optional[pd.DataFrame] = None,
    ) -> StressTestResult:
        """
        Apply historical scenario to portfolio

        Args:
            portfolio: Portfolio composition
            scenario: Stress test scenario
            market_data: Current market data for calibration

        Returns:
            Stress test results
        """
        scenario_params = self.scenario_data.get(scenario)
        if not scenario_params:
            raise ValueError(f"No data for scenario: {scenario}")

        # Calculate base portfolio value (simulated)
        portfolio_value = 1_000_000  # Base value for calculation

        # Apply scenario impacts
        # 1. Equity drop impact
        equity_assets = {
            k: v for k, v in portfolio.assets.items() if self._is_equity_asset(k)
        }
        equity_weight = sum(equity_assets.values())
        equity_drop_impact = (
            portfolio_value * equity_weight * scenario_params["equity_drop"]
        )

        # 2. Volatility impact on options and derivatives
        volatility_impact = self._calculate_volatility_impact(
            portfolio, scenario_params["volatility_spike"], portfolio_value
        )

        # 3. Correlation impact (diversification breakdown)
        correlation_impact = self._calculate_correlation_impact(
            portfolio, scenario_params["correlation_increase"], portfolio_value
        )

        # 4. Liquidity impact
        liquidity_impact = self._calculate_liquidity_impact(
            portfolio, scenario_params["liquidity_reduction"], portfolio_value
        )

        # 5. Leverage impact (if applicable)
        leverage_impact = 0
        if portfolio.leverage > 1.0:
            leverage_impact = (
                portfolio_value
                * (portfolio.leverage - 1)
                * scenario_params["equity_drop"]
            )

        # Calculate total impact
        total_impact = (
            equity_drop_impact
            + volatility_impact
            + correlation_impact
            + liquidity_impact
            + leverage_impact
        )

        # Calculate portfolio value after stress
        portfolio_value_after = max(0, portfolio_value - total_impact)
        loss_percentage = total_impact / portfolio_value

        # Check VaR breach (assuming 95% VaR of 5%)
        var_95 = portfolio_value * 0.05
        var_breach = total_impact > var_95
        var_breach_amount = max(0, total_impact - var_95)

        # Calculate liquid asset ratio
        liquid_assets = sum(
            weight
            for asset, weight in portfolio.assets.items()
            if portfolio.liquidity_profile.get(asset, 1.0) > 0.7
        )
        liquid_asset_ratio = liquid_assets / sum(portfolio.assets.values())

        # Margin call risk (if leverage > 1.5 and loss > 20%)
        margin_call_risk = (
            portfolio.leverage > 1.5 and loss_percentage > 0.2 / portfolio.leverage
        )

        return StressTestResult(
            scenario=scenario,
            portfolio_value_before=portfolio_value,
            portfolio_value_after=portfolio_value_after,
            loss_amount=total_impact,
            loss_percentage=loss_percentage,
            var_breach=var_breach,
            var_breach_amount=var_breach_amount,
            liquid_asset_ratio=liquid_asset_ratio,
            margin_call_risk=margin_call_risk,
            recovery_period_days=scenario_params.get("recovery_period"),
            worst_day_loss=scenario_params["equity_drop"]
            * 1.5,  # Conservative estimate
            peak_to_trough=scenario_params["equity_drop"],
            additional_metrics={
                "equity_impact": equity_drop_impact,
                "volatility_impact": volatility_impact,
                "correlation_impact": correlation_impact,
                "liquidity_impact": liquidity_impact,
                "leverage_impact": leverage_impact,
                "scenario_duration": scenario_params["duration"],
            },
        )

    def _is_equity_asset(self, asset: str) -> bool:
        """Check if asset is equity-like"""
        equity_keywords = ["stock", "equity", "share", "ETF", "SPY", "QQQ", "IWM"]
        return any(keyword.lower() in asset.lower() for keyword in equity_keywords)

    def _calculate_volatility_impact(
        self,
        portfolio: PortfolioComposition,
        volatility_spike: float,
        portfolio_value: float,
    ) -> float:
        """Calculate impact of volatility spike"""
        # Simplified calculation
        # In production, would use option greeks and volatility surfaces
        impact = 0
        for asset, weight in portfolio.assets.items():
            # Assume some assets are volatility-sensitive
            if any(x in asset.lower() for x in ["option", "vix", "volatility"]):
                impact += portfolio_value * weight * (volatility_spike - 1) * 0.1

        return impact

    def _calculate_correlation_impact(
        self,
        portfolio: PortfolioComposition,
        correlation_increase: float,
        portfolio_value: float,
    ) -> float:
        """Calculate impact of correlation breakdown"""
        # Diversification benefit loss
        # More correlated assets = less diversification benefit
        asset_count = len(portfolio.assets)
        if asset_count <= 1:
            return 0

        # Base diversification benefit (simplified)
        diversification_benefit = 1 - (1 / np.sqrt(asset_count))

        # Reduced benefit due to increased correlation
        reduced_benefit = diversification_benefit * (1 - correlation_increase)

        # Impact is loss of diversification benefit
        impact = portfolio_value * reduced_benefit * 0.1  # 10% of benefit as impact

        return max(0, impact)

    def _calculate_liquidity_impact(
        self,
        portfolio: PortfolioComposition,
        liquidity_reduction: float,
        portfolio_value: float,
    ) -> float:
        """Calculate impact of liquidity reduction"""
        impact = 0
        for asset, weight in portfolio.assets.items():
            liquidity = portfolio.liquidity_profile.get(asset, 1.0)
            if liquidity < 0.3:  # Illiquid assets
                # Illiquid assets suffer more during liquidity crises
                impact += portfolio_value * weight * liquidity_reduction * 0.15

        return impact

    def create_custom_scenario(
        self,
        equity_drop: float,
        duration_days: int,
        volatility_spike: float,
        correlation_change: float = 0.8,
        liquidity_reduction: float = 0.5,
    ) -> Dict[str, Any]:
        """Create custom stress test scenario"""
        return {
            "equity_drop": equity_drop,
            "duration": duration_days,
            "volatility_spike": volatility_spike,
            "correlation_increase": correlation_change,
            "recovery_period": duration_days * 3,  # Estimate recovery
            "liquidity_reduction": liquidity_reduction,
            "description": f"Custom scenario: {equity_drop*100:.1f}% drop over {duration_days} days",
        }


class MonteCarloSimulator:
    """Monte Carlo simulation for stress testing"""

    def __init__(self, n_simulations: int = 10000, time_horizon: int = 252):
        """
        Args:
            n_simulations: Number of Monte Carlo simulations
            time_horizon: Time horizon in trading days
        """
        self.n_simulations = n_simulations
        self.time_horizon = time_horizon

    def simulate_portfolio_returns(
        self,
        portfolio: PortfolioComposition,
        asset_returns: pd.DataFrame,
        correlation_matrix: pd.DataFrame,
        include_extreme_events: bool = True,
    ) -> pd.DataFrame:
        """
        Simulate portfolio returns using Monte Carlo

        Args:
            portfolio: Portfolio composition
            asset_returns: Historical returns for each asset
            correlation_matrix: Correlation matrix
            include_extreme_events: Include fat tails and extreme events

        Returns:
            DataFrame of simulated portfolio returns
        """
        n_assets = len(portfolio.assets)
        asset_names = list(portfolio.assets.keys())
        weights = np.array([portfolio.assets[asset] for asset in asset_names])

        # Calculate statistics from historical data
        means = asset_returns.mean().values
        cov_matrix = asset_returns.cov().values

        if include_extreme_events:
            # Use t-distribution for fat tails
            df = 3  # Degrees of freedom for t-distribution (lower = fatter tails)
            returns_simulated = np.zeros((self.n_simulations, self.time_horizon))

            for i in range(self.n_simulations):
                # Simulate correlated t-distributed returns
                correlated_normal = np.random.multivariate_normal(
                    np.zeros(n_assets), correlation_matrix.values, self.time_horizon
                )

                # Convert to t-distribution
                chi2 = np.random.chisquare(df, (self.time_horizon, n_assets))
                t_returns = correlated_normal / np.sqrt(chi2 / df)

                # Scale by volatility and add mean
                scaled_returns = t_returns * asset_returns.std().values + means

                # Calculate portfolio returns
                portfolio_returns = scaled_returns @ weights
                returns_simulated[i] = portfolio_returns
        else:
            # Use normal distribution
            returns_simulated = np.zeros((self.n_simulations, self.time_horizon))

            for i in range(self.n_simulations):
                # Simulate correlated normal returns
                simulated = np.random.multivariate_normal(
                    means, cov_matrix, self.time_horizon
                )

                # Calculate portfolio returns
                portfolio_returns = simulated @ weights
                returns_simulated[i] = portfolio_returns

        # Convert to DataFrame
        return pd.DataFrame(returns_simulated)

    def analyze_simulation_results(
        self, simulated_returns: pd.DataFrame, initial_portfolio_value: float
    ) -> Dict[str, Any]:
        """
        Analyze Monte Carlo simulation results

        Args:
            simulated_returns: Simulated portfolio returns
            initial_portfolio_value: Initial portfolio value

        Returns:
            Analysis results
        """
        # Calculate terminal values for each simulation
        terminal_values = initial_portfolio_value * (1 + simulated_returns).prod(axis=1)

        # Calculate statistics
        mean_terminal_value = terminal_values.mean()
        median_terminal_value = terminal_values.median()
        std_terminal_value = terminal_values.std()

        # Calculate percentiles
        percentiles = {
            "p5": np.percentile(terminal_values, 5),
            "p25": np.percentile(terminal_values, 25),
            "p50": np.percentile(terminal_values, 50),
            "p75": np.percentile(terminal_values, 75),
            "p95": np.percentile(terminal_values, 95),
            "p99": np.percentile(terminal_values, 99),
            "p99_5": np.percentile(terminal_values, 99.5),
            "p99_9": np.percentile(terminal_values, 99.9),
        }

        # Calculate probability of loss
        probability_loss = (terminal_values < initial_portfolio_value).mean()

        # Calculate expected shortfall (CVaR) at 95%
        var_95 = np.percentile(terminal_values, 5)
        cvar_95 = terminal_values[terminal_values <= var_95].mean()

        # Calculate maximum drawdown distribution
        max_drawdowns = []
        for i in range(len(simulated_returns)):
            cumulative = (1 + simulated_returns.iloc[i]).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            max_drawdowns.append(drawdown.min())

        avg_max_drawdown = np.mean(max_drawdowns)

        return {
            "initial_value": initial_portfolio_value,
            "mean_terminal_value": mean_terminal_value,
            "median_terminal_value": median_terminal_value,
            "std_terminal_value": std_terminal_value,
            "percentiles": percentiles,
            "probability_of_loss": probability_loss,
            "var_95": var_95,
            "cvar_95": cvar_95,
            "expected_return": (mean_terminal_value / initial_portfolio_value - 1),
            "sharpe_ratio": (mean_terminal_value - initial_portfolio_value)
            / std_terminal_value,
            "average_max_drawdown": avg_max_drawdown,
            "worst_case_scenario": (
                percentiles["p1"] if "p1" in percentiles else percentiles["p5"]
            ),
            "best_case_scenario": (
                percentiles["p99"] if "p99" in percentiles else percentiles["p95"]
            ),
        }

    def stress_test_with_monte_carlo(
        self,
        portfolio: PortfolioComposition,
        asset_returns: pd.DataFrame,
        stress_scenario: Dict[str, Any],
        initial_value: float = 1_000_000,
    ) -> Dict[str, Any]:
        """
        Run Monte Carlo stress test with specific scenario parameters

        Args:
            portfolio: Portfolio composition
            asset_returns: Historical returns
            stress_scenario: Scenario parameters
            initial_value: Initial portfolio value

        Returns:
            Stress test results
        """
        # Adjust returns based on stress scenario
        adjusted_returns = self._adjust_returns_for_scenario(
            asset_returns, stress_scenario
        )

        # Run simulation with adjusted returns
        simulated = self.simulate_portfolio_returns(
            portfolio, adjusted_returns, asset_returns.corr()
        )

        # Analyze results
        analysis = self.analyze_simulation_results(simulated, initial_value)

        # Add scenario-specific metrics
        analysis["scenario_name"] = stress_scenario.get("name", "custom_scenario")
        analysis["scenario_parameters"] = stress_scenario

        # Calculate stress metrics
        stress_metrics = {
            "loss_at_confidence": initial_value - analysis["percentiles"]["p99"],
            "recovery_probability": self._calculate_recovery_probability(
                simulated, initial_value
            ),
            "tail_risk_measure": analysis["cvar_95"] / initial_value,
        }

        analysis.update(stress_metrics)

        return analysis

    def _adjust_returns_for_scenario(
        self, returns: pd.DataFrame, scenario: Dict[str, Any]
    ) -> pd.DataFrame:
        """Adjust returns based on stress scenario parameters"""
        adjusted = returns.copy()

        # Apply equity drop (shift mean)
        if "equity_drop" in scenario:
            annual_drop = scenario["equity_drop"]
            daily_drop = (1 - annual_drop) ** (1 / 252) - 1
            adjusted = adjusted + daily_drop

        # Apply volatility spike
        if "volatility_spike" in scenario:
            adjusted = adjusted * scenario["volatility_spike"]

        # Apply correlation increase (simplified)
        if "correlation_increase" in scenario:
            # This would require more sophisticated adjustment
            pass

        return adjusted

    def _calculate_recovery_probability(
        self,
        simulated_returns: pd.DataFrame,
        initial_value: float,
        recovery_threshold: float = 0.9,
    ) -> float:
        """Calculate probability of recovering to threshold of initial value"""
        terminal_values = initial_value * (1 + simulated_returns).prod(axis=1)
        recovery_values = terminal_values[
            terminal_values >= initial_value * recovery_threshold
        ]

        if len(terminal_values) > 0:
            return len(recovery_values) / len(terminal_values)
        return 0.0


class StressTester:
    """Comprehensive stress testing engine"""

    def __init__(self):
        self.scenario_analyzer = ScenarioAnalyzer()
        self.monte_carlo = MonteCarloSimulator()
        self.results_history: List[StressTestResult] = []

    def run_comprehensive_stress_test(
        self,
        portfolio: PortfolioComposition,
        market_data: pd.DataFrame,
        initial_value: float = 1_000_000,
    ) -> Dict[str, Any]:
        """
        Run comprehensive stress test with multiple scenarios

        Args:
            portfolio: Portfolio composition
            market_data: Market data for all assets
            initial_value: Initial portfolio value

        Returns:
            Comprehensive stress test results
        """
        scenarios = [
            StressTestScenario.MARKET_CRASH_2008,
            StressTestScenario.COVID_CRASH,
            StressTestScenario.DOTCOM_BUBBLE,
            StressTestScenario.FLASH_CRASH,
        ]

        results = {}

        # Run historical scenario analysis
        historical_results = []
        for scenario in scenarios:
            result = self.scenario_analyzer.apply_scenario(
                portfolio, scenario, market_data
            )
            historical_results.append(result)
            results[f"historical_{scenario.value}"] = result.dict()

        # Run Monte Carlo stress test
        asset_returns = self._prepare_asset_returns(market_data, portfolio.assets)

        # Create stress scenario for Monte Carlo
        stress_scenario = {
            "name": "severe_stress",
            "equity_drop": 0.4,  # 40% drop
            "volatility_spike": 3.0,
            "correlation_increase": 0.8,
            "liquidity_reduction": 0.7,
        }

        mc_results = self.monte_carlo.stress_test_with_monte_carlo(
            portfolio, asset_returns, stress_scenario, initial_value
        )
        results["monte_carlo_stress"] = mc_results

        # Calculate composite stress score
        composite_score = self._calculate_composite_stress_score(
            historical_results, mc_results
        )
        results["composite_stress_score"] = composite_score

        # Generate recommendations
        recommendations = self._generate_stress_test_recommendations(
            historical_results, mc_results, portfolio
        )
        results["recommendations"] = recommendations

        # Store results
        self.results_history.extend(historical_results)

        return results

    def _prepare_asset_returns(
        self, market_data: pd.DataFrame, assets: Dict[str, float]
    ) -> pd.DataFrame:
        """Prepare asset returns for simulation"""
        returns_data = {}

        for asset in assets.keys():
            if asset in market_data.columns:
                # Calculate returns
                price_series = market_data[asset].dropna()
                if len(price_series) > 1:
                    returns = price_series.pct_change().dropna()
                    returns_data[asset] = returns

        return pd.DataFrame(returns_data)

    def _calculate_composite_stress_score(
        self, historical_results: List[StressTestResult], mc_results: Dict[str, Any]
    ) -> float:
        """Calculate composite stress score (0-100)"""
        scores = []

        # Historical scenario scores
        for result in historical_results:
            # Score based on loss percentage
            loss_score = min(result.loss_percentage * 200, 100)  # Scale to 100
            scores.append(loss_score)

        # Monte Carlo stress score
        if "probability_of_loss" in mc_results:
            mc_score = mc_results["probability_of_loss"] * 100
            scores.append(mc_score)

        if "average_max_drawdown" in mc_results:
            drawdown_score = abs(mc_results["average_max_drawdown"]) * 200
            scores.append(drawdown_score)

        if scores:
            return np.mean(scores)
        return 0.0

    def _generate_stress_test_recommendations(
        self,
        historical_results: List[StressTestResult],
        mc_results: Dict[str, Any],
        portfolio: PortfolioComposition,
    ) -> List[str]:
        """Generate recommendations based on stress test results"""
        recommendations = []

        # Analyze worst historical scenario
        worst_scenario = max(historical_results, key=lambda x: x.loss_percentage)

        if worst_scenario.loss_percentage > 0.3:
            recommendations.append(
                f"Portfolio vulnerable to {worst_scenario.scenario.value}: "
                f"{worst_scenario.loss_percentage:.1%} potential loss. "
                "Consider increasing hedges or reducing equity exposure."
            )

        # Check Monte Carlo results
        if mc_results.get("probability_of_loss", 0) > 0.4:
            recommendations.append(
                f"High probability of loss ({mc_results['probability_of_loss']:.1%}). "
                "Consider more conservative positioning."
            )

        # Check liquidity
        liquid_assets = sum(
            weight
            for asset, weight in portfolio.assets.items()
            if portfolio.liquidity_profile.get(asset, 1.0) > 0.7
        )
        if liquid_assets < 0.3:  # Less than 30% liquid
            recommendations.append(
                "Low liquidity portfolio. Increase liquid assets to at least 30% "
                "for stress scenario resilience."
            )

        # Check leverage
        if portfolio.leverage > 1.5:
            recommendations.append(
                f"High leverage ({portfolio.leverage:.1f}x) increases stress vulnerability. "
                "Consider deleveraging to below 1.5x."
            )

        # Check diversification
        if len(portfolio.assets) < 10:
            recommendations.append(
                f"Low diversification ({len(portfolio.assets)} assets). "
                "Consider increasing to at least 10 positions for better risk distribution."
            )

        # If no major issues found
        if not recommendations:
            recommendations.append(
                "Portfolio shows good stress resilience. Maintain current risk management practices."
            )

        return recommendations

    def generate_stress_test_report(
        self,
        portfolio: PortfolioComposition,
        market_data: pd.DataFrame,
        output_format: str = "json",
    ) -> Union[Dict[str, Any], str]:
        """
        Generate comprehensive stress test report

        Args:
            portfolio: Portfolio composition
            market_data: Market data
            output_format: Output format (json, html, text)

        Returns:
            Stress test report
        """
        # Run stress test
        results = self.run_comprehensive_stress_test(portfolio, market_data)

        # Calculate summary metrics
        historical_losses = [
            r.loss_percentage for r in self.results_history[-4:]  # Last 4 scenarios
        ]

        summary = {
            "report_date": datetime.now().isoformat(),
            "portfolio_summary": {
                "total_assets": len(portfolio.assets),
                "total_weight": sum(portfolio.assets.values()),
                "leverage": portfolio.leverage,
                "hedge_ratio": portfolio.hedge_ratio,
            },
            "stress_test_results": results,
            "summary_metrics": {
                "average_historical_loss": (
                    np.mean(historical_losses) if historical_losses else 0
                ),
                "maximum_historical_loss": (
                    max(historical_losses) if historical_losses else 0
                ),
                "composite_stress_score": results.get("composite_stress_score", 0),
                "risk_category": self._determine_risk_category(results),
            },
            "recommendations": results.get("recommendations", []),
        }

        if output_format == "json":
            return summary
        elif output_format == "html":
            return self._generate_html_report(summary)
        else:
            return str(summary)

    def _determine_risk_category(self, results: Dict[str, Any]) -> str:
        """Determine risk category based on stress test results"""
        stress_score = results.get("composite_stress_score", 0)

        if stress_score < 20:
            return "LOW_RISK"
        elif stress_score < 40:
            return "MODERATE_RISK"
        elif stress_score < 60:
            return "ELEVATED_RISK"
        elif stress_score < 80:
            return "HIGH_RISK"
        else:
            return "EXTREME_RISK"

    def _generate_html_report(self, summary: Dict[str, Any]) -> str:
        """Generate HTML stress test report"""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Stress Test Report - {summary['report_date']}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                .risk-low {{ color: green; }}
                .risk-moderate {{ color: orange; }}
                .risk-high {{ color: red; }}
                .recommendation {{ background-color: #fff8e1; padding: 10px; margin: 5px 0; border-left: 4px solid #ffc107; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Portfolio Stress Test Report</h1>
                <p>Generated: {summary['report_date']}</p>
            </div>
            
            <div class="section">
                <h2>Portfolio Summary</h2>
                <p>Total Assets: {summary['portfolio_summary']['total_assets']}</p>
                <p>Leverage: {summary['portfolio_summary']['leverage']:.2f}x</p>
            </div>
            
            <div class="section">
                <h2>Risk Assessment</h2>
                <p>Composite Stress Score: <strong>{summary['summary_metrics']['composite_stress_score']:.1f}/100</strong></p>
                <p>Risk Category: <span class="risk-{summary['summary_metrics']['risk_category'].lower().split('_')[0]}">
                    {summary['summary_metrics']['risk_category']}
                </span></p>
            </div>
            
            <div class="section">
                <h2>Recommendations</h2>
        """

        for rec in summary["recommendations"]:
            html += f'<div class="recommendation">{rec}</div>'

        html += """
            </div>
        </body>
        </html>
        """

        return html
