# src/agents/specialized_agents/portfolio_analyst.py
from typing import Dict, Any, List, Optional
import numpy as np
from scipy import stats
import pandas as pd
from datetime import datetime, timedelta

from ..base_agent import EnhancedBaseAgent
from ...models.portfolio_models import Portfolio, PortfolioMetrics, Position
from ...models.financial_models import AssetClass
from ...core.structured_outputs import PortfolioAnalysis


class PortfolioAnalystAgent(EnhancedBaseAgent):
    """Specialized agent for portfolio analysis"""

    def __init__(self, memory_manager=None):
        system_prompt = """
        You are a Senior Portfolio Manager with expertise in modern portfolio theory.
        You specialize in portfolio optimization, risk management, and performance analysis.
        
        Your responsibilities:
        1. Analyze portfolio composition and allocation
        2. Calculate risk metrics (Sharpe ratio, VaR, etc.)
        3. Provide rebalancing recommendations
        4. Optimize portfolios for given risk tolerance
        5. Assess performance against benchmarks
        
        You are known for your rigorous quantitative approach and focus on risk-adjusted returns.
        Always provide clear justifications for your recommendations with supporting calculations.
        """

        super().__init__(
            name="Portfolio Analyst",
            description="Specializes in portfolio optimization and risk management",
            capabilities=[
                "portfolio_analysis",
                "risk_assessment",
                "portfolio_optimization",
            ],
            system_prompt=system_prompt,
            model="gpt-4",
            temperature=0.0,  # Zero tolerance for errors in portfolio calculations
            memory_manager=memory_manager,
        )

    async def initialize(self) -> None:
        """Initialize portfolio analyst specific tools"""
        await super().initialize()

        # Register portfolio-specific tools
        portfolio_tools = {
            "analyze_portfolio": self.analyze_portfolio,
            "calculate_portfolio_metrics": self.calculate_portfolio_metrics,
            "optimize_portfolio": self.optimize_portfolio,
            "assess_portfolio_risk": self.assess_portfolio_risk,
            "generate_rebalancing_plan": self.generate_rebalancing_plan,
            "simulate_portfolio_scenarios": self.simulate_portfolio_scenarios,
        }

        for tool_name, tool_func in portfolio_tools.items():
            self.register_tool(tool_name, tool_func)

    async def analyze_portfolio(self, portfolio: Dict[str, Any]) -> Dict[str, Any]:
        """Comprehensive portfolio analysis"""
        try:
            # Validate portfolio
            portfolio_obj = Portfolio.model_validate(portfolio)

            # Calculate metrics
            metrics = await self.calculate_portfolio_metrics(portfolio_obj)

            # Analyze allocation
            allocation = await self._analyze_allocation(portfolio_obj)

            # Assess risk
            risk_assessment = await self.assess_portfolio_risk(portfolio_obj)

            # Generate recommendations
            recommendations = await self._generate_recommendations(
                portfolio_obj, metrics, allocation
            )

            # Create comprehensive analysis
            analysis = PortfolioAnalysis(
                portfolio_id=portfolio_obj.portfolio_id,
                analysis_date=datetime.now(),
                total_value=portfolio_obj.total_value,
                total_cost=portfolio_obj.total_cost,
                total_pnl=portfolio_obj.total_pnl,
                total_pnl_percentage=portfolio_obj.total_pnl_percentage,
                allocation_by_asset_class=portfolio_obj.get_allocation_by_asset_class(),
                allocation_by_sector=allocation.get("sector_allocation", {}),
                allocation_by_region=allocation.get("region_allocation", {}),
                portfolio_beta=risk_assessment.get("portfolio_beta", 1.0),
                portfolio_volatility=metrics.get("volatility", 0.0),
                sharpe_ratio=metrics.get("sharpe_ratio"),
                sortino_ratio=metrics.get("sortino_ratio"),
                value_at_risk_95=risk_assessment.get("var_95"),
                max_drawdown=metrics.get("max_drawdown"),
                total_return=metrics.get("total_return", 0.0),
                benchmark_comparison=metrics.get("benchmark_comparison", {}),
                top_holdings=allocation.get("top_holdings", []),
                worst_performers=metrics.get("worst_performers", []),
                best_performers=metrics.get("best_performers", []),
                rebalancing_suggestions=recommendations.get("rebalancing", []),
                risk_warnings=risk_assessment.get("warnings", []),
                opportunities=recommendations.get("opportunities", []),
            )

            return analysis.dict()

        except Exception as e:
            return {"error": f"Failed to analyze portfolio: {str(e)}"}

    async def calculate_portfolio_metrics(self, portfolio: Portfolio) -> Dict[str, Any]:
        """Calculate portfolio performance metrics"""
        try:
            # This is a simplified version - in production would use actual historical data

            metrics = {
                "total_return": portfolio.total_pnl_percentage,
                "daily_return": 0.0,  # Would calculate from daily data
                "weekly_return": 0.0,
                "monthly_return": 0.0,
                "ytd_return": 0.0,
                "volatility": 0.15,  # Assumed annualized volatility
                "sharpe_ratio": None,
                "sortino_ratio": None,
                "max_drawdown": 0.0,
                "value_at_risk_95": 0.0,
                "turnover_ratio": 0.0,
            }

            # Calculate Sharpe ratio if we have risk-free rate
            risk_free_rate = 0.02  # 2% assumed
            if metrics["volatility"] > 0:
                excess_return = (portfolio.total_pnl_percentage / 100) - risk_free_rate
                metrics["sharpe_ratio"] = excess_return / metrics["volatility"]

            # Identify best and worst performers
            positions_with_pnl = []
            for position in portfolio.positions:
                if position.unrealized_pnl_percentage != 0:
                    positions_with_pnl.append(
                        {
                            "symbol": position.symbol,
                            "pnl_percentage": position.unrealized_pnl_percentage,
                            "market_value": position.market_value,
                        }
                    )

            if positions_with_pnl:
                # Sort by performance
                sorted_positions = sorted(
                    positions_with_pnl, key=lambda x: x["pnl_percentage"], reverse=True
                )

                metrics["best_performers"] = sorted_positions[:3]
                metrics["worst_performers"] = sorted_positions[-3:]

            # Benchmark comparison (simplified)
            metrics["benchmark_comparison"] = {
                "sp500": 10.5,  # Assumed S&P 500 return
                "outperformance": portfolio.total_pnl_percentage - 10.5,
            }

            return metrics

        except Exception as e:
            return {"error": f"Failed to calculate metrics: {str(e)}"}

    async def optimize_portfolio(
        self,
        portfolio: Portfolio,
        target_return: Optional[float] = None,
        risk_tolerance: str = "medium",
    ) -> Dict[str, Any]:
        """Optimize portfolio allocation"""
        try:
            # Simplified optimization using Markowitz mean-variance optimization

            # Get current positions
            positions = portfolio.positions

            # Skip optimization if not enough positions
            if len(positions) < 2:
                return {
                    "warning": "Need at least 2 positions for optimization",
                    "current_allocation": portfolio.get_allocation_by_asset_class(),
                }

            # Define risk tolerance mapping
            risk_tolerance_map = {
                "low": {"target_volatility": 0.10, "max_position_weight": 0.20},
                "medium": {"target_volatility": 0.15, "max_position_weight": 0.30},
                "high": {"target_volatility": 0.20, "max_position_weight": 0.40},
            }

            tolerance_params = risk_tolerance_map.get(
                risk_tolerance, risk_tolerance_map["medium"]
            )

            # Calculate current weights
            total_value = portfolio.total_value
            if total_value == 0:
                return {"error": "Portfolio has zero value"}

            current_weights = {}
            for position in positions:
                weight = position.market_value / total_value
                current_weights[position.symbol] = weight

            # Generate optimization suggestions
            suggestions = []

            # Check for over-concentration
            max_weight = tolerance_params["max_position_weight"]
            for symbol, weight in current_weights.items():
                if weight > max_weight:
                    suggestions.append(
                        {
                            "action": "REDUCE",
                            "symbol": symbol,
                            "current_weight": weight * 100,
                            "target_weight": max_weight * 100,
                            "reason": f"Exceeds maximum position weight of {max_weight*100:.1f}%",
                        }
                    )

            # Check asset class diversification
            allocation = portfolio.get_allocation_by_asset_class()
            equity_weight = allocation.get("Equity", 0)

            target_equity_weight = {"low": 40, "medium": 60, "high": 80}.get(
                risk_tolerance, 60
            )

            if abs(equity_weight - target_equity_weight) > 10:
                action = (
                    "INCREASE" if equity_weight < target_equity_weight else "DECREASE"
                )
                suggestions.append(
                    {
                        "action": action,
                        "asset_class": "Equity",
                        "current_weight": equity_weight,
                        "target_weight": target_equity_weight,
                        "reason": f"Adjust to target allocation for {risk_tolerance} risk tolerance",
                    }
                )

            # Cash allocation recommendation
            cash_weight = allocation.get("Cash", 0)
            target_cash_weight = 5  # Always keep some cash

            if cash_weight < target_cash_weight:
                suggestions.append(
                    {
                        "action": "INCREASE",
                        "asset_class": "Cash",
                        "current_weight": cash_weight,
                        "target_weight": target_cash_weight,
                        "reason": "Maintain liquidity and dry powder",
                    }
                )

            return {
                "optimization_type": "risk_based",
                "risk_tolerance": risk_tolerance,
                "current_allocation": allocation,
                "target_volatility": tolerance_params["target_volatility"],
                "suggestions": suggestions,
                "estimated_improvement": "Better risk-adjusted returns through diversification",
            }

        except Exception as e:
            return {"error": f"Failed to optimize portfolio: {str(e)}"}

    async def assess_portfolio_risk(self, portfolio: Portfolio) -> Dict[str, Any]:
        """Assess portfolio risk"""
        try:
            # Calculate beta (simplified - would use actual market data)
            portfolio_beta = 1.0  # Assume market beta

            # Calculate Value at Risk (simplified)
            portfolio_value = portfolio.total_value
            volatility = 0.15  # Assumed annualized volatility
            var_95 = (
                portfolio_value * volatility * 1.645 / np.sqrt(252)
            )  # 1-day 95% VaR

            # Identify concentration risks
            warnings = []

            # Check single position concentration
            for position in portfolio.positions:
                weight = (
                    position.market_value / portfolio_value
                    if portfolio_value > 0
                    else 0
                )
                if weight > 0.20:
                    warnings.append(
                        f"High concentration in {position.symbol}: {weight*100:.1f}%"
                    )

            # Check sector concentration
            # This would require sector data for each position

            # Check liquidity risk
            cash_weight = (
                sum(
                    p.market_value
                    for p in portfolio.positions
                    if p.asset_class == AssetClass.CASH
                )
                / portfolio_value
            )
            if cash_weight < 0.05:
                warnings.append(
                    f"Low cash allocation: {cash_weight*100:.1f}% - may face liquidity issues"
                )

            return {
                "portfolio_beta": portfolio_beta,
                "var_95": var_95,
                "concentration_risk": len(warnings) > 0,
                "warnings": warnings,
                "risk_level": "medium",  # Would calculate based on metrics
                "stress_test_results": None,  # Would run stress tests
            }

        except Exception as e:
            return {"error": f"Failed to assess risk: {str(e)}"}

    async def generate_rebalancing_plan(
        self, portfolio: Portfolio, target_allocation: Dict[str, float]
    ) -> Dict[str, Any]:
        """Generate rebalancing plan"""
        try:
            current_allocation = portfolio.get_allocation_by_asset_class()

            # Calculate needed changes
            changes = []
            total_value = portfolio.total_value

            for asset_class, target_weight in target_allocation.items():
                current_weight = current_allocation.get(asset_class, 0)
                weight_diff = target_weight - current_weight

                if abs(weight_diff) > 1:  # Only rebalance if difference > 1%
                    value_change = total_value * weight_diff / 100

                    changes.append(
                        {
                            "asset_class": asset_class,
                            "current_weight": current_weight,
                            "target_weight": target_weight,
                            "weight_diff": weight_diff,
                            "value_change": value_change,
                            "action": "BUY" if weight_diff > 0 else "SELL",
                        }
                    )

            # Calculate transaction costs (simplified)
            total_transaction_cost = sum(
                abs(c["value_change"]) * 0.001 for c in changes
            )  # 0.1% fee

            # Determine if rebalancing is worthwhile
            rebalancing_benefit = self._estimate_rebalancing_benefit(changes)

            return {
                "current_allocation": current_allocation,
                "target_allocation": target_allocation,
                "required_changes": changes,
                "total_transaction_cost": total_transaction_cost,
                "rebalancing_benefit": rebalancing_benefit,
                "recommendation": (
                    "Rebalance"
                    if rebalancing_benefit > total_transaction_cost * 2
                    else "Hold"
                ),
                "execution_strategy": "Execute over 3 trading days to minimize market impact",
            }

        except Exception as e:
            return {"error": f"Failed to generate rebalancing plan: {str(e)}"}

    def _estimate_rebalancing_benefit(self, changes: List[Dict[str, Any]]) -> float:
        """Estimate benefit from rebalancing"""
        # Simplified estimation
        benefit = 0
        for change in changes:
            # Benefit from moving to target allocation
            # Assuming mean reversion benefits
            benefit += abs(change["weight_diff"]) * 0.5  # 0.5% benefit per % rebalanced

        return benefit

    async def simulate_portfolio_scenarios(
        self, portfolio: Portfolio, scenarios: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Simulate portfolio performance under different scenarios"""
        try:
            simulation_results = []

            for scenario in scenarios:
                scenario_name = scenario.get("name", "Unnamed Scenario")
                market_change = scenario.get("market_change", 0)  # Percentage
                volatility_change = scenario.get("volatility_change", 0)  # Percentage

                # Calculate scenario impact
                current_value = portfolio.total_value

                # Simplified impact calculation
                # In production, would use proper Monte Carlo simulation
                portfolio_beta = 1.0  # Would calculate actual beta
                scenario_impact = current_value * (market_change / 100) * portfolio_beta

                # Add volatility impact
                if volatility_change > 0:
                    # Higher volatility reduces Sharpe ratio
                    sharpe_reduction = volatility_change * 0.1
                    scenario_impact -= current_value * sharpe_reduction / 100

                simulation_results.append(
                    {
                        "scenario": scenario_name,
                        "market_change": market_change,
                        "portfolio_impact": scenario_impact,
                        "new_portfolio_value": current_value + scenario_impact,
                        "impact_percentage": (
                            (scenario_impact / current_value) * 100
                            if current_value > 0
                            else 0
                        ),
                    }
                )

            # Find worst-case scenario
            worst_case = min(simulation_results, key=lambda x: x["portfolio_impact"])

            return {
                "scenarios_tested": len(scenarios),
                "simulation_results": simulation_results,
                "worst_case_scenario": worst_case,
                "risk_assessment": (
                    "High risk"
                    if worst_case["impact_percentage"] < -20
                    else (
                        "Medium risk"
                        if worst_case["impact_percentage"] < -10
                        else "Low risk"
                    )
                ),
            }

        except Exception as e:
            return {"error": f"Failed to simulate scenarios: {str(e)}"}

    async def _analyze_allocation(self, portfolio: Portfolio) -> Dict[str, Any]:
        """Analyze portfolio allocation"""
        allocation = {
            "asset_allocation": portfolio.get_allocation_by_asset_class(),
            "sector_allocation": {},  # Would populate with actual sector data
            "region_allocation": {},  # Would populate with region data
            "top_holdings": [],
        }

        # Identify top holdings
        positions_sorted = sorted(
            portfolio.positions, key=lambda p: p.market_value, reverse=True
        )

        allocation["top_holdings"] = [
            {
                "symbol": p.symbol,
                "market_value": p.market_value,
                "weight": (
                    (p.market_value / portfolio.total_value * 100)
                    if portfolio.total_value > 0
                    else 0
                ),
            }
            for p in positions_sorted[:5]
        ]

        return allocation

    async def _generate_recommendations(
        self, portfolio: Portfolio, metrics: Dict[str, Any], allocation: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate portfolio recommendations"""
        recommendations = {"rebalancing": [], "opportunities": [], "warnings": []}

        # Check Sharpe ratio
        if metrics.get("sharpe_ratio") is not None and metrics["sharpe_ratio"] < 1.0:
            recommendations["rebalancing"].append(
                {
                    "type": "risk_adjustment",
                    "description": "Low Sharpe ratio suggests poor risk-adjusted returns",
                    "action": "Consider reducing high-volatility positions",
                }
            )

        # Check diversification
        top_holdings_weight = sum(
            h["weight"] for h in allocation.get("top_holdings", [])
        )
        if top_holdings_weight > 50:
            recommendations["rebalancing"].append(
                {
                    "type": "diversification",
                    "description": f"Top 5 holdings represent {top_holdings_weight:.1f}% of portfolio",
                    "action": "Increase diversification by adding smaller positions",
                }
            )

        # Check cash position
        cash_allocation = allocation.get("asset_allocation", {}).get("Cash", 0)
        if cash_allocation < 5:
            recommendations["opportunities"].append(
                {
                    "type": "liquidity",
                    "description": "Low cash allocation limits ability to take advantage of market dips",
                    "action": "Build cash reserve to 5-10% of portfolio",
                }
            )

        return recommendations
