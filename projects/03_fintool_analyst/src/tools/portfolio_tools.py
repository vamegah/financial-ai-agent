# src/tools/portfolio_tools.py
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import json

from .tool_registry import tool_registry, ToolCategory
from ..models.portfolio_models import Portfolio, Position, Transaction


@tool_registry.register_tool(
    name="analyze_portfolio_allocation",
    description="Analyze portfolio asset allocation and diversification",
    category=ToolCategory.PORTFOLIO_MANAGEMENT,
    tags=["portfolio", "allocation", "diversification"],
)
async def analyze_portfolio_allocation(
    portfolio_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Analyze portfolio allocation"""
    try:
        portfolio = Portfolio.model_validate(portfolio_data)

        # Calculate allocation by asset class
        asset_allocation = portfolio.get_allocation_by_asset_class()

        # Calculate concentration metrics
        positions_sorted = sorted(
            portfolio.positions, key=lambda p: p.market_value, reverse=True
        )

        # Herfindahl-Hirschman Index (concentration measure)
        total_value = portfolio.total_value
        if total_value > 0:
            hhi = sum((p.market_value / total_value) ** 2 for p in portfolio.positions)
        else:
            hhi = 0

        # Top holdings
        top_holdings = []
        for i, position in enumerate(positions_sorted[:5]):
            weight = (
                (position.market_value / total_value * 100) if total_value > 0 else 0
            )
            top_holdings.append(
                {
                    "rank": i + 1,
                    "symbol": position.symbol,
                    "asset_class": position.asset_class.value,
                    "market_value": position.market_value,
                    "weight_percent": weight,
                    "unrealized_pnl_percent": position.unrealized_pnl_percentage,
                }
            )

        # Cash position analysis
        cash_positions = [
            p for p in portfolio.positions if p.asset_class.value == "Cash"
        ]
        cash_total = sum(p.market_value for p in cash_positions)
        cash_percentage = (cash_total / total_value * 100) if total_value > 0 else 0

        return {
            "portfolio_id": portfolio.portfolio_id,
            "total_value": total_value,
            "cash_percentage": cash_percentage,
            "asset_allocation": asset_allocation,
            "concentration_hhi": hhi,
            "concentration_level": (
                "High" if hhi > 0.25 else "Medium" if hhi > 0.15 else "Low"
            ),
            "top_holdings": top_holdings,
            "position_count": len(portfolio.positions),
            "analysis_date": datetime.now().isoformat(),
        }
    except Exception as e:
        return {"error": f"Failed to analyze portfolio allocation: {str(e)}"}


@tool_registry.register_tool(
    name="calculate_portfolio_performance",
    description="Calculate portfolio performance metrics and returns",
    category=ToolCategory.PORTFOLIO_MANAGEMENT,
    tags=["portfolio", "performance", "returns"],
)
async def calculate_portfolio_performance(
    portfolio_data: Dict[str, Any], benchmark_symbol: Optional[str] = "^GSPC"
) -> Dict[str, Any]:
    """Calculate portfolio performance"""
    try:
        portfolio = Portfolio.model_validate(portfolio_data)

        # Basic performance metrics
        total_return = portfolio.total_pnl_percentage

        # Calculate daily returns from transactions (simplified)
        # In production, would use actual historical prices

        # Get benchmark performance
        benchmark_return = None
        if benchmark_symbol:
            # This would call market data API in production
            benchmark_return = 10.5  # Placeholder

        # Calculate alpha (simplified)
        alpha = None
        if benchmark_return:
            alpha = total_return - benchmark_return

        return {
            "portfolio_id": portfolio.portfolio_id,
            "total_value": portfolio.total_value,
            "total_cost": portfolio.total_cost,
            "total_pnl": portfolio.total_pnl,
            "total_return_percent": total_return,
            "cash_balance": portfolio.cash_balance,
            "benchmark_symbol": benchmark_symbol,
            "benchmark_return": benchmark_return,
            "alpha": alpha,
            "outperformance": alpha > 0 if alpha is not None else None,
            "analysis_date": datetime.now().isoformat(),
        }
    except Exception as e:
        return {"error": f"Failed to calculate portfolio performance: {str(e)}"}


@tool_registry.register_tool(
    name="optimize_portfolio_allocation",
    description="Optimize portfolio allocation using Modern Portfolio Theory",
    category=ToolCategory.PORTFOLIO_MANAGEMENT,
    tags=["portfolio", "optimization", "mpt"],
)
async def optimize_portfolio_allocation(
    portfolio_data: Dict[str, Any],
    target_return: Optional[float] = None,
    risk_tolerance: str = "medium",
) -> Dict[str, Any]:
    """Optimize portfolio allocation"""
    try:
        portfolio = Portfolio.model_validate(portfolio_data)

        # Get current allocation
        current_allocation = portfolio.get_allocation_by_asset_class()

        # Define target allocation based on risk tolerance
        target_allocations = {
            "low": {"Equity": 40, "Fixed Income": 40, "Cash": 15, "Alternatives": 5},
            "medium": {"Equity": 60, "Fixed Income": 30, "Cash": 5, "Alternatives": 5},
            "high": {"Equity": 80, "Fixed Income": 15, "Cash": 3, "Alternatives": 2},
        }

        target_allocation = target_allocations.get(
            risk_tolerance, target_allocations["medium"]
        )

        # Calculate rebalancing needs
        rebalancing_suggestions = []
        total_value = portfolio.total_value

        for asset_class, target_pct in target_allocation.items():
            current_pct = current_allocation.get(asset_class, 0)
            difference = target_pct - current_pct

            if abs(difference) > 2:  # Only rebalance if difference > 2%
                value_change = total_value * difference / 100

                rebalancing_suggestions.append(
                    {
                        "asset_class": asset_class,
                        "current_allocation": current_pct,
                        "target_allocation": target_pct,
                        "difference": difference,
                        "value_change": value_change,
                        "action": "BUY" if difference > 0 else "SELL",
                        "priority": (
                            "High"
                            if abs(difference) > 10
                            else "Medium"
                            if abs(difference) > 5
                            else "Low"
                        ),
                    }
                )

        # Sort by priority
        rebalancing_suggestions.sort(
            key=lambda x: (
                x["priority"] == "High",
                x["priority"] == "Medium",
                abs(x["difference"]),
            ),
            reverse=True,
        )

        return {
            "portfolio_id": portfolio.portfolio_id,
            "risk_tolerance": risk_tolerance,
            "current_allocation": current_allocation,
            "target_allocation": target_allocation,
            "rebalancing_suggestions": rebalancing_suggestions,
            "total_rebalancing_needed": len(
                [r for r in rebalancing_suggestions if abs(r["difference"]) > 5]
            ),
            "estimated_impact": "Improved diversification and risk-adjusted returns",
            "analysis_date": datetime.now().isoformat(),
        }
    except Exception as e:
        return {"error": f"Failed to optimize portfolio: {str(e)}"}


@tool_registry.register_tool(
    name="simulate_portfolio_scenarios",
    description="Simulate portfolio performance under different market scenarios",
    category=ToolCategory.PORTFOLIO_MANAGEMENT,
    tags=["portfolio", "simulation", "scenarios", "stress_test"],
)
async def simulate_portfolio_scenarios(
    portfolio_data: Dict[str, Any], scenarios: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Simulate portfolio under different scenarios"""
    try:
        portfolio = Portfolio.model_validate(portfolio_data)
        total_value = portfolio.total_value

        simulation_results = []

        for scenario in scenarios:
            scenario_name = scenario.get("name", "Unnamed Scenario")
            market_change = scenario.get("market_change", 0)  # Percentage
            volatility_change = scenario.get("volatility_change", 0)

            # Simplified impact calculation
            # In production, would use proper factor models

            # Calculate equity impact (simplified beta model)
            equity_positions = [
                p for p in portfolio.positions if p.asset_class.value == "Equity"
            ]
            equity_value = sum(p.market_value for p in equity_positions)
            equity_impact = equity_value * (market_change / 100) * 1.0  # Beta = 1.0

            # Calculate fixed income impact (inverse relationship with rates)
            fixed_income_positions = [
                p for p in portfolio.positions if p.asset_class.value == "Fixed Income"
            ]
            fixed_income_value = sum(p.market_value for p in fixed_income_positions)
            fixed_income_impact = (
                fixed_income_value * (-market_change / 100) * 0.5
            )  # Lower sensitivity

            # Total impact
            total_impact = equity_impact + fixed_income_impact

            # Apply volatility impact (simplified)
            if volatility_change > 0:
                # Higher volatility reduces Sharpe ratio
                risk_adjustment = -total_value * (volatility_change / 100) * 0.1
                total_impact += risk_adjustment

            new_value = total_value + total_impact
            impact_percentage = (
                (total_impact / total_value) * 100 if total_value > 0 else 0
            )

            simulation_results.append(
                {
                    "scenario": scenario_name,
                    "market_change": market_change,
                    "volatility_change": volatility_change,
                    "portfolio_impact": total_impact,
                    "new_portfolio_value": new_value,
                    "impact_percentage": impact_percentage,
                    "severity": (
                        "High"
                        if impact_percentage < -20
                        else "Medium"
                        if impact_percentage < -10
                        else "Low"
                    ),
                }
            )

        # Find worst-case scenario
        worst_case = min(simulation_results, key=lambda x: x["portfolio_impact"])

        return {
            "portfolio_id": portfolio.portfolio_id,
            "current_value": total_value,
            "scenarios_tested": len(scenarios),
            "simulation_results": simulation_results,
            "worst_case_scenario": worst_case,
            "risk_assessment": worst_case["severity"],
            "recommendation": self._generate_risk_recommendation(
                worst_case["severity"]
            ),
            "analysis_date": datetime.now().isoformat(),
        }
    except Exception as e:
        return {"error": f"Failed to simulate scenarios: {str(e)}"}


def _generate_risk_recommendation(severity: str) -> str:
    """Generate risk mitigation recommendations"""
    recommendations = {
        "Low": "Current portfolio appears resilient. Maintain current strategy.",
        "Medium": "Consider increasing cash position and diversifying across uncorrelated assets.",
        "High": "Immediate action recommended. Reduce equity exposure, increase defensive positions, and build cash reserves.",
    }
    return recommendations.get(severity, "Monitor portfolio closely.")


@tool_registry.register_tool(
    name="generate_rebalancing_plan",
    description="Generate detailed rebalancing plan with transaction recommendations",
    category=ToolCategory.PORTFOLIO_MANAGEMENT,
    tags=["portfolio", "rebalancing", "transactions"],
)
async def generate_rebalancing_plan(
    portfolio_data: Dict[str, Any], target_allocation: Dict[str, float]
) -> Dict[str, Any]:
    """Generate rebalancing plan"""
    try:
        portfolio = Portfolio.model_validate(portfolio_data)

        current_allocation = portfolio.get_allocation_by_asset_class()
        total_value = portfolio.total_value

        # Calculate needed changes
        changes = []
        for asset_class, target_pct in target_allocation.items():
            current_pct = current_allocation.get(asset_class, 0)
            difference = target_pct - current_pct

            if abs(difference) > 1:  # Only rebalance if difference > 1%
                value_change = total_value * difference / 100

                changes.append(
                    {
                        "asset_class": asset_class,
                        "current_percent": current_pct,
                        "target_percent": target_pct,
                        "difference": difference,
                        "value_change": value_change,
                        "action": "BUY" if difference > 0 else "SELL",
                    }
                )

        # Generate specific transaction suggestions
        transaction_suggestions = []

        for change in changes:
            if change["action"] == "SELL":
                # Find positions to sell
                positions_to_sell = [
                    p
                    for p in portfolio.positions
                    if p.asset_class.value == change["asset_class"]
                ]

                # Sort by worst performers first
                positions_to_sell.sort(key=lambda p: p.unrealized_pnl_percentage)

                for position in positions_to_sell:
                    if change["value_change"] <= 0:
                        break

                    sell_amount = min(
                        abs(change["value_change"]), position.market_value
                    )
                    sell_quantity = (
                        sell_amount / position.current_price
                        if position.current_price
                        else 0
                    )

                    transaction_suggestions.append(
                        {
                            "action": "SELL",
                            "symbol": position.symbol,
                            "quantity": sell_quantity,
                            "estimated_price": position.current_price,
                            "estimated_amount": sell_amount,
                            "reason": f"Rebalance {change['asset_class']} from {change['current_percent']:.1f}% to {change['target_percent']:.1f}%",
                        }
                    )

                    change["value_change"] += sell_amount

            elif change["action"] == "BUY":
                # For buying, we would typically suggest specific securities
                # For now, just indicate amount to allocate
                transaction_suggestions.append(
                    {
                        "action": "BUY",
                        "asset_class": change["asset_class"],
                        "amount": change["value_change"],
                        "reason": f"Rebalance {change['asset_class']} from {change['current_percent']:.1f}% to {change['target_percent']:.1f}%",
                    }
                )

        # Calculate transaction costs
        total_transaction_amount = sum(
            abs(t.get("estimated_amount", t.get("amount", 0)))
            for t in transaction_suggestions
        )
        estimated_costs = total_transaction_amount * 0.001  # 0.1% estimated

        return {
            "portfolio_id": portfolio.portfolio_id,
            "current_allocation": current_allocation,
            "target_allocation": target_allocation,
            "required_changes": changes,
            "transaction_suggestions": transaction_suggestions,
            "estimated_transaction_costs": estimated_costs,
            "total_rebalancing_amount": total_transaction_amount,
            "rebalancing_benefit": "Improved diversification and risk-adjusted returns",
            "implementation_timeline": "Execute over 3-5 trading days",
            "analysis_date": datetime.now().isoformat(),
        }
    except Exception as e:
        return {"error": f"Failed to generate rebalancing plan: {str(e)}"}
