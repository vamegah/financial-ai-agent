# src/api/routes/portfolio.py
from fastapi import APIRouter, HTTPException, Query
from typing import Dict, List, Optional
from pydantic import BaseModel
import asyncio
from datetime import datetime, timedelta

from src.models.portfolio_models import (
    PortfolioAnalysisRequest,
    PortfolioOptimizationRequest,
    RebalancingRecommendation,
    PortfolioPerformance,
)
from src.agents.specialized_agents.portfolio_analyst import PortfolioAnalyst
from src.tools.portfolio_tools import PortfolioOptimizer, RiskCalculator
from src.utils.visualization import PortfolioVisualizer

router = APIRouter(prefix="/api/v1/portfolio", tags=["portfolio"])


class PortfolioCreateRequest(BaseModel):
    name: str
    description: Optional[str] = None
    initial_cash: float = 100000.0
    strategy: str = "balanced"
    risk_tolerance: str = "moderate"
    user_id: str


class PortfolioUpdateRequest(BaseModel):
    portfolio_id: str
    adjustments: List[Dict]
    reason: Optional[str] = None


@router.post("/create")
async def create_portfolio(request: PortfolioCreateRequest):
    """
    Create a new investment portfolio
    """
    try:
        portfolio_analyst = PortfolioAnalyst()

        portfolio = await portfolio_analyst.create_portfolio(
            name=request.name,
            strategy=request.strategy,
            risk_tolerance=request.risk_tolerance,
            initial_cash=request.initial_cash,
            user_id=request.user_id,
        )

        return {
            "portfolio_id": portfolio["portfolio_id"],
            "name": portfolio["name"],
            "strategy": portfolio["strategy"],
            "holdings": portfolio["initial_holdings"],
            "created_at": datetime.now().isoformat(),
            "performance_benchmark": portfolio.get("benchmark", "SPY"),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze")
async def analyze_portfolio(request: PortfolioAnalysisRequest):
    """
    Comprehensive portfolio analysis
    """
    try:
        portfolio_analyst = PortfolioAnalyst()

        # Get portfolio data
        portfolio_data = await portfolio_analyst.get_portfolio_data(
            portfolio_id=request.portfolio_id, user_id=request.user_id
        )

        if not portfolio_data:
            raise HTTPException(status_code=404, detail="Portfolio not found")

        # Perform analysis
        analysis_results = await portfolio_analyst.analyze_portfolio(
            portfolio_data=portfolio_data,
            include_risk_metrics=request.include_risk_metrics,
            include_performance=request.include_performance,
            benchmark=request.benchmark,
        )

        # Generate visualization
        visualizer = PortfolioVisualizer()
        visualizations = visualizer.generate_portfolio_dashboard(analysis_results)

        # Generate recommendations
        recommendations = await portfolio_analyst.generate_recommendations(
            analysis_results=analysis_results,
            risk_tolerance=portfolio_data.get("risk_tolerance", "moderate"),
        )

        return {
            "portfolio_id": request.portfolio_id,
            "analysis_date": datetime.now().isoformat(),
            "summary": analysis_results.get("summary", {}),
            "risk_metrics": analysis_results.get("risk_metrics", {}),
            "performance": analysis_results.get("performance", {}),
            "visualizations": visualizations,
            "recommendations": recommendations,
            "alerts": _generate_alerts(analysis_results),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/optimize")
async def optimize_portfolio(request: PortfolioOptimizationRequest):
    """
    Optimize portfolio allocation using Modern Portfolio Theory
    """
    try:
        optimizer = PortfolioOptimizer()

        # Get historical data for optimization
        from src.tools.market_data_tools import MarketDataFetcher

        data_fetcher = MarketDataFetcher()

        tickers = [h["ticker"] for h in request.current_holdings]
        historical_data = await data_fetcher.fetch_historical_prices(
            tickers=tickers, period=request.optimization_period
        )

        # Run optimization
        optimization_results = optimizer.optimize_portfolio(
            current_holdings=request.current_holdings,
            historical_data=historical_data,
            risk_tolerance=request.risk_tolerance,
            optimization_method=request.optimization_method,
            constraints=request.constraints,
        )

        # Calculate transition cost
        transition_analysis = optimizer.calculate_transition_costs(
            current=request.current_holdings,
            target=optimization_results["optimal_allocation"],
            transaction_cost_rate=request.transaction_cost_rate,
        )

        return {
            "optimization_id": f"opt_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "current_allocation": request.current_holdings,
            "optimal_allocation": optimization_results["optimal_allocation"],
            "expected_return": optimization_results["expected_return"],
            "expected_risk": optimization_results["expected_risk"],
            "efficient_frontier": optimization_results.get("efficient_frontier", []),
            "transition_costs": transition_analysis,
            "implementation_plan": _generate_implementation_plan(
                current=request.current_holdings,
                target=optimization_results["optimal_allocation"],
                transition_analysis=transition_analysis,
            ),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/rebalance")
async def rebalance_portfolio(request: RebalancingRecommendation):
    """
    Execute portfolio rebalancing
    """
    try:
        portfolio_analyst = PortfolioAnalyst()

        rebalance_result = await portfolio_analyst.execute_rebalancing(
            portfolio_id=request.portfolio_id,
            target_allocation=request.target_allocation,
            execution_strategy=request.execution_strategy,
            user_id=request.user_id,
        )

        # Generate execution report
        from src.utils.report_generators import generate_rebalancing_report

        report = generate_rebalancing_report(rebalance_result)

        return {
            "rebalancing_id": rebalance_result["rebalancing_id"],
            "portfolio_id": request.portfolio_id,
            "execution_summary": rebalance_result["execution_summary"],
            "transactions": rebalance_result["transactions"],
            "costs": rebalance_result["costs"],
            "new_allocation": rebalance_result["new_allocation"],
            "report": report,
            "executed_at": datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/performance/{portfolio_id}")
async def get_portfolio_performance(
    portfolio_id: str,
    period: str = Query("1y", pattern="^(1d|1w|1m|3m|6m|1y|3y|5y|all)$"),
    frequency: str = Query("daily", pattern="^(daily|weekly|monthly|quarterly)$"),
):
    """
    Get portfolio performance metrics
    """
    try:
        portfolio_analyst = PortfolioAnalyst()

        performance = await portfolio_analyst.calculate_performance(
            portfolio_id=portfolio_id, period=period, frequency=frequency
        )

        # Calculate additional metrics
        risk_calculator = RiskCalculator()
        risk_metrics = risk_calculator.calculate_portfolio_risk_metrics(
            performance["returns"]
        )

        # Benchmark comparison
        benchmark_comparison = await portfolio_analyst.compare_to_benchmark(
            portfolio_returns=performance["returns"],
            benchmark_ticker="SPY",
            period=period,
        )

        return {
            "portfolio_id": portfolio_id,
            "period": period,
            "performance": performance,
            "risk_metrics": risk_metrics,
            "benchmark_comparison": benchmark_comparison,
            "drawdown_analysis": _calculate_drawdowns(performance["returns"]),
            "attribution_analysis": await _perform_attribution_analysis(portfolio_id),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/holdings/{portfolio_id}")
async def get_portfolio_holdings(portfolio_id: str):
    """
    Get current portfolio holdings
    """
    try:
        from src.tools.database_tools import PortfolioDatabase

        db = PortfolioDatabase()
        holdings = await db.get_portfolio_holdings(portfolio_id)

        # Enrich with current prices
        from src.tools.market_data_tools import MarketDataFetcher

        data_fetcher = MarketDataFetcher()

        enriched_holdings = []
        for holding in holdings:
            current_price = await data_fetcher.get_current_price(holding["ticker"])
            enriched_holdings.append(
                {
                    **holding,
                    "current_price": current_price,
                    "current_value": holding["quantity"] * current_price,
                    "unrealized_pnl": (current_price - holding["average_cost"])
                    * holding["quantity"],
                }
            )

        return {
            "portfolio_id": portfolio_id,
            "as_of": datetime.now().isoformat(),
            "total_value": sum(h["current_value"] for h in enriched_holdings),
            "holdings": enriched_holdings,
            "allocation_by_sector": _calculate_sector_allocation(enriched_holdings),
            "allocation_by_asset_class": _calculate_asset_class_allocation(
                enriched_holdings
            ),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _generate_alerts(analysis_results: Dict) -> List[Dict]:
    """Generate alerts based on portfolio analysis"""
    alerts = []

    # Concentration risk alert
    if analysis_results.get("concentration_risk", {}).get("level") == "high":
        alerts.append(
            {
                "type": "concentration_risk",
                "severity": "high",
                "message": "Portfolio is highly concentrated in few positions",
                "recommendation": "Consider diversifying across more assets",
            }
        )

    # Risk metrics alerts
    risk_metrics = analysis_results.get("risk_metrics", {})
    if risk_metrics.get("var_95") and risk_metrics["var_95"] > 0.05:  # 5% VaR
        alerts.append(
            {
                "type": "value_at_risk",
                "severity": "medium",
                "message": f"High Value at Risk: {risk_metrics['var_95']*100:.1f}%",
                "recommendation": "Consider reducing position sizes or adding hedges",
            }
        )

    return alerts[:10]  # Limit to 10 alerts


def _generate_implementation_plan(
    current: List[Dict], target: List[Dict], transition_analysis: Dict
) -> List[Dict]:
    """Generate step-by-step implementation plan"""
    plan = []

    # Sort by priority (largest deviations first)
    deviations = []
    for curr, tgt in zip(current, target):
        if curr["ticker"] == tgt["ticker"]:
            deviation = abs(tgt["target_weight"] - curr["current_weight"])
            deviations.append(
                {
                    "ticker": curr["ticker"],
                    "deviation": deviation,
                    "action": (
                        "buy"
                        if tgt["target_weight"] > curr["current_weight"]
                        else "sell"
                    ),
                    "amount": abs(tgt["target_weight"] - curr["current_weight"]),
                }
            )

    deviations.sort(key=lambda x: x["deviation"], reverse=True)

    # Create phased implementation
    phases = [
        {"name": "Immediate", "timeline": "1 day", "threshold": 0.05},
        {"name": "Short-term", "timeline": "1 week", "threshold": 0.02},
        {"name": "Long-term", "timeline": "1 month", "threshold": 0.0},
    ]

    for phase in phases:
        phase_actions = []
        remaining_deviations = []

        for dev in deviations:
            if dev["deviation"] >= phase["threshold"]:
                phase_actions.append(
                    {
                        "ticker": dev["ticker"],
                        "action": dev["action"],
                        "amount_percent": dev["amount"],
                        "priority": "high" if dev["deviation"] > 0.1 else "medium",
                    }
                )
            else:
                remaining_deviations.append(dev)

        if phase_actions:
            plan.append(
                {
                    "phase": phase["name"],
                    "timeline": phase["timeline"],
                    "actions": phase_actions,
                    "estimated_cost": sum(
                        a.get("estimated_cost", 0) for a in phase_actions
                    ),
                }
            )

        deviations = remaining_deviations

    return plan


def _calculate_drawdowns(returns: List[float]) -> Dict:
    """Calculate drawdown statistics"""
    if not returns:
        return {}

    cumulative = [1]
    for r in returns:
        cumulative.append(cumulative[-1] * (1 + r))

    peak = cumulative[0]
    max_drawdown = 0
    drawdown_start = None
    drawdown_end = None

    for i, value in enumerate(cumulative):
        if value > peak:
            peak = value
        else:
            drawdown = (peak - value) / peak
            if drawdown > max_drawdown:
                max_drawdown = drawdown
                # Simplified - in production would track exact dates

    return {
        "max_drawdown": max_drawdown,
        "current_drawdown": (peak - cumulative[-1]) / peak if peak > 0 else 0,
        "recovery_required": (
            max_drawdown / (1 - max_drawdown) if max_drawdown < 1 else float("inf")
        ),
    }


async def _perform_attribution_analysis(portfolio_id: str) -> Dict:
    """Perform performance attribution analysis"""
    # Simplified - in production would use proper attribution models
    return {
        "attribution_by_sector": {},
        "attribution_by_security": {},
        "allocation_effect": 0,
        "selection_effect": 0,
        "interaction_effect": 0,
    }


def _calculate_sector_allocation(holdings: List[Dict]) -> Dict[str, float]:
    """Calculate allocation by sector"""
    # Simplified - would fetch sector data from database
    sectors = {}
    total = sum(h["current_value"] for h in holdings)

    for holding in holdings:
        sector = holding.get("sector", "Unknown")
        sectors[sector] = sectors.get(sector, 0) + holding["current_value"] / total

    return sectors


def _calculate_asset_class_allocation(holdings: List[Dict]) -> Dict[str, float]:
    """Calculate allocation by asset class"""
    asset_classes = {"equity": 0, "fixed_income": 0, "cash": 0, "alternative": 0}

    total = sum(h["current_value"] for h in holdings)

    for holding in holdings:
        asset_class = holding.get("asset_class", "equity")
        if asset_class in asset_classes:
            asset_classes[asset_class] += holding["current_value"] / total

    return asset_classes
