"""
Risk Management API Routes for Agentic Alpha
Endpoints for risk calculation, monitoring, and stress testing.
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

from ...risk_management.risk_calculator import RiskCalculator, PortfolioRiskMetrics
from ...risk_management.position_sizing import (
    PositionSizingEngine,
    PositionSizingMethod,
)
from ...risk_management.stop_loss_manager import StopLossManager
from ...risk_management.stress_tester import StressTester, StressTestScenario
from ...core.trading_framework import TradingFramework
from ...state_management.state_manager import StateManager

router = APIRouter()


# Dependencies
def get_risk_calculator():
    return RiskCalculator()


def get_position_sizer():
    return PositionSizingEngine(total_capital=1_000_000)


def get_stop_loss_manager():
    return StopLossManager()


def get_stress_tester():
    return StressTester()


def get_trading_framework():
    from ...api.main import get_trading_framework

    return get_trading_framework()


def get_state_manager():
    from ...api.main import get_state_manager

    return get_state_manager()


@router.get("/metrics/portfolio")
async def get_portfolio_risk_metrics(
    lookback_days: int = Query(
        252, ge=30, le=1000, description="Lookback period in days"
    ),
    trading_framework: TradingFramework = Depends(get_trading_framework),
    risk_calculator: RiskCalculator = Depends(get_risk_calculator),
):
    """
    Calculate comprehensive portfolio risk metrics
    """
    try:
        # Get portfolio returns
        portfolio_data = await trading_framework.get_portfolio_returns(lookback_days)

        if not portfolio_data or len(portfolio_data) < 30:
            raise HTTPException(
                status_code=400,
                detail="Insufficient portfolio data for risk calculation",
            )

        # Get benchmark returns (using S&P 500 as default)
        benchmark_returns = await trading_framework.get_benchmark_returns(lookback_days)

        # Get portfolio value
        portfolio_value = await trading_framework.get_portfolio_value()

        # Calculate risk metrics
        returns_series = pd.Series(portfolio_data)
        benchmark_series = pd.Series(benchmark_returns) if benchmark_returns else None

        risk_metrics = risk_calculator.calculate_portfolio_metrics(
            portfolio_returns=returns_series,
            benchmark_returns=(
                benchmark_series if benchmark_series is not None else returns_series
            ),
            portfolio_value=portfolio_value,
        )

        return {
            "timestamp": datetime.now(),
            "lookback_days": lookback_days,
            "portfolio_value": portfolio_value,
            "metrics": risk_metrics.__dict__,
            "risk_assessment": _assess_risk_level(risk_metrics),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/metrics/var")
async def calculate_value_at_risk(
    confidence_level: float = Query(
        0.95, ge=0.9, le=0.999, description="Confidence level (0.9-0.999)"
    ),
    time_horizon: int = Query(1, ge=1, le=30, description="Time horizon in days"),
    method: str = Query(
        "historical",
        description="VaR method: historical, parametric, monte_carlo, hybrid",
    ),
    trading_framework: TradingFramework = Depends(get_trading_framework),
    risk_calculator: RiskCalculator = Depends(get_risk_calculator),
):
    """
    Calculate Value at Risk (VaR) for portfolio
    """
    try:
        # Get portfolio returns
        portfolio_data = await trading_framework.get_portfolio_returns(252)

        if len(portfolio_data) < 30:
            raise HTTPException(
                status_code=400, detail="Insufficient data for VaR calculation"
            )

        portfolio_value = await trading_framework.get_portfolio_value()
        returns_series = pd.Series(portfolio_data)

        # Calculate VaR
        var_result = risk_calculator.calculate_portfolio_var(
            returns=returns_series,
            portfolio_value=portfolio_value,
            confidence_level=confidence_level,
            method=method,
            time_horizon=time_horizon,
        )

        return {
            "timestamp": datetime.now(),
            "portfolio_value": portfolio_value,
            "var_result": var_result.dict(),
            "interpretation": _interpret_var_result(var_result, portfolio_value),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/metrics/expected-shortfall")
async def calculate_expected_shortfall(
    confidence_level: float = Query(0.95, ge=0.9, le=0.999),
    trading_framework: TradingFramework = Depends(get_trading_framework),
    risk_calculator: RiskCalculator = Depends(get_risk_calculator),
):
    """
    Calculate Expected Shortfall (CVaR) for portfolio
    """
    try:
        portfolio_data = await trading_framework.get_portfolio_returns(252)

        if len(portfolio_data) < 30:
            raise HTTPException(
                status_code=400,
                detail="Insufficient data for Expected Shortfall calculation",
            )

        portfolio_value = await trading_framework.get_portfolio_value()
        returns_series = pd.Series(portfolio_data)

        # Calculate Expected Shortfall
        es_result = risk_calculator.calculate_expected_shortfall(
            returns=returns_series,
            portfolio_value=portfolio_value,
            confidence_level=confidence_level,
        )

        return {
            "timestamp": datetime.now(),
            "portfolio_value": portfolio_value,
            "expected_shortfall": es_result.dict(),
            "interpretation": (
                f"Expected loss in worst {100*(1-confidence_level):.1f}% of cases: "
                f"${es_result.es_absolute:,.2f} ({es_result.es_relative:.2f}%)"
            ),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/position-sizing/calculate")
async def calculate_position_sizes(
    assets: List[Dict[str, Any]],
    method: PositionSizingMethod = Query(..., description="Position sizing method"),
    total_capital: float = Query(1_000_000, gt=0),
    position_sizer: PositionSizingEngine = Depends(get_position_sizer),
):
    """
    Calculate optimal position sizes using various methodologies
    """
    try:
        # Update position sizer with provided capital
        position_sizer.total_capital = total_capital

        # Convert assets to required format
        from ...risk_management.position_sizing import AssetMetrics

        asset_metrics = []

        for asset in assets:
            metrics = AssetMetrics(
                symbol=asset["symbol"],
                expected_return=asset.get("expected_return", 0.1),
                volatility=asset.get("volatility", 0.2),
                win_rate=asset.get("win_rate", 0.5),
                avg_win=asset.get("avg_win", 0.05),
                avg_loss=asset.get("avg_loss", 0.03),
                sharpe_ratio=asset.get("sharpe_ratio", 1.0),
            )
            asset_metrics.append(metrics)

        # Calculate position sizes
        result = position_sizer.calculate_position_sizes(
            assets=asset_metrics, method=method
        )

        return {
            "timestamp": datetime.now(),
            "method": method.value,
            "total_capital": total_capital,
            "results": result.dict(),
            "validation": position_sizer.validate_position_sizes(
                result.position_sizes,
                current_positions={},  # No current positions for this calculation
            ),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stop-loss/calculate")
async def calculate_stop_loss(
    symbol: str,
    entry_price: float = Query(..., gt=0),
    current_price: float = Query(..., gt=0),
    position_size: float = Query(..., gt=0),
    stop_type: str = Query("trailing", description="Stop loss type"),
    stop_loss_manager: StopLossManager = Depends(get_stop_loss_manager),
):
    """
    Calculate stop loss price for a position
    """
    try:
        from ...risk_management.stop_loss_manager import PositionInfo

        position = PositionInfo(
            symbol=symbol,
            position_id=f"POS-{symbol}",
            entry_price=entry_price,
            current_price=current_price,
            position_size=position_size,
            entry_time=datetime.now(),
        )

        # Calculate stop loss
        stop_price = stop_loss_manager.set_stop_loss(position)

        return {
            "timestamp": datetime.now(),
            "symbol": symbol,
            "entry_price": entry_price,
            "current_price": current_price,
            "calculated_stop": stop_price,
            "stop_distance_percent": (current_price - stop_price) / current_price * 100,
            "risk_amount": (entry_price - stop_price) * position_size,
            "recommendations": _generate_stop_loss_recommendations(
                entry_price, current_price, stop_price
            ),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stress-test/run")
async def run_stress_test(
    scenarios: List[StressTestScenario] = Query(
        ..., description="Stress test scenarios to run"
    ),
    custom_scenario: Optional[Dict[str, Any]] = None,
    trading_framework: TradingFramework = Depends(get_trading_framework),
    stress_tester: StressTester = Depends(get_stress_tester),
):
    """
    Run stress test scenarios on current portfolio
    """
    try:
        # Get current portfolio composition
        portfolio_data = await trading_framework.get_portfolio_composition()

        if not portfolio_data:
            raise HTTPException(
                status_code=400, detail="No portfolio data available for stress testing"
            )

        from ...risk_management.stress_tester import PortfolioComposition

        portfolio = PortfolioComposition(
            assets=portfolio_data.get("assets", {}),
            asset_classes=portfolio_data.get("asset_classes", {}),
            regions=portfolio_data.get("regions", {}),
            liquidity_profile=portfolio_data.get("liquidity_profile", {}),
            leverage=portfolio_data.get("leverage", 1.0),
            hedge_ratio=portfolio_data.get("hedge_ratio", 0.0),
        )

        # Get market data for stress testing
        market_data = await trading_framework.get_market_data_for_stress_test()

        # Run stress tests
        results = {}

        for scenario in scenarios:
            if scenario == StressTestScenario.CUSTOM_SCENARIO and custom_scenario:
                # Create custom scenario
                custom_params = stress_tester.scenario_analyzer.create_custom_scenario(
                    equity_drop=custom_scenario.get("equity_drop", 0.3),
                    duration_days=custom_scenario.get("duration_days", 30),
                    volatility_spike=custom_scenario.get("volatility_spike", 2.0),
                    correlation_change=custom_scenario.get("correlation_change", 0.8),
                    liquidity_reduction=custom_scenario.get("liquidity_reduction", 0.5),
                )

                # Apply custom scenario
                result = stress_tester.scenario_analyzer.apply_scenario(
                    portfolio=portfolio,
                    scenario=StressTestScenario.CUSTOM_SCENARIO,
                    market_data=market_data,
                )
                results["custom_scenario"] = result.dict()
            else:
                # Apply historical scenario
                result = stress_tester.scenario_analyzer.apply_scenario(
                    portfolio=portfolio, scenario=scenario, market_data=market_data
                )
                results[scenario.value] = result.dict()

        # Generate comprehensive report
        report = stress_tester.generate_stress_test_report(
            portfolio=portfolio, market_data=market_data, output_format="json"
        )

        return {
            "timestamp": datetime.now(),
            "scenarios_tested": [s.value for s in scenarios],
            "results": results,
            "comprehensive_report": report,
            "recommendations": report.get("recommendations", []),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/limits/check")
async def check_risk_limits(
    trading_framework: TradingFramework = Depends(get_trading_framework),
    state_manager: StateManager = Depends(get_state_manager),
):
    """
    Check current portfolio against risk limits
    """
    try:
        # Get current risk metrics
        portfolio_metrics = await get_portfolio_risk_metrics(
            trading_framework=trading_framework, risk_calculator=get_risk_calculator()
        )

        # Get configured risk limits
        risk_limits = await state_manager.get_risk_limits()

        # Check each limit
        violations = []
        warnings = []

        # Check VaR limit
        var_95 = portfolio_metrics["metrics"]["var_95_1d"]
        var_limit = risk_limits.get("daily_var_limit", 50000)
        if var_95 > var_limit:
            violations.append(
                {
                    "limit": "Daily VaR",
                    "current": var_95,
                    "limit_value": var_limit,
                    "breach_percent": (var_95 / var_limit - 1) * 100,
                }
            )
        elif var_95 > var_limit * 0.8:
            warnings.append(
                {
                    "limit": "Daily VaR",
                    "current": var_95,
                    "limit_value": var_limit,
                    "warning": "Approaching limit",
                }
            )

        # Check concentration limits
        positions = await trading_framework.get_positions()
        for symbol, position in positions.items():
            position_value = position.get("value", 0)
            portfolio_value = portfolio_metrics["portfolio_value"]
            position_pct = position_value / portfolio_value

            concentration_limit = risk_limits.get(
                "max_position_size", 0.1
            )  # 10% default
            if position_pct > concentration_limit:
                violations.append(
                    {
                        "limit": f"Concentration - {symbol}",
                        "current": position_pct,
                        "limit_value": concentration_limit,
                        "breach_percent": (position_pct / concentration_limit - 1)
                        * 100,
                    }
                )

        # Check leverage limit
        leverage = portfolio_metrics.get("metrics", {}).get("leverage", 1.0)
        leverage_limit = risk_limits.get("max_leverage", 2.0)
        if leverage > leverage_limit:
            violations.append(
                {
                    "limit": "Leverage",
                    "current": leverage,
                    "limit_value": leverage_limit,
                    "breach_percent": (leverage / leverage_limit - 1) * 100,
                }
            )

        return {
            "timestamp": datetime.now(),
            "risk_limits": risk_limits,
            "current_metrics": portfolio_metrics,
            "violations": violations,
            "warnings": warnings,
            "overall_status": "within_limits" if not violations else "limit_breach",
            "action_required": len(violations) > 0,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/limits/update")
async def update_risk_limits(
    new_limits: Dict[str, Any], state_manager: StateManager = Depends(get_state_manager)
):
    """
    Update risk limits configuration
    """
    try:
        # Validate new limits
        required_fields = ["daily_var_limit", "max_position_size", "max_leverage"]
        for field in required_fields:
            if field not in new_limits:
                raise HTTPException(
                    status_code=400, detail=f"Missing required field: {field}"
                )

        # Update limits
        await state_manager.update_risk_limits(new_limits)

        return {
            "timestamp": datetime.now(),
            "status": "updated",
            "new_limits": new_limits,
            "message": "Risk limits updated successfully",
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/exposure/analysis")
async def analyze_exposure(
    by_dimension: str = Query(
        "asset_class", description="Group by: asset_class, region, sector"
    ),
    trading_framework: TradingFramework = Depends(get_trading_framework),
):
    """
    Analyze portfolio exposure by different dimensions
    """
    try:
        # Get portfolio composition
        portfolio_data = await trading_framework.get_portfolio_composition()

        if not portfolio_data:
            raise HTTPException(status_code=400, detail="No portfolio data available")

        # Group by requested dimension
        if by_dimension == "asset_class":
            exposure_data = portfolio_data.get("asset_classes", {})
        elif by_dimension == "region":
            exposure_data = portfolio_data.get("regions", {})
        elif by_dimension == "sector":
            # Would need sector mapping
            exposure_data = {"Unknown": 1.0}
        else:
            raise HTTPException(
                status_code=400, detail=f"Invalid dimension: {by_dimension}"
            )

        # Calculate concentration metrics
        total = sum(exposure_data.values())
        normalized = {k: v / total for k, v in exposure_data.items()}

        # Calculate Herfindahl-Hirschman Index (HHI) for concentration
        hhi = sum([(v * 100) ** 2 for v in normalized.values()])

        # Find top exposures
        top_exposures = sorted(normalized.items(), key=lambda x: x[1], reverse=True)[:5]

        return {
            "timestamp": datetime.now(),
            "dimension": by_dimension,
            "exposures": normalized,
            "concentration_metrics": {
                "hhi_index": hhi,
                "hhi_interpretation": _interpret_hhi(hhi),
                "top_3_concentration": sum(v for _, v in top_exposures[:3]),
                "top_5_concentration": sum(v for _, v in top_exposures[:5]),
            },
            "top_exposures": [
                {"category": cat, "percentage": pct * 100} for cat, pct in top_exposures
            ],
            "recommendations": _generate_exposure_recommendations(normalized, hhi),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Helper functions
def _assess_risk_level(metrics: PortfolioRiskMetrics) -> Dict[str, Any]:
    """Assess overall risk level based on metrics"""
    risk_score = 0

    # Score based on volatility
    if metrics.volatility_annual < 0.1:
        risk_score += 1
    elif metrics.volatility_annual < 0.2:
        risk_score += 2
    elif metrics.volatility_annual < 0.3:
        risk_score += 3
    else:
        risk_score += 4

    # Score based on VaR
    var_ratio = metrics.var_95_1d / metrics.portfolio_value
    if var_ratio < 0.01:
        risk_score += 1
    elif var_ratio < 0.02:
        risk_score += 2
    elif var_ratio < 0.03:
        risk_score += 3
    else:
        risk_score += 4

    # Score based on max drawdown
    if abs(metrics.max_drawdown) < 0.1:
        risk_score += 1
    elif abs(metrics.max_drawdown) < 0.2:
        risk_score += 2
    elif abs(metrics.max_drawdown) < 0.3:
        risk_score += 3
    else:
        risk_score += 4

    # Determine risk level
    if risk_score <= 6:
        risk_level = "LOW"
    elif risk_score <= 9:
        risk_level = "MODERATE"
    elif risk_score <= 12:
        risk_level = "HIGH"
    else:
        risk_level = "EXTREME"

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "components": {
            "volatility_score": 1 if metrics.volatility_annual < 0.15 else 2,
            "var_score": 1 if var_ratio < 0.02 else 2,
            "drawdown_score": 1 if abs(metrics.max_drawdown) < 0.15 else 2,
        },
    }


def _interpret_var_result(var_result, portfolio_value: float) -> str:
    """Generate interpretation of VaR results"""
    var_pct = var_result.var_relative
    confidence = var_result.confidence_level * 100

    interpretation = (
        f"With {confidence:.1f}% confidence, the portfolio is not expected to lose "
        f"more than ${var_result.var_absolute:,.2f} ({var_pct:.2f}%) "
        f"over the next {var_result.historical_period} days."
    )

    if var_pct > 0.05:
        interpretation += " WARNING: High risk level detected."

    return interpretation


def _interpret_hhi(hhi: float) -> str:
    """Interpret Herfindahl-Hirschman Index"""
    if hhi < 1500:
        return "Unconcentrated (competitive market)"
    elif hhi < 2500:
        return "Moderately concentrated"
    else:
        return "Highly concentrated"


def _generate_stop_loss_recommendations(
    entry_price: float, current_price: float, stop_price: float
) -> List[str]:
    """Generate stop loss recommendations"""
    recommendations = []

    profit = current_price - entry_price
    profit_pct = profit / entry_price

    stop_distance = (current_price - stop_price) / current_price

    if profit_pct > 0:
        recommendations.append(
            f"Position in profit ({profit_pct:.1%}). Consider trailing stop to lock in gains."
        )

    if stop_distance > 0.1:
        recommendations.append(
            f"Stop loss distance is large ({stop_distance:.1%}). "
            "Consider tightening stop to reduce potential loss."
        )

    if stop_price < entry_price * 0.9:
        recommendations.append(
            "Stop loss is more than 10% below entry. "
            "Consider if this aligns with your risk tolerance."
        )

    return recommendations


def _generate_exposure_recommendations(
    exposures: Dict[str, float], hhi: float
) -> List[str]:
    """Generate exposure recommendations"""
    recommendations = []

    # Check concentration
    if hhi > 2500:
        recommendations.append(
            "Portfolio is highly concentrated. Consider diversifying across more categories."
        )

    # Check individual exposures
    for category, exposure in exposures.items():
        if exposure > 0.3:  # More than 30% exposure
            recommendations.append(
                f"High exposure to {category} ({exposure:.1%}). "
                "Consider reducing to improve diversification."
            )

    # Check if too many small positions
    small_positions = sum(1 for exp in exposures.values() if exp < 0.05)
    if small_positions > len(exposures) * 0.5:  # More than 50% are small
        recommendations.append(
            "Many small positions may increase complexity. "
            "Consider consolidating small positions."
        )

    if not recommendations:
        recommendations.append("Portfolio exposures are well-balanced.")

    return recommendations
