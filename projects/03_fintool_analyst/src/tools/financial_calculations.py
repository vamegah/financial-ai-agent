# src/tools/financial_calculations.py
import numpy as np
from scipy import stats
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
import math

from .tool_registry import tool_registry, ToolCategory


@tool_registry.register_tool(
    name="calculate_returns",
    description="Calculate investment returns (simple and logarithmic)",
    category=ToolCategory.FINANCIAL_CALCULATIONS,
    tags=["returns", "performance", "calculations"],
)
async def calculate_returns(
    initial_value: float, final_value: float, periods: int = 1
) -> Dict[str, Any]:
    """Calculate investment returns"""
    try:
        # Simple return
        simple_return = (final_value - initial_value) / initial_value
        simple_return_pct = simple_return * 100

        # Logarithmic return (continuously compounded)
        if initial_value > 0 and final_value > 0:
            log_return = math.log(final_value / initial_value)
            log_return_pct = log_return * 100
        else:
            log_return = None
            log_return_pct = None

        # Annualized return if periods > 1
        if periods > 1:
            annualized_simple = (1 + simple_return) ** (1 / periods) - 1
            annualized_log = log_return / periods if log_return else None
        else:
            annualized_simple = simple_return
            annualized_log = log_return

        return {
            "initial_value": initial_value,
            "final_value": final_value,
            "periods": periods,
            "simple_return": simple_return,
            "simple_return_pct": simple_return_pct,
            "log_return": log_return,
            "log_return_pct": log_return_pct,
            "annualized_simple": annualized_simple,
            "annualized_log": annualized_log,
            "total_gain": final_value - initial_value,
        }
    except Exception as e:
        return {"error": f"Failed to calculate returns: {str(e)}"}


@tool_registry.register_tool(
    name="calculate_risk_metrics",
    description="Calculate risk metrics (volatility, VaR, Sharpe ratio)",
    category=ToolCategory.FINANCIAL_CALCULATIONS,
    tags=["risk", "volatility", "sharpe", "var"],
)
async def calculate_risk_metrics(
    returns: List[float], risk_free_rate: float = 0.02, confidence_level: float = 0.95
) -> Dict[str, Any]:
    """Calculate risk metrics from return series"""
    try:
        returns_array = np.array(returns)

        # Basic statistics
        mean_return = np.mean(returns_array)
        std_deviation = np.std(returns_array)

        # Annualized metrics (assuming daily returns)
        annualized_return = (1 + mean_return) ** 252 - 1
        annualized_volatility = std_deviation * np.sqrt(252)

        # Sharpe ratio
        if annualized_volatility > 0:
            sharpe_ratio = (annualized_return - risk_free_rate) / annualized_volatility
        else:
            sharpe_ratio = None

        # Sortino ratio (only downside deviation)
        downside_returns = returns_array[returns_array < 0]
        if len(downside_returns) > 0:
            downside_deviation = np.std(downside_returns) * np.sqrt(252)
            if downside_deviation > 0:
                sortino_ratio = (
                    annualized_return - risk_free_rate
                ) / downside_deviation
            else:
                sortino_ratio = None
        else:
            sortino_ratio = None

        # Value at Risk (Historical)
        var_historical = np.percentile(returns_array, (1 - confidence_level) * 100)

        # Conditional VaR (Expected Shortfall)
        cvar = returns_array[returns_array <= var_historical].mean()

        # Maximum Drawdown
        cumulative = (1 + returns_array).cumprod()
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()

        # Skewness and Kurtosis
        skewness = stats.skew(returns_array)
        kurtosis = stats.kurtosis(returns_array)

        return {
            "returns_count": len(returns),
            "mean_return": mean_return,
            "std_deviation": std_deviation,
            "annualized_return": annualized_return,
            "annualized_volatility": annualized_volatility,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
            f"var_{int(confidence_level*100)}": var_historical,
            "conditional_var": cvar,
            "max_drawdown": max_drawdown,
            "skewness": skewness,
            "kurtosis": kurtosis,
            "risk_free_rate": risk_free_rate,
        }
    except Exception as e:
        return {"error": f"Failed to calculate risk metrics: {str(e)}"}


@tool_registry.register_tool(
    name="calculate_portfolio_metrics",
    description="Calculate portfolio performance and risk metrics",
    category=ToolCategory.FINANCIAL_CALCULATIONS,
    tags=["portfolio", "performance", "metrics"],
)
async def calculate_portfolio_metrics(
    portfolio_values: List[float],
    benchmark_values: Optional[List[float]] = None,
    risk_free_rate: float = 0.02,
) -> Dict[str, Any]:
    """Calculate portfolio metrics"""
    try:
        # Calculate portfolio returns
        portfolio_returns = []
        for i in range(1, len(portfolio_values)):
            ret = (portfolio_values[i] - portfolio_values[i - 1]) / portfolio_values[
                i - 1
            ]
            portfolio_returns.append(ret)

        # Calculate benchmark returns if provided
        benchmark_returns = None
        if benchmark_values and len(benchmark_values) == len(portfolio_values):
            benchmark_returns = []
            for i in range(1, len(benchmark_values)):
                ret = (
                    benchmark_values[i] - benchmark_values[i - 1]
                ) / benchmark_values[i - 1]
                benchmark_returns.append(ret)

        # Calculate risk metrics
        risk_metrics = await calculate_risk_metrics(portfolio_returns, risk_free_rate)

        # Additional portfolio metrics
        total_return = (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[
            0
        ]

        # CAGR
        n_periods = len(portfolio_values) - 1
        cagr = (portfolio_values[-1] / portfolio_values[0]) ** (1 / n_periods) - 1

        # Alpha and Beta (if benchmark provided)
        alpha = None
        beta = None
        if benchmark_returns and len(portfolio_returns) == len(benchmark_returns):
            covariance = np.cov(portfolio_returns, benchmark_returns)[0, 1]
            benchmark_variance = np.var(benchmark_returns)

            if benchmark_variance > 0:
                beta = covariance / benchmark_variance

                # Alpha calculation
                portfolio_mean = np.mean(portfolio_returns)
                benchmark_mean = np.mean(benchmark_returns)
                alpha = portfolio_mean - (
                    risk_free_rate / 252
                    + beta * (benchmark_mean - risk_free_rate / 252)
                )

        # Information ratio
        information_ratio = None
        if benchmark_returns:
            active_returns = np.array(portfolio_returns) - np.array(benchmark_returns)
            if len(active_returns) > 0 and np.std(active_returns) > 0:
                information_ratio = (
                    np.mean(active_returns) / np.std(active_returns) * np.sqrt(252)
                )

        # Treynor ratio
        treynor_ratio = None
        if beta and beta != 0:
            portfolio_mean = np.mean(portfolio_returns)
            treynor_ratio = (portfolio_mean * 252 - risk_free_rate) / beta

        return {
            **risk_metrics,
            "total_return": total_return,
            "cagr": cagr,
            "portfolio_beta": beta,
            "portfolio_alpha": alpha,
            "information_ratio": information_ratio,
            "treynor_ratio": treynor_ratio,
            "initial_value": portfolio_values[0],
            "final_value": portfolio_values[-1],
            "periods": n_periods,
            "has_benchmark": benchmark_values is not None,
        }
    except Exception as e:
        return {"error": f"Failed to calculate portfolio metrics: {str(e)}"}


@tool_registry.register_tool(
    name="calculate_present_value",
    description="Calculate present value of future cash flows",
    category=ToolCategory.FINANCIAL_CALCULATIONS,
    tags=["present_value", "discounting", "valuation"],
)
async def calculate_present_value(
    cash_flows: List[float],
    discount_rate: float = 0.1,
    growth_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Calculate present value of cash flows"""
    try:
        pv = 0
        discounted_cash_flows = []

        for i, cf in enumerate(cash_flows):
            # Apply growth rate if specified
            if growth_rate is not None:
                cf = cf * ((1 + growth_rate) ** i)

            # Discount to present value
            discount_factor = 1 / ((1 + discount_rate) ** (i + 1))
            discounted = cf * discount_factor
            pv += discounted

            discounted_cash_flows.append(
                {
                    "period": i + 1,
                    "cash_flow": cf,
                    "discount_factor": discount_factor,
                    "present_value": discounted,
                }
            )

        # Calculate NPV if initial investment provided
        npv = None
        if len(cash_flows) > 0:
            npv = pv + cash_flows[0]  # First cash flow is typically initial investment

        return {
            "present_value": pv,
            "net_present_value": npv,
            "discount_rate": discount_rate,
            "growth_rate": growth_rate,
            "cash_flow_count": len(cash_flows),
            "discounted_cash_flows": discounted_cash_flows,
        }
    except Exception as e:
        return {"error": f"Failed to calculate present value: {str(e)}"}


@tool_registry.register_tool(
    name="calculate_loan_payment",
    description="Calculate loan payment amounts and amortization schedule",
    category=ToolCategory.FINANCIAL_CALCULATIONS,
    tags=["loan", "mortgage", "payment", "amortization"],
)
async def calculate_loan_payment(
    principal: float,
    annual_interest_rate: float,
    loan_term_years: int,
    payments_per_year: int = 12,
) -> Dict[str, Any]:
    """Calculate loan payment and amortization schedule"""
    try:
        # Convert annual rate to periodic rate
        periodic_rate = annual_interest_rate / payments_per_year

        # Total number of payments
        n_payments = loan_term_years * payments_per_year

        # Calculate payment using loan formula
        if periodic_rate == 0:
            payment = principal / n_payments
        else:
            payment = (
                principal
                * (periodic_rate * (1 + periodic_rate) ** n_payments)
                / ((1 + periodic_rate) ** n_payments - 1)
            )

        # Generate amortization schedule
        schedule = []
        remaining_balance = principal

        for period in range(1, n_payments + 1):
            interest_payment = remaining_balance * periodic_rate
            principal_payment = payment - interest_payment
            remaining_balance -= principal_payment

            # Handle rounding errors
            if period == n_payments:
                principal_payment += remaining_balance
                remaining_balance = 0

            schedule.append(
                {
                    "period": period,
                    "payment": payment,
                    "interest": interest_payment,
                    "principal": principal_payment,
                    "remaining_balance": max(0, remaining_balance),
                }
            )

        # Summary
        total_payments = payment * n_payments
        total_interest = total_payments - principal

        return {
            "principal": principal,
            "annual_interest_rate": annual_interest_rate,
            "loan_term_years": loan_term_years,
            "payments_per_year": payments_per_year,
            "monthly_payment": payment,
            "total_payments": total_payments,
            "total_interest": total_interest,
            "interest_to_principal_ratio": total_interest / principal,
            "amortization_schedule": schedule[:12],  # First year only for brevity
            "schedule_complete": len(schedule),
        }
    except Exception as e:
        return {"error": f"Failed to calculate loan payment: {str(e)}"}
