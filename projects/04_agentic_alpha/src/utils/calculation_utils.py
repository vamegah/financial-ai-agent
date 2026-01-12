"""
Financial Calculation Utilities for Agentic Alpha
Advanced financial calculations for trading and risk management.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime, timedelta
from scipy import stats
from scipy.optimize import minimize
import warnings

warnings.filterwarnings("ignore")


class FinancialCalculator:
    """Advanced financial calculations"""

    def __init__(self, risk_free_rate: float = 0.02, trading_days: int = 252):
        self.risk_free_rate = risk_free_rate
        self.trading_days = trading_days

    def calculate_present_value(
        self,
        future_value: float,
        rate: float,
        periods: int,
        compounding: str = "annual",
    ) -> float:
        """
        Calculate present value

        Args:
            future_value: Future value
            rate: Interest rate (decimal)
            periods: Number of periods
            compounding: Compounding frequency

        Returns:
            Present value
        """
        if compounding == "annual":
            return future_value / ((1 + rate) ** periods)
        elif compounding == "semi_annual":
            return future_value / ((1 + rate / 2) ** (2 * periods))
        elif compounding == "quarterly":
            return future_value / ((1 + rate / 4) ** (4 * periods))
        elif compounding == "monthly":
            return future_value / ((1 + rate / 12) ** (12 * periods))
        elif compounding == "continuous":
            return future_value * np.exp(-rate * periods)
        else:
            return future_value / ((1 + rate) ** periods)

    def calculate_future_value(
        self,
        present_value: float,
        rate: float,
        periods: int,
        compounding: str = "annual",
    ) -> float:
        """
        Calculate future value

        Args:
            present_value: Present value
            rate: Interest rate (decimal)
            periods: Number of periods
            compounding: Compounding frequency

        Returns:
            Future value
        """
        if compounding == "annual":
            return present_value * ((1 + rate) ** periods)
        elif compounding == "semi_annual":
            return present_value * ((1 + rate / 2) ** (2 * periods))
        elif compounding == "quarterly":
            return present_value * ((1 + rate / 4) ** (4 * periods))
        elif compounding == "monthly":
            return present_value * ((1 + rate / 12) ** (12 * periods))
        elif compounding == "continuous":
            return present_value * np.exp(rate * periods)
        else:
            return present_value * ((1 + rate) ** periods)

    def calculate_annuity_payment(
        self,
        present_value: float,
        rate: float,
        periods: int,
        annuity_type: str = "ordinary",
    ) -> float:
        """
        Calculate annuity payment

        Args:
            present_value: Present value of annuity
            rate: Interest rate per period (decimal)
            periods: Number of periods
            annuity_type: 'ordinary' or 'due'

        Returns:
            Annuity payment
        """
        if rate == 0:
            return present_value / periods

        if annuity_type == "ordinary":
            # Ordinary annuity (payments at end of period)
            payment = present_value * rate / (1 - (1 + rate) ** -periods)
        else:
            # Annuity due (payments at beginning of period)
            payment = present_value * rate / ((1 + rate) * (1 - (1 + rate) ** -periods))

        return payment

    def calculate_loan_payment(
        self,
        loan_amount: float,
        annual_rate: float,
        years: int,
        payments_per_year: int = 12,
    ) -> float:
        """
        Calculate loan payment

        Args:
            loan_amount: Loan amount
            annual_rate: Annual interest rate (decimal)
            years: Loan term in years
            payments_per_year: Number of payments per year

        Returns:
            Monthly payment
        """
        total_payments = years * payments_per_year
        period_rate = annual_rate / payments_per_year

        if period_rate == 0:
            return loan_amount / total_payments

        payment = loan_amount * period_rate / (1 - (1 + period_rate) ** -total_payments)
        return payment

    def calculate_interest_rate(
        self,
        present_value: float,
        future_value: float,
        periods: int,
        compounding: str = "annual",
    ) -> float:
        """
        Calculate interest rate

        Args:
            present_value: Present value
            future_value: Future value
            periods: Number of periods
            compounding: Compounding frequency

        Returns:
            Interest rate (decimal)
        """
        if present_value <= 0 or future_value <= 0:
            return 0.0

        if compounding == "annual":
            rate = (future_value / present_value) ** (1 / periods) - 1
        elif compounding == "semi_annual":
            rate = 2 * ((future_value / present_value) ** (1 / (2 * periods)) - 1)
        elif compounding == "quarterly":
            rate = 4 * ((future_value / present_value) ** (1 / (4 * periods)) - 1)
        elif compounding == "monthly":
            rate = 12 * ((future_value / present_value) ** (1 / (12 * periods)) - 1)
        elif compounding == "continuous":
            rate = np.log(future_value / present_value) / periods
        else:
            rate = (future_value / present_value) ** (1 / periods) - 1

        return rate

    def calculate_black_scholes(
        self,
        S: float,  # Current stock price
        K: float,  # Strike price
        T: float,  # Time to expiration (years)
        r: float,  # Risk-free rate
        sigma: float,  # Volatility
        option_type: str = "call",
    ) -> float:
        """
        Calculate Black-Scholes option price

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (years)
            r: Risk-free rate
            sigma: Volatility
            option_type: 'call' or 'put'

        Returns:
            Option price
        """
        if T <= 0:
            if option_type == "call":
                return max(0, S - K)
            else:
                return max(0, K - S)

        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        if option_type == "call":
            price = S * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)
        else:  # put
            price = K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)

        return price

    def calculate_greeks(
        self,
        S: float,  # Current stock price
        K: float,  # Strike price
        T: float,  # Time to expiration (years)
        r: float,  # Risk-free rate
        sigma: float,  # Volatility
        option_type: str = "call",
    ) -> Dict[str, float]:
        """
        Calculate option Greeks

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (years)
            r: Risk-free rate
            sigma: Volatility
            option_type: 'call' or 'put'

        Returns:
            Dictionary of Greeks
        """
        if T <= 0:
            # At expiration
            if option_type == "call":
                delta = 1.0 if S > K else 0.0
                gamma = 0.0
                theta = 0.0
                vega = 0.0
                rho = 0.0
            else:  # put
                delta = -1.0 if S < K else 0.0
                gamma = 0.0
                theta = 0.0
                vega = 0.0
                rho = 0.0
        else:
            d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)

            # Calculate PDF of standard normal
            pdf_d1 = stats.norm.pdf(d1)

            if option_type == "call":
                delta = stats.norm.cdf(d1)
                gamma = pdf_d1 / (S * sigma * np.sqrt(T))
                theta = -(S * pdf_d1 * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(
                    -r * T
                ) * stats.norm.cdf(d2)
                vega = S * np.sqrt(T) * pdf_d1
                rho = K * T * np.exp(-r * T) * stats.norm.cdf(d2)
            else:  # put
                delta = stats.norm.cdf(d1) - 1
                gamma = pdf_d1 / (S * sigma * np.sqrt(T))
                theta = -(S * pdf_d1 * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(
                    -r * T
                ) * stats.norm.cdf(-d2)
                vega = S * np.sqrt(T) * pdf_d1
                rho = -K * T * np.exp(-r * T) * stats.norm.cdf(-d2)

        # Adjust for per unit changes
        theta = theta / 365  # Per day
        vega = vega / 100  # Per 1% change in volatility
        rho = rho / 100  # Per 1% change in interest rate

        return {
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
            "vega": vega,
            "rho": rho,
        }

    def calculate_var_monte_carlo(
        self,
        portfolio_value: float,
        returns: pd.Series,
        confidence_level: float = 0.95,
        time_horizon: int = 1,
        simulations: int = 10000,
    ) -> float:
        """
        Calculate Value at Risk using Monte Carlo simulation

        Args:
            portfolio_value: Current portfolio value
            returns: Historical returns series
            confidence_level: Confidence level (0.95 for 95%)
            time_horizon: Time horizon in days
            simulations: Number of simulations

        Returns:
            VaR (absolute value)
        """
        if returns.empty:
            return 0.0

        # Estimate parameters from historical returns
        mu = returns.mean()
        sigma = returns.std()

        # Generate simulated returns
        simulated_returns = np.random.normal(mu, sigma, (simulations, time_horizon))

        # Calculate portfolio values
        portfolio_values = portfolio_value * (1 + simulated_returns).prod(axis=1)

        # Calculate VaR
        var_percentile = np.percentile(portfolio_values, (1 - confidence_level) * 100)
        var_absolute = portfolio_value - var_percentile

        return max(0, var_absolute)

    def calculate_portfolio_variance(
        self, weights: np.ndarray, covariance_matrix: pd.DataFrame
    ) -> float:
        """
        Calculate portfolio variance

        Args:
            weights: Portfolio weights
            covariance_matrix: Covariance matrix

        Returns:
            Portfolio variance
        """
        return weights.T @ covariance_matrix.values @ weights

    def calculate_efficient_frontier(
        self,
        expected_returns: pd.Series,
        covariance_matrix: pd.DataFrame,
        risk_free_rate: float = 0.02,
        n_portfolios: int = 100,
    ) -> Dict[str, Any]:
        """
        Calculate efficient frontier

        Args:
            expected_returns: Expected returns for assets
            covariance_matrix: Covariance matrix
            risk_free_rate: Risk-free rate
            n_portfolios: Number of portfolios to generate

        Returns:
            Efficient frontier data
        """
        n_assets = len(expected_returns)

        # Generate random portfolios
        portfolios = []

        for _ in range(n_portfolios):
            # Generate random weights
            weights = np.random.random(n_assets)
            weights = weights / weights.sum()

            # Calculate portfolio metrics
            expected_return = np.dot(weights, expected_returns)
            portfolio_variance = self.calculate_portfolio_variance(
                weights, covariance_matrix
            )
            portfolio_volatility = np.sqrt(portfolio_variance)
            sharpe_ratio = (expected_return - risk_free_rate) / portfolio_volatility

            portfolios.append(
                {
                    "weights": weights.tolist(),
                    "expected_return": expected_return,
                    "volatility": portfolio_volatility,
                    "sharpe_ratio": sharpe_ratio,
                }
            )

        # Find minimum variance portfolio
        def minimize_variance(weights):
            return self.calculate_portfolio_variance(weights, covariance_matrix)

        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(n_assets)]
        initial_weights = np.ones(n_assets) / n_assets

        min_var_result = minimize(
            minimize_variance,
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )

        min_var_weights = min_var_result.x
        min_var_return = np.dot(min_var_weights, expected_returns)
        min_var_volatility = np.sqrt(min_var_result.fun)

        # Find maximum Sharpe ratio portfolio (tangency portfolio)
        def negative_sharpe(weights):
            portfolio_return = np.dot(weights, expected_returns)
            portfolio_volatility = np.sqrt(
                self.calculate_portfolio_variance(weights, covariance_matrix)
            )
            return -(portfolio_return - risk_free_rate) / portfolio_volatility

        max_sharpe_result = minimize(
            negative_sharpe,
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )

        max_sharpe_weights = max_sharpe_result.x
        max_sharpe_return = np.dot(max_sharpe_weights, expected_returns)
        max_sharpe_volatility = np.sqrt(
            self.calculate_portfolio_variance(max_sharpe_weights, covariance_matrix)
        )
        max_sharpe_ratio = (max_sharpe_return - risk_free_rate) / max_sharpe_volatility

        return {
            "portfolios": portfolios,
            "minimum_variance_portfolio": {
                "weights": min_var_weights.tolist(),
                "expected_return": min_var_return,
                "volatility": min_var_volatility,
                "sharpe_ratio": (min_var_return - risk_free_rate) / min_var_volatility,
            },
            "maximum_sharpe_portfolio": {
                "weights": max_sharpe_weights.tolist(),
                "expected_return": max_sharpe_return,
                "volatility": max_sharpe_volatility,
                "sharpe_ratio": max_sharpe_ratio,
            },
            "risk_free_rate": risk_free_rate,
            "efficient_frontier": self._calculate_efficient_frontier_points(
                expected_returns, covariance_matrix, min_var_return, max_sharpe_return
            ),
        }

    def _calculate_efficient_frontier_points(
        self,
        expected_returns: pd.Series,
        covariance_matrix: pd.DataFrame,
        min_return: float,
        max_return: float,
        n_points: int = 50,
    ) -> List[Dict[str, float]]:
        """
        Calculate points on the efficient frontier
        """
        n_assets = len(expected_returns)
        frontier_points = []

        target_returns = np.linspace(min_return, max_return, n_points)

        for target_return in target_returns:
            # Minimize variance for given target return
            def portfolio_variance(weights):
                return self.calculate_portfolio_variance(weights, covariance_matrix)

            constraints = [
                {"type": "eq", "fun": lambda w: np.sum(w) - 1},
                {
                    "type": "eq",
                    "fun": lambda w: np.dot(w, expected_returns) - target_return,
                },
            ]
            bounds = [(0, 1) for _ in range(n_assets)]
            initial_weights = np.ones(n_assets) / n_assets

            result = minimize(
                portfolio_variance,
                initial_weights,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
            )

            if result.success:
                frontier_points.append(
                    {
                        "expected_return": target_return,
                        "volatility": np.sqrt(result.fun),
                        "weights": result.x.tolist(),
                    }
                )

        return frontier_points

    def calculate_bond_price(
        self,
        face_value: float,
        coupon_rate: float,
        years_to_maturity: int,
        market_rate: float,
        payments_per_year: int = 2,
    ) -> float:
        """
        Calculate bond price

        Args:
            face_value: Face value of bond
            coupon_rate: Annual coupon rate (decimal)
            years_to_maturity: Years to maturity
            market_rate: Market interest rate (decimal)
            payments_per_year: Number of coupon payments per year

        Returns:
            Bond price
        """
        total_payments = years_to_maturity * payments_per_year
        period_rate = market_rate / payments_per_year
        coupon_payment = (face_value * coupon_rate) / payments_per_year

        if period_rate == 0:
            return face_value + (coupon_payment * total_payments)

        # Present value of coupon payments
        pv_coupons = (
            coupon_payment * (1 - (1 + period_rate) ** -total_payments) / period_rate
        )

        # Present value of face value
        pv_face = face_value / ((1 + period_rate) ** total_payments)

        return pv_coupons + pv_face

    def calculate_yield_to_maturity(
        self,
        bond_price: float,
        face_value: float,
        coupon_rate: float,
        years_to_maturity: int,
        payments_per_year: int = 2,
    ) -> float:
        """
        Calculate yield to maturity

        Args:
            bond_price: Current bond price
            face_value: Face value of bond
            coupon_rate: Annual coupon rate (decimal)
            years_to_maturity: Years to maturity
            payments_per_year: Number of coupon payments per year

        Returns:
            Yield to maturity (annual, decimal)
        """
        total_payments = years_to_maturity * payments_per_year
        coupon_payment = (face_value * coupon_rate) / payments_per_year

        # Use numerical methods to solve for YTM
        def bond_price_equation(ytm):
            period_ytm = ytm / payments_per_year
            if period_ytm == 0:
                return face_value + (coupon_payment * total_payments) - bond_price

            pv_coupons = (
                coupon_payment * (1 - (1 + period_ytm) ** -total_payments) / period_ytm
            )
            pv_face = face_value / ((1 + period_ytm) ** total_payments)
            return (pv_coupons + pv_face) - bond_price

        # Use binary search
        lower = 0.0
        upper = 1.0  # 100% upper bound

        for _ in range(50):  # 50 iterations for precision
            mid = (lower + upper) / 2
            if bond_price_equation(mid) * bond_price_equation(lower) <= 0:
                upper = mid
            else:
                lower = mid

        return (lower + upper) / 2

    def calculate_duration(
        self,
        face_value: float,
        coupon_rate: float,
        years_to_maturity: int,
        market_rate: float,
        payments_per_year: int = 2,
    ) -> float:
        """
        Calculate Macaulay duration

        Args:
            face_value: Face value of bond
            coupon_rate: Annual coupon rate (decimal)
            years_to_maturity: Years to maturity
            market_rate: Market interest rate (decimal)
            payments_per_year: Number of coupon payments per year

        Returns:
            Macaulay duration (in years)
        """
        total_payments = years_to_maturity * payments_per_year
        period_rate = market_rate / payments_per_year
        coupon_payment = (face_value * coupon_rate) / payments_per_year

        # Calculate bond price
        bond_price = self.calculate_bond_price(
            face_value, coupon_rate, years_to_maturity, market_rate, payments_per_year
        )

        if bond_price == 0:
            return 0.0

        # Calculate weighted average time
        weighted_time_sum = 0

        for t in range(1, total_payments + 1):
            if t < total_payments:
                cash_flow = coupon_payment
            else:
                cash_flow = coupon_payment + face_value

            pv_cash_flow = cash_flow / ((1 + period_rate) ** t)
            weighted_time_sum += (t / payments_per_year) * pv_cash_flow

        duration = weighted_time_sum / bond_price
        return duration

    def calculate_convexity(
        self,
        face_value: float,
        coupon_rate: float,
        years_to_maturity: int,
        market_rate: float,
        payments_per_year: int = 2,
    ) -> float:
        """
        Calculate bond convexity

        Args:
            face_value: Face value of bond
            coupon_rate: Annual coupon rate (decimal)
            years_to_maturity: Years to maturity
            market_rate: Market interest rate (decimal)
            payments_per_year: Number of coupon payments per year

        Returns:
            Convexity
        """
        total_payments = years_to_maturity * payments_per_year
        period_rate = market_rate / payments_per_year
        coupon_payment = (face_value * coupon_rate) / payments_per_year

        # Calculate bond price
        bond_price = self.calculate_bond_price(
            face_value, coupon_rate, years_to_maturity, market_rate, payments_per_year
        )

        if bond_price == 0:
            return 0.0

        # Calculate convexity
        convexity_sum = 0

        for t in range(1, total_payments + 1):
            if t < total_payments:
                cash_flow = coupon_payment
            else:
                cash_flow = coupon_payment + face_value

            pv_cash_flow = cash_flow / ((1 + period_rate) ** t)
            time_factor = t * (t + 1) / ((1 + period_rate) ** 2)
            convexity_sum += pv_cash_flow * time_factor

        convexity = convexity_sum / (bond_price * (payments_per_year**2))
        return convexity


# Convenience functions
def calculate_present_value(
    future_value: float, rate: float, periods: int, compounding: str = "annual"
) -> float:
    """Calculate present value"""
    calculator = FinancialCalculator()
    return calculator.calculate_present_value(future_value, rate, periods, compounding)


def calculate_future_value(
    present_value: float, rate: float, periods: int, compounding: str = "annual"
) -> float:
    """Calculate future value"""
    calculator = FinancialCalculator()
    return calculator.calculate_future_value(present_value, rate, periods, compounding)


def calculate_annuity(
    present_value: float, rate: float, periods: int, annuity_type: str = "ordinary"
) -> float:
    """Calculate annuity payment"""
    calculator = FinancialCalculator()
    return calculator.calculate_annuity_payment(
        present_value, rate, periods, annuity_type
    )


def calculate_loan_payment(
    loan_amount: float, annual_rate: float, years: int, payments_per_year: int = 12
) -> float:
    """Calculate loan payment"""
    calculator = FinancialCalculator()
    return calculator.calculate_loan_payment(
        loan_amount, annual_rate, years, payments_per_year
    )


def calculate_interest_rate(
    present_value: float, future_value: float, periods: int, compounding: str = "annual"
) -> float:
    """Calculate interest rate"""
    calculator = FinancialCalculator()
    return calculator.calculate_interest_rate(
        present_value, future_value, periods, compounding
    )


def calculate_black_scholes(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call"
) -> float:
    """Calculate Black-Scholes option price"""
    calculator = FinancialCalculator()
    return calculator.calculate_black_scholes(S, K, T, r, sigma, option_type)


def calculate_greeks(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call"
) -> Dict[str, float]:
    """Calculate option Greeks"""
    calculator = FinancialCalculator()
    return calculator.calculate_greeks(S, K, T, r, sigma, option_type)


def calculate_var_monte_carlo(
    portfolio_value: float,
    returns: pd.Series,
    confidence_level: float = 0.95,
    time_horizon: int = 1,
    simulations: int = 10000,
) -> float:
    """Calculate Value at Risk using Monte Carlo"""
    calculator = FinancialCalculator()
    return calculator.calculate_var_monte_carlo(
        portfolio_value, returns, confidence_level, time_horizon, simulations
    )


def calculate_portfolio_variance(
    weights: np.ndarray, covariance_matrix: pd.DataFrame
) -> float:
    """Calculate portfolio variance"""
    calculator = FinancialCalculator()
    return calculator.calculate_portfolio_variance(weights, covariance_matrix)


def calculate_efficient_frontier(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02,
    n_portfolios: int = 100,
) -> Dict[str, Any]:
    """Calculate efficient frontier"""
    calculator = FinancialCalculator()
    return calculator.calculate_efficient_frontier(
        expected_returns, covariance_matrix, risk_free_rate, n_portfolios
    )
