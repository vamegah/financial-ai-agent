# src/agents/specialized_agents/risk_analyst.py
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import asyncio
import numpy as np
import pandas as pd
from scipy import stats

from src.agents.base_agent import BaseAgent
from src.core.structured_outputs import PydanticOutput
from src.models.analysis_models import RiskAssessment, RiskFactor


@dataclass
class RiskMetrics:
    """Comprehensive risk metrics"""

    volatility: float = 0.0
    beta: float = 1.0
    alpha: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    value_at_risk_95: float = 0.0
    expected_shortfall_95: float = 0.0
    max_drawdown: float = 0.0
    correlation_matrix: Optional[np.ndarray] = None
    stress_test_results: Dict[str, float] = field(default_factory=dict)


class RiskAnalyst(BaseAgent):
    """Specialized agent for risk assessment and analysis"""

    def __init__(
        self,
        confidence_level: float = 0.95,
        historical_window: int = 252,
        memory_manager=None,
    ):  # Trading days in a year
        super().__init__(
            name="RISK_ANALYST",
            description="Senior Risk Analyst with expertise in quantitative risk modeling and stress testing",
            capabilities=["risk_assessment", "portfolio_risk", "stress_testing"],
            model="gpt-4",
            temperature=0.1,
        )

        self.confidence_level = confidence_level
        self.historical_window = historical_window

        # Risk factor models
        self.factor_models = {
            "market": ["SPY"],  # Market factor
            "size": ["IWM", "SPY"],  # Size factor (small vs large cap)
            "value": ["VTV", "VUG"],  # Value vs Growth
            "momentum": ["MTUM", "SPY"],  # Momentum factor
        }

    async def assess_company_risk(
        self,
        ticker: str,
        financial_data: Dict[str, Any],
        ratios: Dict[str, float],
        market_data: Optional[Dict] = None,
    ) -> RiskAssessment:
        """Assess risk for a specific company"""

        # Step 1: Calculate quantitative risk metrics
        quant_metrics = await self._calculate_quantitative_risk(ticker, market_data)

        # Step 2: Analyze fundamental risk factors
        fundamental_risk = self._analyze_fundamental_risk(financial_data, ratios)

        # Step 3: Assess industry and market risk
        market_risk = await self._assess_market_risk(ticker, market_data)

        # Step 4: Generate overall risk assessment
        overall_risk = self._calculate_overall_risk(
            quant_metrics, fundamental_risk, market_risk
        )

        # Step 5: Generate risk factors with LLM
        risk_factors = await self._generate_risk_factors(
            ticker=ticker,
            quant_metrics=quant_metrics,
            fundamental_data=financial_data,
            market_context=market_data,
        )

        return RiskAssessment(
            ticker=ticker,
            overall_risk_score=overall_risk["score"],
            risk_level=overall_risk["level"],
            quant_metrics=quant_metrics.__dict__,
            fundamental_risk=fundamental_risk,
            market_risk=market_risk,
            risk_factors=risk_factors,
            assessment_date=datetime.now().isoformat(),
            confidence_score=overall_risk["confidence"],
        )

    async def calculate_portfolio_risk(
        self,
        holdings: List[Dict[str, Any]],
        portfolio_weights: List[float],
        historical_returns: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Calculate portfolio-level risk metrics"""

        if len(holdings) != len(portfolio_weights):
            raise ValueError("Holdings and weights must have same length")

        # Get returns data if not provided
        if historical_returns is None:
            historical_returns = await self._fetch_historical_returns(
                [h["ticker"] for h in holdings]
            )

        # Calculate portfolio returns
        portfolio_returns = self._calculate_portfolio_returns(
            historical_returns, portfolio_weights
        )

        # Calculate risk metrics
        risk_metrics = self._calculate_portfolio_risk_metrics(portfolio_returns)

        # Calculate diversification metrics
        diversification = self._calculate_diversification_metrics(
            historical_returns, portfolio_weights
        )

        # Perform stress tests
        stress_tests = self._perform_stress_tests(portfolio_returns, portfolio_weights)

        return {
            "portfolio_risk_metrics": risk_metrics,
            "diversification_metrics": diversification,
            "stress_test_results": stress_tests,
            "component_risks": await self._calculate_component_risks(
                holdings, portfolio_weights
            ),
            "risk_decomposition": self._decompose_portfolio_risk(
                historical_returns, portfolio_weights
            ),
        }

    async def perform_stress_testing(
        self, portfolio_returns: pd.Series, scenarios: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Perform stress testing under various scenarios"""

        results = {}

        for scenario in scenarios:
            scenario_name = scenario.get("name", f"Scenario_{len(results)}")
            scenario_type = scenario.get("type", "historical")

            if scenario_type == "historical":
                # Use historical worst periods
                result = self._historical_stress_test(portfolio_returns, scenario)
            elif scenario_type == "hypothetical":
                # Apply hypothetical shocks
                result = self._hypothetical_stress_test(portfolio_returns, scenario)
            elif scenario_type == "monte_carlo":
                # Monte Carlo simulation
                result = await self._monte_carlo_stress_test(
                    portfolio_returns, scenario
                )
            else:
                result = {"error": f"Unknown scenario type: {scenario_type}"}

            results[scenario_name] = result

        return {
            "stress_tests": results,
            "worst_case_scenario": min(
                results.items(), key=lambda x: x[1].get("portfolio_loss", 0)
            ),
            "scenario_count": len(results),
            "performed_at": datetime.now().isoformat(),
        }

    async def analyze_counterparty_risk(
        self, counterparty_data: Dict[str, Any], exposure_amount: float
    ) -> Dict[str, Any]:
        """Analyze counterparty credit risk"""

        # Extract credit metrics
        credit_metrics = {
            "credit_rating": counterparty_data.get("credit_rating", "NR"),
            "probability_of_default": counterparty_data.get("pd", 0.01),
            "loss_given_default": counterparty_data.get("lgd", 0.40),
            "exposure_at_default": exposure_amount,
        }

        # Calculate expected loss
        expected_loss = (
            credit_metrics["probability_of_default"]
            * credit_metrics["loss_given_default"]
            * credit_metrics["exposure_at_default"]
        )

        # Calculate credit value adjustment (CVA)
        cva = await self._calculate_cva(
            exposure_amount,
            credit_metrics["probability_of_default"],
            credit_metrics["loss_given_default"],
        )

        # Generate risk assessment
        risk_assessment = await self._assess_counterparty_risk_level(
            credit_metrics, expected_loss, cva
        )

        return {
            "counterparty_id": counterparty_data.get("id", "unknown"),
            "credit_metrics": credit_metrics,
            "expected_loss": expected_loss,
            "credit_value_adjustment": cva,
            "risk_assessment": risk_assessment,
            "recommendations": self._generate_counterparty_recommendations(
                risk_assessment
            ),
            "calculated_at": datetime.now().isoformat(),
        }

    async def monitor_risk_thresholds(
        self, current_metrics: Dict[str, float], thresholds: Dict[str, float]
    ) -> Dict[str, Any]:
        """Monitor risk metrics against thresholds"""

        breaches = {}
        warnings = {}

        for metric, threshold in thresholds.items():
            if metric in current_metrics:
                current_value = current_metrics[metric]

                # Check for breach
                if current_value > threshold:
                    breaches[metric] = {
                        "current_value": current_value,
                        "threshold": threshold,
                        "breach_amount": current_value - threshold,
                        "severity": self._calculate_breach_severity(
                            current_value, threshold
                        ),
                    }
                elif current_value > threshold * 0.8:  # Warning at 80% of threshold
                    warnings[metric] = {
                        "current_value": current_value,
                        "threshold": threshold,
                        "warning_level": "high",
                    }
                elif current_value > threshold * 0.6:  # Warning at 60% of threshold
                    warnings[metric] = {
                        "current_value": current_value,
                        "threshold": threshold,
                        "warning_level": "medium",
                    }

        return {
            "monitoring_date": datetime.now().isoformat(),
            "breaches": breaches,
            "warnings": warnings,
            "metrics_monitored": len(thresholds),
            "breach_count": len(breaches),
            "warning_count": len(warnings),
            "recommended_actions": self._generate_threshold_actions(breaches, warnings),
        }

    # Helper methods for risk calculations

    async def _calculate_quantitative_risk(
        self, ticker: str, market_data: Optional[Dict]
    ) -> RiskMetrics:
        """Calculate quantitative risk metrics"""

        # Fetch historical returns if not provided
        if market_data is None:
            from src.tools.market_data_tools import MarketDataFetcher

            fetcher = MarketDataFetcher()
            market_data = await fetcher.fetch_historical_prices(
                tickers=[ticker, "SPY"], period="1y"  # Include market benchmark
            )

        # Calculate returns
        returns = self._calculate_returns(market_data.get(ticker, []))
        market_returns = self._calculate_returns(market_data.get("SPY", []))

        if len(returns) < 20 or len(market_returns) < 20:
            # Insufficient data, return default metrics
            return RiskMetrics()

        # Calculate volatility (annualized)
        volatility = np.std(returns) * np.sqrt(252)

        # Calculate beta and alpha
        if len(returns) == len(market_returns):
            beta, alpha = self._calculate_beta_alpha(returns, market_returns)
        else:
            beta, alpha = 1.0, 0.0

        # Calculate Sharpe ratio (assuming risk-free rate = 0.02)
        sharpe = self._calculate_sharpe_ratio(returns, risk_free_rate=0.02)

        # Calculate Sortino ratio
        sortino = self._calculate_sortino_ratio(returns, risk_free_rate=0.02)

        # Calculate Value at Risk
        var_95 = self._calculate_var(returns, confidence=self.confidence_level)
        es_95 = self._calculate_expected_shortfall(
            returns, confidence=self.confidence_level
        )

        # Calculate maximum drawdown
        max_dd = self._calculate_max_drawdown(returns)

        return RiskMetrics(
            volatility=volatility,
            beta=beta,
            alpha=alpha,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            value_at_risk_95=var_95,
            expected_shortfall_95=es_95,
            max_drawdown=max_dd,
        )

    def _analyze_fundamental_risk(
        self, financial_data: Dict[str, Any], ratios: Dict[str, float]
    ) -> Dict[str, Any]:
        """Analyze fundamental risk factors"""

        risk_factors = {}

        # Leverage risk
        debt_to_equity = ratios.get("debt_to_equity", 0)
        if debt_to_equity > 2.0:
            risk_factors["leverage_risk"] = "high"
        elif debt_to_equity > 1.0:
            risk_factors["leverage_risk"] = "medium"
        else:
            risk_factors["leverage_risk"] = "low"

        # Liquidity risk
        current_ratio = ratios.get("current_ratio", 0)
        if current_ratio < 1.0:
            risk_factors["liquidity_risk"] = "high"
        elif current_ratio < 1.5:
            risk_factors["liquidity_risk"] = "medium"
        else:
            risk_factors["liquidity_risk"] = "low"

        # Profitability risk
        net_margin = ratios.get("net_margin", 0)
        if net_margin < 0:
            risk_factors["profitability_risk"] = "high"
        elif net_margin < 0.05:
            risk_factors["profitability_risk"] = "medium"
        else:
            risk_factors["profitability_risk"] = "low"

        # Revenue concentration risk (simplified)
        revenue_growth = financial_data.get("revenue_growth", 0)
        if revenue_growth < -0.1:
            risk_factors["revenue_risk"] = "high"
        elif revenue_growth < 0:
            risk_factors["revenue_risk"] = "medium"
        else:
            risk_factors["revenue_risk"] = "low"

        return risk_factors

    async def _assess_market_risk(
        self, ticker: str, market_data: Optional[Dict]
    ) -> Dict[str, Any]:
        """Assess market and industry risk"""

        # Get industry information
        from src.tools.market_data_tools import MarketDataFetcher

        fetcher = MarketDataFetcher()

        try:
            info = await fetcher.get_company_info(ticker)
            industry = info.get("industry", "Unknown")
            sector = info.get("sector", "Unknown")

            # Assess industry risk (simplified)
            high_risk_industries = ["Biotechnology", "Oil & Gas", "Airlines"]
            medium_risk_industries = ["Technology", "Retail", "Automotive"]

            if industry in high_risk_industries:
                industry_risk = "high"
            elif industry in medium_risk_industries:
                industry_risk = "medium"
            else:
                industry_risk = "low"

            # Market risk based on beta
            if market_data:
                returns = self._calculate_returns(market_data.get(ticker, []))
                market_returns = self._calculate_returns(market_data.get("SPY", []))

                if len(returns) == len(market_returns) and len(returns) > 20:
                    beta, _ = self._calculate_beta_alpha(returns, market_returns)

                    if beta > 1.5:
                        market_risk_level = "high"
                    elif beta > 1.0:
                        market_risk_level = "medium_high"
                    elif beta > 0.5:
                        market_risk_level = "medium"
                    else:
                        market_risk_level = "low"
                else:
                    market_risk_level = "medium"
            else:
                market_risk_level = "medium"

            return {
                "industry": industry,
                "sector": sector,
                "industry_risk": industry_risk,
                "market_risk": market_risk_level,
                "systemic_risk": "medium",  # Default
            }

        except Exception:
            return {
                "industry": "Unknown",
                "sector": "Unknown",
                "industry_risk": "medium",
                "market_risk": "medium",
                "systemic_risk": "medium",
            }

    def _calculate_overall_risk(
        self,
        quant_metrics: RiskMetrics,
        fundamental_risk: Dict[str, Any],
        market_risk: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Calculate overall risk score and level"""

        # Weight different risk components
        weights = {"quantitative": 0.4, "fundamental": 0.3, "market": 0.3}

        # Quantitative risk score (0-100)
        quant_score = 0
        if quant_metrics.volatility > 0:
            # Higher volatility = higher risk
            vol_score = min(100, quant_metrics.volatility * 100)
            var_score = min(100, abs(quant_metrics.value_at_risk_95) * 200)
            dd_score = min(100, abs(quant_metrics.max_drawdown) * 100)
            quant_score = (vol_score + var_score + dd_score) / 3

        # Fundamental risk score
        fundamental_scores = {"high": 80, "medium": 50, "low": 20}

        fund_scores = []
        for risk_level in fundamental_risk.values():
            if risk_level in fundamental_scores:
                fund_scores.append(fundamental_scores[risk_level])

        fundamental_score = sum(fund_scores) / len(fund_scores) if fund_scores else 50

        # Market risk score
        market_risk_scores = {"high": 80, "medium_high": 65, "medium": 50, "low": 20}

        market_score = market_risk_scores.get(
            market_risk.get("market_risk", "medium"), 50
        )
        industry_score = fundamental_scores.get(
            market_risk.get("industry_risk", "medium"), 50
        )
        market_overall = (market_score + industry_score) / 2

        # Calculate weighted overall score
        overall_score = (
            weights["quantitative"] * quant_score
            + weights["fundamental"] * fundamental_score
            + weights["market"] * market_overall
        )

        # Determine risk level
        if overall_score >= 70:
            risk_level = "high"
        elif overall_score >= 40:
            risk_level = "medium"
        else:
            risk_level = "low"

        # Calculate confidence (simplified)
        confidence = 0.7  # Base confidence

        # Adjust based on data quality
        if quant_metrics.volatility == 0:  # No quantitative data
            confidence *= 0.8

        return {
            "score": overall_score,
            "level": risk_level,
            "confidence": confidence,
            "component_scores": {
                "quantitative": quant_score,
                "fundamental": fundamental_score,
                "market": market_overall,
            },
        }

    async def _generate_risk_factors(
        self,
        ticker: str,
        quant_metrics: RiskMetrics,
        fundamental_data: Dict[str, Any],
        market_context: Optional[Dict],
    ) -> List[RiskFactor]:
        """Generate detailed risk factors using LLM"""

        prompt = f"""
        Analyze the risk factors for {ticker} based on the following data:
        
        Quantitative Risk Metrics:
        - Volatility: {quant_metrics.volatility:.2%}
        - Beta: {quant_metrics.beta:.2f}
        - Value at Risk (95%): {quant_metrics.value_at_risk_95:.2%}
        - Maximum Drawdown: {quant_metrics.max_drawdown:.2%}
        
        Fundamental Data (Key metrics):
        - Revenue Growth: {fundamental_data.get('revenue_growth', 0):.2%}
        - Net Margin: {fundamental_data.get('net_margin', 0):.2%}
        - Debt to Equity: {fundamental_data.get('debt_to_equity', 0):.2f}
        
        Generate 5-7 key risk factors with:
        1. Risk factor name/type
        2. Severity (high/medium/low)
        3. Likelihood (high/medium/low)
        4. Impact description
        5. Mitigation suggestions
        
        Format as JSON list.
        """

        class RiskFactorResponse(PydanticOutput):
            risk_factors: List[RiskFactor]

        response = await self.call_llm(prompt, RiskFactorResponse)
        return response.risk_factors if hasattr(response, "risk_factors") else []

    # Quantitative calculation methods

    def _calculate_returns(self, price_data: List[Dict[str, Any]]) -> np.ndarray:
        """Calculate returns from price data"""
        if not price_data or len(price_data) < 2:
            return np.array([])

        prices = [p.get("close", 0) for p in price_data if p.get("close")]
        if len(prices) < 2:
            return np.array([])

        returns = np.diff(prices) / prices[:-1]
        return returns

    def _calculate_beta_alpha(
        self, asset_returns: np.ndarray, market_returns: np.ndarray
    ) -> Tuple[float, float]:
        """Calculate beta and alpha"""
        if len(asset_returns) != len(market_returns) or len(asset_returns) < 2:
            return 1.0, 0.0

        # Ensure same length
        min_len = min(len(asset_returns), len(market_returns))
        asset_returns = asset_returns[:min_len]
        market_returns = market_returns[:min_len]

        # Calculate beta (covariance / variance)
        covariance = np.cov(asset_returns, market_returns)[0, 1]
        market_variance = np.var(market_returns)

        if market_variance == 0:
            beta = 1.0
        else:
            beta = covariance / market_variance

        # Calculate alpha (mean return - beta * mean market return)
        alpha = np.mean(asset_returns) - beta * np.mean(market_returns)

        return beta, alpha

    def _calculate_sharpe_ratio(
        self, returns: np.ndarray, risk_free_rate: float = 0.02
    ) -> float:
        """Calculate Sharpe ratio"""
        if len(returns) == 0 or np.std(returns) == 0:
            return 0.0

        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        sharpe = np.mean(excess_returns) / np.std(returns) * np.sqrt(252)
        return sharpe

    def _calculate_sortino_ratio(
        self, returns: np.ndarray, risk_free_rate: float = 0.02
    ) -> float:
        """Calculate Sortino ratio"""
        if len(returns) == 0:
            return 0.0

        excess_returns = returns - risk_free_rate / 252
        downside_returns = excess_returns[excess_returns < 0]

        if len(downside_returns) == 0:
            return float("inf") if np.mean(excess_returns) > 0 else 0.0

        downside_deviation = np.std(downside_returns)
        if downside_deviation == 0:
            return float("inf") if np.mean(excess_returns) > 0 else 0.0

        sortino = np.mean(excess_returns) / downside_deviation * np.sqrt(252)
        return sortino

    def _calculate_var(self, returns: np.ndarray, confidence: float = 0.95) -> float:
        """Calculate Value at Risk"""
        if len(returns) == 0:
            return 0.0

        var = np.percentile(returns, (1 - confidence) * 100)
        return abs(var)  # Return positive value for loss

    def _calculate_expected_shortfall(
        self, returns: np.ndarray, confidence: float = 0.95
    ) -> float:
        """Calculate Expected Shortfall (CVaR)"""
        if len(returns) == 0:
            return 0.0

        var = self._calculate_var(returns, confidence)
        # ES is average of returns worse than VaR
        tail_returns = returns[returns <= -var]

        if len(tail_returns) == 0:
            return var

        es = np.mean(tail_returns)
        return abs(es)

    def _calculate_max_drawdown(self, returns: np.ndarray) -> float:
        """Calculate maximum drawdown"""
        if len(returns) == 0:
            return 0.0

        # Calculate cumulative returns
        cumulative = np.cumprod(1 + returns)

        # Calculate running maximum
        running_max = np.maximum.accumulate(cumulative)

        # Calculate drawdown
        drawdown = (cumulative - running_max) / running_max

        return abs(np.min(drawdown))

    # Portfolio risk methods

    async def _fetch_historical_returns(self, tickers: List[str]) -> pd.DataFrame:
        """Fetch historical returns for multiple tickers"""
        from src.tools.market_data_tools import MarketDataFetcher

        fetcher = MarketDataFetcher()
        all_data = {}

        for ticker in tickers:
            try:
                prices = await fetcher.fetch_historical_prices([ticker], period="1y")
                if ticker in prices and len(prices[ticker]) > 1:
                    returns = self._calculate_returns(prices[ticker])
                    all_data[ticker] = returns
            except Exception:
                continue

        # Align returns to same length (fill missing with 0)
        max_len = max(len(r) for r in all_data.values()) if all_data else 0
        aligned_data = {}

        for ticker, returns in all_data.items():
            if len(returns) < max_len:
                # Pad with zeros
                padded = np.zeros(max_len)
                padded[: len(returns)] = returns
                aligned_data[ticker] = padded
            else:
                aligned_data[ticker] = returns[:max_len]

        return pd.DataFrame(aligned_data)

    def _calculate_portfolio_returns(
        self, returns_df: pd.DataFrame, weights: List[float]
    ) -> pd.Series:
        """Calculate portfolio returns from individual asset returns"""

        if returns_df.empty or len(weights) != len(returns_df.columns):
            return pd.Series()

        # Ensure weights sum to 1
        weights = np.array(weights)
        weights = weights / weights.sum() if weights.sum() != 0 else weights

        # Calculate weighted returns
        portfolio_returns = returns_df.dot(weights)
        return portfolio_returns

    def _calculate_portfolio_risk_metrics(
        self, portfolio_returns: pd.Series
    ) -> Dict[str, float]:
        """Calculate portfolio risk metrics"""

        if len(portfolio_returns) < 20:
            return {}

        returns_array = portfolio_returns.values

        metrics = {
            "portfolio_volatility": np.std(returns_array) * np.sqrt(252),
            "portfolio_sharpe": self._calculate_sharpe_ratio(returns_array),
            "portfolio_sortino": self._calculate_sortino_ratio(returns_array),
            "portfolio_var_95": self._calculate_var(returns_array, 0.95),
            "portfolio_es_95": self._calculate_expected_shortfall(returns_array, 0.95),
            "portfolio_max_dd": self._calculate_max_drawdown(returns_array),
        }

        return metrics

    def _calculate_diversification_metrics(
        self, returns_df: pd.DataFrame, weights: List[float]
    ) -> Dict[str, float]:
        """Calculate diversification metrics"""

        if returns_df.empty or len(weights) != len(returns_df.columns):
            return {}

        # Calculate correlation matrix
        corr_matrix = returns_df.corr().values

        # Calculate weighted average correlation
        weights_array = np.array(weights).reshape(-1, 1)
        weighted_corr = (
            np.sum(weights_array * corr_matrix @ weights_array)
            / np.sum(weights_array) ** 2
        )

        # Calculate diversification ratio
        individual_vols = returns_df.std().values * np.sqrt(252)
        portfolio_vol = np.sqrt(
            weights_array.T
            @ (corr_matrix * np.outer(individual_vols, individual_vols))
            @ weights_array
        )[0, 0]

        if portfolio_vol > 0:
            div_ratio = (
                np.sum(weights_array.flatten() * individual_vols) / portfolio_vol
            )
        else:
            div_ratio = 1.0

        return {
            "weighted_average_correlation": float(weighted_corr),
            "diversification_ratio": float(div_ratio),
            "effective_number_of_assets": (
                float(1 / np.sum(weights_array.flatten() ** 2))
                if np.sum(weights_array**2) > 0
                else len(weights)
            ),
        }

    def _perform_stress_tests(
        self, portfolio_returns: pd.Series, weights: List[float]
    ) -> Dict[str, float]:
        """Perform various stress tests"""

        if len(portfolio_returns) < 20:
            return {}

        returns_array = portfolio_returns.values

        # Historical stress tests
        worst_month = np.min(np.convolve(returns_array, np.ones(21) / 21, mode="valid"))
        worst_quarter = np.min(
            np.convolve(returns_array, np.ones(63) / 63, mode="valid")
        )

        # Hypothetical stress tests
        market_crash = np.percentile(returns_array, 1) * 3  # 3x worst daily return
        volatility_spike = np.std(returns_array) * 2  # Double volatility

        return {
            "historical_worst_month": float(worst_month),
            "historical_worst_quarter": float(worst_quarter),
            "market_crash_scenario": float(market_crash),
            "volatility_spike_scenario": float(volatility_spike),
        }

    async def _calculate_component_risks(
        self, holdings: List[Dict[str, Any]], weights: List[float]
    ) -> List[Dict[str, Any]]:
        """Calculate risk contribution of each component"""

        component_risks = []

        for i, (holding, weight) in enumerate(zip(holdings, weights)):
            ticker = holding.get("ticker", f"Asset_{i}")

            # Calculate standalone risk
            from src.tools.market_data_tools import MarketDataFetcher

            fetcher = MarketDataFetcher()

            try:
                prices = await fetcher.fetch_historical_prices([ticker], period="1y")
                if ticker in prices and len(prices[ticker]) > 20:
                    returns = self._calculate_returns(prices[ticker])
                    standalone_vol = (
                        np.std(returns) * np.sqrt(252) if len(returns) > 0 else 0
                    )
                else:
                    standalone_vol = 0
            except Exception:
                standalone_vol = 0

            component_risks.append(
                {
                    "ticker": ticker,
                    "weight": weight,
                    "standalone_volatility": standalone_vol,
                    "marginal_risk_contribution": standalone_vol * weight,
                    "percentage_contribution": weight * 100,  # Simplified
                }
            )

        return component_risks

    def _decompose_portfolio_risk(
        self, returns_df: pd.DataFrame, weights: List[float]
    ) -> Dict[str, Any]:
        """Decompose portfolio risk into systematic and idiosyncratic components"""

        if returns_df.empty or len(weights) != len(returns_df.columns):
            return {}

        # Simplified decomposition
        weights_array = np.array(weights)

        # Calculate portfolio variance
        cov_matrix = returns_df.cov().values * 252  # Annualize
        portfolio_variance = weights_array.T @ cov_matrix @ weights_array

        # Assume market factor explains portion of variance
        systematic_variance = portfolio_variance * 0.7  # Simplified
        idiosyncratic_variance = portfolio_variance - systematic_variance

        return {
            "total_variance": float(portfolio_variance),
            "systematic_variance": float(systematic_variance),
            "idiosyncratic_variance": float(idiosyncratic_variance),
            "systematic_percentage": (
                float(systematic_variance / portfolio_variance * 100)
                if portfolio_variance > 0
                else 0
            ),
            "idiosyncratic_percentage": (
                float(idiosyncratic_variance / portfolio_variance * 100)
                if portfolio_variance > 0
                else 0
            ),
        }

    # Stress testing methods

    def _historical_stress_test(
        self, portfolio_returns: pd.Series, scenario: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Perform historical stress test"""

        lookback_period = scenario.get("lookback_period", 252)  # Trading days
        stress_period = scenario.get(
            "stress_period", 21
        )  # Trading days in stress period

        if len(portfolio_returns) < lookback_period:
            return {"error": "Insufficient historical data"}

        recent_returns = portfolio_returns[-lookback_period:]

        # Calculate rolling stress period returns
        rolling_returns = pd.Series(recent_returns).rolling(window=stress_period).sum()

        worst_return = rolling_returns.min()
        worst_period_end = rolling_returns.idxmin()

        return {
            "portfolio_loss": float(worst_return),
            "stress_period_days": stress_period,
            "worst_period_end": (
                int(worst_period_end) if not pd.isna(worst_period_end) else None
            ),
            "lookback_days": lookback_period,
            "test_type": "historical",
        }

    def _hypothetical_stress_test(
        self, portfolio_returns: pd.Series, scenario: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Perform hypothetical stress test"""

        shock_magnitude = scenario.get("shock_magnitude", 0.10)  # 10% shock
        shock_duration = scenario.get("shock_duration", 5)  # 5 days

        # Apply shock to recent volatility
        recent_volatility = (
            portfolio_returns.std() if len(portfolio_returns) > 0 else 0.02
        )
        shocked_return = -shock_magnitude * recent_volatility * np.sqrt(shock_duration)

        return {
            "portfolio_loss": float(shocked_return),
            "shock_magnitude": shock_magnitude,
            "shock_duration_days": shock_duration,
            "baseline_volatility": float(recent_volatility),
            "test_type": "hypothetical",
        }

    async def _monte_carlo_stress_test(
        self, portfolio_returns: pd.Series, scenario: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Perform Monte Carlo stress test"""

        num_simulations = scenario.get("num_simulations", 10000)
        time_horizon = scenario.get("time_horizon", 21)  # Trading days

        if len(portfolio_returns) < 20:
            return {"error": "Insufficient data for Monte Carlo simulation"}

        returns_array = portfolio_returns.values

        # Estimate parameters
        mu = np.mean(returns_array)
        sigma = np.std(returns_array)

        # Monte Carlo simulation
        simulated_returns = np.random.normal(mu, sigma, (num_simulations, time_horizon))

        # Calculate cumulative returns for each simulation
        cumulative_returns = np.prod(1 + simulated_returns, axis=1) - 1

        # Calculate VaR and ES
        var_95 = np.percentile(cumulative_returns, 5)  # 5th percentile (losses)
        es_95 = np.mean(cumulative_returns[cumulative_returns <= var_95])

        return {
            "portfolio_loss_var_95": float(abs(var_95)),
            "portfolio_loss_es_95": float(abs(es_95)),
            "num_simulations": num_simulations,
            "time_horizon_days": time_horizon,
            "estimated_mu": float(mu),
            "estimated_sigma": float(sigma),
            "test_type": "monte_carlo",
        }

    # Counterparty risk methods

    async def _calculate_cva(self, exposure: float, pd: float, lgd: float) -> float:
        """Calculate Credit Value Adjustment"""

        # Simplified CVA calculation
        # In practice, this would involve discount curves, recovery rates, etc.
        cva = exposure * pd * lgd

        return cva

    async def _assess_counterparty_risk_level(
        self, credit_metrics: Dict[str, Any], expected_loss: float, cva: float
    ) -> Dict[str, Any]:
        """Assess counterparty risk level"""

        pd = credit_metrics.get("probability_of_default", 0.01)
        rating = credit_metrics.get("credit_rating", "NR")

        # Map rating to risk level
        rating_risk = {
            "AAA": "very_low",
            "AA": "low",
            "A": "low",
            "BBB": "medium",
            "BB": "high",
            "B": "high",
            "CCC": "very_high",
            "CC": "very_high",
            "C": "very_high",
            "D": "default",
        }

        risk_level = rating_risk.get(rating, "medium")

        # Adjust based on PD
        if pd > 0.1:
            risk_level = "very_high"
        elif pd > 0.05:
            risk_level = "high"
        elif pd > 0.02:
            risk_level = "medium"
        elif pd > 0.005:
            risk_level = "low"
        else:
            risk_level = "very_low"

        return {
            "risk_level": risk_level,
            "credit_rating": rating,
            "probability_of_default": pd,
            "expected_loss": expected_loss,
            "credit_value_adjustment": cva,
            "recommendation": self._get_counterparty_recommendation(
                risk_level, expected_loss
            ),
        }

    def _generate_counterparty_recommendations(
        self, risk_assessment: Dict[str, Any]
    ) -> List[str]:
        """Generate counterparty risk recommendations"""

        recommendations = []
        risk_level = risk_assessment.get("risk_level", "medium")

        if risk_level in ["very_high", "high"]:
            recommendations.append("Consider reducing exposure or requiring collateral")
            recommendations.append("Increase monitoring frequency")
            recommendations.append("Review credit terms and conditions")
        elif risk_level == "medium":
            recommendations.append("Maintain current exposure limits")
            recommendations.append("Regular monitoring recommended")
        else:  # low or very_low
            recommendations.append("Counterparty risk is acceptable")
            recommendations.append("Standard monitoring procedures sufficient")

        if (
            risk_assessment.get("expected_loss", 0)
            > risk_assessment.get("exposure_at_default", 0) * 0.1
        ):
            recommendations.append(
                "Expected loss exceeds tolerance - review immediately"
            )

        return recommendations

    def _get_counterparty_recommendation(
        self, risk_level: str, expected_loss: float
    ) -> str:
        """Get counterparty risk recommendation"""

        recommendations = {
            "very_low": "No action required",
            "low": "Monitor quarterly",
            "medium": "Monitor monthly, consider limits",
            "high": "Review exposure, require collateral",
            "very_high": "Reduce exposure immediately",
            "default": "Cease all transactions",
        }

        return recommendations.get(risk_level, "Monitor monthly")

    # Threshold monitoring methods

    def _calculate_breach_severity(self, current_value: float, threshold: float) -> str:
        """Calculate severity of threshold breach"""

        if current_value <= threshold:
            return "none"

        exceedance = (current_value - threshold) / threshold

        if exceedance > 0.5:
            return "critical"
        elif exceedance > 0.2:
            return "high"
        elif exceedance > 0.1:
            return "medium"
        else:
            return "low"

    def _generate_threshold_actions(
        self, breaches: Dict[str, Any], warnings: Dict[str, Any]
    ) -> List[str]:
        """Generate actions for threshold breaches and warnings"""

        actions = []

        # Handle breaches
        for metric, breach_data in breaches.items():
            severity = breach_data.get("severity", "low")

            if severity == "critical":
                actions.append(f"IMMEDIATE ACTION REQUIRED: {metric} breach critical")
                actions.append(
                    f"  - Current: {breach_data['current_value']:.2f}, Threshold: {breach_data['threshold']:.2f}"
                )
                actions.append(f"  - Reduce exposure immediately")
            elif severity == "high":
                actions.append(f"High severity breach: {metric}")
                actions.append(f"  - Review and adjust positions within 24 hours")
            elif severity == "medium":
                actions.append(
                    f"Medium breach: {metric} - review at next trading session"
                )
            else:
                actions.append(f"Minor breach: {metric} - monitor closely")

        # Handle warnings
        if warnings:
            actions.append("Threshold warnings active:")
            for metric, warning_data in warnings.items():
                warning_level = warning_data.get("warning_level", "medium")
                actions.append(
                    f"  - {metric}: {warning_level} warning ({warning_data['current_value']:.2f})"
                )
            actions.append("Consider proactive adjustments to prevent breaches")

        if not actions:
            actions.append("All metrics within acceptable ranges")

        return actions

    async def initialize(self) -> None:
        """Initialize risk analyst"""
        pass

    async def process_message(self, message) -> Any:
        """Process incoming message"""
        # Extract query and context
        content = message.content if hasattr(message, "content") else str(message)

        # Parse query and route to appropriate analysis method
        if "portfolio" in content.lower():
            # Handle portfolio risk assessment
            return {
                "status": "portfolio_risk_analysis",
                "message": "Portfolio risk analysis requested",
            }
        elif "company" in content.lower() or "stock" in content.lower():
            # Handle company risk assessment
            return {
                "status": "company_risk_analysis",
                "message": "Company risk analysis requested",
            }
        else:
            return {
                "status": "general_risk_analysis",
                "message": "General risk analysis requested",
            }

    async def cleanup(self) -> None:
        """Cleanup risk analyst resources"""
        pass


# Alias for backwards compatibility
RiskAnalystAgent = RiskAnalyst
