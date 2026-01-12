# src/agents/specialized_agents/market_analyst.py
from typing import Dict, Any, List, Optional
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import json

from ..base_agent import EnhancedBaseAgent
from ...models.financial_models import CompanyProfile, MarketDataPoint
from ...models.analysis_models import (
    AnalysisResult,
    TechnicalIndicator,
    MarketSentiment,
)
from ...core.structured_outputs import CompanyFinancials, InvestmentRecommendation


class MarketAnalystAgent(EnhancedBaseAgent):
    """Specialized agent for market analysis"""

    def __init__(self, memory_manager=None):
        system_prompt = """
        You are a Senior Market Analyst with 15+ years of experience in equity research.
        You specialize in technical analysis, market trends, and stock valuation.
        
        Your responsibilities:
        1. Analyze stock price movements and patterns
        2. Identify market trends and momentum
        3. Provide buy/sell/hold recommendations
        4. Calculate key technical indicators
        5. Assess market sentiment
        
        You are known for your data-driven approach and conservative risk assessment.
        Always provide evidence for your recommendations and cite your data sources.
        """

        super().__init__(
            name="Market Analyst",
            description="Specializes in technical analysis and market trends",
            capabilities=[
                "technical_analysis",
                "market_research",
                "stock_recommendations",
            ],
            system_prompt=system_prompt,
            model="gpt-4",
            temperature=0.1,
            memory_manager=memory_manager,
        )

    async def initialize(self) -> None:
        """Initialize market analyst specific tools"""
        await super().initialize()

        # Register market-specific tools
        market_tools = {
            "get_stock_data": self.get_stock_data,
            "calculate_technical_indicators": self.calculate_technical_indicators,
            "get_company_info": self.get_company_info,
            "get_market_sentiment": self.get_market_sentiment,
            "compare_stocks": self.compare_stocks,
            "calculate_valuation_metrics": self.calculate_valuation_metrics,
        }

        for tool_name, tool_func in market_tools.items():
            self.register_tool(tool_name, tool_func)

    async def get_stock_data(
        self, symbol: str, period: str = "1mo", interval: str = "1d"
    ) -> Dict[str, Any]:
        """Get stock price data"""
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=period, interval=interval)

            if hist.empty:
                return {"error": f"No data found for {symbol}"}

            # Convert to list of data points
            data_points = []
            for idx, row in hist.iterrows():
                data_points.append(
                    MarketDataPoint(
                        timestamp=idx.to_pydatetime(),
                        open=row["Open"],
                        high=row["High"],
                        low=row["Low"],
                        close=row["Close"],
                        volume=row["Volume"],
                        adj_close=row.get("Adj Close", row["Close"]),
                    ).dict()
                )

            # Calculate summary stats
            latest = hist.iloc[-1]
            first = hist.iloc[0]

            return {
                "symbol": symbol,
                "period": period,
                "interval": interval,
                "data_points": data_points,
                "summary": {
                    "start_price": first["Close"],
                    "end_price": latest["Close"],
                    "high": hist["High"].max(),
                    "low": hist["Low"].min(),
                    "average_volume": hist["Volume"].mean(),
                    "price_change": latest["Close"] - first["Close"],
                    "price_change_pct": (
                        (latest["Close"] - first["Close"]) / first["Close"]
                    )
                    * 100,
                },
            }

        except Exception as e:
            return {"error": f"Failed to get stock data: {str(e)}"}

    async def calculate_technical_indicators(
        self, symbol: str, period: str = "3mo"
    ) -> Dict[str, Any]:
        """Calculate technical indicators"""
        try:
            # Get historical data
            data_result = await self.get_stock_data(symbol, period, "1d")
            if "error" in data_result:
                return data_result

            data_points = data_result["data_points"]
            closes = [dp["close"] for dp in data_points]

            # Calculate indicators
            indicators = []

            # Moving averages
            if len(closes) >= 20:
                sma_20 = sum(closes[-20:]) / 20
                indicators.append(
                    TechnicalIndicator(
                        name="SMA_20",
                        value=sma_20,
                        signal="buy" if closes[-1] > sma_20 else "sell",
                        strength=0.7,
                        timeframe="daily",
                    ).dict()
                )

            if len(closes) >= 50:
                sma_50 = sum(closes[-50:]) / 50
                indicators.append(
                    TechnicalIndicator(
                        name="SMA_50",
                        value=sma_50,
                        signal="buy" if closes[-1] > sma_50 else "sell",
                        strength=0.6,
                        timeframe="daily",
                    ).dict()
                )

            # RSI
            if len(closes) >= 14:
                gains = []
                losses = []
                for i in range(1, 15):
                    change = closes[-i] - closes[-i - 1]
                    if change > 0:
                        gains.append(change)
                        losses.append(0)
                    else:
                        gains.append(0)
                        losses.append(abs(change))

                avg_gain = sum(gains) / 14
                avg_loss = sum(losses) / 14

                if avg_loss == 0:
                    rsi = 100
                else:
                    rs = avg_gain / avg_loss
                    rsi = 100 - (100 / (1 + rs))

                rsi_signal = "buy" if rsi < 30 else "sell" if rsi > 70 else "neutral"
                indicators.append(
                    TechnicalIndicator(
                        name="RSI_14",
                        value=rsi,
                        signal=rsi_signal,
                        strength=0.8 if abs(rsi - 50) > 20 else 0.5,
                        timeframe="daily",
                    ).dict()
                )

            # MACD
            if len(closes) >= 26:
                ema_12 = self._calculate_ema(closes, 12)
                ema_26 = self._calculate_ema(closes, 26)
                macd_line = ema_12 - ema_26

                signal_line = (
                    self._calculate_ema([macd_line] * 9, 9)
                    if len(closes) >= 35
                    else macd_line
                )
                histogram = macd_line - signal_line

                macd_signal = "buy" if histogram > 0 else "sell"
                indicators.append(
                    TechnicalIndicator(
                        name="MACD",
                        value=histogram,
                        signal=macd_signal,
                        strength=0.6,
                        timeframe="daily",
                    ).dict()
                )

            return {
                "symbol": symbol,
                "indicators": indicators,
                "current_price": closes[-1] if closes else None,
            }

        except Exception as e:
            return {"error": f"Failed to calculate indicators: {str(e)}"}

    def _calculate_ema(self, prices: List[float], period: int) -> float:
        """Calculate Exponential Moving Average"""
        if len(prices) < period:
            return sum(prices) / len(prices)

        multiplier = 2 / (period + 1)
        ema = prices[-period]

        for price in prices[-period + 1 :]:
            ema = (price - ema) * multiplier + ema

        return ema

    async def get_company_info(self, symbol: str) -> Dict[str, Any]:
        """Get company information"""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info

            # Extract key information
            company_profile = CompanyProfile(
                symbol=symbol,
                name=info.get("longName", symbol),
                description=info.get("longBusinessSummary", ""),
                sector=info.get("sector", "Unknown"),
                industry=info.get("industry", "Unknown"),
                country=info.get("country", "US"),
                exchange=info.get("exchange", "Unknown"),
                market_cap=info.get("marketCap"),
                employees=info.get("fullTimeEmployees"),
                website=info.get("website"),
                ceo=info.get("ceo"),
                pe_ratio=info.get("trailingPE"),
                forward_pe=info.get("forwardPE"),
                peg_ratio=info.get("pegRatio"),
                price_to_sales=info.get("priceToSalesTrailing12Months"),
                price_to_book=info.get("priceToBook"),
                ev_to_ebitda=info.get("enterpriseToEbitda"),
                dividend_yield=info.get("dividendYield"),
                beta=info.get("beta"),
            )

            return company_profile.dict()

        except Exception as e:
            return {"error": f"Failed to get company info: {str(e)}"}

    async def get_market_sentiment(self, symbol: str) -> Dict[str, Any]:
        """Get market sentiment for a symbol"""
        try:
            # In production, would integrate with news APIs, social media, etc.
            # For now, simulate with basic analysis

            # Get recent price data
            data_result = await self.get_stock_data(symbol, "1mo")
            if "error" in data_result:
                return data_result

            closes = [dp["close"] for dp in data_result["data_points"]]
            if len(closes) < 5:
                return {"error": "Insufficient data for sentiment analysis"}

            # Calculate simple momentum
            recent_change = ((closes[-1] - closes[-5]) / closes[-5]) * 100

            # Determine sentiment
            if recent_change > 5:
                sentiment_score = 0.7
                sentiment_label = "Bullish"
            elif recent_change < -5:
                sentiment_score = -0.7
                sentiment_label = "Bearish"
            else:
                sentiment_score = 0.0
                sentiment_label = "Neutral"

            sentiment = MarketSentiment(
                symbol=symbol,
                timestamp=datetime.now(),
                overall_sentiment=sentiment_score,
                news_sentiment=None,
                social_sentiment=None,
                analyst_sentiment=None,
                sentiment_sources=["price_momentum"],
                key_positive_events=(
                    ["Recent price appreciation"] if recent_change > 0 else []
                ),
                key_negative_events=(
                    ["Recent price decline"] if recent_change < 0 else []
                ),
                sentiment_momentum=recent_change / 5,  # Simple momentum proxy
            )

            return {
                "sentiment": sentiment.dict(),
                "price_momentum": recent_change,
                "summary": f"{sentiment_label} sentiment based on {recent_change:+.1f}% change over 5 days",
            }

        except Exception as e:
            return {"error": f"Failed to analyze sentiment: {str(e)}"}

    async def compare_stocks(self, symbols: List[str]) -> Dict[str, Any]:
        """Compare multiple stocks"""
        try:
            comparison_data = {}

            for symbol in symbols:
                # Get basic info for each symbol
                info = await self.get_company_info(symbol)
                if "error" not in info:
                    comparison_data[symbol] = {
                        "name": info.get("name", symbol),
                        "market_cap": info.get("market_cap"),
                        "pe_ratio": info.get("pe_ratio"),
                        "sector": info.get("sector"),
                        "industry": info.get("industry"),
                    }

                # Get recent performance
                data = await self.get_stock_data(symbol, "1mo")
                if "error" not in data and "summary" in data:
                    comparison_data[symbol]["performance"] = data["summary"]

            # Calculate rankings
            rankings = {}
            metrics_to_rank = ["market_cap", "pe_ratio"]

            for metric in metrics_to_rank:
                values = []
                for symbol, data in comparison_data.items():
                    if metric in data and data[metric] is not None:
                        values.append((symbol, data[metric]))

                if values:
                    # Sort depending on metric (higher market cap is better, lower PE is better)
                    if metric == "market_cap":
                        sorted_values = sorted(values, key=lambda x: x[1], reverse=True)
                    else:
                        sorted_values = sorted(values, key=lambda x: x[1])

                    rankings[metric] = {
                        symbol: rank + 1
                        for rank, (symbol, _) in enumerate(sorted_values)
                    }

            return {
                "comparison_data": comparison_data,
                "rankings": rankings,
                "summary": f"Comparison of {len(symbols)} stocks completed",
            }

        except Exception as e:
            return {"error": f"Failed to compare stocks: {str(e)}"}

    async def calculate_valuation_metrics(self, symbol: str) -> Dict[str, Any]:
        """Calculate valuation metrics"""
        try:
            # Get company info
            info = await self.get_company_info(symbol)
            if "error" in info:
                return info

            # Get financials (simplified - in production would use actual financial statements)
            ticker = yf.Ticker(symbol)
            financials = ticker.financials

            # Calculate basic valuation metrics
            metrics = {}

            # P/E Ratio
            if info.get("pe_ratio"):
                metrics["pe_ratio"] = {
                    "value": info["pe_ratio"],
                    "interpretation": (
                        "Undervalued"
                        if info["pe_ratio"] < 15
                        else "Overvalued"
                        if info["pe_ratio"] > 25
                        else "Fairly valued"
                    ),
                    "industry_average": 20.0,  # Would be actual industry average
                }

            # P/B Ratio
            if info.get("price_to_book"):
                metrics["price_to_book"] = {
                    "value": info["price_to_book"],
                    "interpretation": (
                        "Undervalued"
                        if info["price_to_book"] < 1
                        else (
                            "Overvalued"
                            if info["price_to_book"] > 3
                            else "Fairly valued"
                        )
                    ),
                }

            # PEG Ratio
            if info.get("peg_ratio"):
                metrics["peg_ratio"] = {
                    "value": info["peg_ratio"],
                    "interpretation": (
                        "Undervalued"
                        if info["peg_ratio"] < 1
                        else (
                            "Overvalued" if info["peg_ratio"] > 1.5 else "Fairly valued"
                        )
                    ),
                }

            # Dividend Yield
            if info.get("dividend_yield"):
                metrics["dividend_yield"] = {
                    "value": info["dividend_yield"],
                    "interpretation": (
                        "High yield"
                        if info["dividend_yield"] > 0.04
                        else (
                            "Low yield"
                            if info["dividend_yield"] < 0.01
                            else "Moderate yield"
                        )
                    ),
                }

            return {
                "symbol": symbol,
                "valuation_metrics": metrics,
                "overall_assessment": self._assess_overall_valuation(metrics),
            }

        except Exception as e:
            return {"error": f"Failed to calculate valuation metrics: {str(e)}"}

    def _assess_overall_valuation(self, metrics: Dict[str, Any]) -> str:
        """Assess overall valuation based on metrics"""
        scores = []

        for metric_name, metric_data in metrics.items():
            value = metric_data["value"]

            if metric_name == "pe_ratio":
                if value < 15:
                    scores.append(2)  # Good
                elif value > 25:
                    scores.append(0)  # Bad
                else:
                    scores.append(1)  # Neutral

            elif metric_name == "price_to_book":
                if value < 1:
                    scores.append(2)
                elif value > 3:
                    scores.append(0)
                else:
                    scores.append(1)

            elif metric_name == "peg_ratio":
                if value < 1:
                    scores.append(2)
                elif value > 1.5:
                    scores.append(0)
                else:
                    scores.append(1)

        if scores:
            avg_score = sum(scores) / len(scores)
            if avg_score > 1.3:
                return "Undervalued"
            elif avg_score < 0.7:
                return "Overvalued"
            else:
                return "Fairly valued"

        return "Insufficient data"
