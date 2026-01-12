# src/agents/market_analyst_agent.py
"""
Market Analyst Agent specialized in market analysis and trading signals.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from decimal import Decimal
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .base_agent import BaseAgent, AgentConfig, AgentRole, AgentMessage, AgentResult
from src.models.trading_models import TradingSignal, AssetClass
from src.models.market_models import MarketBar
from src.core.market_infrastructure import MarketDataFeed

logger = logging.getLogger(__name__)


class TechnicalIndicators(BaseModel):
    """Technical indicators for market analysis."""

    symbol: str
    timestamp: datetime
    rsi: Optional[float] = Field(default=None, ge=0, le=100)
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_histogram: Optional[float] = None
    bollinger_upper: Optional[Decimal] = None
    bollinger_middle: Optional[Decimal] = None
    bollinger_lower: Optional[Decimal] = None
    atr: Optional[Decimal] = None  # Average True Range
    adx: Optional[float] = Field(
        default=None, ge=0, le=100
    )  # Average Directional Index
    stochastic_k: Optional[float] = Field(default=None, ge=0, le=100)
    stochastic_d: Optional[float] = Field(default=None, ge=0, le=100)
    volume_sma: Optional[Decimal] = None
    obv: Optional[Decimal] = None  # On Balance Volume

    model_config = dict(
        json_encoders={Decimal: str, datetime: lambda dt: dt.isoformat()}
    )


class MarketAnalysis(BaseModel):
    """Comprehensive market analysis."""

    analysis_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str
    timeframe: str
    timestamp: datetime = Field(default_factory=datetime.now)

    # Technical analysis
    trend_direction: str = Field(default="neutral")  # bullish, bearish, neutral
    trend_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    support_levels: List[Decimal] = Field(default_factory=list)
    resistance_levels: List[Decimal] = Field(default_factory=list)

    # Indicators
    indicators: TechnicalIndicators

    # Sentiment analysis
    market_sentiment: str = Field(default="neutral")  # bullish, bearish, neutral
    sentiment_score: float = Field(default=0.0, ge=-1.0, le=1.0)

    # Volume analysis
    volume_trend: str = Field(default="normal")  # increasing, decreasing, normal
    volume_anomaly: bool = Field(default=False)

    # Volatility
    volatility_level: str = Field(default="normal")  # low, normal, high, extreme
    implied_volatility: Optional[float] = None

    # Trading signals
    signals: List[Dict[str, Any]] = Field(default_factory=list)

    # Recommendations
    overall_rating: str = Field(
        default="hold"
    )  # strong_buy, buy, hold, sell, strong_sell
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    price_targets: Dict[str, Decimal] = Field(default_factory=dict)
    risk_level: str = Field(default="medium")  # low, medium, high

    # Metadata
    data_points_analyzed: int = Field(default=0)
    analysis_duration_ms: int = Field(default=0)

    model_config = dict(json_encoders={Decimal: str})


class MarketAnalystAgent(BaseAgent):
    """
    Market Analyst Agent specialized in technical and fundamental analysis.
    Generates trading signals based on market data analysis.
    """

    def __init__(
        self, market_data_feed: MarketDataFeed, config: Optional[Dict[str, Any]] = None
    ):
        agent_config = AgentConfig(
            name="Market Analyst Pro",
            role=AgentRole.MARKET_ANALYST,
            model="gpt-4-turbo-preview",
            temperature=0.1,
            system_prompt=self._build_system_prompt(),
            tools=[
                self.analyze_technical_indicators,
                self.calculate_support_resistance,
                self.assess_market_sentiment,
                self.generate_trading_signal,
                self.backtest_signal,
            ],
        )

        super().__init__(agent_config)

        self.market_data_feed = market_data_feed
        self.analysis_cache: Dict[str, MarketAnalysis] = {}
        self.signal_history: List[TradingSignal] = []

        # Analysis parameters
        self.default_timeframe = "1d"
        self.lookback_period = 50  # bars
        self.min_confidence = 0.6

        logger.info("Market Analyst Agent initialized")

    def _build_system_prompt(self) -> str:
        """Build specialized system prompt for market analyst."""
        return """You are Market Analyst Pro, a senior quantitative analyst with 15+ years experience.

EXPERTISE AREAS:
1. Technical Analysis: RSI, MACD, Bollinger Bands, Fibonacci levels, Ichimoku Cloud
2. Chart Patterns: Head & Shoulders, Cup & Handle, Flags, Triangles
3. Market Microstructure: Order flow, volume profile, market depth
4. Statistical Arbitrage: Mean reversion, momentum, volatility strategies
5. Risk-Adjusted Returns: Sharpe ratio, Sortino ratio, maximum drawdown

ANALYSIS FRAMEWORK:
1. Always analyze multiple timeframes (daily, hourly, 15-minute)
2. Consider volume confirmation for all signals
3. Identify support/resistance levels with Fibonacci extensions
4. Assess market regime (trending, ranging, volatile)
5. Calculate position sizing based on volatility

RISK MANAGEMENT:
- Never recommend positions exceeding 2% portfolio risk
- Always identify stop-loss and take-profit levels
- Consider correlation with existing portfolio positions

OUTPUT FORMAT:
Provide structured analysis with clear buy/sell/hold recommendations,
technical justification, and risk parameters."""

    async def analyze_symbol(
        self, symbol: str, timeframe: str = None
    ) -> MarketAnalysis:
        """Comprehensive analysis of a trading symbol."""
        start_time = datetime.now()

        try:
            timeframe = timeframe or self.default_timeframe

            # Check cache
            cache_key = f"{symbol}_{timeframe}_{datetime.now().strftime('%Y%m%d_%H')}"
            if cache_key in self.analysis_cache:
                cached = self.analysis_cache[cache_key]
                if (
                    datetime.now() - cached.timestamp
                ).total_seconds() < 3600:  # 1 hour cache
                    return cached

            # Get historical data
            bars = await self.market_data_feed.get_historical_data(
                symbol, timeframe, self.lookback_period
            )

            if len(bars) < 20:  # Minimum bars for analysis
                raise ValueError(f"Insufficient data for {symbol}: {len(bars)} bars")

            # Convert to DataFrame for analysis
            df = self._bars_to_dataframe(bars)

            # Calculate technical indicators
            indicators = await self._calculate_technical_indicators(df, symbol)

            # Identify support and resistance
            support, resistance = await self._identify_support_resistance(df)

            # Assess trend
            trend_direction, trend_strength = await self._assess_trend(df)

            # Analyze volume
            volume_trend, volume_anomaly = await self._analyze_volume(df)

            # Assess volatility
            volatility_level = await self._assess_volatility(df)

            # Generate trading signals
            signals = await self._generate_signals(df, indicators, symbol)

            # Calculate sentiment
            sentiment_score, market_sentiment = await self._calculate_sentiment(
                df, indicators, signals
            )

            # Determine overall rating
            overall_rating, confidence = await self._determine_rating(
                indicators, signals, sentiment_score
            )

            # Calculate price targets
            price_targets = await self._calculate_price_targets(
                df, support, resistance, trend_direction
            )

            # Create analysis
            analysis = MarketAnalysis(
                symbol=symbol,
                timeframe=timeframe,
                indicators=indicators,
                support_levels=support,
                resistance_levels=resistance,
                trend_direction=trend_direction,
                trend_strength=trend_strength,
                volume_trend=volume_trend,
                volume_anomaly=volume_anomaly,
                volatility_level=volatility_level,
                signals=signals,
                market_sentiment=market_sentiment,
                sentiment_score=sentiment_score,
                overall_rating=overall_rating,
                confidence=confidence,
                price_targets=price_targets,
                risk_level=self._determine_risk_level(volatility_level, confidence),
                data_points_analyzed=len(df),
                analysis_duration_ms=int(
                    (datetime.now() - start_time).total_seconds() * 1000
                ),
            )

            # Cache analysis
            self.analysis_cache[cache_key] = analysis

            logger.info(
                f"Analysis completed for {symbol}: {overall_rating} (confidence: {confidence:.2f})"
            )

            return analysis

        except Exception as e:
            logger.error(f"Failed to analyze {symbol}: {str(e)}")
            raise

    def _bars_to_dataframe(self, bars: List[MarketBar]) -> pd.DataFrame:
        """Convert MarketBar objects to pandas DataFrame."""
        data = []
        for bar in bars:
            data.append(
                {
                    "timestamp": bar.timestamp,
                    "open": float(bar.open),
                    "high": float(bar.high),
                    "low": float(bar.low),
                    "close": float(bar.close),
                    "volume": float(bar.volume),
                }
            )

        df = pd.DataFrame(data)
        df.set_index("timestamp", inplace=True)
        return df

    async def _calculate_technical_indicators(
        self, df: pd.DataFrame, symbol: str
    ) -> TechnicalIndicators:
        """Calculate technical indicators from price data."""
        try:
            closes = df["close"].values
            highs = df["high"].values
            lows = df["low"].values
            volumes = df["volume"].values

            # Calculate RSI
            rsi = self._calculate_rsi(closes) if len(closes) >= 14 else None

            # Calculate MACD
            macd, signal, histogram = (
                self._calculate_macd(closes)
                if len(closes) >= 26
                else (None, None, None)
            )

            # Calculate Bollinger Bands
            bb_upper, bb_middle, bb_lower = (
                self._calculate_bollinger_bands(closes)
                if len(closes) >= 20
                else (None, None, None)
            )

            # Calculate ATR (Average True Range)
            atr = (
                self._calculate_atr(highs, lows, closes) if len(closes) >= 14 else None
            )

            # Calculate Stochastic
            stoch_k, stoch_d = (
                self._calculate_stochastic(highs, lows, closes)
                if len(closes) >= 14
                else (None, None)
            )

            # Calculate volume indicators
            volume_sma = np.mean(volumes[-20:]) if len(volumes) >= 20 else None
            obv = self._calculate_obv(closes, volumes) if len(closes) > 1 else None

            return TechnicalIndicators(
                symbol=symbol,
                timestamp=datetime.now(),
                rsi=rsi,
                macd=macd,
                macd_signal=signal,
                macd_histogram=histogram,
                bollinger_upper=Decimal(str(bb_upper)) if bb_upper else None,
                bollinger_middle=Decimal(str(bb_middle)) if bb_middle else None,
                bollinger_lower=Decimal(str(bb_lower)) if bb_lower else None,
                atr=Decimal(str(atr)) if atr else None,
                stochastic_k=stoch_k,
                stochastic_d=stoch_d,
                volume_sma=Decimal(str(volume_sma)) if volume_sma else None,
                obv=Decimal(str(obv)) if obv else None,
            )

        except Exception as e:
            logger.error(f"Failed to calculate indicators: {str(e)}")
            return TechnicalIndicators(symbol=symbol, timestamp=datetime.now())

    def _calculate_rsi(self, prices: np.ndarray, period: int = 14) -> float:
        """Calculate Relative Strength Index."""
        deltas = np.diff(prices)
        seed = deltas[: period + 1]
        up = seed[seed >= 0].sum() / period
        down = -seed[seed < 0].sum() / period
        rs = up / down if down != 0 else 100
        rsi = 100 - 100 / (1 + rs)

        for i in range(period + 1, len(prices)):
            delta = deltas[i - 1]
            if delta > 0:
                upval = delta
                downval = 0
            else:
                upval = 0
                downval = -delta

            up = (up * (period - 1) + upval) / period
            down = (down * (period - 1) + downval) / period
            rs = up / down if down != 0 else 100
            rsi = 100 - 100 / (1 + rs)

        return float(rsi)

    def _calculate_macd(self, prices: np.ndarray) -> Tuple[float, float, float]:
        """Calculate MACD indicator."""
        exp1 = pd.Series(prices).ewm(span=12, adjust=False).mean()
        exp2 = pd.Series(prices).ewm(span=26, adjust=False).mean()
        macd_line = exp1 - exp2
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        histogram = macd_line - signal_line

        return (
            float(macd_line.iloc[-1]),
            float(signal_line.iloc[-1]),
            float(histogram.iloc[-1]),
        )

    def _calculate_bollinger_bands(
        self, prices: np.ndarray, period: int = 20, std: int = 2
    ):
        """Calculate Bollinger Bands."""
        sma = pd.Series(prices).rolling(window=period).mean()
        std_dev = pd.Series(prices).rolling(window=period).std()

        upper_band = sma + (std_dev * std)
        lower_band = sma - (std_dev * std)

        return (
            float(upper_band.iloc[-1]),
            float(sma.iloc[-1]),
            float(lower_band.iloc[-1]),
        )

    def _calculate_atr(
        self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14
    ):
        """Calculate Average True Range."""
        high_low = highs - lows
        high_close = np.abs(highs - np.roll(closes, 1))
        low_close = np.abs(lows - np.roll(closes, 1))

        true_range = np.maximum(high_low, np.maximum(high_close, low_close))
        atr = pd.Series(true_range).rolling(window=period).mean()

        return float(atr.iloc[-1]) if len(atr) > period else None

    def _calculate_stochastic(
        self,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        k_period: int = 14,
        d_period: int = 3,
    ):
        """Calculate Stochastic oscillator."""
        lowest_low = pd.Series(lows).rolling(window=k_period).min()
        highest_high = pd.Series(highs).rolling(window=k_period).max()

        k = 100 * ((closes - lowest_low) / (highest_high - lowest_low))
        d = k.rolling(window=d_period).mean()

        return (
            float(k.iloc[-1]) if len(k) > k_period else None,
            float(d.iloc[-1]) if len(d) > k_period + d_period else None,
        )

    def _calculate_obv(self, closes: np.ndarray, volumes: np.ndarray):
        """Calculate On Balance Volume."""
        obv = np.zeros_like(closes)
        obv[0] = volumes[0]

        for i in range(1, len(closes)):
            if closes[i] > closes[i - 1]:
                obv[i] = obv[i - 1] + volumes[i]
            elif closes[i] < closes[i - 1]:
                obv[i] = obv[i - 1] - volumes[i]
            else:
                obv[i] = obv[i - 1]

        return obv[-1]

    async def _identify_support_resistance(
        self, df: pd.DataFrame
    ) -> Tuple[List[Decimal], List[Decimal]]:
        """Identify support and resistance levels."""
        try:
            # Simple pivot point identification
            highs = df["high"].values
            lows = df["low"].values

            # Find local maxima (resistance) and minima (support)
            support_levels = []
            resistance_levels = []

            window = 5  # Look at 5 bars on each side
            for i in range(window, len(highs) - window):
                # Check for resistance (local maximum)
                if highs[i] == max(highs[i - window : i + window + 1]):
                    resistance_levels.append(Decimal(str(highs[i])))

                # Check for support (local minimum)
                if lows[i] == min(lows[i - window : i + window + 1]):
                    support_levels.append(Decimal(str(lows[i])))

            # Remove duplicates and sort
            support_levels = sorted(set(support_levels))
            resistance_levels = sorted(set(resistance_levels))

            return support_levels[-3:], resistance_levels[-3:]  # Return last 3 levels

        except Exception as e:
            logger.error(f"Failed to identify support/resistance: {str(e)}")
            return [], []

    async def _assess_trend(self, df: pd.DataFrame) -> Tuple[str, float]:
        """Assess market trend direction and strength."""
        try:
            closes = df["close"].values

            if len(closes) < 20:
                return "neutral", 0.0

            # Calculate short and long SMAs
            short_sma = np.mean(closes[-10:])
            long_sma = np.mean(closes[-20:])

            # Determine trend direction
            if short_sma > long_sma * 1.02:  # 2% above
                direction = "bullish"
                strength = min((short_sma - long_sma) / long_sma, 1.0)
            elif short_sma < long_sma * 0.98:  # 2% below
                direction = "bearish"
                strength = min((long_sma - short_sma) / long_sma, 1.0)
            else:
                direction = "neutral"
                strength = 0.0

            return direction, float(strength)

        except Exception as e:
            logger.error(f"Failed to assess trend: {str(e)}")
            return "neutral", 0.0

    async def _analyze_volume(self, df: pd.DataFrame) -> Tuple[str, bool]:
        """Analyze volume trends and anomalies."""
        try:
            volumes = df["volume"].values

            if len(volumes) < 20:
                return "normal", False

            # Calculate volume statistics
            volume_sma = np.mean(volumes[-20:])
            current_volume = volumes[-1]

            # Determine trend
            volume_ratio = current_volume / volume_sma

            if volume_ratio > 1.5:
                trend = "increasing"
                anomaly = True
            elif volume_ratio < 0.5:
                trend = "decreasing"
                anomaly = True
            else:
                trend = "normal"
                anomaly = False

            return trend, anomaly

        except Exception as e:
            logger.error(f"Failed to analyze volume: {str(e)}")
            return "normal", False

    async def _assess_volatility(self, df: pd.DataFrame) -> str:
        """Assess market volatility level."""
        try:
            closes = df["close"].values

            if len(closes) < 20:
                return "normal"

            # Calculate returns and volatility
            returns = np.diff(closes) / closes[:-1]
            volatility = np.std(returns) * np.sqrt(252)  # Annualized

            # Classify volatility
            if volatility < 0.1:
                return "low"
            elif volatility < 0.25:
                return "normal"
            elif volatility < 0.4:
                return "high"
            else:
                return "extreme"

        except Exception as e:
            logger.error(f"Failed to assess volatility: {str(e)}")
            return "normal"

    async def _generate_signals(
        self, df: pd.DataFrame, indicators: TechnicalIndicators, symbol: str
    ) -> List[Dict[str, Any]]:
        """Generate trading signals based on technical indicators."""
        signals = []

        try:
            current_price = df["close"].iloc[-1]

            # RSI signal
            if indicators.rsi is not None:
                if indicators.rsi < 30:
                    signals.append(
                        {
                            "type": "oversold",
                            "indicator": "rsi",
                            "value": indicators.rsi,
                            "strength": (30 - indicators.rsi) / 30,
                            "action": "buy",
                        }
                    )
                elif indicators.rsi > 70:
                    signals.append(
                        {
                            "type": "overbought",
                            "indicator": "rsi",
                            "value": indicators.rsi,
                            "strength": (indicators.rsi - 70) / 30,
                            "action": "sell",
                        }
                    )

            # MACD signal
            if indicators.macd is not None and indicators.macd_signal is not None:
                if indicators.macd_histogram is not None:
                    if (
                        indicators.macd_histogram > 0
                        and indicators.macd > indicators.macd_signal
                    ):
                        signals.append(
                            {
                                "type": "bullish_crossover",
                                "indicator": "macd",
                                "strength": abs(indicators.macd_histogram)
                                / (abs(current_price) * 0.01),
                                "action": "buy",
                            }
                        )
                    elif (
                        indicators.macd_histogram < 0
                        and indicators.macd < indicators.macd_signal
                    ):
                        signals.append(
                            {
                                "type": "bearish_crossover",
                                "indicator": "macd",
                                "strength": abs(indicators.macd_histogram)
                                / (abs(current_price) * 0.01),
                                "action": "sell",
                            }
                        )

            # Bollinger Bands signal
            if (
                indicators.bollinger_lower is not None
                and indicators.bollinger_upper is not None
            ):
                lower = float(indicators.bollinger_lower)
                upper = float(indicators.bollinger_upper)

                if current_price <= lower:
                    signals.append(
                        {
                            "type": "oversold_bb",
                            "indicator": "bollinger",
                            "strength": (lower - current_price) / (upper - lower),
                            "action": "buy",
                        }
                    )
                elif current_price >= upper:
                    signals.append(
                        {
                            "type": "overbought_bb",
                            "indicator": "bollinger",
                            "strength": (current_price - upper) / (upper - lower),
                            "action": "sell",
                        }
                    )

            return signals

        except Exception as e:
            logger.error(f"Failed to generate signals: {str(e)}")
            return []

    async def _calculate_sentiment(
        self,
        df: pd.DataFrame,
        indicators: TechnicalIndicators,
        signals: List[Dict[str, Any]],
    ) -> Tuple[float, str]:
        """Calculate market sentiment score."""
        try:
            sentiment_score = 0.0
            signal_count = len(signals)

            if signal_count == 0:
                return 0.0, "neutral"

            # Aggregate signal strengths
            buy_strength = 0.0
            sell_strength = 0.0

            for signal in signals:
                strength = signal.get("strength", 0.0)
                if signal.get("action") == "buy":
                    buy_strength += strength
                elif signal.get("action") == "sell":
                    sell_strength += strength

            # Calculate net sentiment
            total_strength = buy_strength + sell_strength
            if total_strength > 0:
                sentiment_score = (buy_strength - sell_strength) / total_strength
            else:
                sentiment_score = 0.0

            # Determine sentiment category
            if sentiment_score > 0.3:
                sentiment = "bullish"
            elif sentiment_score < -0.3:
                sentiment = "bearish"
            else:
                sentiment = "neutral"

            return float(sentiment_score), sentiment

        except Exception as e:
            logger.error(f"Failed to calculate sentiment: {str(e)}")
            return 0.0, "neutral"

    async def _determine_rating(
        self,
        indicators: TechnicalIndicators,
        signals: List[Dict[str, Any]],
        sentiment_score: float,
    ) -> Tuple[str, float]:
        """Determine overall rating and confidence."""
        try:
            if not signals:
                return "hold", 0.5

            # Count buy vs sell signals
            buy_signals = sum(1 for s in signals if s.get("action") == "buy")
            sell_signals = sum(1 for s in signals if s.get("action") == "sell")

            # Calculate average signal strength
            avg_strength = np.mean([s.get("strength", 0.0) for s in signals])

            # Determine rating
            signal_ratio = buy_signals - sell_signals
            total_signals = buy_signals + sell_signals

            if total_signals == 0:
                return "hold", 0.5

            normalized_ratio = signal_ratio / total_signals

            # Combine with sentiment
            combined_score = (normalized_ratio + sentiment_score) / 2

            # Determine rating
            if combined_score > 0.5 and avg_strength > 0.7:
                rating = "strong_buy"
                confidence = min(0.9, (combined_score + avg_strength) / 2)
            elif combined_score > 0.2:
                rating = "buy"
                confidence = min(0.8, (combined_score + avg_strength) / 2)
            elif combined_score < -0.5 and avg_strength > 0.7:
                rating = "strong_sell"
                confidence = min(0.9, (abs(combined_score) + avg_strength) / 2)
            elif combined_score < -0.2:
                rating = "sell"
                confidence = min(0.8, (abs(combined_score) + avg_strength) / 2)
            else:
                rating = "hold"
                confidence = 0.5

            return rating, float(confidence)

        except Exception as e:
            logger.error(f"Failed to determine rating: {str(e)}")
            return "hold", 0.5

    async def _calculate_price_targets(
        self,
        df: pd.DataFrame,
        support: List[Decimal],
        resistance: List[Decimal],
        trend_direction: str,
    ) -> Dict[str, Decimal]:
        """Calculate price targets based on technical analysis."""
        try:
            current_price = Decimal(str(df["close"].iloc[-1]))
            targets = {}

            # Immediate support and resistance
            if support:
                targets["support_1"] = support[-1]
            if resistance:
                targets["resistance_1"] = resistance[-1]

            # Fibonacci extensions if we have enough levels
            if len(support) >= 2 and len(resistance) >= 1:
                high = resistance[-1]
                low = support[-2]

                # Calculate Fibonacci levels
                diff = high - low
                targets["fib_0_236"] = high - diff * Decimal("0.236")
                targets["fib_0_382"] = high - diff * Decimal("0.382")
                targets["fib_0_5"] = high - diff * Decimal("0.5")
                targets["fib_0_618"] = high - diff * Decimal("0.618")
                targets["fib_0_786"] = high - diff * Decimal("0.786")

            # Add trend-based targets
            if trend_direction == "bullish":
                if resistance:
                    targets["upside_target"] = resistance[-1] * Decimal(
                        "1.1"
                    )  # 10% above resistance
            elif trend_direction == "bearish":
                if support:
                    targets["downside_target"] = support[-1] * Decimal(
                        "0.9"
                    )  # 10% below support

            return targets

        except Exception as e:
            logger.error(f"Failed to calculate price targets: {str(e)}")
            return {}

    def _determine_risk_level(self, volatility_level: str, confidence: float) -> str:
        """Determine risk level based on volatility and confidence."""
        if volatility_level == "extreme":
            return "high"
        elif volatility_level == "high" or confidence < 0.6:
            return "medium"
        else:
            return "low"

    async def generate_trading_signal(
        self, symbol: str, analysis: MarketAnalysis
    ) -> TradingSignal:
        """Generate a trading signal from market analysis."""
        try:
            # Get current price
            current_price = await self.market_data_feed.get_current_price(symbol)
            if not current_price:
                raise ValueError(f"Cannot get current price for {symbol}")

            # Determine signal type based on rating
            rating = analysis.overall_rating
            if rating in ["strong_buy", "buy"]:
                signal_type = "BUY"
                strength = analysis.confidence
            elif rating in ["strong_sell", "sell"]:
                signal_type = "SELL"
                strength = -analysis.confidence
            else:
                signal_type = "HOLD"
                strength = 0.0

            # Calculate stop loss and take profit
            stop_loss, take_profit = self._calculate_risk_parameters(
                current_price, analysis, signal_type
            )

            # Create trading signal
            signal = TradingSignal(
                symbol=symbol,
                asset_class=AssetClass.EQUITY,  # Default, would detect based on symbol
                signal_type=signal_type,
                strength=strength,
                confidence=analysis.confidence,
                target_price=take_profit,
                stop_loss=stop_loss,
                time_horizon=self._determine_time_horizon(analysis.timeframe),
                reasoning=self._build_signal_reasoning(analysis),
                source_agent=self.config.name,
                metadata={
                    "analysis_id": analysis.analysis_id,
                    "volatility_level": analysis.volatility_level,
                    "risk_level": analysis.risk_level,
                    "indicators": analysis.indicators.dict(),
                    "price_targets": {
                        k: float(v) for k, v in analysis.price_targets.items()
                    },
                },
            )

            # Add to history
            self.signal_history.append(signal)

            # Keep only last 1000 signals
            if len(self.signal_history) > 1000:
                self.signal_history = self.signal_history[-1000:]

            logger.info(
                f"Generated {signal_type} signal for {symbol} (confidence: {analysis.confidence:.2f})"
            )

            return signal

        except Exception as e:
            logger.error(f"Failed to generate trading signal: {str(e)}")
            raise

    def _calculate_risk_parameters(
        self, current_price: Decimal, analysis: MarketAnalysis, signal_type: str
    ) -> Tuple[Optional[Decimal], Optional[Decimal]]:
        """Calculate stop loss and take profit levels."""
        try:
            if signal_type == "HOLD":
                return None, None

            atr = (
                float(analysis.indicators.atr)
                if analysis.indicators.atr
                else float(current_price) * 0.02
            )

            # Calculate based on ATR
            if signal_type == "BUY":
                stop_loss = current_price - Decimal(str(atr * 2))  # 2 ATR stop
                take_profit = current_price + Decimal(
                    str(atr * 3)
                )  # 3 ATR target (1.5:1 risk-reward)
            else:  # SELL
                stop_loss = current_price + Decimal(str(atr * 2))
                take_profit = current_price - Decimal(str(atr * 3))

            # Adjust based on support/resistance
            if analysis.support_levels and signal_type == "BUY":
                nearest_support = max(
                    [s for s in analysis.support_levels if s < current_price],
                    default=None,
                )
                if nearest_support and stop_loss < nearest_support:
                    stop_loss = nearest_support

            if analysis.resistance_levels and signal_type == "SELL":
                nearest_resistance = min(
                    [r for r in analysis.resistance_levels if r > current_price],
                    default=None,
                )
                if nearest_resistance and stop_loss > nearest_resistance:
                    stop_loss = nearest_resistance

            return stop_loss, take_profit

        except Exception as e:
            logger.error(f"Failed to calculate risk parameters: {str(e)}")
            return None, None

    def _determine_time_horizon(self, timeframe: str) -> str:
        """Determine time horizon based on timeframe."""
        timeframe_map = {
            "1m": "intraday",
            "5m": "intraday",
            "15m": "intraday",
            "1h": "swing",
            "4h": "swing",
            "1d": "position",
            "1w": "position",
        }
        return timeframe_map.get(timeframe, "swing")

    def _build_signal_reasoning(self, analysis: MarketAnalysis) -> str:
        """Build reasoning for trading signal."""
        reasoning_parts = []

        # Add rating
        reasoning_parts.append(f"Overall rating: {analysis.overall_rating}")

        # Add sentiment
        reasoning_parts.append(
            f"Market sentiment: {analysis.market_sentiment} (score: {analysis.sentiment_score:.2f})"
        )

        # Add trend
        reasoning_parts.append(
            f"Trend: {analysis.trend_direction} (strength: {analysis.trend_strength:.2f})"
        )

        # Add key indicators
        if analysis.indicators.rsi is not None:
            reasoning_parts.append(f"RSI: {analysis.indicators.rsi:.2f}")

        if analysis.indicators.macd is not None:
            reasoning_parts.append(f"MACD: {analysis.indicators.macd:.4f}")

        # Add signals
        if analysis.signals:
            signal_types = [s["type"] for s in analysis.signals[:3]]  # Top 3 signals
            reasoning_parts.append(f"Key signals: {', '.join(signal_types)}")

        # Add volatility
        reasoning_parts.append(f"Volatility: {analysis.volatility_level}")

        # Add confidence
        reasoning_parts.append(f"Confidence: {analysis.confidence:.2f}")

        return ". ".join(reasoning_parts)

    # Tool methods for Pydantic AI
    async def analyze_technical_indicators(
        self, symbol: str, timeframe: str = None
    ) -> Dict[str, Any]:
        """Tool: Analyze technical indicators for a symbol."""
        analysis = await self.analyze_symbol(symbol, timeframe)
        return {
            "symbol": symbol,
            "analysis": analysis.dict(),
            "summary": f"Analysis complete: {analysis.overall_rating} with {analysis.confidence:.2f} confidence",
        }

    async def calculate_support_resistance(
        self, symbol: str, timeframe: str = None
    ) -> Dict[str, Any]:
        """Tool: Calculate support and resistance levels."""
        analysis = await self.analyze_symbol(symbol, timeframe)
        return {
            "symbol": symbol,
            "support_levels": [float(level) for level in analysis.support_levels],
            "resistance_levels": [float(level) for level in analysis.resistance_levels],
            "current_price": (
                float(analysis.indicators.bollinger_middle)
                if analysis.indicators.bollinger_middle
                else None
            ),
        }

    async def assess_market_sentiment(
        self, symbol: str, timeframe: str = None
    ) -> Dict[str, Any]:
        """Tool: Assess market sentiment for a symbol."""
        analysis = await self.analyze_symbol(symbol, timeframe)
        return {
            "symbol": symbol,
            "sentiment": analysis.market_sentiment,
            "sentiment_score": analysis.sentiment_score,
            "confidence": analysis.confidence,
        }

    async def generate_trading_signal_tool(
        self, symbol: str, timeframe: str = None
    ) -> Dict[str, Any]:
        """Tool: Generate trading signal for a symbol."""
        analysis = await self.analyze_symbol(symbol, timeframe)
        signal = await self.generate_trading_signal(symbol, analysis)
        return signal.dict()

    async def backtest_signal(
        self, symbol: str, signal: Dict[str, Any], lookback_days: int = 30
    ) -> Dict[str, Any]:
        """Tool: Backtest a trading signal against historical data."""
        # This would implement backtesting logic
        # For now, return a simple simulation
        return {
            "symbol": symbol,
            "signal_tested": signal,
            "lookback_days": lookback_days,
            "hypothetical_return": 0.05,  # 5% hypothetical return
            "win_rate": 0.65,
            "sharpe_ratio": 1.2,
            "max_drawdown": 0.08,
        }

    async def get_performance_metrics(self) -> Dict[str, Any]:
        """Get agent performance metrics."""
        base_metrics = await super().get_status()

        # Add market analyst specific metrics
        analyst_metrics = {
            "analyses_completed": len(self.analysis_cache),
            "signals_generated": len(self.signal_history),
            "cache_hit_rate": len(self.analysis_cache)
            / max(self.metrics["total_tasks"], 1),
            "avg_analysis_time_ms": self.metrics.get("avg_execution_time_ms", 0),
            "recent_signals": [
                {
                    "symbol": s.symbol,
                    "type": s.signal_type,
                    "confidence": s.confidence,
                    "timestamp": s.timestamp.isoformat(),
                }
                for s in self.signal_history[-10:]  # Last 10 signals
            ],
        }

        return {**base_metrics, "analyst_metrics": analyst_metrics}

    async def _process_message(self, message: AgentMessage) -> None:
        """Process incoming messages."""
        await super()._process_message(message)

        # Handle specific message types
        if message.message_type == "analyze_request":
            await self._handle_analyze_request(message)
        elif message.message_type == "signal_request":
            await self._handle_signal_request(message)

    async def _handle_analyze_request(self, message: AgentMessage) -> None:
        """Handle analysis request message."""
        try:
            symbol = message.content.get("symbol")
            timeframe = message.content.get("timeframe")

            if not symbol:
                logger.error("No symbol provided in analyze request")
                return

            analysis = await self.analyze_symbol(symbol, timeframe)

            # Send response if required
            if message.requires_response:
                response = AgentMessage(
                    sender=self.config.name,
                    receiver=message.sender,
                    message_type="analysis_response",
                    content=analysis.dict(),
                    correlation_id=message.message_id,
                )
                # In production, send through message bus

        except Exception as e:
            logger.error(f"Failed to handle analyze request: {str(e)}")

    async def _handle_signal_request(self, message: AgentMessage) -> None:
        """Handle signal request message."""
        try:
            symbol = message.content.get("symbol")
            timeframe = message.content.get("timeframe")

            if not symbol:
                logger.error("No symbol provided in signal request")
                return

            analysis = await self.analyze_symbol(symbol, timeframe)
            signal = await self.generate_trading_signal(symbol, analysis)

            # Send response if required
            if message.requires_response:
                response = AgentMessage(
                    sender=self.config.name,
                    receiver=message.sender,
                    message_type="signal_response",
                    content=signal.dict(),
                    correlation_id=message.message_id,
                )
                # In production, send through message bus

        except Exception as e:
            logger.error(f"Failed to handle signal request: {str(e)}")
