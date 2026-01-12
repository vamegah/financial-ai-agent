"""
Market Utility Functions for Agentic Alpha
Helper functions for market data processing, validation, and calculations.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime, timedelta
import re
import warnings

warnings.filterwarnings("ignore")


class MarketDataProcessor:
    """Market data processing utilities"""

    def __init__(self):
        self.cache = {}

    def process_price_data(
        self,
        price_data: pd.DataFrame,
        normalize: bool = True,
        fill_method: str = "ffill",
    ) -> pd.DataFrame:
        """
        Process raw price data

        Args:
            price_data: DataFrame with price data
            normalize: Whether to normalize prices
            fill_method: Method for filling missing values

        Returns:
            Processed DataFrame
        """
        if price_data.empty:
            return price_data

        # Make a copy
        processed = price_data.copy()

        # Ensure datetime index
        if not isinstance(processed.index, pd.DatetimeIndex):
            if "date" in processed.columns:
                processed.set_index("date", inplace=True)
            elif "timestamp" in processed.columns:
                processed.set_index("timestamp", inplace=True)

        # Sort by date
        processed.sort_index(inplace=True)

        # Handle missing values
        if fill_method == "ffill":
            processed.ffill(inplace=True)
            processed.bfill(inplace=True)  # Handle leading NaNs
        elif fill_method == "interpolate":
            processed.interpolate(method="linear", inplace=True)

        # Normalize if requested
        if normalize:
            for column in processed.columns:
                if processed[column].dtype in [np.float64, np.int64]:
                    first_valid = processed[column].first_valid_index()
                    if first_valid:
                        first_value = processed.loc[first_valid, column]
                        if first_value != 0:
                            processed[column] = processed[column] / first_value

        return processed

    def calculate_technical_indicators(
        self, price_data: pd.DataFrame, symbol: str
    ) -> pd.DataFrame:
        """
        Calculate technical indicators for price data

        Args:
            price_data: DataFrame with OHLC data
            symbol: Symbol for caching

        Returns:
            DataFrame with technical indicators
        """
        cache_key = f"{symbol}_indicators"
        if cache_key in self.cache:
            return self.cache[cache_key].copy()

        if price_data.empty:
            return pd.DataFrame()

        # Ensure we have required columns
        required_cols = ["open", "high", "low", "close", "volume"]
        if not all(col in price_data.columns for col in required_cols):
            # Try to infer columns
            if len(price_data.columns) >= 4:
                price_data.columns = ["open", "high", "low", "close"][
                    : len(price_data.columns)
                ]
                if len(price_data.columns) == 5:
                    price_data.columns = ["open", "high", "low", "close", "volume"]

        result = price_data.copy()

        # Calculate simple moving averages
        for period in [5, 10, 20, 50, 200]:
            result[f"SMA_{period}"] = result["close"].rolling(window=period).mean()

        # Calculate exponential moving averages
        for period in [12, 26]:
            result[f"EMA_{period}"] = (
                result["close"].ewm(span=period, adjust=False).mean()
            )

        # Calculate MACD
        result["MACD"] = result["EMA_12"] - result["EMA_26"]
        result["MACD_Signal"] = result["MACD"].ewm(span=9, adjust=False).mean()
        result["MACD_Histogram"] = result["MACD"] - result["MACD_Signal"]

        # Calculate RSI
        delta = result["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        result["RSI"] = 100 - (100 / (1 + rs))

        # Calculate Bollinger Bands
        result["BB_Middle"] = result["close"].rolling(window=20).mean()
        bb_std = result["close"].rolling(window=20).std()
        result["BB_Upper"] = result["BB_Middle"] + (bb_std * 2)
        result["BB_Lower"] = result["BB_Middle"] - (bb_std * 2)
        result["BB_Width"] = (result["BB_Upper"] - result["BB_Lower"]) / result[
            "BB_Middle"
        ]

        # Calculate ATR (Average True Range)
        high_low = result["high"] - result["low"]
        high_close = np.abs(result["high"] - result["close"].shift())
        low_close = np.abs(result["low"] - result["close"].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        result["ATR"] = true_range.rolling(window=14).mean()

        # Calculate volume indicators
        result["Volume_SMA"] = result["volume"].rolling(window=20).mean()
        result["Volume_Ratio"] = result["volume"] / result["Volume_SMA"]

        # Calculate momentum
        result["Momentum"] = result["close"] - result["close"].shift(10)
        result["Rate_of_Change"] = (
            result["close"] / result["close"].shift(10) - 1
        ) * 100

        # Cache results
        self.cache[cache_key] = result.copy()

        return result

    def detect_anomalies(
        self, price_data: pd.DataFrame, method: str = "zscore", threshold: float = 3.0
    ) -> pd.DataFrame:
        """
        Detect anomalies in price data

        Args:
            price_data: Price DataFrame
            method: Detection method (zscore, iqr, ewma)
            threshold: Detection threshold

        Returns:
            DataFrame with anomaly flags
        """
        if price_data.empty:
            return pd.DataFrame()

        result = price_data.copy()
        returns = result["close"].pct_change().dropna()

        if method == "zscore":
            # Z-score method
            mean = returns.mean()
            std = returns.std()
            z_scores = (returns - mean) / std
            result["anomaly"] = np.abs(z_scores) > threshold

        elif method == "iqr":
            # Interquartile Range method
            Q1 = returns.quantile(0.25)
            Q3 = returns.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            result["anomaly"] = (returns < lower_bound) | (returns > upper_bound)

        elif method == "ewma":
            # Exponentially Weighted Moving Average method
            ewma = returns.ewm(span=20).mean()
            ewma_std = returns.ewm(span=20).std()
            result["anomaly"] = np.abs(returns - ewma) > (threshold * ewma_std)

        # Fill NaN values
        result["anomaly"].fillna(False, inplace=True)

        return result

    def calculate_volatility(
        self, price_data: pd.DataFrame, window: int = 20, annualize: bool = True
    ) -> pd.Series:
        """
        Calculate rolling volatility

        Args:
            price_data: Price DataFrame
            window: Rolling window size
            annualize: Whether to annualize volatility

        Returns:
            Volatility series
        """
        if price_data.empty:
            return pd.Series()

        returns = price_data["close"].pct_change().dropna()
        volatility = returns.rolling(window=window).std()

        if annualize:
            # Annualize assuming 252 trading days
            volatility = volatility * np.sqrt(252)

        return volatility

    def calculate_correlation_matrix(
        self, price_data: Dict[str, pd.DataFrame], columns: List[str] = ["close"]
    ) -> pd.DataFrame:
        """
        Calculate correlation matrix between multiple symbols

        Args:
            price_data: Dictionary of symbol -> price DataFrame
            columns: Columns to use for correlation

        Returns:
            Correlation matrix DataFrame
        """
        if not price_data:
            return pd.DataFrame()

        # Extract returns for each symbol
        returns_data = {}

        for symbol, data in price_data.items():
            if not data.empty and "close" in data.columns:
                returns = data["close"].pct_change().dropna()
                returns_data[symbol] = returns

        if not returns_data:
            return pd.DataFrame()

        # Create DataFrame of returns
        returns_df = pd.DataFrame(returns_data)

        # Calculate correlation matrix
        correlation_matrix = returns_df.corr()

        return correlation_matrix

    def calculate_beta(
        self, symbol_returns: pd.Series, market_returns: pd.Series
    ) -> float:
        """
        Calculate beta of symbol relative to market

        Args:
            symbol_returns: Symbol returns series
            market_returns: Market returns series

        Returns:
            Beta coefficient
        """
        # Align indices
        aligned_data = pd.concat([symbol_returns, market_returns], axis=1).dropna()
        if aligned_data.empty:
            return 1.0

        symbol_aligned = aligned_data.iloc[:, 0]
        market_aligned = aligned_data.iloc[:, 1]

        # Calculate covariance and variance
        covariance = np.cov(symbol_aligned, market_aligned)[0, 1]
        market_variance = np.var(market_aligned)

        if market_variance == 0:
            return 1.0

        beta = covariance / market_variance
        return beta

    def detect_trend(
        self, price_data: pd.DataFrame, method: str = "moving_average"
    ) -> Dict[str, Any]:
        """
        Detect trend in price data

        Args:
            price_data: Price DataFrame
            method: Trend detection method

        Returns:
            Dictionary with trend information
        """
        if price_data.empty:
            return {"trend": "unknown", "strength": 0.0, "direction": "neutral"}

        close_prices = price_data["close"]

        if method == "moving_average":
            # Use moving average crossover
            ma_short = close_prices.rolling(window=20).mean()
            ma_long = close_prices.rolling(window=50).mean()

            if len(ma_short) < 50 or len(ma_long) < 50:
                return {"trend": "unknown", "strength": 0.0, "direction": "neutral"}

            # Check latest values
            latest_short = ma_short.iloc[-1]
            latest_long = ma_long.iloc[-1]

            if latest_short > latest_long:
                direction = "up"
                strength = (latest_short - latest_long) / latest_long
            else:
                direction = "down"
                strength = (latest_long - latest_short) / latest_short

            # Determine trend
            if abs(strength) > 0.05:
                trend = "strong_" + direction
            elif abs(strength) > 0.02:
                trend = direction
            else:
                trend = "sideways"
                direction = "neutral"

        elif method == "linear_regression":
            # Use linear regression
            x = np.arange(len(close_prices))
            y = close_prices.values

            # Fit linear regression
            slope, intercept = np.polyfit(x, y, 1)

            # Calculate R-squared
            y_pred = slope * x + intercept
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

            if slope > 0:
                direction = "up"
            else:
                direction = "down"

            strength = abs(slope) / np.mean(y)

            if r_squared > 0.7:
                trend = "strong_" + direction
            elif r_squared > 0.3:
                trend = direction
            else:
                trend = "sideways"
                direction = "neutral"

        else:
            # Default method: percentage change
            if len(close_prices) < 2:
                return {"trend": "unknown", "strength": 0.0, "direction": "neutral"}

            recent_period = min(20, len(close_prices))
            recent_prices = close_prices.iloc[-recent_period:]
            pct_change = (
                recent_prices.iloc[-1] - recent_prices.iloc[0]
            ) / recent_prices.iloc[0]

            if pct_change > 0.05:
                trend = "strong_up"
                direction = "up"
                strength = pct_change
            elif pct_change > 0.02:
                trend = "up"
                direction = "up"
                strength = pct_change
            elif pct_change < -0.05:
                trend = "strong_down"
                direction = "down"
                strength = abs(pct_change)
            elif pct_change < -0.02:
                trend = "down"
                direction = "down"
                strength = abs(pct_change)
            else:
                trend = "sideways"
                direction = "neutral"
                strength = 0.0

        return {
            "trend": trend,
            "direction": direction,
            "strength": float(strength),
            "timestamp": datetime.now().isoformat(),
        }

    def calculate_support_resistance(
        self, price_data: pd.DataFrame, window: int = 20, sensitivity: float = 0.02
    ) -> Dict[str, Any]:
        """
        Calculate support and resistance levels

        Args:
            price_data: Price DataFrame
            window: Lookback window
            sensitivity: Sensitivity for level detection

        Returns:
            Dictionary with support and resistance levels
        """
        if price_data.empty or len(price_data) < window:
            return {"support": [], "resistance": [], "current_price": 0.0}

        close_prices = price_data["close"]
        high_prices = price_data["high"]
        low_prices = price_data["low"]

        current_price = close_prices.iloc[-1]

        # Use recent data
        recent_highs = high_prices.iloc[-window:]
        recent_lows = low_prices.iloc[-window:]

        # Find potential resistance levels (local highs)
        resistance_levels = []
        for i in range(1, len(recent_highs) - 1):
            if (
                recent_highs.iloc[i] > recent_highs.iloc[i - 1]
                and recent_highs.iloc[i] > recent_highs.iloc[i + 1]
            ):
                resistance_levels.append(recent_highs.iloc[i])

        # Find potential support levels (local lows)
        support_levels = []
        for i in range(1, len(recent_lows) - 1):
            if (
                recent_lows.iloc[i] < recent_lows.iloc[i - 1]
                and recent_lows.iloc[i] < recent_lows.iloc[i + 1]
            ):
                support_levels.append(recent_lows.iloc[i])

        # Cluster nearby levels
        def cluster_levels(levels, threshold):
            if not levels:
                return []

            levels.sort()
            clusters = []
            current_cluster = [levels[0]]

            for level in levels[1:]:
                if abs(level - current_cluster[-1]) / current_cluster[-1] <= threshold:
                    current_cluster.append(level)
                else:
                    clusters.append(np.mean(current_cluster))
                    current_cluster = [level]

            if current_cluster:
                clusters.append(np.mean(current_cluster))

            return clusters

        clustered_support = cluster_levels(support_levels, sensitivity)
        clustered_resistance = cluster_levels(resistance_levels, sensitivity)

        # Filter levels that are relevant to current price
        relevant_support = [s for s in clustered_support if s < current_price]
        relevant_resistance = [r for r in clustered_resistance if r > current_price]

        # Sort and limit
        relevant_support.sort(reverse=True)
        relevant_resistance.sort()

        return {
            "support": relevant_support[:3],  # Top 3 support levels
            "resistance": relevant_resistance[:3],  # Top 3 resistance levels
            "current_price": float(current_price),
            "distance_to_support": (
                (current_price - relevant_support[0]) / current_price
                if relevant_support
                else None
            ),
            "distance_to_resistance": (
                (relevant_resistance[0] - current_price) / current_price
                if relevant_resistance
                else None
            ),
        }


def validate_symbol(symbol: str) -> bool:
    """
    Validate stock symbol format

    Args:
        symbol: Stock symbol to validate

    Returns:
        True if valid, False otherwise
    """
    if not symbol or not isinstance(symbol, str):
        return False

    # Remove whitespace and convert to uppercase
    symbol = symbol.strip().upper()

    # Check length
    if len(symbol) < 1 or len(symbol) > 10:
        return False

    # Check for valid characters
    pattern = r"^[A-Z0-9.-]+$"
    if not re.match(pattern, symbol):
        return False

    # Check for common invalid patterns
    invalid_patterns = [
        r"^\d+$",  # All numbers
        r"^\.+$",  # All dots
        r"^-+$",  # All dashes
    ]

    for pattern in invalid_patterns:
        if re.match(pattern, symbol):
            return False

    return True


def calculate_returns(prices: pd.Series, period: int = 1) -> pd.Series:
    """
    Calculate returns from price series

    Args:
        prices: Price series
        period: Return period

    Returns:
        Returns series
    """
    if len(prices) < period + 1:
        return pd.Series()

    returns = prices.pct_change(periods=period)
    return returns.dropna()


def calculate_volatility(
    returns: pd.Series, window: int = 20, annualize: bool = True
) -> pd.Series:
    """
    Calculate rolling volatility from returns

    Args:
        returns: Returns series
        window: Rolling window
        annualize: Whether to annualize

    Returns:
        Volatility series
    """
    if len(returns) < window:
        return pd.Series()

    volatility = returns.rolling(window=window).std()

    if annualize:
        volatility = volatility * np.sqrt(252)

    return volatility.dropna()


def normalize_prices(prices: pd.Series, method: str = "minmax") -> pd.Series:
    """
    Normalize price series

    Args:
        prices: Price series
        method: Normalization method

    Returns:
        Normalized series
    """
    if prices.empty:
        return prices

    if method == "minmax":
        min_val = prices.min()
        max_val = prices.max()
        if max_val == min_val:
            return pd.Series([0.5] * len(prices), index=prices.index)
        return (prices - min_val) / (max_val - min_val)

    elif method == "zscore":
        mean = prices.mean()
        std = prices.std()
        if std == 0:
            return pd.Series([0] * len(prices), index=prices.index)
        return (prices - mean) / std

    elif method == "log":
        return np.log(prices / prices.iloc[0])

    else:
        return prices


def detect_outliers(
    data: pd.Series, method: str = "iqr", threshold: float = 1.5
) -> pd.Series:
    """
    Detect outliers in data series

    Args:
        data: Data series
        method: Detection method
        threshold: Detection threshold

    Returns:
        Boolean series indicating outliers
    """
    if data.empty:
        return pd.Series()

    if method == "iqr":
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        outliers = (data < lower_bound) | (data > upper_bound)

    elif method == "zscore":
        mean = data.mean()
        std = data.std()
        if std == 0:
            return pd.Series([False] * len(data), index=data.index)
        z_scores = np.abs((data - mean) / std)
        outliers = z_scores > threshold

    elif method == "mad":
        # Median Absolute Deviation
        median = data.median()
        mad = np.median(np.abs(data - median))
        if mad == 0:
            return pd.Series([False] * len(data), index=data.index)
        modified_z_scores = 0.6745 * (data - median) / mad
        outliers = np.abs(modified_z_scores) > threshold

    else:
        outliers = pd.Series([False] * len(data), index=data.index)

    return outliers


def calculate_correlation(
    series1: pd.Series, series2: pd.Series, method: str = "pearson"
) -> float:
    """
    Calculate correlation between two series

    Args:
        series1: First series
        series2: Second series
        method: Correlation method

    Returns:
        Correlation coefficient
    """
    # Align indices
    aligned = pd.concat([series1, series2], axis=1).dropna()
    if aligned.empty:
        return 0.0

    if method == "pearson":
        return aligned.corr().iloc[0, 1]
    elif method == "spearman":
        return aligned.corr(method="spearman").iloc[0, 1]
    else:
        return 0.0


def calculate_beta(asset_returns: pd.Series, market_returns: pd.Series) -> float:
    """
    Calculate beta coefficient

    Args:
        asset_returns: Asset returns series
        market_returns: Market returns series

    Returns:
        Beta coefficient
    """
    # Align data
    aligned = pd.concat([asset_returns, market_returns], axis=1).dropna()
    if aligned.empty:
        return 1.0

    asset = aligned.iloc[:, 0]
    market = aligned.iloc[:, 1]

    covariance = np.cov(asset, market)[0, 1]
    market_variance = np.var(market)

    if market_variance == 0:
        return 1.0

    return covariance / market_variance


def calculate_sharpe_ratio(
    returns: pd.Series, risk_free_rate: float = 0.02, annualize: bool = True
) -> float:
    """
    Calculate Sharpe ratio

    Args:
        returns: Returns series
        risk_free_rate: Annual risk-free rate
        annualize: Whether to annualize

    Returns:
        Sharpe ratio
    """
    if returns.empty:
        return 0.0

    excess_returns = returns - (risk_free_rate / 252)  # Daily risk-free rate
    sharpe = excess_returns.mean() / excess_returns.std()

    if annualize:
        sharpe *= np.sqrt(252)

    return sharpe


def calculate_sortino_ratio(
    returns: pd.Series, risk_free_rate: float = 0.02, annualize: bool = True
) -> float:
    """
    Calculate Sortino ratio

    Args:
        returns: Returns series
        risk_free_rate: Annual risk-free rate
        annualize: Whether to annualize

    Returns:
        Sortino ratio
    """
    if returns.empty:
        return 0.0

    excess_returns = returns - (risk_free_rate / 252)

    # Calculate downside deviation
    downside_returns = excess_returns[excess_returns < 0]
    if len(downside_returns) == 0:
        return float("inf")

    downside_deviation = downside_returns.std()
    if downside_deviation == 0:
        return float("inf")

    sortino = excess_returns.mean() / downside_deviation

    if annualize:
        sortino *= np.sqrt(252)

    return sortino


def calculate_max_drawdown(prices: pd.Series) -> float:
    """
    Calculate maximum drawdown

    Args:
        prices: Price series

    Returns:
        Maximum drawdown (negative percentage)
    """
    if prices.empty:
        return 0.0

    cumulative = (1 + prices.pct_change()).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max

    return drawdown.min()
