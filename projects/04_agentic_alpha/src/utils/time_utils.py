# src/utils/time_utils.py
"""
Time Utilities for Agentic Alpha Trading System

This module provides comprehensive time and date utilities specifically designed
for financial trading applications, including trading calendars, timeframes,
and temporal analysis tools.
"""

from datetime import datetime, timedelta, time
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from enum import Enum
import pytz
from dateutil.relativedelta import relativedelta
import holidays


class TimeFrame(str, Enum):
    """Standard trading timeframes"""

    TICK = "tick"
    SECOND = "1s"
    MINUTE = "1m"
    MINUTE_5 = "5m"
    MINUTE_15 = "15m"
    MINUTE_30 = "30m"
    HOUR = "1h"
    HOUR_4 = "4h"
    DAILY = "1d"
    WEEKLY = "1w"
    MONTHLY = "1M"
    QUARTERLY = "3M"
    YEARLY = "1y"


class MarketSession(str, Enum):
    """Trading market sessions"""

    PRE_MARKET = "pre_market"
    REGULAR = "regular"
    AFTER_HOURS = "after_hours"
    GLOBEX = "globex"  # For futures
    FULL_DAY = "full_day"


class TradingCalendar:
    """Comprehensive trading calendar with market hours and holidays"""

    # Major market timezones
    TIMEZONES = {
        "NYSE": "America/New_York",
        "NASDAQ": "America/New_York",
        "LSE": "Europe/London",
        "TSE": "Asia/Tokyo",
        "HKEX": "Asia/Hong_Kong",
        "SSE": "Asia/Shanghai",
        "NSE": "Asia/Kolkata",
    }

    # Market hours (in local time)
    MARKET_HOURS = {
        "NYSE": {
            "pre_market": ("04:00", "09:30"),
            "regular": ("09:30", "16:00"),
            "after_hours": ("16:00", "20:00"),
        },
        "NASDAQ": {
            "pre_market": ("04:00", "09:30"),
            "regular": ("09:30", "16:00"),
            "after_hours": ("16:00", "20:00"),
        },
        "LSE": {"regular": ("08:00", "16:30")},
        "TSE": {"regular": ("09:00", "15:00")},
        "HKEX": {"regular": ("09:30", "16:00")},
        "SSE": {"regular": ("09:30", "15:00")},
    }

    def __init__(self, market: str = "NYSE"):
        """
        Initialize trading calendar for a specific market.

        Args:
            market: Market identifier (NYSE, NASDAQ, LSE, etc.)
        """
        self.market = market
        self.timezone = pytz.timezone(self.TIMEZONES.get(market, "America/New_York"))
        self.holidays = self._load_holidays()

    def _load_holidays(self) -> List[datetime]:
        """Load market-specific holidays"""
        if self.market in ["NYSE", "NASDAQ"]:
            us_holidays = holidays.UnitedStates(years=range(2000, 2030))
            # NYSE specific holidays
            market_holidays = []
            for date, name in us_holidays.items():
                if name in [
                    "New Year's Day",
                    "Martin Luther King Jr. Day",
                    "Washington's Birthday",
                    "Good Friday",
                    "Memorial Day",
                    "Independence Day",
                    "Labor Day",
                    "Thanksgiving",
                    "Christmas Day",
                ]:
                    market_holidays.append(date)
            return market_holidays
        else:
            # For other markets, return empty list (would implement for each market)
            return []

    def is_trading_day(self, date: datetime) -> bool:
        """
        Check if a date is a trading day.

        Args:
            date: Date to check

        Returns:
            True if trading day, False otherwise
        """
        # Convert to date object
        date_obj = date.date() if isinstance(date, datetime) else date

        # Check if weekday (0=Monday, 6=Sunday)
        if date_obj.weekday() >= 5:  # Saturday or Sunday
            return False

        # Check if holiday
        if date_obj in self.holidays:
            return False

        return True

    def get_next_trading_day(self, date: datetime, n: int = 1) -> datetime:
        """
        Get the next trading day.

        Args:
            date: Starting date
            n: Number of trading days ahead

        Returns:
            Next trading day
        """
        current_date = date.date() if isinstance(date, datetime) else date

        days_ahead = 0
        while days_ahead < n:
            current_date += timedelta(days=1)
            if self.is_trading_day(current_date):
                days_ahead += 1

        return datetime.combine(current_date, time.min).replace(tzinfo=self.timezone)

    def get_previous_trading_day(self, date: datetime, n: int = 1) -> datetime:
        """
        Get the previous trading day.

        Args:
            date: Starting date
            n: Number of trading days back

        Returns:
            Previous trading day
        """
        current_date = date.date() if isinstance(date, datetime) else date

        days_back = 0
        while days_back < n:
            current_date -= timedelta(days=1)
            if self.is_trading_day(current_date):
                days_back += 1

        return datetime.combine(current_date, time.min).replace(tzinfo=self.timezone)

    def is_market_open(self, dt: datetime) -> Tuple[bool, Optional[MarketSession]]:
        """
        Check if market is open at given datetime.

        Args:
            dt: Datetime to check

        Returns:
            Tuple of (is_open, current_session)
        """
        if not self.is_trading_day(dt):
            return False, None

        market_hours = self.MARKET_HOURS.get(self.market)
        if not market_hours:
            return (
                True,
                MarketSession.REGULAR,
            )  # Assume always open if no hours specified

        # Convert to local market time
        local_dt = dt.astimezone(self.timezone)
        current_time = local_dt.time()

        # Check sessions
        for session, (start_str, end_str) in market_hours.items():
            start_time = self._parse_time(start_str)
            end_time = self._parse_time(end_str)

            if start_time <= current_time < end_time:
                session_enum = MarketSession(session)
                return True, session_enum

        return False, None

    def get_market_hours(
        self, date: datetime
    ) -> Dict[MarketSession, Tuple[time, time]]:
        """
        Get market hours for a specific date.

        Args:
            date: Date to get hours for

        Returns:
            Dictionary of session -> (start_time, end_time)
        """
        if not self.is_trading_day(date):
            return {}

        market_hours = self.MARKET_HOURS.get(self.market)
        if not market_hours:
            return {MarketSession.REGULAR: (time(9, 30), time(16, 0))}

        result = {}
        for session, (start_str, end_str) in market_hours.items():
            start_time = self._parse_time(start_str)
            end_time = self._parse_time(end_str)
            result[MarketSession(session)] = (start_time, end_time)

        return result

    def _parse_time(self, time_str: str) -> time:
        """Parse time string to time object"""
        hour, minute = map(int, time_str.split(":"))
        return time(hour, minute)

    def get_trading_days_between(
        self, start_date: datetime, end_date: datetime
    ) -> List[datetime]:
        """
        Get all trading days between two dates.

        Args:
            start_date: Start date
            end_date: End date

        Returns:
            List of trading days
        """
        start = start_date.date() if isinstance(start_date, datetime) else start_date
        end = end_date.date() if isinstance(end_date, datetime) else end_date

        trading_days = []
        current = start

        while current <= end:
            if self.is_trading_day(current):
                trading_days.append(
                    datetime.combine(current, time.min).replace(tzinfo=self.timezone)
                )
            current += timedelta(days=1)

        return trading_days

    def get_trading_days_in_month(self, year: int, month: int) -> List[datetime]:
        """
        Get all trading days in a specific month.

        Args:
            year: Year
            month: Month (1-12)

        Returns:
            List of trading days in the month
        """
        start_date = datetime(year, month, 1)
        if month == 12:
            end_date = datetime(year + 1, 1, 1) - timedelta(days=1)
        else:
            end_date = datetime(year, month + 1, 1) - timedelta(days=1)

        return self.get_trading_days_between(start_date, end_date)

    def get_quarter_end_dates(self, start_year: int, end_year: int) -> List[datetime]:
        """
        Get quarter-end dates for a range of years.

        Args:
            start_year: Starting year
            end_year: Ending year

        Returns:
            List of quarter-end dates
        """
        quarter_ends = []

        for year in range(start_year, end_year + 1):
            for month in [3, 6, 9, 12]:
                # Last day of month
                if month == 12:
                    date = datetime(year + 1, 1, 1) - timedelta(days=1)
                else:
                    date = datetime(year, month + 1, 1) - timedelta(days=1)

                # Adjust to previous trading day if not a trading day
                while not self.is_trading_day(date):
                    date -= timedelta(days=1)

                quarter_ends.append(date)

        return quarter_ends

    def get_year_end_dates(self, start_year: int, end_year: int) -> List[datetime]:
        """
        Get year-end dates for a range of years.

        Args:
            start_year: Starting year
            end_year: Ending year

        Returns:
            List of year-end dates
        """
        year_ends = []

        for year in range(start_year, end_year + 1):
            date = datetime(year, 12, 31)

            # Adjust to previous trading day if not a trading day
            while not self.is_trading_day(date):
                date -= timedelta(days=1)

            year_ends.append(date)

        return year_ends


class TimeFrameConverter:
    """Convert between different timeframes"""

    @staticmethod
    def resample_data(
        data: pd.DataFrame, timeframe: TimeFrame, price_col: str = "close"
    ) -> pd.DataFrame:
        """
        Resample data to a different timeframe.

        Args:
            data: Input DataFrame with datetime index
            timeframe: Target timeframe
            price_col: Column to use for price aggregation

        Returns:
            Resampled DataFrame
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("Data index must be DatetimeIndex")

        # Define aggregation rules
        agg_rules = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "vwap": "mean",
        }

        # Map timeframe to pandas resample rule
        timeframe_map = {
            TimeFrame.MINUTE: "1T",
            TimeFrame.MINUTE_5: "5T",
            TimeFrame.MINUTE_15: "15T",
            TimeFrame.MINUTE_30: "30T",
            TimeFrame.HOUR: "1H",
            TimeFrame.HOUR_4: "4H",
            TimeFrame.DAILY: "1D",
            TimeFrame.WEEKLY: "1W-MON",  # Weekly starting Monday
            TimeFrame.MONTHLY: "1M",
            TimeFrame.QUARTERLY: "3M",
            TimeFrame.YEARLY: "1Y",
        }

        if timeframe not in timeframe_map:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        # Resample
        resampled = data.resample(timeframe_map[timeframe]).agg(agg_rules)

        # Drop rows with NaN values (incomplete periods)
        resampled = resampled.dropna()

        return resampled

    @staticmethod
    def convert_timeframe_string(tf_string: str) -> TimeFrame:
        """
        Convert string to TimeFrame enum.

        Args:
            tf_string: Timeframe string (e.g., '1d', '1h', '15m')

        Returns:
            TimeFrame enum
        """
        tf_map = {
            "tick": TimeFrame.TICK,
            "1s": TimeFrame.SECOND,
            "1m": TimeFrame.MINUTE,
            "5m": TimeFrame.MINUTE_5,
            "15m": TimeFrame.MINUTE_15,
            "30m": TimeFrame.MINUTE_30,
            "1h": TimeFrame.HOUR,
            "4h": TimeFrame.HOUR_4,
            "1d": TimeFrame.DAILY,
            "1w": TimeFrame.WEEKLY,
            "1M": TimeFrame.MONTHLY,
            "3M": TimeFrame.QUARTERLY,
            "1y": TimeFrame.YEARLY,
        }

        tf_string = tf_string.lower()
        if tf_string not in tf_map:
            raise ValueError(f"Unknown timeframe: {tf_string}")

        return tf_map[tf_string]


class TimeAnalysis:
    """Advanced time analysis tools for trading"""

    @staticmethod
    def calculate_time_based_features(data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate time-based features from datetime index.

        Args:
            data: DataFrame with datetime index

        Returns:
            DataFrame with added time features
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("Data index must be DatetimeIndex")

        df = data.copy()

        # Basic time features
        df["year"] = df.index.year
        df["month"] = df.index.month
        df["day"] = df.index.day
        df["dayofweek"] = df.index.dayofweek  # Monday=0, Sunday=6
        df["dayofyear"] = df.index.dayofyear
        df["weekofyear"] = df.index.isocalendar().week
        df["quarter"] = df.index.quarter

        # Time of day features (for intraday data)
        if pd.infer_freq(df.index) in ["T", "H", "min", "h"]:  # Intraday frequencies
            df["hour"] = df.index.hour
            df["minute"] = df.index.minute
            df["second"] = df.index.second

            # Trading session
            df["is_premarket"] = (df["hour"] >= 4) & (df["hour"] < 9) | (
                (df["hour"] == 9) & (df["minute"] < 30)
            )
            df["is_regular"] = (
                (df["hour"] >= 9) & (df["hour"] < 16)
                | ((df["hour"] == 9) & (df["minute"] >= 30))
                | ((df["hour"] == 16) & (df["minute"] == 0))
            )
            df["is_afterhours"] = (df["hour"] >= 16) & (df["hour"] < 20) | (
                (df["hour"] == 16) & (df["minute"] > 0)
            )

        # Seasonal features
        df["is_month_start"] = df.index.is_month_start.astype(int)
        df["is_month_end"] = df.index.is_month_end.astype(int)
        df["is_quarter_start"] = df.index.is_quarter_start.astype(int)
        df["is_quarter_end"] = df.index.is_quarter_end.astype(int)
        df["is_year_start"] = df.index.is_year_start.astype(int)
        df["is_year_end"] = df.index.is_year_end.astype(int)

        # Holiday proximity (simplified)
        df["days_to_month_end"] = (df.index + pd.offsets.MonthEnd(0) - df.index).days
        df["days_to_quarter_end"] = (
            df.index + pd.offsets.QuarterEnd(0) - df.index
        ).days
        df["days_to_year_end"] = (df.index + pd.offsets.YearEnd(0) - df.index).days

        # Cyclical encoding for periodic features
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["dayofweek_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
        df["dayofweek_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)

        if "hour" in df.columns:
            df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
            df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

        return df

    @staticmethod
    def analyze_time_patterns(data: pd.DataFrame, price_col: str = "close") -> Dict:
        """
        Analyze time-based patterns in returns.

        Args:
            data: DataFrame with datetime index and price data
            price_col: Price column name

        Returns:
            Dictionary of time pattern analysis
        """
        df = data.copy()

        # Calculate returns
        df["returns"] = df[price_col].pct_change()

        # Initialize results
        results = {}

        # Day of week analysis
        day_names = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]
        day_results = {}

        for day_num in range(7):
            day_returns = df[df.index.dayofweek == day_num]["returns"].dropna()
            if len(day_returns) > 0:
                day_results[day_names[day_num]] = {
                    "mean_return": day_returns.mean(),
                    "std_return": day_returns.std(),
                    "positive_days": (day_returns > 0).mean(),
                    "count": len(day_returns),
                }

        results["day_of_week"] = day_results

        # Month of year analysis
        month_names = [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ]
        month_results = {}

        for month_num in range(1, 13):
            month_returns = df[df.index.month == month_num]["returns"].dropna()
            if len(month_returns) > 0:
                month_results[month_names[month_num - 1]] = {
                    "mean_return": month_returns.mean(),
                    "std_return": month_returns.std(),
                    "positive_months": (month_returns > 0).mean(),
                    "count": len(month_returns),
                }

        results["month_of_year"] = month_results

        # Quarter analysis
        quarter_results = {}

        for quarter in range(1, 5):
            quarter_returns = df[df.index.quarter == quarter]["returns"].dropna()
            if len(quarter_returns) > 0:
                quarter_results[f"Q{quarter}"] = {
                    "mean_return": quarter_returns.mean(),
                    "std_return": quarter_returns.std(),
                    "positive_quarters": (quarter_returns > 0).mean(),
                    "count": len(quarter_returns),
                }

        results["quarter"] = quarter_results

        # Time of day analysis (for intraday data)
        if "hour" in df.columns:
            hour_results = {}

            for hour in range(24):
                hour_returns = df[df.index.hour == hour]["returns"].dropna()
                if len(hour_returns) > 0:
                    hour_results[hour] = {
                        "mean_return": hour_returns.mean(),
                        "std_return": hour_returns.std(),
                        "positive_hours": (hour_returns > 0).mean(),
                        "count": len(hour_returns),
                    }

            results["hour_of_day"] = hour_results

        # Month-end effect
        month_end_returns = df[df["is_month_end"] == 1]["returns"].dropna()
        month_start_returns = df[df["is_month_start"] == 1]["returns"].dropna()

        results["month_end_effect"] = {
            "month_end": {
                "mean_return": (
                    month_end_returns.mean() if len(month_end_returns) > 0 else 0
                ),
                "count": len(month_end_returns),
            },
            "month_start": {
                "mean_return": (
                    month_start_returns.mean() if len(month_start_returns) > 0 else 0
                ),
                "count": len(month_start_returns),
            },
            "difference": (
                month_end_returns.mean() - month_start_returns.mean()
                if len(month_end_returns) > 0 and len(month_start_returns) > 0
                else 0
            ),
        }

        return results

    @staticmethod
    def create_time_based_signals(
        data: pd.DataFrame, calendar: TradingCalendar = None
    ) -> pd.DataFrame:
        """
        Create time-based trading signals.

        Args:
            data: DataFrame with datetime index
            calendar: TradingCalendar instance

        Returns:
            DataFrame with time-based signals
        """
        df = data.copy()

        # Initialize signals
        df["time_signal"] = 0

        if calendar:
            # Add trading day signal
            df["is_trading_day"] = df.index.map(lambda x: calendar.is_trading_day(x))
            df.loc[df["is_trading_day"], "time_signal"] += 1

            # Add market hours signal
            market_open_info = df.index.map(lambda x: calendar.is_market_open(x))
            df["is_market_open"] = [info[0] for info in market_open_info]
            df.loc[df["is_market_open"], "time_signal"] += 1

        # Day of week signals
        df.loc[df.index.dayofweek == 4, "time_signal"] += 1  # Favorable Friday
        df.loc[df.index.dayofweek == 0, "time_signal"] -= 1  # Unfavorable Monday

        # Month of year signals
        favorable_months = [11, 12, 1]  # Nov, Dec, Jan (year-end rally)
        unfavorable_months = [9, 10]  # Sep, Oct (historically weak)

        df.loc[df.index.month.isin(favorable_months), "time_signal"] += 1
        df.loc[df.index.month.isin(unfavorable_months), "time_signal"] -= 1

        # Month-end/start signals
        df.loc[df.index.is_month_start, "time_signal"] += 1
        df.loc[df.index.is_month_end, "time_signal"] -= 1

        # Normalize signal
        df["time_signal"] = df["time_signal"].clip(-2, 2)

        return df


class PerformancePeriods:
    """Define and manage performance periods for analysis"""

    @staticmethod
    def get_performance_periods(
        end_date: datetime = None,
    ) -> Dict[str, Tuple[datetime, datetime]]:
        """
        Get standard performance periods for analysis.

        Args:
            end_date: End date for periods (defaults to today)

        Returns:
            Dictionary of period_name -> (start_date, end_date)
        """
        if end_date is None:
            end_date = datetime.now()

        periods = {}

        # Last week (5 trading days)
        periods["last_week"] = (end_date - timedelta(days=7), end_date)

        # Last month (21 trading days)
        periods["last_month"] = (end_date - timedelta(days=30), end_date)

        # Last quarter (63 trading days)
        periods["last_quarter"] = (end_date - timedelta(days=90), end_date)

        # Year to date
        periods["ytd"] = (datetime(end_date.year, 1, 1), end_date)

        # Last year
        periods["last_year"] = (end_date - timedelta(days=365), end_date)

        # Last 3 years
        periods["last_3_years"] = (end_date - timedelta(days=3 * 365), end_date)

        # Last 5 years
        periods["last_5_years"] = (end_date - timedelta(days=5 * 365), end_date)

        # Since inception (5 years back for demo)
        periods["since_inception"] = (end_date - timedelta(days=10 * 365), end_date)

        # Month-to-date
        periods["mtd"] = (datetime(end_date.year, end_date.month, 1), end_date)

        # Quarter-to-date
        quarter = (end_date.month - 1) // 3 + 1
        quarter_start_month = (quarter - 1) * 3 + 1
        periods["qtd"] = (datetime(end_date.year, quarter_start_month, 1), end_date)

        return periods

    @staticmethod
    def get_rolling_windows() -> Dict[str, int]:
        """
        Get standard rolling window sizes for analysis.

        Returns:
            Dictionary of window_name -> days
        """
        return {
            "1_week": 5,
            "1_month": 21,
            "3_months": 63,
            "6_months": 126,
            "1_year": 252,
            "2_years": 504,
            "3_years": 756,
            "5_years": 1260,
        }


# Example usage functions
def create_trading_schedule(
    start_date: datetime, end_date: datetime, market: str = "NYSE"
) -> pd.DataFrame:
    """
    Create a trading schedule between two dates.

    Args:
        start_date: Start date
        end_date: End date
        market: Market identifier

    Returns:
        DataFrame with trading schedule
    """
    calendar = TradingCalendar(market)

    trading_days = calendar.get_trading_days_between(start_date, end_date)

    schedule_data = []
    for day in trading_days:
        market_hours = calendar.get_market_hours(day)

        for session, (start_time, end_time) in market_hours.items():
            schedule_data.append(
                {
                    "date": day.date(),
                    "session": session.value,
                    "start_time": start_time,
                    "end_time": end_time,
                    "market": market,
                }
            )

    return pd.DataFrame(schedule_data)


def analyze_time_based_returns(
    returns: pd.Series, calendar: TradingCalendar = None
) -> pd.DataFrame:
    """
    Analyze returns based on different time dimensions.

    Args:
        returns: Series of returns with datetime index
        calendar: TradingCalendar instance

    Returns:
        DataFrame with time-based return analysis
    """
    df = returns.to_frame("returns")

    # Add time features
    df = TimeAnalysis.calculate_time_based_features(df)

    # Group and analyze
    analysis_results = []

    # By day of week
    for day in range(7):
        day_returns = df[df["dayofweek"] == day]["returns"]
        if len(day_returns) > 0:
            analysis_results.append(
                {
                    "dimension": "day_of_week",
                    "value": day,
                    "mean_return": day_returns.mean(),
                    "std_return": day_returns.std(),
                    "sharpe": (
                        day_returns.mean() / day_returns.std() * np.sqrt(252)
                        if day_returns.std() > 0
                        else 0
                    ),
                    "positive_pct": (day_returns > 0).mean(),
                    "count": len(day_returns),
                }
            )

    # By month
    for month in range(1, 13):
        month_returns = df[df["month"] == month]["returns"]
        if len(month_returns) > 0:
            analysis_results.append(
                {
                    "dimension": "month",
                    "value": month,
                    "mean_return": month_returns.mean(),
                    "std_return": month_returns.std(),
                    "sharpe": (
                        month_returns.mean() / month_returns.std() * np.sqrt(252)
                        if month_returns.std() > 0
                        else 0
                    ),
                    "positive_pct": (month_returns > 0).mean(),
                    "count": len(month_returns),
                }
            )

    # By quarter
    for quarter in range(1, 5):
        quarter_returns = df[df["quarter"] == quarter]["returns"]
        if len(quarter_returns) > 0:
            analysis_results.append(
                {
                    "dimension": "quarter",
                    "value": quarter,
                    "mean_return": quarter_returns.mean(),
                    "std_return": quarter_returns.std(),
                    "sharpe": (
                        quarter_returns.mean() / quarter_returns.std() * np.sqrt(252)
                        if quarter_returns.std() > 0
                        else 0
                    ),
                    "positive_pct": (quarter_returns > 0).mean(),
                    "count": len(quarter_returns),
                }
            )

    # Convert to DataFrame
    results_df = pd.DataFrame(analysis_results)

    return results_df


# Test function
def test_time_utils():
    """Test time utility functions"""
    print("Testing Time Utilities...")

    # Create trading calendar
    calendar = TradingCalendar("NYSE")

    # Test basic functionality
    test_date = datetime(2024, 1, 15)  # Monday
    print(f"Is trading day {test_date.date()}: {calendar.is_trading_day(test_date)}")

    # Test market hours
    test_dt = datetime(2024, 1, 15, 10, 30, tzinfo=pytz.UTC)
    is_open, session = calendar.is_market_open(test_dt)
    print(f"Market open at {test_dt}: {is_open}, Session: {session}")

    # Test timeframe conversion
    tf = TimeFrameConverter.convert_timeframe_string("1d")
    print(f"Timeframe string '1d' converted to: {tf}")

    # Test time analysis
    dates = pd.date_range("2023-01-01", "2023-12-31", freq="D")
    test_data = pd.DataFrame(
        {"close": np.random.randn(len(dates)) * 0.01 + 0.0005}, index=dates
    )

    features = TimeAnalysis.calculate_time_based_features(test_data)
    print(f"Time features added: {list(features.columns)}")

    # Test performance periods
    periods = PerformancePeriods.get_performance_periods()
    print(f"\\nPerformance periods defined: {list(periods.keys())}")

    print("\\nTime utilities test complete!")


if __name__ == "__main__":
    test_time_utils()
