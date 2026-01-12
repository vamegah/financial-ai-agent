# src/utils/data_processors.py
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
import re
import json
import pandas as pd
import numpy as np
from decimal import Decimal, ROUND_HALF_UP
import hashlib


class TextProcessor:
    """Text processing utilities for financial data"""

    @staticmethod
    def clean_financial_text(text: str) -> str:
        """Clean and normalize financial text"""
        if not text:
            return ""

        # Remove extra whitespace
        text = " ".join(text.split())

        # Remove special characters but keep financial symbols
        text = re.sub(r"[^\w\s$€£¥%,.-]", " ", text)

        # Normalize currency symbols
        text = text.replace("€", "EUR ").replace("£", "GBP ").replace("¥", "JPY ")

        # Normalize number formatting
        text = re.sub(r"(\d),(\d)", r"\1\2", text)  # Remove thousands separators

        return text.strip()

    @staticmethod
    def extract_financial_numbers(text: str) -> List[Dict[str, Any]]:
        """Extract financial numbers from text"""
        numbers = []

        # Patterns for different number formats
        patterns = [
            # Currency amounts: $1.2M, €3.4B, £5.6K
            (r"[$€£¥]?\s*(\d+\.?\d*)\s*([MKBT]?)", "currency"),
            # Percentages: 12.5%, -3.2%
            (r"([+-]?\d+\.?\d*)%", "percentage"),
            # Ratios: 3.5:1, 2/3
            (r"(\d+\.?\d*)[:/](\d+\.?\d*)", "ratio"),
            # Plain numbers with possible scale indicators
            (r"(\d+\.?\d*)\s*(million|billion|trillion|M|B|T)", "scaled"),
        ]

        for pattern, num_type in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                value = match.group(1)
                scale = match.group(2) if len(match.groups()) > 1 else ""

                numbers.append(
                    {
                        "value": float(value),
                        "type": num_type,
                        "scale": scale.upper(),
                        "text": match.group(0),
                        "position": match.start(),
                    }
                )

        return numbers

    @staticmethod
    def extract_tickers(text: str) -> List[str]:
        """Extract stock tickers from text"""
        # Pattern for ticker symbols (1-5 uppercase letters)
        ticker_pattern = r"\b([A-Z]{1,5})\b"

        # Common words to exclude
        common_words = {
            "THE",
            "AND",
            "FOR",
            "WITH",
            "THIS",
            "THAT",
            "ARE",
            "YOU",
            "HAVE",
        }

        matches = re.findall(ticker_pattern, text)

        # Filter out common words and duplicates
        tickers = []
        for match in matches:
            if len(match) >= 2 and match not in common_words and match not in tickers:
                tickers.append(match)

        return tickers

    @staticmethod
    def extract_dates(text: str) -> List[Dict[str, Any]]:
        """Extract dates from text"""
        dates = []

        # Various date patterns
        patterns = [
            # YYYY-MM-DD, MM/DD/YYYY, etc.
            (r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", "iso"),
            # Month day, year
            (
                r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{1,2}),?\s+(\d{4})\b",
                "month_year",
            ),
            # Q1 2024, Q2 2023
            (r"\bQ([1-4])\s+(\d{4})\b", "quarter"),
            # Last year, next quarter, etc.
            (r"\b(last|next|this|current)\s+(year|quarter|month|week)\b", "relative"),
        ]

        month_map = {
            "Jan": 1,
            "Feb": 2,
            "Mar": 3,
            "Apr": 4,
            "May": 5,
            "Jun": 6,
            "Jul": 7,
            "Aug": 8,
            "Sep": 9,
            "Oct": 10,
            "Nov": 11,
            "Dec": 12,
        }

        for pattern, date_type in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    if date_type == "iso":
                        year, month, day = map(int, match.groups())
                        date_obj = datetime(year, month, day)
                    elif date_type == "month_year":
                        month_str, day, year = match.groups()
                        month = month_map[month_str[:3].title()]
                        date_obj = datetime(int(year), month, int(day))
                    elif date_type == "quarter":
                        quarter, year = match.groups()
                        month = (int(quarter) - 1) * 3 + 1
                        date_obj = datetime(int(year), month, 1)
                    else:  # relative
                        # For relative dates, return the text
                        date_obj = None

                    dates.append(
                        {
                            "text": match.group(0),
                            "type": date_type,
                            "date": date_obj.isoformat() if date_obj else None,
                            "position": match.start(),
                        }
                    )
                except (ValueError, KeyError):
                    continue

        return dates

    @staticmethod
    def summarize_text(text: str, max_length: int = 200) -> str:
        """Create a summary of text"""
        if len(text) <= max_length:
            return text

        # Simple sentence-based summarization
        sentences = re.split(r"[.!?]+", text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) <= 3:
            return text[:max_length] + "..."

        # Take first, last, and middle sentences
        summary_sentences = [
            sentences[0],
            sentences[len(sentences) // 2],
            sentences[-1],
        ]

        summary = ". ".join(summary_sentences) + "."

        if len(summary) > max_length:
            summary = summary[: max_length - 3] + "..."

        return summary

    @staticmethod
    def calculate_text_similarity(text1: str, text2: str) -> float:
        """Calculate similarity between two texts (0-1)"""
        if not text1 or not text2:
            return 0.0

        # Simple Jaccard similarity
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 or not words2:
            return 0.0

        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))

        return intersection / union


class FinancialDataProcessor:
    """Process financial data structures"""

    @staticmethod
    def normalize_financial_statement(data: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize financial statement data"""
        normalized = {}

        for key, value in data.items():
            if isinstance(value, (int, float)):
                # Round financial numbers appropriately
                if abs(value) >= 1_000_000_000:
                    normalized[key] = round(value / 1_000_000_000, 2)  # Billions
                elif abs(value) >= 1_000_000:
                    normalized[key] = round(value / 1_000_000, 2)  # Millions
                elif abs(value) >= 1_000:
                    normalized[key] = round(value / 1_000, 2)  # Thousands
                else:
                    normalized[key] = round(value, 2)
            else:
                normalized[key] = value

        return normalized

    @staticmethod
    def calculate_growth_rates(values: List[float]) -> List[Optional[float]]:
        """Calculate growth rates from a series of values"""
        if len(values) < 2:
            return []

        growth_rates = []
        for i in range(1, len(values)):
            if values[i - 1] != 0:
                growth_rate = (values[i] - values[i - 1]) / abs(values[i - 1])
                growth_rates.append(round(growth_rate * 100, 2))  # As percentage
            else:
                growth_rates.append(None)

        return growth_rates

    @staticmethod
    def detect_outliers(values: List[float], threshold: float = 2.0) -> List[bool]:
        """Detect outliers in financial data"""
        if len(values) < 3:
            return [False] * len(values)

        # Calculate Z-scores
        mean = np.mean(values)
        std = np.std(values)

        if std == 0:
            return [False] * len(values)

        z_scores = [(x - mean) / std for x in values]

        # Identify outliers
        outliers = [abs(z) > threshold for z in z_scores]

        return outliers

    @staticmethod
    def interpolate_missing_values(values: List[Optional[float]]) -> List[float]:
        """Interpolate missing values in financial time series"""
        if not values:
            return []

        # Convert to numpy array with NaN for missing values
        np_values = np.array([np.nan if v is None else v for v in values])

        # Forward fill, then backward fill
        filled = (
            pd.Series(np_values).fillna(method="ffill").fillna(method="bfill").tolist()
        )

        # If still NaN, fill with 0
        filled = [0.0 if np.isnan(v) else v for v in filled]

        return filled

    @staticmethod
    def calculate_moving_average(
        values: List[float], window: int = 3
    ) -> List[Optional[float]]:
        """Calculate moving average"""
        if len(values) < window:
            return [None] * len(values)

        moving_avg = []
        for i in range(len(values)):
            if i < window - 1:
                moving_avg.append(None)
            else:
                avg = sum(values[i - window + 1 : i + 1]) / window
                moving_avg.append(round(avg, 2))

        return moving_avg

    @staticmethod
    def normalize_to_percentage(values: List[float], total: float) -> List[float]:
        """Normalize values to percentages of total"""
        if total == 0:
            return [0.0] * len(values)

        return [round((v / total) * 100, 2) for v in values]

    @staticmethod
    def format_currency(value: float, currency: str = "USD") -> str:
        """Format currency value"""
        if value is None:
            return f"{currency} --"

        abs_value = abs(value)

        if abs_value >= 1_000_000_000:
            formatted = f"{currency} {value/1_000_000_000:.2f}B"
        elif abs_value >= 1_000_000:
            formatted = f"{currency} {value/1_000_000:.2f}M"
        elif abs_value >= 1_000:
            formatted = f"{currency} {value/1_000:.1f}K"
        else:
            formatted = f"{currency} {value:.2f}"

        if value < 0:
            formatted = f"-{formformed}"

        return formatted

    @staticmethod
    def calculate_compound_annual_growth_rate(
        start_value: float, end_value: float, years: float
    ) -> float:
        """Calculate CAGR"""
        if start_value == 0 or years == 0:
            return 0.0

        cagr = (end_value / start_value) ** (1 / years) - 1
        return round(cagr * 100, 2)  # As percentage


class QueryProcessor:
    """Process and optimize queries"""

    @staticmethod
    def clean_query(query: str) -> str:
        """Clean user query"""
        if not query:
            return ""

        # Remove extra whitespace
        query = " ".join(query.split())

        # Remove common filler words
        filler_words = {
            "please",
            "could you",
            "would you",
            "can you",
            "i need",
            "i want",
        }
        words = query.lower().split()
        cleaned_words = [w for w in words if w not in filler_words]

        # Capitalize first letter
        cleaned = " ".join(cleaned_words)
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:]

        return cleaned

    @staticmethod
    def extract_query_intent(query: str) -> Dict[str, Any]:
        """Extract intent from query"""
        query_lower = query.lower()

        intent = {
            "type": "unknown",
            "entities": [],
            "time_frame": None,
            "comparison": False,
        }

        # Check for question words
        question_patterns = {
            "what": "information",
            "how": "explanation",
            "why": "reason",
            "when": "timing",
            "where": "location",
            "who": "identification",
        }

        for word, intent_type in question_patterns.items():
            if query_lower.startswith(word):
                intent["type"] = intent_type
                break

        # Check for analysis requests
        analysis_keywords = ["analyze", "compare", "evaluate", "assess", "review"]
        for keyword in analysis_keywords:
            if keyword in query_lower:
                intent["type"] = "analysis"
                if keyword == "compare":
                    intent["comparison"] = True
                break

        # Check for prediction requests
        prediction_keywords = ["predict", "forecast", "outlook", "future"]
        for keyword in prediction_keywords:
            if keyword in query_lower:
                intent["type"] = "prediction"
                break

        # Extract time frame
        time_patterns = [
            (r"last\s+(\d+)\s+(years?|months?|quarters?|days?)", "past"),
            (r"next\s+(\d+)\s+(years?|months?|quarters?|days?)", "future"),
            (r"in\s+(\d+)\s+(years?|months?|quarters?|days?)", "future"),
            (r"(\d{4})", "specific_year"),
            (r"Q[1-4]\s+\d{4}", "quarter"),
        ]

        for pattern, time_type in time_patterns:
            match = re.search(pattern, query_lower)
            if match:
                intent["time_frame"] = {"type": time_type, "text": match.group(0)}
                break

        # Extract entities (tickers, companies)
        intent["entities"] = TextProcessor.extract_tickers(query)

        return intent

    @staticmethod
    def expand_query_terms(query: str) -> List[str]:
        """Expand query with related terms"""
        expansions = [query]

        # Financial term expansions
        term_expansions = {
            "profit": ["earnings", "income", "revenue"],
            "loss": ["deficit", "negative earnings"],
            "growth": ["expansion", "increase", "rise"],
            "decline": ["decrease", "drop", "fall"],
            "risk": ["volatility", "uncertainty", "exposure"],
            "return": ["gain", "yield", "profit"],
        }

        words = query.lower().split()
        for i, word in enumerate(words):
            if word in term_expansions:
                for synonym in term_expansions[word]:
                    new_words = words.copy()
                    new_words[i] = synonym
                    expansions.append(" ".join(new_words))

        return list(set(expansions))


class SQLProcessor:
    """Process and validate SQL queries"""

    DANGEROUS_KEYWORDS = [
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "TRUNCATE",
        "GRANT",
        "REVOKE",
        "EXECUTE",
        "CREATE",
        "SHUTDOWN",
    ]

    ALLOWED_TABLES = ["portfolios", "holdings", "transactions", "analysis_results"]

    @staticmethod
    def validate_sql(sql: str) -> Tuple[bool, Optional[str]]:
        """Validate SQL query for safety"""

        sql_upper = sql.upper().strip()

        # Check for dangerous keywords
        for keyword in SQLProcessor.DANGEROUS_KEYWORDS:
            if keyword in sql_upper:
                return False, f"Dangerous SQL keyword detected: {keyword}"

        # Only allow SELECT queries
        if not sql_upper.startswith("SELECT"):
            return False, "Only SELECT queries are allowed"

        # Check for allowed tables
        sql_lower = sql.lower()
        for table in SQLProcessor.ALLOWED_TABLES:
            if table in sql_lower:
                break
        else:
            # No allowed table found
            return (
                False,
                f"Query must reference one of the allowed tables: {SQLProcessor.ALLOWED_TABLES}",
            )

        # Check for suspicious patterns
        suspicious_patterns = [
            (r";\s*DROP", "Multiple statements with DROP"),
            (r"1=1", "Always true condition"),
            (r"UNION.*SELECT", "UNION based injection"),
            (r"EXEC\s*\(", "Dynamic execution"),
            (r"WAITFOR.*DELAY", "Time-based injection"),
        ]

        for pattern, description in suspicious_patterns:
            if re.search(pattern, sql_upper, re.IGNORECASE):
                return False, f"Suspicious pattern detected: {description}"

        # Check query length (prevent extremely long queries)
        if len(sql) > 10000:
            return False, "Query too long"

        return True, None

    @staticmethod
    def format_sql_results(results: List[Dict], max_rows: int = 50) -> str:
        """Format SQL results for display"""
        if not results:
            return "No results found."

        if len(results) > max_rows:
            results = results[:max_rows]
            row_count = f"Showing {max_rows} of {len(results)} rows"
        else:
            row_count = f"{len(results)} rows"

        # Create a simple table representation
        columns = list(results[0].keys())

        # Calculate column widths
        col_widths = {}
        for col in columns:
            max_len = len(str(col))
            for row in results:
                max_len = max(max_len, len(str(row.get(col, ""))))
            col_widths[col] = min(max_len, 30)  # Limit width

        # Create header
        header = " | ".join([str(col).ljust(col_widths[col]) for col in columns])
        separator = "-+-".join(["-" * col_widths[col] for col in columns])

        # Create rows
        rows = []
        for row in results:
            row_str = " | ".join(
                [
                    str(row.get(col, "")).ljust(col_widths[col])[: col_widths[col]]
                    for col in columns
                ]
            )
            rows.append(row_str)

        # Combine
        formatted = f"{row_count}\n\n{header}\n{separator}\n" + "\n".join(rows)

        return formatted

    @staticmethod
    def explain_sql_query(sql: str) -> str:
        """Generate explanation of SQL query"""
        # Simple explanation based on patterns
        sql_lower = sql.lower()

        explanation_parts = []

        # What tables are being accessed
        tables_accessed = []
        for table in SQLProcessor.ALLOWED_TABLES:
            if table in sql_lower:
                tables_accessed.append(table)

        if tables_accessed:
            explanation_parts.append(f"Accessing tables: {', '.join(tables_accessed)}")

        # What columns are being selected
        select_match = re.search(r"select\s+(.+?)\s+from", sql_lower, re.DOTALL)
        if select_match:
            columns = select_match.group(1).strip()
            if columns == "*":
                explanation_parts.append("Selecting all columns")
            else:
                explanation_parts.append(f"Selecting columns: {columns}")

        # Filter conditions
        where_match = re.search(r"where\s+(.+)", sql_lower, re.DOTALL)
        if where_match:
            conditions = (
                where_match.group(1).split("order by")[0].split("limit")[0].strip()
            )
            explanation_parts.append(f"With conditions: {conditions}")

        # Sorting
        order_match = re.search(r"order by\s+(.+)", sql_lower, re.DOTALL)
        if order_match:
            order_clause = order_match.group(1).split("limit")[0].strip()
            explanation_parts.append(f"Sorted by: {order_clause}")

        # Row limiting
        limit_match = re.search(r"limit\s+(\d+)", sql_lower)
        if limit_match:
            limit = limit_match.group(1)
            explanation_parts.append(f"Limited to {limit} rows")

        return "\n".join(explanation_parts)


class DataQualityChecker:
    """Check data quality for financial data"""

    @staticmethod
    def check_financial_data_quality(data: Dict[str, Any]) -> Dict[str, Any]:
        """Check quality of financial data"""

        issues = []
        warnings = []

        # Check for missing required fields
        required_fields = ["period", "revenue", "net_income"]
        for field in required_fields:
            if field not in data or data[field] is None:
                issues.append(f"Missing required field: {field}")

        # Check for negative values where not expected
        if "revenue" in data and data["revenue"] < 0:
            warnings.append("Revenue is negative")

        if "assets" in data and data["assets"] < 0:
            issues.append("Assets cannot be negative")

        # Check for data consistency
        if all(k in data for k in ["revenue", "expenses", "net_income"]):
            calculated_ni = data["revenue"] - data["expenses"]
            if abs(calculated_ni - data["net_income"]) > 0.01 * abs(data["net_income"]):
                warnings.append(
                    f"Net income doesn't match revenue - expenses. Diff: {calculated_ni - data['net_income']:.2f}"
                )

        # Check date validity
        if "period" in data and isinstance(data["period"], str):
            try:
                datetime.fromisoformat(data["period"].replace("Z", "+00:00"))
            except ValueError:
                issues.append(f"Invalid date format: {data['period']}")

        # Calculate quality score
        total_checks = len(issues) + len(warnings)
        if total_checks == 0:
            quality_score = 1.0
        else:
            quality_score = 1.0 - (len(issues) * 0.1 + len(warnings) * 0.05)
            quality_score = max(0.0, min(1.0, quality_score))

        return {
            "quality_score": quality_score,
            "issues": issues,
            "warnings": warnings,
            "checks_performed": total_checks,
            "timestamp": datetime.now().isoformat(),
        }

    @staticmethod
    def validate_time_series_data(series: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Validate time series financial data"""

        if len(series) < 2:
            return {
                "valid": False,
                "error": "Need at least 2 data points for time series",
            }

        issues = []

        # Check for consistent date ordering
        dates = []
        for point in series:
            if "date" in point:
                try:
                    dates.append(
                        datetime.fromisoformat(point["date"].replace("Z", "+00:00"))
                    )
                except (ValueError, TypeError):
                    issues.append(f"Invalid date in point: {point.get('date')}")

        if len(dates) > 1:
            # Check if dates are in order
            for i in range(1, len(dates)):
                if dates[i] <= dates[i - 1]:
                    issues.append(
                        f"Dates not in ascending order: {dates[i-1]} -> {dates[i]}"
                    )

        # Check for missing values in key metrics
        key_metrics = ["value", "price", "amount"]
        for point in series:
            for metric in key_metrics:
                if metric in point and point[metric] is None:
                    issues.append(f"Missing {metric} in data point")
                    break

        # Check for outliers
        values = [p.get("value") for p in series if p.get("value") is not None]
        if len(values) >= 3:
            outliers = FinancialDataProcessor.detect_outliers(values)
            outlier_count = sum(outliers)
            if outlier_count > 0:
                issues.append(f"Found {outlier_count} potential outliers in data")

        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "data_points": len(series),
            "date_range": (
                {
                    "start": min(dates).isoformat() if dates else None,
                    "end": max(dates).isoformat() if dates else None,
                }
                if dates
                else None
            ),
        }


class DataTransformer:
    """Transform data between different formats"""

    @staticmethod
    def dict_to_dataframe(data: List[Dict[str, Any]]) -> pd.DataFrame:
        """Convert list of dicts to pandas DataFrame"""
        if not data:
            return pd.DataFrame()

        return pd.DataFrame(data)

    @staticmethod
    def dataframe_to_dict(
        df: pd.DataFrame, orient: str = "records"
    ) -> List[Dict[str, Any]]:
        """Convert DataFrame to list of dicts"""
        if df.empty:
            return []

        return df.to_dict(orient)

    @staticmethod
    def normalize_json_structure(data: Any) -> Any:
        """Normalize JSON structure for consistency"""
        if isinstance(data, dict):
            normalized = {}
            for key, value in data.items():
                # Convert keys to snake_case
                normalized_key = re.sub(r"(?<!^)(?=[A-Z])", "_", key).lower()
                normalized[normalized_key] = DataTransformer.normalize_json_structure(
                    value
                )
            return normalized
        elif isinstance(data, list):
            return [DataTransformer.normalize_json_structure(item) for item in data]
        elif isinstance(data, (int, float)):
            # Handle NaN and Inf
            if pd.isna(data):
                return None
            return float(data)
        else:
            return data

    @staticmethod
    def flatten_nested_dict(
        data: Dict[str, Any], parent_key: str = "", sep: str = "."
    ) -> Dict[str, Any]:
        """Flatten nested dictionary"""
        items = []
        for k, v in data.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(
                    DataTransformer.flatten_nested_dict(v, new_key, sep=sep).items()
                )
            else:
                items.append((new_key, v))
        return dict(items)
