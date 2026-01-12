# src/tools/external_apis.py
import requests
import json
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import pandas as pd

from .tool_registry import tool_registry, ToolCategory
from ..config.settings import settings


class ExternalAPITools:
    """External API integrations"""

    def __init__(self):
        self.alpha_vantage_key = settings.alpha_vantage_api_key
        self.finnhub_key = settings.finnhub_api_key
        self.polygon_key = settings.polygon_api_key

    @tool_registry.register_tool(
        name="get_alpha_vantage_data",
        description="Get financial data from Alpha Vantage API",
        category=ToolCategory.EXTERNAL_APIS,
        tags=["alpha_vantage", "financial_data", "api"],
        requires_auth=True,
    )
    async def get_alpha_vantage_data(
        self,
        symbol: str,
        function: str = "TIME_SERIES_DAILY",
        output_size: str = "compact",
    ) -> Dict[str, Any]:
        """Get data from Alpha Vantage"""
        try:
            if not self.alpha_vantage_key:
                return {"error": "Alpha Vantage API key not configured"}

            url = f"https://www.alphavantage.co/query"
            params = {
                "function": function,
                "symbol": symbol,
                "apikey": self.alpha_vantage_key,
                "outputsize": output_size,
            }

            response = requests.get(url, params=params, timeout=10)

            if response.status_code != 200:
                return {"error": f"API request failed: {response.status_code}"}

            data = response.json()

            # Check for error messages
            if "Error Message" in data:
                return {"error": data["Error Message"]}
            if "Note" in data:  # Rate limit notice
                return {"error": "Rate limit exceeded. Please wait."}

            # Process based on function
            if function == "TIME_SERIES_DAILY":
                time_series = data.get("Time Series (Daily)", {})
                processed_data = []

                for date, values in time_series.items():
                    processed_data.append(
                        {
                            "date": date,
                            "open": float(values["1. open"]),
                            "high": float(values["2. high"]),
                            "low": float(values["3. low"]),
                            "close": float(values["4. close"]),
                            "volume": int(values["5. volume"]),
                        }
                    )

                processed_data.sort(key=lambda x: x["date"])

                return {
                    "symbol": symbol,
                    "function": function,
                    "data_points": processed_data,
                    "metadata": data.get("Meta Data", {}),
                    "last_updated": datetime.now().isoformat(),
                }

            elif function == "OVERVIEW":
                return {
                    "symbol": symbol,
                    "function": function,
                    "company_overview": data,
                    "last_updated": datetime.now().isoformat(),
                }

            else:
                return {
                    "symbol": symbol,
                    "function": function,
                    "raw_data": data,
                    "last_updated": datetime.now().isoformat(),
                }

        except Exception as e:
            return {"error": f"Alpha Vantage API failed: {str(e)}"}

    @tool_registry.register_tool(
        name="get_economic_indicators",
        description="Get economic indicators data",
        category=ToolCategory.EXTERNAL_APIS,
        tags=["economic", "indicators", "api"],
        requires_auth=True,
    )
    async def get_economic_indicators(
        self, indicator: str = "GDP", country: str = "US"
    ) -> Dict[str, Any]:
        """Get economic indicators"""
        try:
            # This is a simplified version
            # In production, would use FRED API or similar

            # Mock data for demonstration
            indicators_data = {
                "GDP": {
                    "US": {"value": 22000, "unit": "Billion USD", "period": "Q3 2023"},
                    "EU": {"value": 18000, "unit": "Billion EUR", "period": "Q3 2023"},
                },
                "INFLATION": {
                    "US": {"value": 3.2, "unit": "%", "period": "November 2023"},
                    "EU": {"value": 2.9, "unit": "%", "period": "November 2023"},
                },
                "UNEMPLOYMENT": {
                    "US": {"value": 3.7, "unit": "%", "period": "November 2023"},
                    "EU": {"value": 6.5, "unit": "%", "period": "October 2023"},
                },
                "INTEREST_RATE": {
                    "US": {"value": 5.25, "unit": "%", "period": "December 2023"},
                    "EU": {"value": 4.0, "unit": "%", "period": "December 2023"},
                },
            }

            data = indicators_data.get(indicator, {}).get(country)

            if not data:
                return {"error": f"Indicator {indicator} not found for {country}"}

            return {
                "indicator": indicator,
                "country": country,
                "value": data["value"],
                "unit": data["unit"],
                "period": data["period"],
                "source": "Simulated Data",
                "timestamp": datetime.now().isoformat(),
            }

        except Exception as e:
            return {"error": f"Failed to get economic indicators: {str(e)}"}

    @tool_registry.register_tool(
        name="get_currency_exchange_rate",
        description="Get currency exchange rates",
        category=ToolCategory.EXTERNAL_APIS,
        tags=["currency", "forex", "exchange"],
        requires_auth=True,
    )
    async def get_currency_exchange_rate(
        self, from_currency: str = "USD", to_currency: str = "EUR"
    ) -> Dict[str, Any]:
        """Get currency exchange rate"""
        try:
            if not self.alpha_vantage_key:
                # Use fallback API or mock data
                # Mock data for demonstration
                rates = {
                    "USD_EUR": 0.92,
                    "USD_GBP": 0.79,
                    "USD_JPY": 142.50,
                    "USD_CHF": 0.88,
                    "USD_CAD": 1.35,
                    "USD_AUD": 1.52,
                    "USD_CNY": 7.15,
                }

                key = f"{from_currency}_{to_currency}"
                rate = rates.get(key)

                if not rate:
                    # Try inverse
                    key = f"{to_currency}_{from_currency}"
                    rate = 1 / rates.get(key, 1)

                return {
                    "from_currency": from_currency,
                    "to_currency": to_currency,
                    "exchange_rate": rate,
                    "timestamp": datetime.now().isoformat(),
                    "source": "Mock Data",
                }

            # Use Alpha Vantage
            url = "https://www.alphavantage.co/query"
            params = {
                "function": "CURRENCY_EXCHANGE_RATE",
                "from_currency": from_currency,
                "to_currency": to_currency,
                "apikey": self.alpha_vantage_key,
            }

            response = requests.get(url, params=params, timeout=10)

            if response.status_code != 200:
                return {"error": f"API request failed: {response.status_code}"}

            data = response.json()

            if "Realtime Currency Exchange Rate" in data:
                exchange_data = data["Realtime Currency Exchange Rate"]

                return {
                    "from_currency": from_currency,
                    "to_currency": to_currency,
                    "exchange_rate": float(exchange_data["5. Exchange Rate"]),
                    "bid_price": float(exchange_data.get("8. Bid Price", 0)),
                    "ask_price": float(exchange_data.get("9. Ask Price", 0)),
                    "last_refreshed": exchange_data.get("6. Last Refreshed"),
                    "time_zone": exchange_data.get("7. Time Zone"),
                    "source": "Alpha Vantage",
                    "timestamp": datetime.now().isoformat(),
                }
            else:
                return {"error": "Exchange rate data not found"}

        except Exception as e:
            return {"error": f"Failed to get exchange rate: {str(e)}"}

    @tool_registry.register_tool(
        name="get_crypto_data",
        description="Get cryptocurrency data from external APIs",
        category=ToolCategory.EXTERNAL_APIS,
        tags=["crypto", "cryptocurrency", "api"],
        requires_auth=True,
    )
    async def get_crypto_data(
        self, symbol: str = "BTC", vs_currency: str = "USD"
    ) -> Dict[str, Any]:
        """Get cryptocurrency data"""
        try:
            # Using CoinGecko API (public, no key needed)
            url = f"https://api.coingecko.com/api/v3/coins/{symbol.lower()}"
            params = {
                "localization": "false",
                "tickers": "false",
                "market_data": "true",
                "community_data": "false",
                "developer_data": "false",
                "sparkline": "false",
            }

            response = requests.get(url, params=params, timeout=10)

            if response.status_code != 200:
                # Try alternative API
                return await self._get_crypto_fallback(symbol, vs_currency)

            data = response.json()

            market_data = data.get("market_data", {})

            return {
                "symbol": symbol.upper(),
                "name": data.get("name", ""),
                "current_price": market_data.get("current_price", {}).get(
                    vs_currency.lower()
                ),
                "market_cap": market_data.get("market_cap", {}).get(
                    vs_currency.lower()
                ),
                "market_cap_rank": data.get("market_cap_rank"),
                "total_volume": market_data.get("total_volume", {}).get(
                    vs_currency.lower()
                ),
                "price_change_24h": market_data.get("price_change_24h"),
                "price_change_percentage_24h": market_data.get(
                    "price_change_percentage_24h"
                ),
                "circulating_supply": market_data.get("circulating_supply"),
                "total_supply": market_data.get("total_supply"),
                "max_supply": market_data.get("max_supply"),
                "ath": market_data.get("ath", {}).get(vs_currency.lower()),
                "ath_change_percentage": market_data.get(
                    "ath_change_percentage", {}
                ).get(vs_currency.lower()),
                "last_updated": market_data.get("last_updated"),
                "source": "CoinGecko",
                "timestamp": datetime.now().isoformat(),
            }

        except Exception as e:
            return {"error": f"Failed to get crypto data: {str(e)}"}

    async def _get_crypto_fallback(
        self, symbol: str, vs_currency: str
    ) -> Dict[str, Any]:
        """Fallback method for crypto data"""
        try:
            # Use yfinance as fallback
            import yfinance as yf

            ticker = yf.Ticker(f"{symbol}-{vs_currency}")
            info = ticker.info

            return {
                "symbol": symbol.upper(),
                "name": info.get("shortName", symbol),
                "current_price": info.get("regularMarketPrice"),
                "market_cap": info.get("marketCap"),
                "total_volume": info.get("volume24Hr"),
                "day_high": info.get("dayHigh"),
                "day_low": info.get("dayLow"),
                "previous_close": info.get("previousClose"),
                "source": "Yahoo Finance",
                "timestamp": datetime.now().isoformat(),
            }

        except Exception as e:
            return {"error": f"Fallback also failed: {str(e)}"}


# Create instance and register tools
external_api_tools = ExternalAPITools()
