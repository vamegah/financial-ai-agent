# src/tools/market_data_tools.py
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
import requests
import json

from .tool_registry import tool_registry, ToolCategory


@tool_registry.register_tool(
    name="get_stock_price",
    description="Get current stock price and basic information",
    category=ToolCategory.MARKET_DATA,
    tags=["stock", "price", "quote"],
)
async def get_stock_price(symbol: str) -> Dict[str, Any]:
    """Get current stock price"""
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info

        current_price = info.get("regularMarketPrice") or info.get("currentPrice")

        return {
            "symbol": symbol,
            "current_price": current_price,
            "currency": info.get("currency", "USD"),
            "market_cap": info.get("marketCap"),
            "volume": info.get("volume"),
            "day_high": info.get("dayHigh"),
            "day_low": info.get("dayLow"),
            "previous_close": info.get("previousClose"),
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        return {"error": f"Failed to get stock price: {str(e)}"}


@tool_registry.register_tool(
    name="get_historical_prices",
    description="Get historical stock prices for a given period",
    category=ToolCategory.MARKET_DATA,
    tags=["historical", "prices", "chart"],
)
async def get_historical_prices(
    symbol: str, period: str = "1mo", interval: str = "1d"
) -> Dict[str, Any]:
    """Get historical stock prices"""
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period=period, interval=interval)

        if hist.empty:
            return {"error": f"No historical data found for {symbol}"}

        # Convert to list of records
        records = []
        for idx, row in hist.iterrows():
            records.append(
                {
                    "date": idx.strftime("%Y-%m-%d"),
                    "open": float(row["Open"]),
                    "high": float(row["High"]),
                    "low": float(row["Low"]),
                    "close": float(row["Close"]),
                    "volume": int(row["Volume"]),
                    "adj_close": float(row.get("Adj Close", row["Close"])),
                }
            )

        # Calculate summary statistics
        summary = {
            "start_date": hist.index[0].strftime("%Y-%m-%d"),
            "end_date": hist.index[-1].strftime("%Y-%m-%d"),
            "start_price": float(hist.iloc[0]["Close"]),
            "end_price": float(hist.iloc[-1]["Close"]),
            "price_change": float(hist.iloc[-1]["Close"] - hist.iloc[0]["Close"]),
            "price_change_pct": float(
                (hist.iloc[-1]["Close"] - hist.iloc[0]["Close"])
                / hist.iloc[0]["Close"]
                * 100
            ),
            "average_volume": int(hist["Volume"].mean()),
            "volatility": float(
                hist["Close"].pct_change().std() * np.sqrt(252)
            ),  # Annualized
        }

        return {
            "symbol": symbol,
            "period": period,
            "interval": interval,
            "records": records,
            "summary": summary,
            "record_count": len(records),
        }
    except Exception as e:
        return {"error": f"Failed to get historical prices: {str(e)}"}


@tool_registry.register_tool(
    name="get_company_info",
    description="Get detailed company information and financial metrics",
    category=ToolCategory.MARKET_DATA,
    tags=["company", "info", "fundamentals"],
)
async def get_company_info(symbol: str) -> Dict[str, Any]:
    """Get company information"""
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info

        # Extract key information
        company_info = {
            "symbol": symbol,
            "name": info.get("longName", symbol),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "country": info.get("country"),
            "exchange": info.get("exchange"),
            "market_cap": info.get("marketCap"),
            "employees": info.get("fullTimeEmployees"),
            "website": info.get("website"),
            "ceo": info.get("ceo"),
            "description": info.get("longBusinessSummary", ""),
            # Valuation metrics
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "peg_ratio": info.get("pegRatio"),
            "price_to_sales": info.get("priceToSalesTrailing12Months"),
            "price_to_book": info.get("priceToBook"),
            "ev_to_ebitda": info.get("enterpriseToEbitda"),
            # Profitability
            "profit_margins": info.get("profitMargins"),
            "operating_margins": info.get("operatingMargins"),
            "return_on_assets": info.get("returnOnAssets"),
            "return_on_equity": info.get("returnOnEquity"),
            # Dividends
            "dividend_yield": info.get("dividendYield"),
            "dividend_rate": info.get("dividendRate"),
            "payout_ratio": info.get("payoutRatio"),
            # Risk
            "beta": info.get("beta"),
            "debt_to_equity": info.get("debtToEquity"),
            # Growth
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            "free_cash_flow": info.get("freeCashflow"),
        }

        # Clean up None values
        company_info = {k: v for k, v in company_info.items() if v is not None}

        return company_info
    except Exception as e:
        return {"error": f"Failed to get company info: {str(e)}"}


@tool_registry.register_tool(
    name="get_financial_statements",
    description="Get financial statements (income statement, balance sheet, cash flow)",
    category=ToolCategory.MARKET_DATA,
    tags=["financials", "statements", "earnings"],
)
async def get_financial_statements(
    symbol: str, statement_type: str = "all"  # "income", "balance", "cashflow", "all"
) -> Dict[str, Any]:
    """Get financial statements"""
    try:
        ticker = yf.Ticker(symbol)
        results = {}

        if statement_type in ["income", "all"]:
            income_stmt = ticker.income_stmt
            if not income_stmt.empty:
                results["income_statement"] = income_stmt.to_dict()

        if statement_type in ["balance", "all"]:
            balance_sheet = ticker.balance_sheet
            if not balance_sheet.empty:
                results["balance_sheet"] = balance_sheet.to_dict()

        if statement_type in ["cashflow", "all"]:
            cash_flow = ticker.cashflow
            if not cash_flow.empty:
                results["cash_flow"] = cash_flow.to_dict()

        return {
            "symbol": symbol,
            "statements": results,
            "available_statements": list(results.keys()),
        }
    except Exception as e:
        return {"error": f"Failed to get financial statements: {str(e)}"}


@tool_registry.register_tool(
    name="get_market_index",
    description="Get major market index information",
    category=ToolCategory.MARKET_DATA,
    tags=["index", "market", "sp500"],
)
async def get_market_index(index_symbol: str = "^GSPC") -> Dict[str, Any]:
    """Get market index information"""
    try:
        ticker = yf.Ticker(index_symbol)
        info = ticker.info
        hist = ticker.history(period="1d")

        index_names = {
            "^GSPC": "S&P 500",
            "^IXIC": "NASDAQ Composite",
            "^DJI": "Dow Jones Industrial Average",
            "^RUT": "Russell 2000",
            "VIX": "CBOE Volatility Index",
        }

        return {
            "symbol": index_symbol,
            "name": index_names.get(index_symbol, index_symbol),
            "current_price": info.get("regularMarketPrice"),
            "change": info.get("regularMarketChange"),
            "change_percent": info.get("regularMarketChangePercent"),
            "volume": info.get("regularMarketVolume"),
            "market_cap": info.get("marketCap"),
            "day_high": float(hist["High"].iloc[0]) if not hist.empty else None,
            "day_low": float(hist["Low"].iloc[0]) if not hist.empty else None,
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        return {"error": f"Failed to get market index: {str(e)}"}


@tool_registry.register_tool(
    name="get_crypto_price",
    description="Get cryptocurrency price information",
    category=ToolCategory.MARKET_DATA,
    tags=["crypto", "bitcoin", "cryptocurrency"],
)
async def get_crypto_price(symbol: str = "BTC-USD") -> Dict[str, Any]:
    """Get cryptocurrency price"""
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        hist = ticker.history(period="1d")

        crypto_names = {
            "BTC-USD": "Bitcoin",
            "ETH-USD": "Ethereum",
            "USDT-USD": "Tether",
            "BNB-USD": "Binance Coin",
            "SOL-USD": "Solana",
        }

        return {
            "symbol": symbol,
            "name": crypto_names.get(symbol, symbol),
            "current_price": info.get("regularMarketPrice"),
            "market_cap": info.get("marketCap"),
            "volume_24h": info.get("volume24Hr"),
            "circulating_supply": info.get("circulatingSupply"),
            "max_supply": info.get("maxSupply"),
            "day_high": float(hist["High"].iloc[0]) if not hist.empty else None,
            "day_low": float(hist["Low"].iloc[0]) if not hist.empty else None,
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        return {"error": f"Failed to get crypto price: {str(e)}"}
