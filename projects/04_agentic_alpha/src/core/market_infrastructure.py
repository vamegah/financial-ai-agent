# src/core/market_infrastructure.py
"""
Market data infrastructure for real-time data feeds.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Set, Callable
from decimal import Decimal
import json
import threading

import redis
import yfinance as yf
import pandas as pd
from sqlalchemy.orm import Session
from websockets import connect

from src.models.market_models import MarketTick, MarketBar, MarketEvent

logger = logging.getLogger(__name__)


class MarketDataFeed:
    """
    Real-time market data feed aggregator.
    Supports multiple data sources and caching.
    """

    def __init__(self, redis_client: redis.Redis, config: Dict[str, Any]):
        self.redis_client = redis_client
        self.config = config

        # Data sources configuration
        self.sources = config.get(
            "market_data_sources", ["yfinance", "polygon", "alpaca"]
        )
        self.active_sources: Set[str] = set()

        # Subscription management
        self.subscriptions: Dict[str, Set[str]] = {
            "tickers": set(),
            "bars": set(),
            "quotes": set(),
            "trades": set(),
        }

        # Cache configuration
        self.cache_ttl = config.get("cache_ttl_seconds", 300)
        self.historical_days = config.get("historical_days", 30)

        # Real-time connections
        self.websocket_connections: Dict[str, Any] = {}
        self.websocket_tasks: Set[asyncio.Task] = set()

        # Data processors
        self.data_processors: List[Callable] = []
        self.event_handlers: Dict[str, List[Callable]] = {
            "tick": [],
            "bar": [],
            "trade": [],
            "quote": [],
        }

        # Statistics
        self.metrics = {
            "total_ticks": 0,
            "total_bars": 0,
            "connected_sources": 0,
            "last_update": None,
            "subscription_count": 0,
        }

        # Initialize cache
        self.cache = MarketDataCache(redis_client, config)

        logger.info("Market Data Feed initialized")

    async def initialize(self) -> bool:
        """Initialize market data feed connections."""
        try:
            logger.info("Initializing Market Data Feed...")

            # Initialize cache
            await self.cache.initialize()

            # Connect to configured sources
            for source in self.sources:
                if await self._connect_to_source(source):
                    self.active_sources.add(source)
                    logger.info(f"Connected to market data source: {source}")

            self.metrics["connected_sources"] = len(self.active_sources)
            self.metrics["last_update"] = datetime.now()

            logger.info(
                f"Market Data Feed initialized with {len(self.active_sources)} sources"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to initialize Market Data Feed: {str(e)}")
            return False

    async def _connect_to_source(self, source: str) -> bool:
        """Connect to a specific market data source."""
        try:
            if source == "yfinance":
                # Yahoo Finance doesn't require connection
                return True

            elif source == "polygon":
                # Connect to Polygon WebSocket
                api_key = self.config.get("polygon_api_key")
                if api_key:
                    task = asyncio.create_task(self._connect_polygon_websocket(api_key))
                    self.websocket_tasks.add(task)
                    task.add_done_callback(self.websocket_tasks.discard)
                    return True

            elif source == "alpaca":
                # Connect to Alpaca WebSocket
                api_key = self.config.get("alpaca_api_key")
                api_secret = self.config.get("alpaca_api_secret")
                if api_key and api_secret:
                    task = asyncio.create_task(
                        self._connect_alpaca_websocket(api_key, api_secret)
                    )
                    self.websocket_tasks.add(task)
                    task.add_done_callback(self.websocket_tasks.discard)
                    return True

            return False

        except Exception as e:
            logger.error(f"Failed to connect to {source}: {str(e)}")
            return False

    async def _connect_polygon_websocket(self, api_key: str) -> None:
        """Connect to Polygon.io WebSocket."""
        ws_url = f"wss://socket.polygon.io/stocks"

        try:
            async with connect(ws_url) as websocket:
                # Authenticate
                auth_msg = {"action": "auth", "params": api_key}
                await websocket.send(json.dumps(auth_msg))

                # Subscribe to symbols
                if self.subscriptions["tickers"]:
                    subscribe_msg = {
                        "action": "subscribe",
                        "params": ",".join(
                            f"T.{symbol}" for symbol in self.subscriptions["tickers"]
                        ),
                    }
                    await websocket.send(json.dumps(subscribe_msg))

                # Listen for messages
                async for message in websocket:
                    data = json.loads(message)
                    await self._process_polygon_message(data)

        except Exception as e:
            logger.error(f"Polygon WebSocket error: {str(e)}")

    async def _connect_alpaca_websocket(self, api_key: str, api_secret: str) -> None:
        """Connect to Alpaca WebSocket."""
        ws_url = "wss://stream.data.alpaca.markets/v2/iex"

        try:
            async with connect(ws_url) as websocket:
                # Authenticate
                auth_msg = {"action": "auth", "key": api_key, "secret": api_secret}
                await websocket.send(json.dumps(auth_msg))

                # Subscribe to symbols
                if self.subscriptions["tickers"]:
                    subscribe_msg = {
                        "action": "subscribe",
                        "trades": list(self.subscriptions["tickers"]),
                        "quotes": list(self.subscriptions["tickers"]),
                        "bars": list(self.subscriptions["tickers"]),
                    }
                    await websocket.send(json.dumps(subscribe_msg))

                # Listen for messages
                async for message in websocket:
                    data = json.loads(message)
                    await self._process_alpaca_message(data)

        except Exception as e:
            logger.error(f"Alpaca WebSocket error: {str(e)}")

    async def _process_polygon_message(self, data: Dict[str, Any]) -> None:
        """Process message from Polygon WebSocket."""
        try:
            if data.get("ev") == "T":  # Trade
                tick = MarketTick(
                    timestamp=datetime.fromtimestamp(data.get("t") / 1000),
                    symbol=data.get("sym"),
                    bid=Decimal(str(data.get("bp", 0))),
                    ask=Decimal(str(data.get("ap", 0))),
                    bid_size=Decimal(str(data.get("bs", 0))),
                    ask_size=Decimal(str(data.get("as", 0))),
                    last_price=Decimal(str(data.get("p", 0))),
                    last_size=Decimal(str(data.get("s", 0))),
                    exchange=data.get("ex"),
                    conditions=data.get("c", []),
                )

                # Cache the tick
                await self.cache.store_tick(tick)

                # Notify handlers
                await self._notify_handlers("tick", tick)
                self.metrics["total_ticks"] += 1

        except Exception as e:
            logger.error(f"Error processing Polygon message: {str(e)}")

    async def _process_alpaca_message(self, data: Dict[str, Any]) -> None:
        """Process message from Alpaca WebSocket."""
        try:
            if data.get("T") == "t":  # Trade
                tick = MarketTick(
                    timestamp=datetime.fromisoformat(
                        data.get("t").replace("Z", "+00:00")
                    ),
                    symbol=data.get("S"),
                    bid=Decimal(str(data.get("bp", 0))),
                    ask=Decimal(str(data.get("ap", 0))),
                    bid_size=Decimal(str(data.get("bs", 0))),
                    ask_size=Decimal(str(data.get("as", 0))),
                    last_price=Decimal(str(data.get("p", 0))),
                    last_size=Decimal(str(data.get("s", 0))),
                    exchange=data.get("x"),
                    conditions=[],
                )

                # Cache the tick
                await self.cache.store_tick(tick)

                # Notify handlers
                await self._notify_handlers("tick", tick)
                self.metrics["total_ticks"] += 1

        except Exception as e:
            logger.error(f"Error processing Alpaca message: {str(e)}")

    async def subscribe(self, symbol: str, data_types: List[str] = None) -> bool:
        """Subscribe to market data for a symbol."""
        try:
            symbol = symbol.upper()

            if not data_types:
                data_types = ["tickers", "bars", "quotes", "trades"]

            for data_type in data_types:
                if data_type in self.subscriptions:
                    self.subscriptions[data_type].add(symbol)

            self.metrics["subscription_count"] = sum(
                len(symbols) for symbols in self.subscriptions.values()
            )

            # Update WebSocket subscriptions
            await self._update_websocket_subscriptions()

            # Pre-fetch historical data
            await self._fetch_historical_data(symbol)

            logger.info(f"Subscribed to {symbol} for {data_types}")
            return True

        except Exception as e:
            logger.error(f"Failed to subscribe to {symbol}: {str(e)}")
            return False

    async def _update_websocket_subscriptions(self) -> None:
        """Update WebSocket subscriptions for all active sources."""
        # This would send subscription messages to all active WebSocket connections
        pass

    async def _fetch_historical_data(self, symbol: str) -> None:
        """Fetch historical data for a symbol."""
        try:
            # Fetch from Yahoo Finance
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=f"{self.historical_days}d")

            # Convert to MarketBar objects
            for idx, row in hist.iterrows():
                bar = MarketBar(
                    symbol=symbol,
                    timeframe="1d",
                    timestamp=idx.to_pydatetime(),
                    open=Decimal(str(row["Open"])),
                    high=Decimal(str(row["High"])),
                    low=Decimal(str(row["Low"])),
                    close=Decimal(str(row["Close"])),
                    volume=Decimal(str(row["Volume"])),
                )

                # Cache the bar
                await self.cache.store_bar(bar)

            logger.info(f"Fetched {len(hist)} days of historical data for {symbol}")

        except Exception as e:
            logger.error(f"Failed to fetch historical data for {symbol}: {str(e)}")

    async def unsubscribe(self, symbol: str, data_types: List[str] = None) -> bool:
        """Unsubscribe from market data for a symbol."""
        try:
            symbol = symbol.upper()

            if not data_types:
                data_types = list(self.subscriptions.keys())

            for data_type in data_types:
                if (
                    data_type in self.subscriptions
                    and symbol in self.subscriptions[data_type]
                ):
                    self.subscriptions[data_type].remove(symbol)

            self.metrics["subscription_count"] = sum(
                len(symbols) for symbols in self.subscriptions.values()
            )

            logger.info(f"Unsubscribed from {symbol} for {data_types}")
            return True

        except Exception as e:
            logger.error(f"Failed to unsubscribe from {symbol}: {str(e)}")
            return False

    async def get_current_price(self, symbol: str) -> Optional[Decimal]:
        """Get current price for a symbol."""
        try:
            # Try cache first
            cached_price = await self.cache.get_current_price(symbol)
            if cached_price:
                return cached_price

            # Fallback to Yahoo Finance
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="1d")

            if not hist.empty:
                current_price = Decimal(str(hist["Close"].iloc[-1]))

                # Cache the price
                await self.cache.store_current_price(symbol, current_price)

                return current_price

            return None

        except Exception as e:
            logger.error(f"Failed to get current price for {symbol}: {str(e)}")
            return None

    async def get_historical_data(
        self, symbol: str, timeframe: str = "1d", limit: int = 100
    ) -> List[MarketBar]:
        """Get historical data for a symbol."""
        try:
            # Try cache first
            cached_bars = await self.cache.get_bars(symbol, timeframe, limit)
            if cached_bars:
                return cached_bars

            # Fallback to Yahoo Finance
            ticker = yf.Ticker(symbol)

            # Map timeframe to Yahoo Finance period
            period_map = {"1d": "1mo", "1h": "1mo", "5m": "1mo", "1m": "5d"}

            period = period_map.get(timeframe, "1mo")
            interval = timeframe

            hist = ticker.history(period=period, interval=interval)

            bars = []
            for idx, row in hist.iterrows():
                bar = MarketBar(
                    symbol=symbol,
                    timeframe=timeframe,
                    timestamp=idx.to_pydatetime(),
                    open=Decimal(str(row["Open"])),
                    high=Decimal(str(row["High"])),
                    low=Decimal(str(row["Low"])),
                    close=Decimal(str(row["Close"])),
                    volume=Decimal(str(row["Volume"])),
                )
                bars.append(bar)

            # Cache the bars
            await self.cache.store_bars(symbol, timeframe, bars)

            return bars[-limit:] if len(bars) > limit else bars

        except Exception as e:
            logger.error(f"Failed to get historical data for {symbol}: {str(e)}")
            return []

    async def get_market_depth(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get market depth (order book) for a symbol."""
        try:
            # This would typically come from WebSocket
            # For now, return empty structure
            return {
                "symbol": symbol,
                "timestamp": datetime.now(),
                "bids": [],
                "asks": [],
                "spread": Decimal("0.0"),
            }

        except Exception as e:
            logger.error(f"Failed to get market depth for {symbol}: {str(e)}")
            return None

    def register_event_handler(self, event_type: str, handler: Callable) -> None:
        """Register an event handler for market data events."""
        if event_type in self.event_handlers:
            self.event_handlers[event_type].append(handler)

    async def _notify_handlers(self, event_type: str, data: Any) -> None:
        """Notify registered event handlers."""
        handlers = self.event_handlers.get(event_type, [])
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(data)
                else:
                    handler(data)
            except Exception as e:
                logger.error(f"Event handler error: {str(e)}")

    async def get_metrics(self) -> Dict[str, Any]:
        """Get market data feed metrics."""
        return {
            **self.metrics,
            "active_subscriptions": self.subscriptions,
            "cache_metrics": await self.cache.get_metrics(),
            "timestamp": datetime.now(),
        }

    async def shutdown(self) -> None:
        """Gracefully shutdown market data feed."""
        logger.info("Shutting down Market Data Feed...")

        # Cancel WebSocket tasks
        for task in self.websocket_tasks:
            task.cancel()

        if self.websocket_tasks:
            await asyncio.gather(*self.websocket_tasks, return_exceptions=True)

        # Clear subscriptions
        for data_type in self.subscriptions:
            self.subscriptions[data_type].clear()

        logger.info("Market Data Feed shutdown complete")


class MarketDataCache:
    """
    Redis-based cache for market data.
    """

    def __init__(self, redis_client: redis.Redis, config: Dict[str, Any]):
        self.redis_client = redis_client
        self.config = config

        # Cache configuration
        self.tick_ttl = config.get("tick_cache_ttl", 300)  # 5 minutes
        self.bar_ttl = config.get("bar_cache_ttl", 3600)  # 1 hour
        self.price_ttl = config.get("price_cache_ttl", 60)  # 1 minute

        # Statistics
        self.metrics = {
            "tick_cache_hits": 0,
            "tick_cache_misses": 0,
            "bar_cache_hits": 0,
            "bar_cache_misses": 0,
            "price_cache_hits": 0,
            "price_cache_misses": 0,
            "total_stored": 0,
        }

    async def initialize(self) -> None:
        """Initialize cache."""
        # Clear old cache on startup
        await self.clear_old_data()

    async def store_tick(self, tick: MarketTick) -> None:
        """Store a market tick in cache."""
        try:
            key = f"market:tick:{tick.symbol}:{tick.timestamp.timestamp()}"
            self.redis_client.setex(key, self.tick_ttl, tick.json())

            # Also update current price
            await self.store_current_price(tick.symbol, tick.last_price)

            self.metrics["total_stored"] += 1

        except Exception as e:
            logger.error(f"Failed to store tick in cache: {str(e)}")

    async def get_tick(self, symbol: str, timestamp: datetime) -> Optional[MarketTick]:
        """Get a market tick from cache."""
        try:
            key = f"market:tick:{symbol}:{timestamp.timestamp()}"
            data = self.redis_client.get(key)

            if data:
                self.metrics["tick_cache_hits"] += 1
                return MarketTick.parse_raw(data)
            else:
                self.metrics["tick_cache_misses"] += 1
                return None

        except Exception as e:
            logger.error(f"Failed to get tick from cache: {str(e)}")
            return None

    async def store_bar(self, bar: MarketBar) -> None:
        """Store a market bar in cache."""
        try:
            key = f"market:bar:{bar.symbol}:{bar.timeframe}:{bar.timestamp.timestamp()}"
            self.redis_client.setex(key, self.bar_ttl, bar.json())

            self.metrics["total_stored"] += 1

        except Exception as e:
            logger.error(f"Failed to store bar in cache: {str(e)}")

    async def get_bars(
        self, symbol: str, timeframe: str, limit: int = 100
    ) -> List[MarketBar]:
        """Get market bars from cache."""
        try:
            pattern = f"market:bar:{symbol}:{timeframe}:*"
            keys = self.redis_client.keys(pattern)

            if not keys:
                self.metrics["bar_cache_misses"] += 1
                return []

            # Get all bars
            bars_data = self.redis_client.mget(keys)
            bars = []

            for data in bars_data:
                if data:
                    bar = MarketBar.parse_raw(data)
                    bars.append(bar)

            # Sort by timestamp and limit
            bars.sort(key=lambda x: x.timestamp)
            bars = bars[-limit:] if len(bars) > limit else bars

            self.metrics["bar_cache_hits"] += 1
            return bars

        except Exception as e:
            logger.error(f"Failed to get bars from cache: {str(e)}")
            return []

    async def store_bars(
        self, symbol: str, timeframe: str, bars: List[MarketBar]
    ) -> None:
        """Store multiple market bars in cache."""
        try:
            pipeline = self.redis_client.pipeline()

            for bar in bars:
                key = f"market:bar:{symbol}:{timeframe}:{bar.timestamp.timestamp()}"
                pipeline.setex(key, self.bar_ttl, bar.json())

            pipeline.execute()
            self.metrics["total_stored"] += len(bars)

        except Exception as e:
            logger.error(f"Failed to store bars in cache: {str(e)}")

    async def store_current_price(self, symbol: str, price: Decimal) -> None:
        """Store current price in cache."""
        try:
            key = f"market:price:current:{symbol}"
            self.redis_client.setex(key, self.price_ttl, str(price))

        except Exception as e:
            logger.error(f"Failed to store current price in cache: {str(e)}")

    async def get_current_price(self, symbol: str) -> Optional[Decimal]:
        """Get current price from cache."""
        try:
            key = f"market:price:current:{symbol}"
            data = self.redis_client.get(key)

            if data:
                self.metrics["price_cache_hits"] += 1
                return Decimal(data.decode())
            else:
                self.metrics["price_cache_misses"] += 1
                return None

        except Exception as e:
            logger.error(f"Failed to get current price from cache: {str(e)}")
            return None

    async def clear_old_data(self) -> None:
        """Clear old cached data."""
        # Redis TTL handles this automatically

    async def get_metrics(self) -> Dict[str, Any]:
        """Get cache metrics."""
        return {
            **self.metrics,
            "cache_size": self.metrics["total_stored"],
            "hit_rates": {
                "tick": (
                    self.metrics["tick_cache_hits"]
                    / (
                        self.metrics["tick_cache_hits"]
                        + self.metrics["tick_cache_misses"]
                    )
                    if (
                        self.metrics["tick_cache_hits"]
                        + self.metrics["tick_cache_misses"]
                    )
                    > 0
                    else 0
                ),
                "bar": (
                    self.metrics["bar_cache_hits"]
                    / (
                        self.metrics["bar_cache_hits"]
                        + self.metrics["bar_cache_misses"]
                    )
                    if (
                        self.metrics["bar_cache_hits"]
                        + self.metrics["bar_cache_misses"]
                    )
                    > 0
                    else 0
                ),
                "price": (
                    self.metrics["price_cache_hits"]
                    / (
                        self.metrics["price_cache_hits"]
                        + self.metrics["price_cache_misses"]
                    )
                    if (
                        self.metrics["price_cache_hits"]
                        + self.metrics["price_cache_misses"]
                    )
                    > 0
                    else 0
                ),
            },
        }
