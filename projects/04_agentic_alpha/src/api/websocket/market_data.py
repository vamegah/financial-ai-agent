"""
Market Data WebSocket Handler for Agentic Alpha
Real-time market data streaming for trading agents and clients.
"""

import json
import asyncio
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import uuid
from fastapi import WebSocket, WebSocketDisconnect
from collections import defaultdict

from ...core.market_infrastructure import MarketDataFeed
from ...utils.market_utils import MarketDataProcessor

logger = logging.getLogger(__name__)


class MarketDataWebSocket:
    """WebSocket handler for real-time market data"""

    def __init__(self, app_state: Dict[str, Any]):
        """
        Args:
            app_state: Application state dictionary
        """
        self.app_state = app_state
        self.active_connections: Dict[str, WebSocket] = {}
        self.subscriptions: Dict[str, List[str]] = defaultdict(
            list
        )  # symbol -> [connection_id]
        self.connection_subscriptions: Dict[str, List[str]] = defaultdict(
            list
        )  # connection_id -> [symbol]
        self.market_data_feed: Optional[MarketDataFeed] = None
        self.data_processor = MarketDataProcessor()

    async def handle_connection(self, websocket: WebSocket):
        """Handle new WebSocket connection"""
        await websocket.accept()
        connection_id = str(uuid.uuid4())
        self.active_connections[connection_id] = websocket

        logger.info(f"Market data WebSocket connected: {connection_id}")

        try:
            # Initialize market data feed if not already done
            if not self.market_data_feed:
                self.market_data_feed = MarketDataFeed()
                await self.market_data_feed.connect()

            # Send connection confirmation
            await self._send_message(
                websocket,
                {
                    "type": "connection_established",
                    "connection_id": connection_id,
                    "timestamp": datetime.now().isoformat(),
                    "message": "Market data WebSocket connected successfully",
                },
            )

            # Handle messages from client
            await self._handle_messages(connection_id, websocket)

        except WebSocketDisconnect:
            logger.info(f"Market data WebSocket disconnected: {connection_id}")
        except Exception as e:
            logger.error(f"Error in market data WebSocket {connection_id}: {str(e)}")
        finally:
            await self._cleanup_connection(connection_id)

    async def _handle_messages(self, connection_id: str, websocket: WebSocket):
        """Handle incoming messages from client"""
        try:
            while True:
                # Receive message
                message_data = await websocket.receive_text()

                try:
                    message = json.loads(message_data)
                    await self._process_message(connection_id, websocket, message)

                except json.JSONDecodeError:
                    await self._send_error(websocket, "Invalid JSON message")
                except Exception as e:
                    logger.error(f"Error processing message: {str(e)}")
                    await self._send_error(websocket, f"Processing error: {str(e)}")

        except WebSocketDisconnect:
            raise
        except Exception as e:
            logger.error(f"Error in message handling: {str(e)}")

    async def _process_message(
        self, connection_id: str, websocket: WebSocket, message: Dict[str, Any]
    ):
        """Process incoming message"""
        message_type = message.get("type")

        if message_type == "subscribe":
            await self._handle_subscribe(connection_id, websocket, message)
        elif message_type == "unsubscribe":
            await self._handle_unsubscribe(connection_id, websocket, message)
        elif message_type == "list_subscriptions":
            await self._handle_list_subscriptions(connection_id, websocket)
        elif message_type == "get_historical":
            await self._handle_historical_data(connection_id, websocket, message)
        elif message_type == "ping":
            await self._handle_ping(connection_id, websocket)
        else:
            await self._send_error(websocket, f"Unknown message type: {message_type}")

    async def _handle_subscribe(
        self, connection_id: str, websocket: WebSocket, message: Dict[str, Any]
    ):
        """Handle subscription request"""
        symbols = message.get("symbols", [])

        if not symbols:
            await self._send_error(websocket, "No symbols provided for subscription")
            return

        # Validate symbols
        valid_symbols = []
        invalid_symbols = []

        for symbol in symbols:
            if self._validate_symbol(symbol):
                valid_symbols.append(symbol)
            else:
                invalid_symbols.append(symbol)

        # Subscribe to valid symbols
        subscribed = []
        already_subscribed = []

        for symbol in valid_symbols:
            if symbol not in self.subscriptions:
                # New subscription
                self.subscriptions[symbol].append(connection_id)
                self.connection_subscriptions[connection_id].append(symbol)
                subscribed.append(symbol)

                # Start streaming if this is the first subscriber
                if len(self.subscriptions[symbol]) == 1:
                    await self._start_symbol_streaming(symbol)
            else:
                # Already subscribed
                already_subscribed.append(symbol)

        # Send response
        response = {
            "type": "subscription_confirmation",
            "timestamp": datetime.now().isoformat(),
            "subscribed": subscribed,
            "already_subscribed": already_subscribed,
            "invalid_symbols": invalid_symbols,
            "total_subscriptions": len(self.connection_subscriptions[connection_id]),
        }

        await self._send_message(websocket, response)

        # Send current market data for newly subscribed symbols
        if subscribed and self.market_data_feed:
            for symbol in subscribed:
                current_data = await self.market_data_feed.get_current_price(symbol)
                if current_data:
                    await self._send_message(
                        websocket,
                        {
                            "type": "market_data",
                            "symbol": symbol,
                            "data": current_data,
                            "timestamp": datetime.now().isoformat(),
                        },
                    )

    async def _handle_unsubscribe(
        self, connection_id: str, websocket: WebSocket, message: Dict[str, Any]
    ):
        """Handle unsubscribe request"""
        symbols = message.get("symbols", [])

        if not symbols:
            # Unsubscribe from all symbols
            symbols = self.connection_subscriptions.get(connection_id, [])

        unsubscribed = []
        not_subscribed = []

        for symbol in symbols:
            if (
                symbol in self.subscriptions
                and connection_id in self.subscriptions[symbol]
            ):
                # Remove subscription
                self.subscriptions[symbol].remove(connection_id)
                self.connection_subscriptions[connection_id].remove(symbol)
                unsubscribed.append(symbol)

                # Stop streaming if no more subscribers
                if not self.subscriptions[symbol]:
                    await self._stop_symbol_streaming(symbol)
                    del self.subscriptions[symbol]
            else:
                not_subscribed.append(symbol)

        # Clean up empty connection subscriptions
        if not self.connection_subscriptions[connection_id]:
            del self.connection_subscriptions[connection_id]

        # Send response
        response = {
            "type": "unsubscription_confirmation",
            "timestamp": datetime.now().isoformat(),
            "unsubscribed": unsubscribed,
            "not_subscribed": not_subscribed,
            "remaining_subscriptions": len(
                self.connection_subscriptions.get(connection_id, [])
            ),
        }

        await self._send_message(websocket, response)

    async def _handle_list_subscriptions(
        self, connection_id: str, websocket: WebSocket
    ):
        """Handle list subscriptions request"""
        subscriptions = self.connection_subscriptions.get(connection_id, [])

        response = {
            "type": "subscription_list",
            "timestamp": datetime.now().isoformat(),
            "subscriptions": subscriptions,
            "total_count": len(subscriptions),
        }

        await self._send_message(websocket, response)

    async def _handle_historical_data(
        self, connection_id: str, websocket: WebSocket, message: Dict[str, Any]
    ):
        """Handle historical data request"""
        symbol = message.get("symbol")
        period = message.get("period", "1d")
        interval = message.get("interval", "1m")

        if not symbol:
            await self._send_error(websocket, "Symbol required for historical data")
            return

        if not self._validate_symbol(symbol):
            await self._send_error(websocket, f"Invalid symbol: {symbol}")
            return

        try:
            # Get historical data
            if self.market_data_feed:
                historical_data = await self.market_data_feed.get_historical_data(
                    symbol=symbol, period=period, interval=interval
                )

                # Process data
                processed_data = self.data_processor.process_historical_data(
                    historical_data
                )

                # Send response (might need to chunk for large datasets)
                response = {
                    "type": "historical_data",
                    "symbol": symbol,
                    "period": period,
                    "interval": interval,
                    "data_points": len(processed_data),
                    "data": processed_data[:1000],  # Limit to 1000 data points
                    "timestamp": datetime.now().isoformat(),
                }

                await self._send_message(websocket, response)

                # If more data exists, send in chunks
                if len(processed_data) > 1000:
                    for i in range(1000, len(processed_data), 1000):
                        chunk = processed_data[i : i + 1000]
                        chunk_response = {
                            "type": "historical_data_chunk",
                            "symbol": symbol,
                            "chunk_index": i // 1000,
                            "data": chunk,
                            "timestamp": datetime.now().isoformat(),
                        }
                        await self._send_message(websocket, chunk_response)

                    # Send completion message
                    await self._send_message(
                        websocket,
                        {
                            "type": "historical_data_complete",
                            "symbol": symbol,
                            "total_points": len(processed_data),
                            "timestamp": datetime.now().isoformat(),
                        },
                    )

        except Exception as e:
            logger.error(f"Error fetching historical data: {str(e)}")
            await self._send_error(
                websocket, f"Failed to fetch historical data: {str(e)}"
            )

    async def _handle_ping(self, connection_id: str, websocket: WebSocket):
        """Handle ping request"""
        await self._send_message(
            websocket,
            {
                "type": "pong",
                "timestamp": datetime.now().isoformat(),
                "server_time": datetime.now().isoformat(),
            },
        )

    async def _start_symbol_streaming(self, symbol: str):
        """Start streaming data for a symbol"""
        if not self.market_data_feed:
            return

        logger.info(f"Starting market data stream for {symbol}")

        # Start streaming in background task
        asyncio.create_task(self._stream_market_data(symbol))

    async def _stop_symbol_streaming(self, symbol: str):
        """Stop streaming data for a symbol"""
        logger.info(f"Stopping market data stream for {symbol}")
        # In production, would have proper stream management

    async def _stream_market_data(self, symbol: str):
        """Stream market data for a symbol to all subscribers"""
        try:
            if not self.market_data_feed:
                return

            # Get initial data
            last_price = None
            last_volume = None

            while symbol in self.subscriptions and self.subscriptions[symbol]:
                try:
                    # Get current market data
                    current_data = await self.market_data_feed.get_current_price(symbol)

                    if current_data:
                        # Check if data has changed significantly
                        current_price = current_data.get("price")
                        current_volume = current_data.get("volume")

                        should_send = (
                            last_price is None
                            or current_volume != last_volume
                            or abs(current_price - last_price) / last_price
                            > 0.0001  # 0.01% change
                        )

                        if should_send:
                            # Prepare message
                            message = {
                                "type": "market_data",
                                "symbol": symbol,
                                "data": current_data,
                                "timestamp": datetime.now().isoformat(),
                                "data_type": "real_time",
                            }

                            # Send to all subscribers
                            await self._broadcast_to_subscribers(symbol, message)

                            # Update last values
                            last_price = current_price
                            last_volume = current_volume

                    # Wait before next update
                    await asyncio.sleep(1)  # 1 second interval

                except Exception as e:
                    logger.error(f"Error in market data stream for {symbol}: {str(e)}")
                    await asyncio.sleep(5)  # Wait before retry

        except Exception as e:
            logger.error(f"Market data stream failed for {symbol}: {str(e)}")

    async def _broadcast_to_subscribers(self, symbol: str, message: Dict[str, Any]):
        """Broadcast message to all subscribers of a symbol"""
        if symbol not in self.subscriptions:
            return

        disconnected = []

        for connection_id in self.subscriptions[symbol]:
            websocket = self.active_connections.get(connection_id)
            if websocket:
                try:
                    await self._send_message(websocket, message)
                except Exception as e:
                    logger.error(f"Error sending to {connection_id}: {str(e)}")
                    disconnected.append(connection_id)
            else:
                disconnected.append(connection_id)

        # Clean up disconnected clients
        for connection_id in disconnected:
            if symbol in self.subscriptions:
                self.subscriptions[symbol].remove(connection_id)
            if connection_id in self.connection_subscriptions:
                self.connection_subscriptions[connection_id].remove(symbol)
                if not self.connection_subscriptions[connection_id]:
                    del self.connection_subscriptions[connection_id]

        # Remove symbol if no subscribers
        if symbol in self.subscriptions and not self.subscriptions[symbol]:
            del self.subscriptions[symbol]
            await self._stop_symbol_streaming(symbol)

    async def _send_message(self, websocket: WebSocket, message: Dict[str, Any]):
        """Send message to WebSocket client"""
        try:
            await websocket.send_json(message)
        except Exception as e:
            logger.error(f"Error sending WebSocket message: {str(e)}")
            raise

    async def _send_error(self, websocket: WebSocket, error_message: str):
        """Send error message to client"""
        error_response = {
            "type": "error",
            "timestamp": datetime.now().isoformat(),
            "message": error_message,
        }
        await self._send_message(websocket, error_response)

    def _validate_symbol(self, symbol: str) -> bool:
        """Validate symbol format"""
        # Basic validation - in production would check against valid symbols
        if not symbol or len(symbol) > 10:
            return False

        # Check if symbol contains only valid characters
        valid_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-")
        return all(c.upper() in valid_chars for c in symbol)

    async def _cleanup_connection(self, connection_id: str):
        """Clean up connection resources"""
        # Remove from active connections
        if connection_id in self.active_connections:
            del self.active_connections[connection_id]

        # Remove all subscriptions for this connection
        if connection_id in self.connection_subscriptions:
            symbols = self.connection_subscriptions[connection_id].copy()
            for symbol in symbols:
                if (
                    symbol in self.subscriptions
                    and connection_id in self.subscriptions[symbol]
                ):
                    self.subscriptions[symbol].remove(connection_id)

                    # Stop streaming if no more subscribers
                    if not self.subscriptions[symbol]:
                        await self._stop_symbol_streaming(symbol)
                        del self.subscriptions[symbol]

            del self.connection_subscriptions[connection_id]

        logger.info(f"Cleaned up market data WebSocket connection: {connection_id}")

    async def broadcast_market_event(self, event_type: str, data: Dict[str, Any]):
        """Broadcast market event to all connected clients"""
        message = {
            "type": "market_event",
            "event_type": event_type,
            "data": data,
            "timestamp": datetime.now().isoformat(),
        }

        disconnected = []

        for connection_id, websocket in self.active_connections.items():
            try:
                await self._send_message(websocket, message)
            except Exception as e:
                logger.error(f"Error broadcasting to {connection_id}: {str(e)}")
                disconnected.append(connection_id)

        # Clean up disconnected clients
        for connection_id in disconnected:
            await self._cleanup_connection(connection_id)

    def get_connection_stats(self) -> Dict[str, Any]:
        """Get WebSocket connection statistics"""
        total_connections = len(self.active_connections)
        total_subscriptions = sum(len(subs) for subs in self.subscriptions.values())
        unique_symbols = len(self.subscriptions)

        return {
            "timestamp": datetime.now().isoformat(),
            "total_connections": total_connections,
            "total_subscriptions": total_subscriptions,
            "unique_symbols": unique_symbols,
            "subscriptions_per_connection": (
                total_subscriptions / total_connections if total_connections > 0 else 0
            ),
            "most_popular_symbols": sorted(
                self.subscriptions.items(), key=lambda x: len(x[1]), reverse=True
            )[:5],
        }
