"""
Execution Stream WebSocket Handler for Agentic Alpha
Real-time trade execution streaming and order updates.
"""

import json
import asyncio
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import uuid
from fastapi import WebSocket, WebSocketDisconnect
from collections import defaultdict

from ...core.execution_engine import ExecutionEngine
from ...models.order_models import Order, ExecutionReport
from ...utils.time_utils import format_timestamp

logger = logging.getLogger(__name__)


class ExecutionWebSocket:
    """WebSocket handler for real-time execution streaming"""

    def __init__(self, app_state: Dict[str, Any]):
        """
        Args:
            app_state: Application state dictionary
        """
        self.app_state = app_state
        self.active_connections: Dict[str, WebSocket] = {}
        self.order_subscriptions: Dict[str, List[str]] = defaultdict(
            list
        )  # order_id -> [connection_id]
        self.symbol_subscriptions: Dict[str, List[str]] = defaultdict(
            list
        )  # symbol -> [connection_id]
        self.account_subscriptions: Dict[str, List[str]] = defaultdict(
            list
        )  # account_id -> [connection_id]
        self.connection_subscriptions: Dict[str, Dict[str, List[str]]] = defaultdict(
            lambda: {"orders": [], "symbols": [], "accounts": []}
        )
        self.execution_engine: Optional[ExecutionEngine] = None

    async def handle_connection(self, websocket: WebSocket):
        """Handle new WebSocket connection"""
        await websocket.accept()
        connection_id = str(uuid.uuid4())
        self.active_connections[connection_id] = websocket

        logger.info(f"Execution WebSocket connected: {connection_id}")

        try:
            # Initialize execution engine if not already done
            if not self.execution_engine:
                self.execution_engine = ExecutionEngine()

            # Send connection confirmation
            await self._send_message(
                websocket,
                {
                    "type": "connection_established",
                    "connection_id": connection_id,
                    "timestamp": datetime.now().isoformat(),
                    "message": "Execution WebSocket connected successfully",
                    "capabilities": {
                        "order_updates": True,
                        "execution_reports": True,
                        "position_updates": True,
                        "account_updates": True,
                    },
                },
            )

            # Handle messages from client
            await self._handle_messages(connection_id, websocket)

        except WebSocketDisconnect:
            logger.info(f"Execution WebSocket disconnected: {connection_id}")
        except Exception as e:
            logger.error(f"Error in execution WebSocket {connection_id}: {str(e)}")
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

        if message_type == "subscribe_orders":
            await self._handle_subscribe_orders(connection_id, websocket, message)
        elif message_type == "subscribe_symbol":
            await self._handle_subscribe_symbol(connection_id, websocket, message)
        elif message_type == "subscribe_account":
            await self._handle_subscribe_account(connection_id, websocket, message)
        elif message_type == "unsubscribe":
            await self._handle_unsubscribe(connection_id, websocket, message)
        elif message_type == "list_subscriptions":
            await self._handle_list_subscriptions(connection_id, websocket)
        elif message_type == "get_order_status":
            await self._handle_get_order_status(connection_id, websocket, message)
        elif message_type == "ping":
            await self._handle_ping(connection_id, websocket)
        else:
            await self._send_error(websocket, f"Unknown message type: {message_type}")

    async def _handle_subscribe_orders(
        self, connection_id: str, websocket: WebSocket, message: Dict[str, Any]
    ):
        """Handle order subscription request"""
        order_ids = message.get("order_ids", [])

        if not order_ids:
            await self._send_error(websocket, "No order IDs provided for subscription")
            return

        subscribed = []
        already_subscribed = []
        invalid_orders = []

        for order_id in order_ids:
            # Validate order exists (simplified check)
            if self._validate_order_id(order_id):
                if order_id not in self.order_subscriptions:
                    # New subscription
                    self.order_subscriptions[order_id].append(connection_id)
                    self.connection_subscriptions[connection_id]["orders"].append(
                        order_id
                    )
                    subscribed.append(order_id)
                elif connection_id not in self.order_subscriptions[order_id]:
                    # New subscriber for existing order
                    self.order_subscriptions[order_id].append(connection_id)
                    self.connection_subscriptions[connection_id]["orders"].append(
                        order_id
                    )
                    subscribed.append(order_id)
                else:
                    already_subscribed.append(order_id)
            else:
                invalid_orders.append(order_id)

        # Send response
        response = {
            "type": "order_subscription_confirmation",
            "timestamp": datetime.now().isoformat(),
            "subscribed_orders": subscribed,
            "already_subscribed": already_subscribed,
            "invalid_orders": invalid_orders,
            "total_order_subscriptions": len(
                self.connection_subscriptions[connection_id]["orders"]
            ),
        }

        await self._send_message(websocket, response)

        # Send current status for newly subscribed orders
        if subscribed and self.execution_engine:
            for order_id in subscribed:
                order_status = await self.execution_engine.get_order_status(order_id)
                if order_status:
                    await self._send_message(
                        websocket,
                        {
                            "type": "order_update",
                            "order_id": order_id,
                            "status": order_status,
                            "timestamp": datetime.now().isoformat(),
                        },
                    )

    async def _handle_subscribe_symbol(
        self, connection_id: str, websocket: WebSocket, message: Dict[str, Any]
    ):
        """Handle symbol subscription request"""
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

        subscribed = []
        already_subscribed = []

        for symbol in valid_symbols:
            if symbol not in self.symbol_subscriptions:
                # New subscription
                self.symbol_subscriptions[symbol].append(connection_id)
                self.connection_subscriptions[connection_id]["symbols"].append(symbol)
                subscribed.append(symbol)
            elif connection_id not in self.symbol_subscriptions[symbol]:
                # New subscriber for existing symbol
                self.symbol_subscriptions[symbol].append(connection_id)
                self.connection_subscriptions[connection_id]["symbols"].append(symbol)
                subscribed.append(symbol)
            else:
                already_subscribed.append(symbol)

        # Send response
        response = {
            "type": "symbol_subscription_confirmation",
            "timestamp": datetime.now().isoformat(),
            "subscribed_symbols": subscribed,
            "already_subscribed": already_subscribed,
            "invalid_symbols": invalid_symbols,
            "total_symbol_subscriptions": len(
                self.connection_subscriptions[connection_id]["symbols"]
            ),
        }

        await self._send_message(websocket, response)

    async def _handle_subscribe_account(
        self, connection_id: str, websocket: WebSocket, message: Dict[str, Any]
    ):
        """Handle account subscription request"""
        account_ids = message.get("account_ids", [])

        if not account_ids:
            await self._send_error(
                websocket, "No account IDs provided for subscription"
            )
            return

        # Validate accounts (simplified)
        valid_accounts = []
        invalid_accounts = []

        for account_id in account_ids:
            if self._validate_account_id(account_id):
                valid_accounts.append(account_id)
            else:
                invalid_accounts.append(account_id)

        subscribed = []
        already_subscribed = []

        for account_id in valid_accounts:
            if account_id not in self.account_subscriptions:
                # New subscription
                self.account_subscriptions[account_id].append(connection_id)
                self.connection_subscriptions[connection_id]["accounts"].append(
                    account_id
                )
                subscribed.append(account_id)
            elif connection_id not in self.account_subscriptions[account_id]:
                # New subscriber for existing account
                self.account_subscriptions[account_id].append(connection_id)
                self.connection_subscriptions[connection_id]["accounts"].append(
                    account_id
                )
                subscribed.append(account_id)
            else:
                already_subscribed.append(account_id)

        # Send response
        response = {
            "type": "account_subscription_confirmation",
            "timestamp": datetime.now().isoformat(),
            "subscribed_accounts": subscribed,
            "already_subscribed": already_subscribed,
            "invalid_accounts": invalid_accounts,
            "total_account_subscriptions": len(
                self.connection_subscriptions[connection_id]["accounts"]
            ),
        }

        await self._send_message(websocket, response)

    async def _handle_unsubscribe(
        self, connection_id: str, websocket: WebSocket, message: Dict[str, Any]
    ):
        """Handle unsubscribe request"""
        unsubscribe_type = message.get("unsubscribe_type", "all")
        identifiers = message.get("identifiers", [])

        if unsubscribe_type == "all":
            # Unsubscribe from everything
            identifiers = {
                "orders": self.connection_subscriptions.get(connection_id, {}).get(
                    "orders", []
                ),
                "symbols": self.connection_subscriptions.get(connection_id, {}).get(
                    "symbols", []
                ),
                "accounts": self.connection_subscriptions.get(connection_id, {}).get(
                    "accounts", []
                ),
            }
        elif unsubscribe_type == "orders":
            identifiers = {"orders": identifiers}
        elif unsubscribe_type == "symbols":
            identifiers = {"symbols": identifiers}
        elif unsubscribe_type == "accounts":
            identifiers = {"accounts": identifiers}
        else:
            await self._send_error(
                websocket, f"Invalid unsubscribe type: {unsubscribe_type}"
            )
            return

        unsubscribed = {}

        # Process each type
        for sub_type, id_list in identifiers.items():
            unsubscribed[sub_type] = []
            not_subscribed = []

            for identifier in id_list:
                if sub_type == "orders":
                    success = await self._unsubscribe_order(connection_id, identifier)
                elif sub_type == "symbols":
                    success = await self._unsubscribe_symbol(connection_id, identifier)
                elif sub_type == "accounts":
                    success = await self._unsubscribe_account(connection_id, identifier)
                else:
                    success = False

                if success:
                    unsubscribed[sub_type].append(identifier)
                else:
                    not_subscribed.append(identifier)

        # Send response
        response = {
            "type": "unsubscription_confirmation",
            "timestamp": datetime.now().isoformat(),
            "unsubscribe_type": unsubscribe_type,
            "unsubscribed": unsubscribed,
            "remaining_subscriptions": {
                "orders": len(
                    self.connection_subscriptions.get(connection_id, {}).get(
                        "orders", []
                    )
                ),
                "symbols": len(
                    self.connection_subscriptions.get(connection_id, {}).get(
                        "symbols", []
                    )
                ),
                "accounts": len(
                    self.connection_subscriptions.get(connection_id, {}).get(
                        "accounts", []
                    )
                ),
            },
        }

        await self._send_message(websocket, response)

    async def _handle_list_subscriptions(
        self, connection_id: str, websocket: WebSocket
    ):
        """Handle list subscriptions request"""
        subscriptions = self.connection_subscriptions.get(connection_id, {})

        response = {
            "type": "subscription_list",
            "timestamp": datetime.now().isoformat(),
            "subscriptions": subscriptions,
            "counts": {
                "orders": len(subscriptions.get("orders", [])),
                "symbols": len(subscriptions.get("symbols", [])),
                "accounts": len(subscriptions.get("accounts", [])),
            },
        }

        await self._send_message(websocket, response)

    async def _handle_get_order_status(
        self, connection_id: str, websocket: WebSocket, message: Dict[str, Any]
    ):
        """Handle get order status request"""
        order_id = message.get("order_id")

        if not order_id:
            await self._send_error(websocket, "Order ID required")
            return

        if not self._validate_order_id(order_id):
            await self._send_error(websocket, f"Invalid order ID: {order_id}")
            return

        try:
            if self.execution_engine:
                order_status = await self.execution_engine.get_order_status(order_id)

                if order_status:
                    response = {
                        "type": "order_status",
                        "timestamp": datetime.now().isoformat(),
                        "order_id": order_id,
                        "status": order_status,
                    }
                else:
                    response = {
                        "type": "order_status",
                        "timestamp": datetime.now().isoformat(),
                        "order_id": order_id,
                        "status": "not_found",
                        "message": f"Order {order_id} not found",
                    }

                await self._send_message(websocket, response)
            else:
                await self._send_error(websocket, "Execution engine not available")

        except Exception as e:
            logger.error(f"Error getting order status: {str(e)}")
            await self._send_error(websocket, f"Failed to get order status: {str(e)}")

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

    async def _unsubscribe_order(self, connection_id: str, order_id: str) -> bool:
        """Unsubscribe from order updates"""
        if (
            order_id in self.order_subscriptions
            and connection_id in self.order_subscriptions[order_id]
        ):
            self.order_subscriptions[order_id].remove(connection_id)

            # Clean up if no subscribers
            if not self.order_subscriptions[order_id]:
                del self.order_subscriptions[order_id]

            # Update connection subscriptions
            if connection_id in self.connection_subscriptions:
                if order_id in self.connection_subscriptions[connection_id]["orders"]:
                    self.connection_subscriptions[connection_id]["orders"].remove(
                        order_id
                    )

            return True

        return False

    async def _unsubscribe_symbol(self, connection_id: str, symbol: str) -> bool:
        """Unsubscribe from symbol updates"""
        if (
            symbol in self.symbol_subscriptions
            and connection_id in self.symbol_subscriptions[symbol]
        ):
            self.symbol_subscriptions[symbol].remove(connection_id)

            # Clean up if no subscribers
            if not self.symbol_subscriptions[symbol]:
                del self.symbol_subscriptions[symbol]

            # Update connection subscriptions
            if connection_id in self.connection_subscriptions:
                if symbol in self.connection_subscriptions[connection_id]["symbols"]:
                    self.connection_subscriptions[connection_id]["symbols"].remove(
                        symbol
                    )

            return True

        return False

    async def _unsubscribe_account(self, connection_id: str, account_id: str) -> bool:
        """Unsubscribe from account updates"""
        if (
            account_id in self.account_subscriptions
            and connection_id in self.account_subscriptions[account_id]
        ):
            self.account_subscriptions[account_id].remove(connection_id)

            # Clean up if no subscribers
            if not self.account_subscriptions[account_id]:
                del self.account_subscriptions[account_id]

            # Update connection subscriptions
            if connection_id in self.connection_subscriptions:
                if (
                    account_id
                    in self.connection_subscriptions[connection_id]["accounts"]
                ):
                    self.connection_subscriptions[connection_id]["accounts"].remove(
                        account_id
                    )

            return True

        return False

    async def broadcast_order_update(self, order_id: str, order_data: Dict[str, Any]):
        """Broadcast order update to subscribers"""
        if order_id not in self.order_subscriptions:
            return

        message = {
            "type": "order_update",
            "order_id": order_id,
            "data": order_data,
            "timestamp": datetime.now().isoformat(),
        }

        await self._broadcast_to_subscribers(
            self.order_subscriptions[order_id], message
        )

    async def broadcast_execution_report(self, execution_report: ExecutionReport):
        """Broadcast execution report to relevant subscribers"""
        symbol = execution_report.symbol
        account_id = execution_report.account_id

        # Collect all relevant subscribers
        subscribers = set()

        # Symbol subscribers
        if symbol in self.symbol_subscriptions:
            subscribers.update(self.symbol_subscriptions[symbol])

        # Account subscribers
        if account_id in self.account_subscriptions:
            subscribers.update(self.account_subscriptions[account_id])

        # Order subscribers (if order_id is known)
        if hasattr(execution_report, "order_id") and execution_report.order_id:
            order_id = execution_report.order_id
            if order_id in self.order_subscriptions:
                subscribers.update(self.order_subscriptions[order_id])

        if not subscribers:
            return

        message = {
            "type": "execution_report",
            "report": execution_report.dict(),
            "timestamp": datetime.now().isoformat(),
        }

        await self._broadcast_to_subscribers(list(subscribers), message)

    async def broadcast_position_update(
        self, account_id: str, position_data: Dict[str, Any]
    ):
        """Broadcast position update to account subscribers"""
        if account_id not in self.account_subscriptions:
            return

        message = {
            "type": "position_update",
            "account_id": account_id,
            "data": position_data,
            "timestamp": datetime.now().isoformat(),
        }

        await self._broadcast_to_subscribers(
            self.account_subscriptions[account_id], message
        )

    async def broadcast_account_update(
        self, account_id: str, account_data: Dict[str, Any]
    ):
        """Broadcast account update to subscribers"""
        if account_id not in self.account_subscriptions:
            return

        message = {
            "type": "account_update",
            "account_id": account_id,
            "data": account_data,
            "timestamp": datetime.now().isoformat(),
        }

        await self._broadcast_to_subscribers(
            self.account_subscriptions[account_id], message
        )

    async def _broadcast_to_subscribers(
        self, connection_ids: List[str], message: Dict[str, Any]
    ):
        """Broadcast message to specified connections"""
        disconnected = []

        for connection_id in connection_ids:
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
            await self._cleanup_connection(connection_id)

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

    def _validate_order_id(self, order_id: str) -> bool:
        """Validate order ID format"""
        # Basic validation
        return order_id and len(order_id) > 0

    def _validate_symbol(self, symbol: str) -> bool:
        """Validate symbol format"""
        # Basic validation
        if not symbol or len(symbol) > 10:
            return False

        valid_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-")
        return all(c.upper() in valid_chars for c in symbol)

    def _validate_account_id(self, account_id: str) -> bool:
        """Validate account ID format"""
        # Basic validation
        return account_id and len(account_id) > 0

    async def _cleanup_connection(self, connection_id: str):
        """Clean up connection resources"""
        # Remove from active connections
        if connection_id in self.active_connections:
            del self.active_connections[connection_id]

        # Remove all subscriptions for this connection
        if connection_id in self.connection_subscriptions:
            # Remove order subscriptions
            for order_id in self.connection_subscriptions[connection_id]["orders"]:
                if order_id in self.order_subscriptions:
                    self.order_subscriptions[order_id].remove(connection_id)
                    if not self.order_subscriptions[order_id]:
                        del self.order_subscriptions[order_id]

            # Remove symbol subscriptions
            for symbol in self.connection_subscriptions[connection_id]["symbols"]:
                if symbol in self.symbol_subscriptions:
                    self.symbol_subscriptions[symbol].remove(connection_id)
                    if not self.symbol_subscriptions[symbol]:
                        del self.symbol_subscriptions[symbol]

            # Remove account subscriptions
            for account_id in self.connection_subscriptions[connection_id]["accounts"]:
                if account_id in self.account_subscriptions:
                    self.account_subscriptions[account_id].remove(connection_id)
                    if not self.account_subscriptions[account_id]:
                        del self.account_subscriptions[account_id]

            # Remove connection record
            del self.connection_subscriptions[connection_id]

        logger.info(f"Cleaned up execution WebSocket connection: {connection_id}")

    def get_connection_stats(self) -> Dict[str, Any]:
        """Get WebSocket connection statistics"""
        total_connections = len(self.active_connections)

        # Count subscriptions
        total_order_subscriptions = sum(
            len(subs) for subs in self.order_subscriptions.values()
        )
        total_symbol_subscriptions = sum(
            len(subs) for subs in self.symbol_subscriptions.values()
        )
        total_account_subscriptions = sum(
            len(subs) for subs in self.account_subscriptions.values()
        )

        return {
            "timestamp": datetime.now().isoformat(),
            "total_connections": total_connections,
            "subscription_counts": {
                "orders": total_order_subscriptions,
                "symbols": total_symbol_subscriptions,
                "accounts": total_account_subscriptions,
            },
            "unique_entities": {
                "orders": len(self.order_subscriptions),
                "symbols": len(self.symbol_subscriptions),
                "accounts": len(self.account_subscriptions),
            },
            "most_subscribed": {
                "orders": sorted(
                    self.order_subscriptions.items(),
                    key=lambda x: len(x[1]),
                    reverse=True,
                )[:5],
                "symbols": sorted(
                    self.symbol_subscriptions.items(),
                    key=lambda x: len(x[1]),
                    reverse=True,
                )[:5],
                "accounts": sorted(
                    self.account_subscriptions.items(),
                    key=lambda x: len(x[1]),
                    reverse=True,
                )[:5],
            },
        }
