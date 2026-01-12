"""
WebSocket for real-time updates
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from typing import Dict, List, Any
import asyncio
import json
from datetime import datetime

router = APIRouter()


class ConnectionManager:
    """Manage WebSocket connections"""

    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.subscriptions: Dict[str, List[WebSocket]] = {
            "alerts": [],
            "metrics": [],
            "transactions": [],
            "workflows": [],
        }

    async def connect(self, websocket: WebSocket, client_id: str):
        """Accept WebSocket connection"""
        await websocket.accept()
        self.active_connections.append(websocket)

        # Send welcome message
        await self.send_personal_message(
            {
                "type": "connection_established",
                "client_id": client_id,
                "timestamp": datetime.now().isoformat(),
            },
            websocket,
        )

    def disconnect(self, websocket: WebSocket):
        """Remove WebSocket connection"""
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

        # Remove from all subscriptions
        for topic in self.subscriptions:
            if websocket in self.subscriptions[topic]:
                self.subscriptions[topic].remove(websocket)

    async def send_personal_message(
        self, message: Dict[str, Any], websocket: WebSocket
    ):
        """Send message to specific client"""
        try:
            await websocket.send_json(message)
        except Exception as e:
            print(f"Error sending message: {e}")

    async def broadcast(self, message: Dict[str, Any]):
        """Broadcast message to all connected clients"""
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                print(f"Error broadcasting to client: {e}")

    async def subscribe(self, websocket: WebSocket, topic: str):
        """Subscribe client to topic"""
        if topic in self.subscriptions and websocket not in self.subscriptions[topic]:
            self.subscriptions[topic].append(websocket)
            await self.send_personal_message(
                {
                    "type": "subscription_added",
                    "topic": topic,
                    "timestamp": datetime.now().isoformat(),
                },
                websocket,
            )

    async def unsubscribe(self, websocket: WebSocket, topic: str):
        """Unsubscribe client from topic"""
        if topic in self.subscriptions and websocket in self.subscriptions[topic]:
            self.subscriptions[topic].remove(websocket)
            await self.send_personal_message(
                {
                    "type": "subscription_removed",
                    "topic": topic,
                    "timestamp": datetime.now().isoformat(),
                },
                websocket,
            )

    async def send_to_topic(self, topic: str, message: Dict[str, Any]):
        """Send message to all clients subscribed to topic"""
        if topic in self.subscriptions:
            for connection in self.subscriptions[topic]:
                try:
                    await connection.send_json(
                        {
                            "type": "topic_message",
                            "topic": topic,
                            "data": message,
                            "timestamp": datetime.now().isoformat(),
                        }
                    )
                except Exception as e:
                    print(f"Error sending to topic {topic}: {e}")


# Global connection manager
manager = ConnectionManager()


@router.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    """WebSocket endpoint for real-time communication"""
    await manager.connect(websocket, client_id)

    try:
        while True:
            # Receive message from client
            data = await websocket.receive_json()

            # Handle different message types
            message_type = data.get("type")

            if message_type == "subscribe":
                topic = data.get("topic")
                if topic:
                    await manager.subscribe(websocket, topic)

            elif message_type == "unsubscribe":
                topic = data.get("topic")
                if topic:
                    await manager.unsubscribe(websocket, topic)

            elif message_type == "ping":
                await manager.send_personal_message(
                    {"type": "pong", "timestamp": datetime.now().isoformat()}, websocket
                )

            elif message_type == "get_status":
                # Send current system status
                await manager.send_personal_message(
                    {
                        "type": "status_update",
                        "data": {
                            "active_connections": len(manager.active_connections),
                            "subscriptions": {
                                topic: len(subs)
                                for topic, subs in manager.subscriptions.items()
                            },
                            "timestamp": datetime.now().isoformat(),
                        },
                    },
                    websocket,
                )

            else:
                # Echo message back
                await manager.send_personal_message(
                    {
                        "type": "echo",
                        "data": data,
                        "timestamp": datetime.now().isoformat(),
                    },
                    websocket,
                )

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        # Notify other clients
        await manager.broadcast(
            {
                "type": "client_disconnected",
                "client_id": client_id,
                "timestamp": datetime.now().isoformat(),
            }
        )

    except Exception as e:
        print(f"WebSocket error: {e}")
        manager.disconnect(websocket)


# Background task for sending periodic updates
async def send_periodic_updates():
    """Send periodic updates to subscribed clients"""
    import random

    while True:
        try:
            # Simulate metrics update
            metrics_update = {
                "cpu_percent": random.uniform(10, 80),
                "memory_percent": random.uniform(20, 70),
                "messages_processed": random.randint(100, 1000),
                "active_workflows": random.randint(5, 50),
            }

            await manager.send_to_topic(
                "metrics", {"type": "metrics_update", "data": metrics_update}
            )

            # Occasionally send simulated alerts
            if random.random() < 0.1:  # 10% chance
                alert_types = ["FRAUD_DETECTED", "SANCTIONS_HIT", "PERFORMANCE_ISSUE"]
                alert_update = {
                    "alert_id": f"ALERT-{random.randint(1000, 9999)}",
                    "type": random.choice(alert_types),
                    "severity": random.choice(["LOW", "MEDIUM", "HIGH"]),
                    "description": f"Simulated alert: {random.choice(alert_types)}",
                    "timestamp": datetime.now().isoformat(),
                }

                await manager.send_to_topic(
                    "alerts", {"type": "new_alert", "data": alert_update}
                )

            # Wait before next update
            await asyncio.sleep(5)  # Update every 5 seconds

        except Exception as e:
            print(f"Error in periodic updates: {e}")
            await asyncio.sleep(5)


# Start background task when module loads
# In production, this would be managed by the application lifecycle
# asyncio.create_task(send_periodic_updates())


@router.get("/test-broadcast")
async def test_broadcast(message: str = "Test broadcast message"):
    """Test endpoint to broadcast a message to all WebSocket clients"""
    await manager.broadcast(
        {
            "type": "test_message",
            "message": message,
            "timestamp": datetime.now().isoformat(),
        }
    )

    return {
        "success": True,
        "message": f"Broadcast sent to {len(manager.active_connections)} clients",
    }


@router.get("/connections")
async def get_connections():
    """Get information about active WebSocket connections"""
    return {
        "success": True,
        "total_connections": len(manager.active_connections),
        "subscriptions": {
            topic: len(subs) for topic, subs in manager.subscriptions.items()
        },
        "timestamp": datetime.now().isoformat(),
    }
