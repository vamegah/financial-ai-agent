# src/models/conversation_models.py
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
from datetime import datetime
from enum import Enum


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class MessageType(str, Enum):
    TEXT = "text"
    QUERY = "query"
    ANALYSIS_REQUEST = "analysis_request"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    ERROR = "error"
    REPORT = "report"


class AgentMessage(BaseModel):
    """Message exchanged between agents"""

    content: str
    sender: str = "user"
    recipient: Optional[str] = None
    message_type: MessageType = MessageType.TEXT
    metadata: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)


class ConversationMessage(BaseModel):
    """Message in a conversation"""

    message_id: str
    conversation_id: str
    role: MessageRole
    message_type: MessageType
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # For tool calls
    tool_name: Optional[str] = None
    tool_arguments: Optional[Dict[str, Any]] = None
    tool_result: Optional[Any] = None

    # For structured responses
    structured_data: Optional[Dict[str, Any]] = None

    def to_llm_format(self) -> Dict[str, str]:
        """Convert to LLM message format"""
        if self.role == MessageRole.TOOL:
            return {
                "role": "tool",
                "tool_call_id": self.metadata.get("tool_call_id", ""),
                "content": str(self.content),
            }

        return {"role": self.role.value, "content": self.content}


class Conversation(BaseModel):
    """Conversation between user and agent"""

    conversation_id: str
    user_id: str
    title: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    last_updated: datetime = Field(default_factory=datetime.now)
    messages: List[ConversationMessage] = Field(default_factory=list)

    # Context
    context: Dict[str, Any] = Field(default_factory=dict)
    active_agent: Optional[str] = None
    analysis_in_progress: bool = False

    # Metadata
    tags: List[str] = Field(default_factory=list)
    summary: Optional[str] = None

    def add_message(self, message: ConversationMessage) -> None:
        """Add a message to the conversation"""
        self.messages.append(message)
        self.last_updated = datetime.now()

        # Update summary if needed
        if len(self.messages) % 10 == 0:
            self._update_summary()

    def get_recent_messages(self, limit: int = 20) -> List[ConversationMessage]:
        """Get recent messages"""
        return self.messages[-limit:] if self.messages else []

    def get_messages_by_type(
        self, message_type: MessageType
    ) -> List[ConversationMessage]:
        """Get messages by type"""
        return [msg for msg in self.messages if msg.message_type == message_type]

    def _update_summary(self) -> None:
        """Update conversation summary"""
        # In production, use LLM to generate summary
        if self.messages:
            topics = set()
            for msg in self.messages[-10:]:
                if msg.role == MessageRole.USER:
                    content_lower = msg.content.lower()
                    if "portfolio" in content_lower:
                        topics.add("portfolio")
                    if "stock" in content_lower or "market" in content_lower:
                        topics.add("market")
                    if "risk" in content_lower:
                        topics.add("risk")

            if topics:
                self.summary = f"Discussion about {', '.join(topics)}"

    def to_llm_messages(self, include_system: bool = True) -> List[Dict[str, str]]:
        """Convert to LLM message format"""
        llm_messages = []

        if include_system and self.context.get("system_prompt"):
            llm_messages.append(
                {"role": "system", "content": self.context["system_prompt"]}
            )

        for msg in self.get_recent_messages(limit=30):  # Limit context window
            llm_messages.append(msg.to_llm_format())

        return llm_messages


class UserProfile(BaseModel):
    """User profile for personalization"""

    user_id: str
    name: str
    email: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)

    # Financial profile
    risk_tolerance: str = "medium"  # "low", "medium", "high"
    investment_horizon: str = "long_term"  # "short", "medium", "long"
    investment_goals: List[str] = Field(default_factory=list)
    preferred_sectors: List[str] = Field(default_factory=list)
    excluded_sectors: List[str] = Field(default_factory=list)

    # Conversation preferences
    preferred_detail_level: str = "moderate"  # "brief", "moderate", "detailed"
    preferred_communication_style: str = (
        "professional"  # "casual", "professional", "technical"
    )

    # Performance metrics
    total_interactions: int = 0
    average_session_length: float = 0.0
    preferred_analysis_types: List[str] = Field(default_factory=list)

    def update_preferences(self, **kwargs) -> None:
        """Update user preferences"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def get_personalization_context(self) -> Dict[str, Any]:
        """Get context for personalizing responses"""
        return {
            "risk_tolerance": self.risk_tolerance,
            "investment_horizon": self.investment_horizon,
            "goals": self.investment_goals,
            "preferred_detail": self.preferred_detail_level,
            "communication_style": self.preferred_communication_style,
        }


class AgentResponse(BaseModel):
    """Structured agent response"""

    response_id: str
    conversation_id: str
    agent_name: str
    timestamp: datetime = Field(default_factory=datetime.now)

    # Content
    text_response: str
    structured_data: Optional[Dict[str, Any]] = None
    citations: List[Dict[str, str]] = Field(default_factory=list)

    # Tool usage
    tools_used: List[str] = Field(default_factory=list)
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)

    # Analysis
    analysis_type: Optional[str] = None
    confidence_score: float = Field(ge=0.0, le=1.0)
    processing_time: Optional[float] = None

    # Metadata
    message_type: MessageType = MessageType.TEXT
    follow_up_questions: List[str] = Field(default_factory=list)

    def to_message(self, conversation_id: str) -> ConversationMessage:
        """Convert to conversation message"""
        return ConversationMessage(
            message_id=self.response_id,
            conversation_id=conversation_id,
            role=MessageRole.ASSISTANT,
            message_type=self.message_type,
            content=self.text_response,
            metadata={
                "structured_data": self.structured_data,
                "confidence": self.confidence_score,
                "tools_used": self.tools_used,
            },
        )
