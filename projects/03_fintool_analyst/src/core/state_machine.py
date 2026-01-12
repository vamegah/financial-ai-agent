# src/core/state_machine.py
from typing import Dict, Any, Optional, Callable, List, Union
from enum import Enum
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import asyncio
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class State(str, Enum):
    IDLE = "idle"
    AWAITING_QUERY = "awaiting_query"
    ANALYZING_QUERY = "analyzing_query"
    EXECUTING_TOOLS = "executing_tools"
    PROCESSING_DATA = "processing_data"
    GENERATING_RESPONSE = "generating_response"
    VALIDATING_OUTPUT = "validating_output"
    ERROR = "error"
    COMPLETED = "completed"


class Event(str, Enum):
    QUERY_RECEIVED = "query_received"
    QUERY_ANALYZED = "query_analyzed"
    TOOLS_EXECUTED = "tools_executed"
    DATA_PROCESSED = "data_processed"
    RESPONSE_GENERATED = "response_generated"
    VALIDATION_PASSED = "validation_passed"
    VALIDATION_FAILED = "validation_failed"
    ERROR_OCCURRED = "error_occurred"
    RESET = "reset"


@dataclass
class Transition:
    """State transition definition"""

    from_state: State
    to_state: State
    event: Event
    condition: Optional[Callable[[Dict[str, Any]], bool]] = None
    action: Optional[Callable[[Dict[str, Any]], Any]] = None


class StateMachine(ABC):
    """State machine for agent state management"""

    def __init__(self, initial_state: State = State.IDLE):
        self.current_state: State = initial_state
        self.previous_state: Optional[State] = None
        self.state_history: List[Dict[str, Any]] = []
        self.transitions: List[Transition] = []
        self.context: Dict[str, Any] = {}

        # Define transitions
        self._define_transitions()
        self._record_state_change("initialized", initial_state)

    def _define_transitions(self) -> None:
        """Define state transitions - override in subclasses"""
        base_transitions = [
            Transition(State.IDLE, State.ANALYZING_QUERY, Event.QUERY_RECEIVED),
            Transition(
                State.ANALYZING_QUERY, State.EXECUTING_TOOLS, Event.QUERY_ANALYZED
            ),
            Transition(
                State.EXECUTING_TOOLS, State.PROCESSING_DATA, Event.TOOLS_EXECUTED
            ),
            Transition(
                State.PROCESSING_DATA, State.GENERATING_RESPONSE, Event.DATA_PROCESSED
            ),
            Transition(
                State.GENERATING_RESPONSE,
                State.VALIDATING_OUTPUT,
                Event.RESPONSE_GENERATED,
            ),
            Transition(
                State.VALIDATING_OUTPUT, State.COMPLETED, Event.VALIDATION_PASSED
            ),
            Transition(
                State.VALIDATING_OUTPUT, State.ANALYZING_QUERY, Event.VALIDATION_FAILED
            ),
            # Error transitions
            Transition(State.ANALYZING_QUERY, State.ERROR, Event.ERROR_OCCURRED),
            Transition(State.EXECUTING_TOOLS, State.ERROR, Event.ERROR_OCCURRED),
            Transition(State.PROCESSING_DATA, State.ERROR, Event.ERROR_OCCURRED),
            Transition(State.GENERATING_RESPONSE, State.ERROR, Event.ERROR_OCCURRED),
            Transition(State.VALIDATING_OUTPUT, State.ERROR, Event.ERROR_OCCURRED),
            # Reset transition
            Transition(State.ERROR, State.IDLE, Event.RESET),
            Transition(State.COMPLETED, State.IDLE, Event.RESET),
        ]

        self.transitions.extend(base_transitions)

    async def trigger_event(
        self, event: Event, event_data: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Trigger a state transition event"""
        if event_data:
            self.context.update(event_data)

        logger.info(
            f"Triggering event '{event.value}' from state '{self.current_state.value}'"
        )

        # Find matching transition
        for transition in self.transitions:
            if (
                transition.from_state == self.current_state
                and transition.event == event
                and (transition.condition is None or transition.condition(self.context))
            ):
                # Execute action if defined
                if transition.action:
                    try:
                        result = (
                            await transition.action(self.context)
                            if asyncio.iscoroutinefunction(transition.action)
                            else transition.action(self.context)
                        )
                        self.context["action_result"] = result
                    except Exception as e:
                        logger.error(
                            f"Action failed for transition {transition}: {str(e)}"
                        )
                        self.context["error"] = str(e)
                        await self.trigger_event(
                            Event.ERROR_OCCURRED, {"error": str(e)}
                        )
                        return False

                # Update state
                self.previous_state = self.current_state
                self.current_state = transition.to_state

                self._record_state_change(event, transition.to_state)
                logger.info(
                    f"Transitioned from '{self.previous_state.value}' to '{self.current_state.value}'"
                )
                return True

        logger.warning(
            f"No valid transition found for event '{event.value}' from state '{self.current_state.value}'"
        )
        return False

    def _record_state_change(self, event: Union[Event, str], new_state: State) -> None:
        """Record state change in history"""
        self.state_history.append(
            {
                "timestamp": datetime.now().isoformat(),
                "event": event.value if isinstance(event, Event) else event,
                "from_state": (
                    self.previous_state.value if self.previous_state else None
                ),
                "to_state": new_state.value,
                "context_snapshot": self.context.copy(),
            }
        )

    def get_state_info(self) -> Dict[str, Any]:
        """Get current state information"""
        return {
            "current_state": self.current_state.value,
            "previous_state": (
                self.previous_state.value if self.previous_state else None
            ),
            "state_history_count": len(self.state_history),
            "context_keys": list(self.context.keys()),
        }

    def can_handle_event(self, event: Event) -> bool:
        """Check if event can be handled in current state"""
        return any(
            transition.from_state == self.current_state and transition.event == event
            for transition in self.transitions
        )


class FinancialAnalysisStateMachine(StateMachine):
    """State machine specialized for financial analysis"""

    def __init__(self):
        super().__init__(initial_state=State.IDLE)
        self._define_financial_transitions()

    def _define_financial_transitions(self) -> None:
        """Define financial analysis specific transitions"""
        financial_transitions = [
            # Portfolio analysis path
            Transition(
                State.ANALYZING_QUERY,
                State.EXECUTING_TOOLS,
                Event.QUERY_ANALYZED,
                condition=lambda ctx: ctx.get("analysis_type") == "portfolio",
            ),
            # Market research path
            Transition(
                State.ANALYZING_QUERY,
                State.EXECUTING_TOOLS,
                Event.QUERY_ANALYZED,
                condition=lambda ctx: ctx.get("analysis_type") == "market_research",
            ),
            # Risk assessment path
            Transition(
                State.ANALYZING_QUERY,
                State.EXECUTING_TOOLS,
                Event.QUERY_ANALYZED,
                condition=lambda ctx: ctx.get("analysis_type") == "risk_assessment",
            ),
        ]

        self.transitions.extend(financial_transitions)

    async def analyze_query(self, query: str) -> Dict[str, Any]:
        """Analyze user query to determine analysis type"""
        self.context["user_query"] = query

        # Simple analysis - in production would use LLM
        query_lower = query.lower()

        if any(word in query_lower for word in ["portfolio", "holdings", "allocation"]):
            self.context["analysis_type"] = "portfolio"
        elif any(word in query_lower for word in ["market", "stock", "price", "trend"]):
            self.context["analysis_type"] = "market_research"
        elif any(
            word in query_lower for word in ["risk", "volatility", "sharpe", "var"]
        ):
            self.context["analysis_type"] = "risk_assessment"
        else:
            self.context["analysis_type"] = "general"

        await self.trigger_event(Event.QUERY_ANALYZED)
        return self.context
