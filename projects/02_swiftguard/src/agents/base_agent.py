"""
Base Agent Class
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from pydantic import BaseModel
import asyncio
import json
from tenacity import retry, stop_after_attempt, wait_exponential
from openai import AsyncOpenAI
from functools import wraps
import time


class AgentConfiguration(BaseModel):
    """Agent Configuration"""

    name: str
    role: str
    model: str = "gpt-4"
    temperature: float = 0.1
    max_tokens: int = 2000
    timeout: int = 30
    retry_attempts: int = 3
    system_prompt: Optional[str] = None


class AgentResponse(BaseModel):
    """Standard Agent Response"""

    success: bool = True
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    processing_time: float = 0.0
    metadata: Dict[str, Any] = {}


class BaseAgent(ABC):
    """Base class for all agents"""

    def __init__(self, config: AgentConfiguration, api_key: Optional[str] = None):
        self.config = config
        self.api_key = api_key
        self.system_prompt = config.system_prompt or self._create_system_prompt()
        self.client = AsyncOpenAI(api_key=api_key) if api_key else AsyncOpenAI()

    def _create_system_prompt(self) -> str:
        """Create role-based system prompt"""
        return f"""You are {self.config.name}, a {self.config.role}.
        
        Guidelines:
        1. Always use Chain-of-Thought reasoning
        2. Be precise and evidence-based
        3. Follow regulatory requirements
        4. Consider both risk and business impact
        5. Provide actionable recommendations
        6. Format output as valid JSON
        
        Your expertise: {self._get_expertise_description()}"""

    @abstractmethod
    def _get_expertise_description(self) -> str:
        """Get agent expertise description"""
        pass

    def timing_decorator(self, func):
        """Decorator to measure execution time"""

        @wraps(func)
        async def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                if isinstance(result, AgentResponse):
                    result.processing_time = time.time() - start_time
                return result
            except Exception as e:
                return AgentResponse(
                    success=False,
                    error=str(e),
                    processing_time=time.time() - start_time,
                )

        return wrapper

    @retry(
        stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    async def _call_llm(self, prompt: str, response_format: BaseModel) -> AgentResponse:
        """Call LLM with structured output"""
        try:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ]

            response = await self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                response_format={"type": "json_object"},
            )
            parsed_data = json.loads(response.choices[0].message.content)

            # Validate against response format
            validated_data = response_format.model_validate(parsed_data)

            return AgentResponse(
                success=True,
                data=validated_data.dict(),
                metadata={
                    "model": self.config.model,
                    "tokens_used": response.usage.total_tokens,
                    "agent": self.config.name,
                },
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error=f"LLM call failed: {str(e)}",
                metadata={"agent": self.config.name},
            )

    async def process(self, input_data: Dict[str, Any]) -> AgentResponse:
        """Main processing method to be implemented by subclasses"""
        raise NotImplementedError

    def validate_input(self, input_data: Dict[str, Any]) -> List[str]:
        """Validate input data"""
        errors = []

        required_fields = self._get_required_input_fields()
        for field in required_fields:
            if field not in input_data:
                errors.append(f"Missing required field: {field}")

        return errors

    def _get_required_input_fields(self) -> List[str]:
        """Get list of required input fields"""
        return []

    def log_activity(self, action: str, details: Dict[str, Any]):
        """Log agent activity"""
        log_entry = {
            "timestamp": time.time(),
            "agent": self.config.name,
            "action": action,
            "details": details,
        }
        # In production, this would go to a logging system
        print(f"[{self.config.name}] {action}: {json.dumps(details, indent=2)}")
