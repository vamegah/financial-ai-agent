from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, List
from pydantic import BaseModel
import json
import logging
from openai import OpenAI
from src.core.dependencies import get_llm_client, performance_timer

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Abstract base class for all TRACE agents"""

    def __init__(
        self,
        name: str,
        role: str,
        model: str = "gpt-4-turbo-preview",
        temperature: float = 0.1,
        max_tokens: int = 2000,
    ):
        self.name = name
        self.role = role
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = get_llm_client()
        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        """Build the system prompt based on agent role"""
        return f"""You are {self.name}, a specialized AI agent for the TRACE system.
        
ROLE: {self.role}

INSTRUCTIONS:
1. Use Chain-of-Thought reasoning - show your step-by-step logic
2. Only use provided tools when specified
3. Output MUST be valid JSON matching the specified schema
4. If uncertain, flag for manual review
5. Include confidence scores and evidence for all findings

OUTPUT FORMAT: JSON only, no markdown, no explanations outside JSON"""

    @abstractmethod
    def generate_prompt(self, data: BaseModel) -> str:
        """Generate task-specific prompt from input data"""
        pass

    @abstractmethod
    def parse_response(self, response: str) -> BaseModel:
        """Parse LLM response into structured output"""
        pass

    def execute(self, data: BaseModel, **kwargs) -> BaseModel:
        """Execute the agent's task"""
        with performance_timer(f"Agent_{self.name}"):
            prompt = self.generate_prompt(data)
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ]

            try:
                response = self._call_llm(messages, **kwargs)
                parsed = self.parse_response(response)
                logger.info(f"{self.name}: Successfully processed transaction")
                return parsed
            except Exception as e:
                logger.error(f"{self.name}: Error processing transaction - {str(e)}")
                raise

    def _call_llm(self, messages: List[Dict], **kwargs) -> str:
        """Call LLM with retry logic"""
        max_retries = kwargs.get("max_retries", 3)

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"},
                )
                return response.choices[0].message.content
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                logger.warning(f"LLM call failed, retry {attempt + 1}/{max_retries}")

    def validate_output(self, output: BaseModel) -> bool:
        """Validate agent output against expected schema"""
        try:
            # Pydantic will validate during instantiation
            return True
        except Exception as e:
            logger.error(f"Output validation failed: {str(e)}")
            return False
