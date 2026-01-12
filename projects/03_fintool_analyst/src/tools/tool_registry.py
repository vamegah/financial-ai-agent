# src/tools/tool_registry.py
from typing import Dict, Any, List, Optional, Callable, Type
from dataclasses import dataclass, field
from enum import Enum
import inspect
import json
from datetime import datetime
import asyncio
from functools import wraps


class ToolCategory(str, Enum):
    MARKET_DATA = "market_data"
    FINANCIAL_CALCULATIONS = "financial_calculations"
    PORTFOLIO_MANAGEMENT = "portfolio_management"
    RESEARCH = "research"
    DATABASE = "database"
    WEB_SEARCH = "web_search"
    EXTERNAL_APIS = "external_apis"
    UTILITIES = "utilities"


@dataclass
class ToolParameter:
    """Parameter definition for a tool"""

    name: str
    type: str
    description: str
    required: bool = True
    default: Any = None
    enum: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {"type": self.type, "description": self.description}

        if not self.required:
            result["required"] = False

        if self.default is not None:
            result["default"] = self.default

        if self.enum:
            result["enum"] = self.enum

        return result


@dataclass
class ToolDefinition:
    """Complete tool definition"""

    name: str
    function: Callable
    description: str
    category: ToolCategory
    parameters: List[ToolParameter] = field(default_factory=list)
    return_type: str = "any"
    requires_auth: bool = False
    rate_limit: Optional[int] = None  # Calls per minute
    cost_per_call: Optional[float] = None  # In USD
    tags: List[str] = field(default_factory=list)

    def to_openai_schema(self) -> Dict[str, Any]:
        """Convert to OpenAI function calling schema"""
        parameters = {"type": "object", "properties": {}, "required": []}

        for param in self.parameters:
            parameters["properties"][param.name] = param.to_dict()
            if param.required:
                parameters["required"].append(param.name)

        return {
            "name": self.name,
            "description": self.description,
            "parameters": parameters,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category.value,
            "parameters": [p.to_dict() for p in self.parameters],
            "return_type": self.return_type,
            "requires_auth": self.requires_auth,
            "rate_limit": self.rate_limit,
            "cost_per_call": self.cost_per_call,
            "tags": self.tags,
        }


class ToolRegistry:
    """Registry for managing all tools"""

    def __init__(self):
        self.tools: Dict[str, ToolDefinition] = {}
        self.tool_usage: Dict[str, Dict[str, Any]] = {}
        self.categories: Dict[ToolCategory, List[str]] = {}

    def register_tool(
        self,
        name: str,
        description: str,
        category: ToolCategory,
        requires_auth: bool = False,
        rate_limit: Optional[int] = None,
        cost_per_call: Optional[float] = None,
        tags: Optional[List[str]] = None,
    ):
        """Decorator to register a tool"""

        def decorator(func: Callable):
            # Extract parameter information
            signature = inspect.signature(func)
            parameters = []

            for param_name, param in signature.parameters.items():
                if param_name == "self":
                    continue

                # Determine parameter type
                param_type = "string"
                if param.annotation != inspect.Parameter.empty:
                    type_str = str(param.annotation)
                    if "int" in type_str or "float" in type_str:
                        param_type = "number"
                    elif "bool" in type_str:
                        param_type = "boolean"
                    elif "list" in type_str or "List" in type_str:
                        param_type = "array"
                    elif "dict" in type_str or "Dict" in type_str:
                        param_type = "object"

                # Determine if required
                required = param.default == inspect.Parameter.empty
                default = None if required else param.default

                parameters.append(
                    ToolParameter(
                        name=param_name,
                        type=param_type,
                        description=f"Parameter {param_name}",
                        required=required,
                        default=default,
                    )
                )

            # Create tool definition
            tool_def = ToolDefinition(
                name=name,
                function=func,
                description=description,
                category=category,
                parameters=parameters,
                requires_auth=requires_auth,
                rate_limit=rate_limit,
                cost_per_call=cost_per_call,
                tags=tags or [],
            )

            # Register tool
            self.tools[name] = tool_def

            # Update category index
            if category not in self.categories:
                self.categories[category] = []
            self.categories[category].append(name)

            # Initialize usage tracking
            self.tool_usage[name] = {
                "total_calls": 0,
                "successful_calls": 0,
                "failed_calls": 0,
                "total_cost": 0.0,
                "last_called": None,
            }

            # Return original function
            @wraps(func)
            async def wrapper(*args, **kwargs):
                return await self._call_tool_with_tracking(name, func, *args, **kwargs)

            return wrapper

        return decorator

    async def _call_tool_with_tracking(
        self, tool_name: str, func: Callable, *args, **kwargs
    ) -> Any:
        """Call tool with usage tracking"""

        # Update usage stats
        self.tool_usage[tool_name]["total_calls"] += 1
        self.tool_usage[tool_name]["last_called"] = datetime.now().isoformat()

        try:
            # Call the function
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)

            # Update successful calls
            self.tool_usage[tool_name]["successful_calls"] += 1

            # Track cost if applicable
            tool_def = self.tools[tool_name]
            if tool_def.cost_per_call:
                self.tool_usage[tool_name]["total_cost"] += tool_def.cost_per_call

            return result

        except Exception as e:
            # Update failed calls
            self.tool_usage[tool_name]["failed_calls"] += 1
            raise e

    def get_tool(self, name: str) -> Optional[ToolDefinition]:
        """Get tool definition by name"""
        return self.tools.get(name)

    def get_tools_by_category(self, category: ToolCategory) -> List[ToolDefinition]:
        """Get all tools in a category"""
        tool_names = self.categories.get(category, [])
        return [self.tools[name] for name in tool_names]

    def get_all_tools(self) -> List[ToolDefinition]:
        """Get all registered tools"""
        return list(self.tools.values())

    def get_openai_tools(self) -> List[Dict[str, Any]]:
        """Get all tools in OpenAI function calling format"""
        return [tool.to_openai_schema() for tool in self.tools.values()]

    def search_tools(
        self, query: str, category: Optional[ToolCategory] = None, limit: int = 10
    ) -> List[ToolDefinition]:
        """Search for tools by name or description"""

        results = []
        query_lower = query.lower()

        for tool in self.tools.values():
            if category and tool.category != category:
                continue

            # Search in name and description
            if (
                query_lower in tool.name.lower()
                or query_lower in tool.description.lower()
                or any(query_lower in tag.lower() for tag in tool.tags)
            ):
                results.append(tool)

        # Sort by relevance (simplified)
        results.sort(
            key=lambda x: (
                query_lower in x.name.lower(),  # Name matches first
                query_lower in x.description.lower(),
                -x.tool_usage.get("total_calls", 0),  # More popular tools first
            ),
            reverse=True,
        )

        return results[:limit]

    def get_tool_usage_stats(self) -> Dict[str, Any]:
        """Get usage statistics for all tools"""
        total_stats = {
            "total_tools": len(self.tools),
            "total_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "total_cost": 0.0,
            "by_category": {},
        }

        for tool_name, usage in self.tool_usage.items():
            total_stats["total_calls"] += usage["total_calls"]
            total_stats["successful_calls"] += usage["successful_calls"]
            total_stats["failed_calls"] += usage["failed_calls"]
            total_stats["total_cost"] += usage["total_cost"]

            # Category stats
            tool_def = self.tools[tool_name]
            category = tool_def.category.value

            if category not in total_stats["by_category"]:
                total_stats["by_category"][category] = {
                    "tools": 0,
                    "calls": 0,
                    "cost": 0.0,
                }

            total_stats["by_category"][category]["tools"] += 1
            total_stats["by_category"][category]["calls"] += usage["total_calls"]
            total_stats["by_category"][category]["cost"] += usage["total_cost"]

        return {"summary": total_stats, "detailed": self.tool_usage}

    def validate_tool_call(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> List[str]:
        """Validate tool call arguments"""
        errors = []

        tool_def = self.get_tool(tool_name)
        if not tool_def:
            return [f"Tool '{tool_name}' not found"]

        # Check required parameters
        for param in tool_def.parameters:
            if param.required and param.name not in arguments:
                errors.append(f"Missing required parameter: {param.name}")

        # Check for unknown parameters
        for arg_name in arguments.keys():
            if arg_name not in [p.name for p in tool_def.parameters]:
                errors.append(f"Unknown parameter: {arg_name}")

        # Type validation (basic)
        for param in tool_def.parameters:
            if param.name in arguments:
                value = arguments[param.name]

                # Check enum values
                if param.enum and value not in param.enum:
                    errors.append(
                        f"Parameter {param.name} must be one of: {', '.join(param.enum)}"
                    )

                # Basic type checking
                expected_type = param.type
                if expected_type == "number":
                    if not isinstance(value, (int, float)):
                        errors.append(f"Parameter {param.name} must be a number")
                elif expected_type == "boolean":
                    if not isinstance(value, bool):
                        errors.append(f"Parameter {param.name} must be a boolean")
                elif expected_type == "string":
                    if not isinstance(value, str):
                        errors.append(f"Parameter {param.name} must be a string")

        return errors


# Global tool registry instance
tool_registry = ToolRegistry()
