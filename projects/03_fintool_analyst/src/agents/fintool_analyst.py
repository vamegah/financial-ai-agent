# src/agents/fintool_analyst.py
from typing import Dict, Any, List, Optional
import asyncio
import logging
from datetime import datetime

from .base_agent import EnhancedBaseAgent

logger = logging.getLogger(__name__)
from .specialized_agents.market_analyst import MarketAnalystAgent
from .specialized_agents.portfolio_analyst import PortfolioAnalystAgent
from .specialized_agents.risk_analyst import RiskAnalystAgent
from .specialized_agents.research_analyst import ResearchAnalystAgent
from ..core.agent_framework import AgentMessage
from ..core.structured_outputs import *
from ..models.conversation_models import Conversation, AgentResponse
from ..memory.memory_manager import MemoryManager


class FinToolAnalyst(EnhancedBaseAgent):
    """Main FinTool Analyst - Orchestrates specialized agents"""

    def __init__(self, memory_manager: Optional[MemoryManager] = None):
        system_prompt = """
        You are the FinTool Analyst, a comprehensive AI financial analyst assistant.
        You have access to specialized sub-agents for different types of financial analysis.
        
        Your capabilities include:
        1. Market Analysis - Technical indicators, stock recommendations
        2. Portfolio Analysis - Portfolio optimization, risk assessment
        3. Risk Analysis - Comprehensive risk assessment, stress testing
        4. Research Analysis - Company research, industry analysis
        
        When a user asks a question:
        1. Determine which type of analysis is needed
        2. Route to the appropriate specialized agent
        3. Synthesize results into a comprehensive response
        4. Provide actionable insights and recommendations
        
        You are known for your thorough analysis, clear explanations, and practical recommendations.
        Always cite your sources and explain your reasoning.
        """

        super().__init__(
            name="FinTool Analyst",
            description="Comprehensive financial analyst assistant",
            capabilities=[
                "market_analysis",
                "portfolio_analysis",
                "risk_analysis",
                "research_analysis",
                "report_generation",
            ],
            system_prompt=system_prompt,
            model="gpt-4-1106-preview",
            temperature=0.1,
            max_tokens=4000,
            memory_manager=memory_manager,
        )

        # Initialize specialized agents
        self.specialized_agents: Dict[str, EnhancedBaseAgent] = {}

    async def initialize(self) -> None:
        """Initialize FinTool Analyst and all sub-agents"""
        await super().initialize()

        logger.info("Initializing specialized agents...")

        # Initialize specialized agents
        self.specialized_agents = {
            "market": MarketAnalystAgent(self.memory_manager),
            "portfolio": PortfolioAnalystAgent(self.memory_manager),
            "risk": RiskAnalystAgent(self.memory_manager),
            "research": ResearchAnalystAgent(self.memory_manager),
        }

        # Initialize all agents
        init_tasks = []
        for agent_name, agent in self.specialized_agents.items():
            init_tasks.append(agent.initialize())

        await asyncio.gather(*init_tasks)

        # Register routing tools
        routing_tools = {
            "route_to_market_analyst": self.route_to_market_analyst,
            "route_to_portfolio_analyst": self.route_to_portfolio_analyst,
            "route_to_risk_analyst": self.route_to_risk_analyst,
            "route_to_research_analyst": self.route_to_research_analyst,
            "synthesize_analysis": self.synthesize_analysis,
            "generate_comprehensive_report": self.generate_comprehensive_report,
        }

        for tool_name, tool_func in routing_tools.items():
            self.register_tool(tool_name, tool_func)

        logger.info("FinTool Analyst initialized with all specialized agents")

    async def process_message(self, message: AgentMessage) -> AgentMessage:
        """Process message with intelligent routing to specialized agents"""

        await self.log_reasoning_step(f"Processing message from {message.sender}")

        # Analyze query to determine routing
        query_analysis = await self._analyze_query_for_routing(message.content)
        await self.log_reasoning_step(f"Query analysis: {query_analysis}")

        # Route to appropriate agent(s)
        agent_results = {}
        for agent_type in query_analysis.get("required_agents", []):
            if agent_type in self.specialized_agents:
                await self.log_reasoning_step(f"Routing to {agent_type} analyst")

                # Create sub-message for specialized agent
                sub_message = AgentMessage(
                    id=f"{message.id}-{agent_type}",
                    sender=self.name,
                    recipient=agent_type,
                    content=message.content,
                    metadata={
                        **message.metadata,
                        "analysis_requirements": query_analysis.get("requirements", {}),
                    },
                )

                # Process with specialized agent
                agent = self.specialized_agents[agent_type]
                result = await agent.process_message(sub_message)
                agent_results[agent_type] = result.content

        # Synthesize results
        if agent_results:
            await self.log_reasoning_step("Synthesizing agent results")
            synthesized = await self.synthesize_analysis(
                query=message.content,
                agent_results=agent_results,
                analysis_type=query_analysis.get("primary_type", "general"),
            )

            response_content = synthesized
        else:
            # Handle general queries
            await self.log_reasoning_step("Handling as general query")
            response_content = await self._handle_general_query(message.content)

        # Create response
        response = AgentMessage(
            id=f"resp-{datetime.now().timestamp()}",
            sender=self.name,
            recipient=message.sender,
            content=response_content,
            metadata={
                "processing_time": message.metadata.get("processing_time", 0),
                "agents_used": list(agent_results.keys()),
                "analysis_type": query_analysis.get("primary_type", "general"),
            },
            response_to=message.id,
        )

        return response

    async def _analyze_query_for_routing(self, query: str) -> Dict[str, Any]:
        """Analyze query to determine which agents are needed"""

        prompt = f"""
        Analyze this financial query and determine which specialized agents are needed:
        
        Query: {query}
        
        Available specialized agents:
        1. Market Analyst - Technical analysis, stock recommendations, market trends
        2. Portfolio Analyst - Portfolio optimization, risk metrics, allocation
        3. Risk Analyst - Risk assessment, stress testing, compliance
        4. Research Analyst - Company research, industry analysis, due diligence
        
        Respond in JSON format:
        {{
            "primary_type": "market|portfolio|risk|research|general",
            "required_agents": ["agent1", "agent2"],
            "requirements": {{
                "data_needed": ["data1", "data2"],
                "analysis_depth": "brief|moderate|detailed",
                "output_format": "text|structured|report"
            }},
            "complexity": "low|medium|high"
        }}
        """

        messages = [
            {"role": "system", "content": "You are a query routing expert."},
            {"role": "user", "content": prompt},
        ]

        response = await self.call_llm(
            messages, response_format={"type": "json_object"}
        )

        try:
            return json.loads(response["content"])
        except:
            # Default routing
            return {
                "primary_type": "general",
                "required_agents": [],
                "requirements": {
                    "data_needed": [],
                    "analysis_depth": "moderate",
                    "output_format": "text",
                },
                "complexity": "medium",
            }

    async def route_to_market_analyst(self, query: str, **kwargs) -> Dict[str, Any]:
        """Route query to market analyst"""
        if "market" not in self.specialized_agents:
            return {"error": "Market analyst not available"}

        agent = self.specialized_agents["market"]
        result = await agent._process_with_reasoning(query)

        return {
            "agent": "market_analyst",
            "result": result,
            "timestamp": datetime.now().isoformat(),
        }

    async def route_to_portfolio_analyst(
        self, query: str, portfolio_data: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """Route query to portfolio analyst"""
        if "portfolio" not in self.specialized_agents:
            return {"error": "Portfolio analyst not available"}

        # If portfolio data provided, include it
        context = query
        if portfolio_data:
            context = (
                f"{query}\n\nPortfolio data: {json.dumps(portfolio_data, indent=2)}"
            )

        agent = self.specialized_agents["portfolio"]
        result = await agent._process_with_reasoning(context)

        return {
            "agent": "portfolio_analyst",
            "result": result,
            "timestamp": datetime.now().isoformat(),
        }

    async def route_to_risk_analyst(self, query: str, **kwargs) -> Dict[str, Any]:
        """Route query to risk analyst"""
        if "risk" not in self.specialized_agents:
            return {"error": "Risk analyst not available"}

        agent = self.specialized_agents["risk"]
        result = await agent._process_with_reasoning(query)

        return {
            "agent": "risk_analyst",
            "result": result,
            "timestamp": datetime.now().isoformat(),
        }

    async def route_to_research_analyst(self, query: str, **kwargs) -> Dict[str, Any]:
        """Route query to research analyst"""
        if "research" not in self.specialized_agents:
            return {"error": "Research analyst not available"}

        agent = self.specialized_agents["research"]
        result = await agent._process_with_reasoning(query)

        return {
            "agent": "research_analyst",
            "result": result,
            "timestamp": datetime.now().isoformat(),
        }

    async def synthesize_analysis(
        self, query: str, agent_results: Dict[str, Any], analysis_type: str = "general"
    ) -> str:
        """Synthesize results from multiple agents"""

        await self.log_reasoning_step(
            f"Synthesizing {len(agent_results)} agent results"
        )

        # Prepare synthesis context
        results_summary = []
        for agent_name, result in agent_results.items():
            if isinstance(result, dict) and "error" in result:
                results_summary.append(f"{agent_name}: Error - {result['error']}")
            else:
                result_str = str(result)
                if len(result_str) > 500:
                    result_str = result_str[:500] + "..."
                results_summary.append(f"{agent_name}: {result_str}")

        context = "\n".join(results_summary)

        prompt = f"""
        Synthesize the following analysis results from specialized agents into a comprehensive response.
        
        Original Query: {query}
        Analysis Type: {analysis_type}
        
        Agent Results:
        {context}
        
        Provide a well-structured synthesis that:
        1. Summarizes key findings from each agent
        2. Identifies agreements and conflicts between analyses
        3. Provides actionable recommendations based on the synthesis
        4. Highlights any limitations or uncertainties
        5. Suggests next steps or follow-up questions
        
        Format the response professionally with clear sections.
        """

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]

        response = await self.call_llm(messages)
        return response["content"]

    async def generate_comprehensive_report(
        self, analysis_data: Dict[str, Any], report_type: str = "investment_analysis"
    ) -> Dict[str, Any]:
        """Generate comprehensive report from analysis data"""

        report_templates = {
            "investment_analysis": """
            INVESTMENT ANALYSIS REPORT
            
            Executive Summary:
            {executive_summary}
            
            Analysis Details:
            {analysis_details}
            
            Key Findings:
            {key_findings}
            
            Recommendations:
            {recommendations}
            
            Risk Assessment:
            {risk_assessment}
            
            Appendix:
            {appendix}
            """,
            "portfolio_review": """
            PORTFOLIO REVIEW REPORT
            
            Portfolio Overview:
            {portfolio_overview}
            
            Performance Analysis:
            {performance_analysis}
            
            Risk Assessment:
            {risk_assessment}
            
            Allocation Analysis:
            {allocation_analysis}
            
            Recommendations:
            {recommendations}
            
            Action Plan:
            {action_plan}
            """,
        }

        template = report_templates.get(
            report_type, report_templates["investment_analysis"]
        )

        # Generate report sections using LLM
        sections = {}
        for section_name in ["executive_summary", "key_findings", "recommendations"]:
            section_prompt = f"""
            Based on the following analysis data, write a {section_name.replace('_', ' ')}:
            
            Analysis Data:
            {json.dumps(analysis_data, indent=2)}
            
            Write a concise and informative {section_name.replace('_', ' ')}.
            """

            messages = [
                {"role": "system", "content": "You are a financial report writer."},
                {"role": "user", "content": section_prompt},
            ]

            response = await self.call_llm(messages)
            sections[section_name] = response["content"]

        # Fill template
        report = template.format(**sections)

        return {
            "report_type": report_type,
            "report_content": report,
            "sections_generated": list(sections.keys()),
            "generation_date": datetime.now().isoformat(),
        }

    async def _handle_general_query(self, query: str) -> str:
        """Handle general financial queries"""

        prompt = f"""
        Answer the following general financial question:
        
        Question: {query}
        
        Provide a comprehensive, accurate, and helpful response.
        If the question requires specialized analysis, mention which type of analysis would be needed.
        Include relevant context, explanations, and practical advice.
        """

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]

        response = await self.call_llm(messages)
        return response["content"]

    async def get_agent_status(self) -> Dict[str, Any]:
        """Get status of all agents"""
        status = {"main_agent": self.get_status(), "specialized_agents": {}}

        for agent_name, agent in self.specialized_agents.items():
            status["specialized_agents"][agent_name] = agent.get_status()

        return status

    async def cleanup(self) -> None:
        """Cleanup all agents"""
        await super().cleanup()

        # Cleanup specialized agents
        cleanup_tasks = []
        for agent in self.specialized_agents.values():
            cleanup_tasks.append(agent.cleanup())

        await asyncio.gather(*cleanup_tasks)

        logger.info("All agents cleaned up successfully")
