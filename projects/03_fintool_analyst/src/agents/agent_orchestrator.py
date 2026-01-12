# src/agents/agent_orchestrator.py
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import asyncio
from enum import Enum
import json

from src.agents.base_agent import BaseAgent
from src.agents.specialized_agents.market_analyst import MarketAnalyst
from src.agents.specialized_agents.portfolio_analyst import PortfolioAnalyst
from src.agents.specialized_agents.risk_analyst import RiskAnalyst
from src.agents.specialized_agents.research_analyst import ResearchAnalyst
from src.core.state_machine import StateMachine, State, Transition
from src.core.structured_outputs import PydanticOutput


class AgentTask(str, Enum):
    """Types of tasks agents can perform"""

    MARKET_ANALYSIS = "market_analysis"
    PORTFOLIO_ANALYSIS = "portfolio_analysis"
    RISK_ASSESSMENT = "risk_assessment"
    RESEARCH = "research"
    DATA_FETCHING = "data_fetching"
    REPORT_GENERATION = "report_generation"
    DECISION_SUPPORT = "decision_support"


@dataclass
class OrchestrationPlan:
    """Plan for agent orchestration"""

    task_id: str
    main_task: AgentTask
    subtasks: List[AgentTask]
    agent_assignments: Dict[AgentTask, str]  # task -> agent_name
    dependencies: Dict[AgentTask, List[AgentTask]]
    priority: int = 1
    timeout: int = 300  # seconds


@dataclass
class AgentResult:
    """Result from agent execution"""

    task: AgentTask
    agent_name: str
    success: bool
    result: Any
    execution_time: float
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class AgentOrchestrator(BaseAgent):
    """Orchestrates multiple specialized agents for complex tasks"""

    def __init__(self):
        super().__init__(
            name="ORCHESTRATOR",
            role="Senior Agent Orchestrator with expertise in coordinating multi-agent systems for financial analysis",
            model="gpt-4",
            temperature=0.1,
        )

        # Initialize specialized agents
        self.agents = {
            "market_analyst": MarketAnalyst(),
            "portfolio_analyst": PortfolioAnalyst(),
            "risk_analyst": RiskAnalyst(),
            "research_analyst": ResearchAnalyst(),
        }

        # Initialize state machine for workflow management
        self.state_machine = self._create_state_machine()

        # Task queue and results
        self.task_queue: asyncio.Queue = asyncio.Queue()
        self.results: Dict[str, List[AgentResult]] = {}
        self.active_tasks: Dict[str, asyncio.Task] = {}

        # Performance metrics
        self.metrics = {
            "tasks_completed": 0,
            "tasks_failed": 0,
            "total_execution_time": 0.0,
            "agent_utilization": {agent_name: 0 for agent_name in self.agents},
        }

    async def orchestrate_company_analysis(
        self,
        ticker: str,
        analysis_depth: str = "standard",
        include_forecast: bool = True,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Orchestrate comprehensive company analysis using multiple agents"""

        analysis_id = (
            f"company_analysis_{ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )

        # Create orchestration plan
        plan = self._create_company_analysis_plan(
            ticker=ticker,
            analysis_depth=analysis_depth,
            include_forecast=include_forecast,
            analysis_id=analysis_id,
        )

        # Execute plan
        results = await self._execute_orchestration_plan(plan)

        # Synthesize results
        synthesis = await self._synthesize_company_analysis(
            ticker=ticker,
            agent_results=results,
            analysis_depth=analysis_depth,
            user_id=user_id,
        )

        # Generate final report
        final_report = await self._generate_final_report(
            ticker=ticker,
            synthesis=synthesis,
            agent_results=results,
            analysis_id=analysis_id,
        )

        return {
            "analysis_id": analysis_id,
            "ticker": ticker,
            "orchestration_plan": plan.__dict__,
            "agent_results": [r.__dict__ for r in results],
            "synthesis": synthesis,
            "final_report": final_report,
            "processing_time": datetime.now().timestamp(),
            "status": "completed",
        }

    async def orchestrate_portfolio_analysis(
        self, portfolio_id: str, user_id: str, include_recommendations: bool = True
    ) -> Dict[str, Any]:
        """Orchestrate comprehensive portfolio analysis"""

        analysis_id = f"portfolio_analysis_{portfolio_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Create orchestration plan
        plan = self._create_portfolio_analysis_plan(
            portfolio_id=portfolio_id, user_id=user_id, analysis_id=analysis_id
        )

        # Execute plan
        results = await self._execute_orchestration_plan(plan)

        # Generate recommendations if requested
        recommendations = None
        if include_recommendations:
            recommendations = await self._generate_portfolio_recommendations(
                portfolio_id=portfolio_id, agent_results=results, user_id=user_id
            )

        # Compile analysis report
        report = await self._compile_portfolio_report(
            portfolio_id=portfolio_id,
            agent_results=results,
            recommendations=recommendations,
            analysis_id=analysis_id,
        )

        return {
            "analysis_id": analysis_id,
            "portfolio_id": portfolio_id,
            "orchestration_plan": plan.__dict__,
            "agent_results": [r.__dict__ for r in results],
            "recommendations": recommendations,
            "report": report,
            "processing_time": datetime.now().timestamp(),
            "status": "completed",
        }

    async def orchestrate_investment_research(
        self,
        research_topic: str,
        research_questions: List[str],
        research_depth: str = "deep",
    ) -> Dict[str, Any]:
        """Orchestrate investment research using multiple agents"""

        research_id = f"research_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Create orchestration plan
        plan = self._create_research_plan(
            research_topic=research_topic,
            research_questions=research_questions,
            research_depth=research_depth,
            research_id=research_id,
        )

        # Execute plan
        results = await self._execute_orchestration_plan(plan)

        # Synthesize research findings
        findings = await self._synthesize_research_findings(
            research_topic=research_topic,
            agent_results=results,
            research_questions=research_questions,
        )

        # Generate research report
        report = await self._generate_research_report(
            research_topic=research_topic,
            findings=findings,
            agent_results=results,
            research_id=research_id,
        )

        return {
            "research_id": research_id,
            "topic": research_topic,
            "orchestration_plan": plan.__dict__,
            "agent_results": [r.__dict__ for r in results],
            "findings": findings,
            "report": report,
            "processing_time": datetime.now().timestamp(),
            "status": "completed",
        }

    async def handle_complex_query(
        self, query: str, context: Dict[str, Any], user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Handle complex user queries by orchestrating appropriate agents"""

        # Analyze query to determine needed agents
        needed_agents = await self._analyze_query_needs(query, context)

        if not needed_agents:
            # Simple query, handle directly
            return await self._handle_simple_query(query, context)

        # Create dynamic orchestration plan
        plan = self._create_dynamic_plan(query, needed_agents, context)

        # Execute plan
        results = await self._execute_orchestration_plan(plan)

        # Synthesize response
        response = await self._synthesize_query_response(
            query=query, agent_results=results, context=context, user_id=user_id
        )

        return {
            "query": query,
            "orchestration_plan": plan.__dict__,
            "agents_used": [r.agent_name for r in results],
            "response": response,
            "processing_time": datetime.now().timestamp(),
            "confidence": self._calculate_response_confidence(results),
        }

    async def monitor_agent_performance(self) -> Dict[str, Any]:
        """Monitor performance of all agents"""

        performance_report = {
            "timestamp": datetime.now().isoformat(),
            "agent_performance": {},
            "system_metrics": self.metrics,
            "recommendations": [],
        }

        # Check each agent's performance
        for agent_name, agent in self.agents.items():
            agent_perf = await self._assess_agent_performance(agent_name)
            performance_report["agent_performance"][agent_name] = agent_perf

            # Generate recommendations if performance is poor
            if agent_perf.get("performance_score", 0) < 0.7:
                performance_report["recommendations"].append(
                    f"Consider optimizing {agent_name} - performance score: {agent_perf['performance_score']:.2f}"
                )

        # Check system health
        if self.metrics["tasks_failed"] / max(self.metrics["tasks_completed"], 1) > 0.1:
            performance_report["recommendations"].append(
                "High failure rate detected - review agent configurations"
            )

        return performance_report

    async def optimize_agent_workflow(
        self, workflow_type: str, historical_data: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Optimize agent workflow based on historical performance"""

        # Analyze historical performance
        analysis = await self._analyze_workflow_performance(
            workflow_type, historical_data
        )

        # Identify bottlenecks
        bottlenecks = self._identify_bottlenecks(analysis)

        # Generate optimization suggestions
        optimizations = await self._generate_optimization_suggestions(
            workflow_type, bottlenecks, analysis
        )

        # Apply optimizations if auto-apply is enabled
        applied_optimizations = []
        if optimizations.get("auto_apply", False):
            applied_optimizations = await self._apply_optimizations(optimizations)

        return {
            "workflow_type": workflow_type,
            "analysis": analysis,
            "bottlenecks": bottlenecks,
            "optimization_suggestions": optimizations,
            "applied_optimizations": applied_optimizations,
            "optimization_date": datetime.now().isoformat(),
        }

    # Plan creation methods

    def _create_company_analysis_plan(
        self, ticker: str, analysis_depth: str, include_forecast: bool, analysis_id: str
    ) -> OrchestrationPlan:
        """Create orchestration plan for company analysis"""

        # Define tasks based on analysis depth
        if analysis_depth == "quick":
            tasks = [AgentTask.MARKET_ANALYSIS, AgentTask.DATA_FETCHING]
        elif analysis_depth == "deep":
            tasks = [
                AgentTask.MARKET_ANALYSIS,
                AgentTask.RISK_ASSESSMENT,
                AgentTask.RESEARCH,
                AgentTask.DATA_FETCHING,
                AgentTask.REPORT_GENERATION,
            ]
            if include_forecast:
                tasks.append(AgentTask.DECISION_SUPPORT)
        else:  # standard
            tasks = [
                AgentTask.MARKET_ANALYSIS,
                AgentTask.RISK_ASSESSMENT,
                AgentTask.DATA_FETCHING,
                AgentTask.REPORT_GENERATION,
            ]

        # Assign agents to tasks
        agent_assignments = {}
        for task in tasks:
            if task == AgentTask.MARKET_ANALYSIS:
                agent_assignments[task] = "market_analyst"
            elif task == AgentTask.RISK_ASSESSMENT:
                agent_assignments[task] = "risk_analyst"
            elif task == AgentTask.RESEARCH:
                agent_assignments[task] = "research_analyst"
            elif task == AgentTask.DATA_FETCHING:
                agent_assignments[
                    task
                ] = "market_analyst"  # Market analyst can fetch data
            elif task == AgentTask.REPORT_GENERATION:
                agent_assignments[task] = "research_analyst"
            elif task == AgentTask.DECISION_SUPPORT:
                agent_assignments[task] = "market_analyst"

        # Define dependencies
        dependencies = {
            AgentTask.DATA_FETCHING: [],
            AgentTask.MARKET_ANALYSIS: [AgentTask.DATA_FETCHING],
            AgentTask.RISK_ASSESSMENT: [AgentTask.DATA_FETCHING],
            AgentTask.RESEARCH: [AgentTask.MARKET_ANALYSIS, AgentTask.RISK_ASSESSMENT],
            AgentTask.REPORT_GENERATION: [
                AgentTask.MARKET_ANALYSIS,
                AgentTask.RISK_ASSESSMENT,
            ],
            AgentTask.DECISION_SUPPORT: [
                AgentTask.MARKET_ANALYSIS,
                AgentTask.RISK_ASSESSMENT,
                AgentTask.RESEARCH,
            ],
        }

        # Filter to only include tasks in our plan
        filtered_dependencies = {
            task: deps for task, deps in dependencies.items() if task in tasks
        }

        return OrchestrationPlan(
            task_id=analysis_id,
            main_task=AgentTask.MARKET_ANALYSIS,
            subtasks=tasks,
            agent_assignments=agent_assignments,
            dependencies=filtered_dependencies,
            priority=2 if analysis_depth == "deep" else 1,
            timeout=600 if analysis_depth == "deep" else 300,
        )

    def _create_portfolio_analysis_plan(
        self, portfolio_id: str, user_id: str, analysis_id: str
    ) -> OrchestrationPlan:
        """Create orchestration plan for portfolio analysis"""

        tasks = [
            AgentTask.PORTFOLIO_ANALYSIS,
            AgentTask.RISK_ASSESSMENT,
            AgentTask.MARKET_ANALYSIS,
            AgentTask.DATA_FETCHING,
            AgentTask.REPORT_GENERATION,
        ]

        agent_assignments = {
            AgentTask.PORTFOLIO_ANALYSIS: "portfolio_analyst",
            AgentTask.RISK_ASSESSMENT: "risk_analyst",
            AgentTask.MARKET_ANALYSIS: "market_analyst",
            AgentTask.DATA_FETCHING: "portfolio_analyst",  # Portfolio analyst can fetch portfolio data
            AgentTask.REPORT_GENERATION: "portfolio_analyst",
        }

        dependencies = {
            AgentTask.DATA_FETCHING: [],
            AgentTask.PORTFOLIO_ANALYSIS: [AgentTask.DATA_FETCHING],
            AgentTask.MARKET_ANALYSIS: [AgentTask.DATA_FETCHING],
            AgentTask.RISK_ASSESSMENT: [
                AgentTask.PORTFOLIO_ANALYSIS,
                AgentTask.MARKET_ANALYSIS,
            ],
            AgentTask.REPORT_GENERATION: [
                AgentTask.PORTFOLIO_ANALYSIS,
                AgentTask.RISK_ASSESSMENT,
            ],
        }

        return OrchestrationPlan(
            task_id=analysis_id,
            main_task=AgentTask.PORTFOLIO_ANALYSIS,
            subtasks=tasks,
            agent_assignments=agent_assignments,
            dependencies=dependencies,
            priority=2,
            timeout=450,
        )

    def _create_research_plan(
        self,
        research_topic: str,
        research_questions: List[str],
        research_depth: str,
        research_id: str,
    ) -> OrchestrationPlan:
        """Create orchestration plan for research"""

        tasks = [
            AgentTask.RESEARCH,
            AgentTask.DATA_FETCHING,
            AgentTask.MARKET_ANALYSIS,
            AgentTask.REPORT_GENERATION,
        ]

        if research_depth == "deep":
            tasks.append(AgentTask.RISK_ASSESSMENT)

        agent_assignments = {
            AgentTask.RESEARCH: "research_analyst",
            AgentTask.DATA_FETCHING: "research_analyst",
            AgentTask.MARKET_ANALYSIS: "market_analyst",
            AgentTask.REPORT_GENERATION: "research_analyst",
        }

        if AgentTask.RISK_ASSESSMENT in tasks:
            agent_assignments[AgentTask.RISK_ASSESSMENT] = "risk_analyst"

        dependencies = {
            AgentTask.DATA_FETCHING: [],
            AgentTask.RESEARCH: [AgentTask.DATA_FETCHING],
            AgentTask.MARKET_ANALYSIS: [AgentTask.DATA_FETCHING],
            AgentTask.RISK_ASSESSMENT: [AgentTask.RESEARCH, AgentTask.MARKET_ANALYSIS],
            AgentTask.REPORT_GENERATION: [
                AgentTask.RESEARCH,
                AgentTask.MARKET_ANALYSIS,
            ],
        }

        # Filter dependencies based on tasks
        filtered_dependencies = {
            task: deps for task, deps in dependencies.items() if task in tasks
        }

        return OrchestrationPlan(
            task_id=research_id,
            main_task=AgentTask.RESEARCH,
            subtasks=tasks,
            agent_assignments=agent_assignments,
            dependencies=filtered_dependencies,
            priority=2 if research_depth == "deep" else 1,
            timeout=600 if research_depth == "deep" else 300,
        )

    def _create_dynamic_plan(
        self, query: str, needed_agents: List[str], context: Dict[str, Any]
    ) -> OrchestrationPlan:
        """Create dynamic orchestration plan based on query needs"""

        # Map agent names to tasks
        agent_to_task = {
            "market_analyst": AgentTask.MARKET_ANALYSIS,
            "portfolio_analyst": AgentTask.PORTFOLIO_ANALYSIS,
            "risk_analyst": AgentTask.RISK_ASSESSMENT,
            "research_analyst": AgentTask.RESEARCH,
        }

        tasks = []
        agent_assignments = {}

        for agent_name in needed_agents:
            if agent_name in agent_to_task:
                task = agent_to_task[agent_name]
                tasks.append(task)
                agent_assignments[task] = agent_name

        # Always add data fetching if any analysis task is present
        if tasks:
            tasks.append(AgentTask.DATA_FETCHING)
            # Assign data fetching to first available agent
            agent_assignments[AgentTask.DATA_FETCHING] = needed_agents[0]

        # Add report generation for complex queries
        if len(tasks) > 2:
            tasks.append(AgentTask.REPORT_GENERATION)
            agent_assignments[AgentTask.REPORT_GENERATION] = "research_analyst"

        # Simple dependencies: data fetching first, then other tasks
        dependencies = {}
        for task in tasks:
            if task == AgentTask.DATA_FETCHING:
                dependencies[task] = []
            else:
                dependencies[task] = [AgentTask.DATA_FETCHING]

        return OrchestrationPlan(
            task_id=f"dynamic_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            main_task=tasks[0] if tasks else AgentTask.DATA_FETCHING,
            subtasks=tasks,
            agent_assignments=agent_assignments,
            dependencies=dependencies,
            priority=1,
            timeout=300,
        )

    # Plan execution methods

    async def _execute_orchestration_plan(
        self, plan: OrchestrationPlan
    ) -> List[AgentResult]:
        """Execute an orchestration plan"""

        task_id = plan.task_id
        self.results[task_id] = []

        # Create task execution order based on dependencies
        execution_order = self._create_execution_order(plan)

        # Execute tasks in order
        for task_batch in execution_order:
            batch_results = await self._execute_task_batch(task_batch, plan)
            self.results[task_id].extend(batch_results)

            # Check for failures in batch
            failed_tasks = [r for r in batch_results if not r.success]
            if failed_tasks and task_batch != execution_order[-1]:
                # If critical task failed, abort subsequent batches
                critical_failed = any(r.task == plan.main_task for r in failed_tasks)
                if critical_failed:
                    break

        # Update metrics
        self._update_execution_metrics(self.results[task_id])

        return self.results[task_id]

    def _create_execution_order(self, plan: OrchestrationPlan) -> List[List[AgentTask]]:
        """Create execution order based on dependencies"""

        # Topological sort for task execution
        task_dependencies = plan.dependencies.copy()
        execution_order = []

        while task_dependencies:
            # Find tasks with no unsatisfied dependencies
            ready_tasks = [
                task
                for task, deps in task_dependencies.items()
                if all(dep not in task_dependencies for dep in deps)
            ]

            if not ready_tasks:
                # Cyclic dependency or error
                break

            execution_order.append(ready_tasks)

            # Remove ready tasks from dependencies
            for task in ready_tasks:
                del task_dependencies[task]

        return execution_order

    async def _execute_task_batch(
        self, tasks: List[AgentTask], plan: OrchestrationPlan
    ) -> List[AgentResult]:
        """Execute a batch of tasks in parallel"""

        batch_results = []

        # Create tasks for parallel execution
        execution_tasks = []
        for task in tasks:
            agent_name = plan.agent_assignments.get(task)
            if agent_name in self.agents:
                execution_tasks.append(
                    self._execute_single_task(task, agent_name, plan)
                )

        # Execute in parallel
        if execution_tasks:
            results = await asyncio.gather(*execution_tasks, return_exceptions=True)

            for result in results:
                if isinstance(result, Exception):
                    batch_results.append(
                        AgentResult(
                            task=None,
                            agent_name="unknown",
                            success=False,
                            result=None,
                            execution_time=0.0,
                            error=str(result),
                        )
                    )
                else:
                    batch_results.append(result)

        return batch_results

    async def _execute_single_task(
        self, task: AgentTask, agent_name: str, plan: OrchestrationPlan
    ) -> AgentResult:
        """Execute a single task with an agent"""

        start_time = datetime.now()
        agent = self.agents.get(agent_name)

        if not agent:
            return AgentResult(
                task=task,
                agent_name=agent_name,
                success=False,
                result=None,
                execution_time=0.0,
                error=f"Agent {agent_name} not found",
            )

        try:
            # Execute task based on type
            if task == AgentTask.MARKET_ANALYSIS:
                # Extract ticker from plan context
                ticker = getattr(plan, "ticker", None)
                if ticker:
                    result = await agent.analyze_company(ticker)
                    success = True
                else:
                    result = {"error": "No ticker specified for market analysis"}
                    success = False

            elif task == AgentTask.PORTFOLIO_ANALYSIS:
                # Extract portfolio ID from plan context
                portfolio_id = getattr(plan, "portfolio_id", None)
                user_id = getattr(plan, "user_id", None)
                if portfolio_id and user_id:
                    result = await agent.analyze_portfolio(portfolio_id, user_id)
                    success = True
                else:
                    result = {"error": "Missing portfolio ID or user ID"}
                    success = False

            elif task == AgentTask.RISK_ASSESSMENT:
                # Risk assessment requires context from previous tasks
                previous_results = self._get_previous_results(
                    plan.task_id, task, plan.dependencies
                )
                result = await agent.assess_risk(previous_results)
                success = True

            elif task == AgentTask.RESEARCH:
                research_topic = getattr(plan, "research_topic", None)
                if research_topic:
                    result = await agent.conduct_research(research_topic)
                    success = True
                else:
                    result = {"error": "No research topic specified"}
                    success = False

            elif task == AgentTask.DATA_FETCHING:
                # Determine what data to fetch based on plan
                data_needs = self._determine_data_needs(plan)
                result = await agent.fetch_data(data_needs)
                success = True

            elif task == AgentTask.REPORT_GENERATION:
                # Generate report based on previous results
                previous_results = self._get_previous_results(
                    plan.task_id, task, plan.dependencies
                )
                result = await agent.generate_report(previous_results)
                success = True

            elif task == AgentTask.DECISION_SUPPORT:
                previous_results = self._get_previous_results(
                    plan.task_id, task, plan.dependencies
                )
                result = await agent.provide_decision_support(previous_results)
                success = True

            else:
                result = {"error": f"Unknown task type: {task}"}
                success = False

            execution_time = (datetime.now() - start_time).total_seconds()

            return AgentResult(
                task=task,
                agent_name=agent_name,
                success=success,
                result=result,
                execution_time=execution_time,
                metadata={
                    "plan_id": plan.task_id,
                    "execution_timestamp": start_time.isoformat(),
                },
            )

        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            return AgentResult(
                task=task,
                agent_name=agent_name,
                success=False,
                result=None,
                execution_time=execution_time,
                error=str(e),
                metadata={
                    "plan_id": plan.task_id,
                    "execution_timestamp": start_time.isoformat(),
                },
            )

    # Synthesis and report generation methods

    async def _synthesize_company_analysis(
        self,
        ticker: str,
        agent_results: List[AgentResult],
        analysis_depth: str,
        user_id: Optional[str],
    ) -> Dict[str, Any]:
        """Synthesize results from multiple agents for company analysis"""

        # Extract results by agent type
        market_results = [
            r for r in agent_results if r.task == AgentTask.MARKET_ANALYSIS
        ]
        risk_results = [r for r in agent_results if r.task == AgentTask.RISK_ASSESSMENT]
        research_results = [r for r in agent_results if r.task == AgentTask.RESEARCH]

        # Combine insights
        synthesis = {
            "ticker": ticker,
            "analysis_depth": analysis_depth,
            "market_insights": market_results[0].result if market_results else {},
            "risk_assessment": risk_results[0].result if risk_results else {},
            "research_findings": research_results[0].result if research_results else {},
            "synthesis_timestamp": datetime.now().isoformat(),
        }

        # Use LLM to create integrated analysis
        prompt = f"""
        Synthesize a comprehensive company analysis from multiple specialized analyses:
        
        Company: {ticker}
        
        Market Analysis:
        {json.dumps(synthesis['market_insights'], indent=2)[:1000]}
        
        Risk Assessment:
        {json.dumps(synthesis['risk_assessment'], indent=2)[:1000]}
        
        Research Findings:
        {json.dumps(synthesis['research_findings'], indent=2)[:1000]}
        
        Create an integrated analysis that:
        1. Highlights key strengths and weaknesses
        2. Identifies major opportunities and threats
        3. Provides overall assessment
        4. Suggests investment considerations
        
        Format as structured JSON.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You synthesize financial analyses from multiple perspectives.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1500,
                response_format={"type": "json_object"},
            )

            integrated_analysis = json.loads(response.choices[0].message.content)
            synthesis["integrated_analysis"] = integrated_analysis

        except Exception as e:
            synthesis["integrated_analysis"] = {"error": str(e)}

        return synthesis

    async def _generate_final_report(
        self,
        ticker: str,
        synthesis: Dict[str, Any],
        agent_results: List[AgentResult],
        analysis_id: str,
    ) -> Dict[str, Any]:
        """Generate final report from synthesis"""

        # Use report generator
        from src.utils.report_generators import AnalysisReportGenerator

        report_generator = AnalysisReportGenerator()

        # Prepare report data
        report_data = {
            "ticker": ticker,
            "company_name": synthesis.get("market_insights", {}).get(
                "company_name", ticker
            ),
            "financial_analysis": synthesis.get("market_insights", {}).get(
                "financial_analysis", {}
            ),
            "risk_assessment": synthesis.get("risk_assessment", {}),
            "recommendation": synthesis.get("integrated_analysis", {}).get(
                "recommendation", {}
            ),
            "analysis_id": analysis_id,
        }

        # Generate report
        report = report_generator.generate_company_report(report_data)

        # Add orchestration metadata
        report["orchestration_metadata"] = {
            "agents_used": list(set(r.agent_name for r in agent_results)),
            "total_tasks": len(agent_results),
            "successful_tasks": sum(1 for r in agent_results if r.success),
            "total_execution_time": sum(r.execution_time for r in agent_results),
        }

        return report

    async def _generate_portfolio_recommendations(
        self, portfolio_id: str, agent_results: List[AgentResult], user_id: str
    ) -> Dict[str, Any]:
        """Generate portfolio recommendations from agent results"""

        # Extract relevant results
        portfolio_results = [
            r for r in agent_results if r.task == AgentTask.PORTFOLIO_ANALYSIS
        ]
        risk_results = [r for r in agent_results if r.task == AgentTask.RISK_ASSESSMENT]
        market_results = [
            r for r in agent_results if r.task == AgentTask.MARKET_ANALYSIS
        ]

        if not portfolio_results:
            return {"error": "No portfolio analysis results"}

        portfolio_data = portfolio_results[0].result
        risk_data = risk_results[0].result if risk_results else {}
        market_data = market_results[0].result if market_results else {}

        # Generate recommendations using LLM
        prompt = f"""
        Generate investment recommendations for portfolio {portfolio_id} based on:
        
        Portfolio Analysis:
        {json.dumps(portfolio_data, indent=2)[:1500]}
        
        Risk Assessment:
        {json.dumps(risk_data, indent=2)[:1000]}
        
        Market Analysis:
        {json.dumps(market_data, indent=2)[:1000]}
        
        Provide actionable recommendations including:
        1. Rebalancing suggestions
        2. Risk management strategies
        3. New investment opportunities
        4. Positions to consider reducing
        5. Timeline for implementation
        
        Format as structured JSON with priority levels.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You generate portfolio investment recommendations.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1000,
                response_format={"type": "json_object"},
            )

            recommendations = json.loads(response.choices[0].message.content)

        except Exception as e:
            recommendations = {"error": str(e)}

        return {
            "portfolio_id": portfolio_id,
            "recommendations": recommendations,
            "generated_for": user_id,
            "generated_at": datetime.now().isoformat(),
        }

    async def _compile_portfolio_report(
        self,
        portfolio_id: str,
        agent_results: List[AgentResult],
        recommendations: Optional[Dict[str, Any]],
        analysis_id: str,
    ) -> Dict[str, Any]:
        """Compile portfolio analysis report"""

        from src.utils.report_generators import PortfolioReportGenerator

        report_generator = PortfolioReportGenerator()

        # Extract portfolio analysis results
        portfolio_results = [
            r for r in agent_results if r.task == AgentTask.PORTFOLIO_ANALYSIS
        ]
        portfolio_data = portfolio_results[0].result if portfolio_results else {}

        # Prepare report data
        report_data = {
            "portfolio_id": portfolio_id,
            **portfolio_data,
            "recommendations": recommendations.get("recommendations", [])
            if recommendations
            else [],
        }

        # Generate report
        report = report_generator.generate_portfolio_report(report_data)

        # Add metadata
        report["analysis_id"] = analysis_id
        report["orchestration_info"] = {
            "total_agents": len(set(r.agent_name for r in agent_results)),
            "analysis_completion_time": datetime.now().isoformat(),
        }

        return report

    async def _synthesize_research_findings(
        self,
        research_topic: str,
        agent_results: List[AgentResult],
        research_questions: List[str],
    ) -> Dict[str, Any]:
        """Synthesize research findings from multiple agents"""

        research_results = [r for r in agent_results if r.task == AgentTask.RESEARCH]
        market_results = [
            r for r in agent_results if r.task == AgentTask.MARKET_ANALYSIS
        ]
        risk_results = [r for r in agent_results if r.task == AgentTask.RISK_ASSESSMENT]

        findings = {
            "research_topic": research_topic,
            "research_questions": research_questions,
            "research_findings": research_results[0].result if research_results else {},
            "market_context": market_results[0].result if market_results else {},
            "risk_considerations": risk_results[0].result if risk_results else {},
            "synthesis_timestamp": datetime.now().isoformat(),
        }

        # Answer research questions based on findings
        answered_questions = await self._answer_research_questions_based_on_findings(
            research_questions, findings
        )
        findings["answered_questions"] = answered_questions

        # Generate key insights
        key_insights = await self._extract_key_insights_from_findings(findings)
        findings["key_insights"] = key_insights

        return findings

    async def _generate_research_report(
        self,
        research_topic: str,
        findings: Dict[str, Any],
        agent_results: List[AgentResult],
        research_id: str,
    ) -> Dict[str, Any]:
        """Generate research report"""

        from src.utils.report_generators import ResearchReportGenerator

        report_generator = ResearchReportGenerator()

        # Prepare report data
        report_data = {
            "topic": research_topic,
            "executive_summary": await self._generate_research_summary(findings),
            "key_findings": findings.get("key_insights", []),
            "detailed_analysis": findings,
            "research_id": research_id,
        }

        # Generate report
        report = report_generator.generate_market_research_report(report_data)

        # Add metadata
        report["research_methodology"] = {
            "agents_used": list(set(r.agent_name for r in agent_results)),
            "data_sources": findings.get("research_findings", {}).get(
                "sources_used", []
            ),
            "analysis_depth": "deep"
            if AgentTask.RISK_ASSESSMENT in [r.task for r in agent_results]
            else "standard",
        }

        return report

    # Query handling methods

    async def _analyze_query_needs(
        self, query: str, context: Dict[str, Any]
    ) -> List[str]:
        """Analyze query to determine which agents are needed"""

        prompt = f"""
        Analyze this financial query and determine which specialized agents are needed:
        
        Query: {query}
        
        Context: {json.dumps(context, indent=2)}
        
        Available agents:
        1. market_analyst - Company analysis, market data, financial metrics
        2. portfolio_analyst - Portfolio management, performance analysis, rebalancing
        3. risk_analyst - Risk assessment, volatility analysis, stress testing
        4. research_analyst - Market research, document analysis, trend identification
        
        Return a JSON list of agent names needed to properly answer this query.
        Only include agents that are truly necessary.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You analyze queries to determine needed agents.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=200,
                response_format={"type": "json_object"},
            )

            result = json.loads(response.choices[0].message.content)
            return result.get("agents", [])

        except Exception:
            # Default to research analyst for complex queries
            return ["research_analyst"]

    async def _handle_simple_query(
        self, query: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Handle simple queries without orchestration"""

        # Use research analyst for simple queries
        research_agent = self.agents.get("research_analyst")

        if not research_agent:
            return {
                "query": query,
                "response": "System error: Research agent not available",
                "confidence": 0.0,
            }

        try:
            response = await research_agent.process_message(query, context)

            return {
                "query": query,
                "response": response.get("message", "No response generated"),
                "confidence": response.get("confidence", 0.5),
                "sources": response.get("sources", []),
                "processing_time": datetime.now().timestamp(),
            }

        except Exception as e:
            return {
                "query": query,
                "response": f"Error processing query: {str(e)}",
                "confidence": 0.0,
            }

    async def _synthesize_query_response(
        self,
        query: str,
        agent_results: List[AgentResult],
        context: Dict[str, Any],
        user_id: Optional[str],
    ) -> Dict[str, Any]:
        """Synthesize response from multiple agent results"""

        # Extract successful results
        successful_results = [r for r in agent_results if r.success]

        if not successful_results:
            return {
                "answer": "Unable to generate answer from available agents.",
                "sources": [],
                "confidence": 0.0,
            }

        # Combine results
        combined_results = {}
        for result in successful_results:
            if result.task:
                combined_results[result.task.value] = result.result

        prompt = f"""
        Answer this query based on the results from multiple specialized agents:
        
        Query: {query}
        
        Context: {json.dumps(context, indent=2)}
        
        Agent Results:
        {json.dumps(combined_results, indent=2)}
        
        Create a comprehensive, well-structured answer that:
        1. Directly addresses the query
        2. Integrates information from all relevant agents
        3. Cites specific findings from agents
        4. Provides clear explanations
        5. Notes any limitations or uncertainties
        
        Format the answer for a financial professional.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You synthesize answers from multiple agent analyses.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1500,
            )

            answer = response.choices[0].message.content

            # Extract sources from agent results
            sources = []
            for result in successful_results:
                if isinstance(result.result, dict) and "sources" in result.result:
                    sources.extend(result.result["sources"])

            return {
                "answer": answer,
                "sources": sources[:10],  # Limit to 10 sources
                "confidence": self._calculate_response_confidence(successful_results),
                "agents_consulted": [r.agent_name for r in successful_results],
                "user_id": user_id,
            }

        except Exception as e:
            return {
                "answer": f"Error synthesizing response: {str(e)}",
                "sources": [],
                "confidence": 0.0,
            }

    def _calculate_response_confidence(self, results: List[AgentResult]) -> float:
        """Calculate confidence for synthesized response"""

        if not results:
            return 0.0

        # Average of successful results' confidence (if available)
        confidences = []
        for result in results:
            if result.success and isinstance(result.result, dict):
                confidence = result.result.get("confidence", 0.5)
                confidences.append(confidence)

        if confidences:
            avg_confidence = sum(confidences) / len(confidences)
        else:
            avg_confidence = 0.5

        # Adjust based on number of agents
        num_agents = len(set(r.agent_name for r in results))
        if num_agents >= 3:
            avg_confidence = min(1.0, avg_confidence * 1.2)
        elif num_agents == 2:
            avg_confidence = min(1.0, avg_confidence * 1.1)

        return round(avg_confidence, 2)

    # Performance monitoring methods

    async def _assess_agent_performance(self, agent_name: str) -> Dict[str, Any]:
        """Assess performance of a specific agent"""

        agent = self.agents.get(agent_name)
        if not agent:
            return {"error": f"Agent {agent_name} not found"}

        # Calculate performance metrics from recent results
        recent_results = []
        for task_results in self.results.values():
            agent_results = [r for r in task_results if r.agent_name == agent_name]
            recent_results.extend(agent_results[-10:])  # Last 10 results

        if not recent_results:
            return {
                "agent_name": agent_name,
                "performance_score": 0.5,
                "recent_tasks": 0,
                "success_rate": 0.0,
                "avg_execution_time": 0.0,
                "status": "no_recent_tasks",
            }

        success_rate = sum(1 for r in recent_results if r.success) / len(recent_results)
        avg_execution_time = sum(
            r.execution_time for r in recent_results if r.success
        ) / max(sum(1 for r in recent_results if r.success), 1)

        # Performance score (0-1)
        performance_score = (
            0.6 * success_rate
            + 0.2 * (1.0 - min(avg_execution_time / 60.0, 1.0))
            + 0.2  # Normalize execution time
            * (
                self.metrics["agent_utilization"].get(agent_name, 0) / 100.0
            )  # Utilization
        )

        return {
            "agent_name": agent_name,
            "performance_score": round(performance_score, 2),
            "recent_tasks": len(recent_results),
            "success_rate": round(success_rate, 2),
            "avg_execution_time": round(avg_execution_time, 2),
            "utilization": self.metrics["agent_utilization"].get(agent_name, 0),
            "status": "excellent"
            if performance_score > 0.8
            else "good"
            if performance_score > 0.6
            else "needs_attention"
            if performance_score > 0.4
            else "poor",
        }

    async def _analyze_workflow_performance(
        self, workflow_type: str, historical_data: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Analyze workflow performance from historical data"""

        if not historical_data:
            return {"error": "No historical data provided"}

        # Extract relevant metrics
        execution_times = []
        success_rates = []
        agent_performance = {}

        for workflow in historical_data:
            if workflow.get("workflow_type") == workflow_type:
                # Extract execution time
                if "processing_time" in workflow:
                    execution_times.append(workflow["processing_time"])

                # Extract success information
                if "status" in workflow:
                    success_rates.append(
                        1.0 if workflow["status"] == "completed" else 0.0
                    )

                # Extract agent performance
                if "agent_results" in workflow:
                    for result in workflow["agent_results"]:
                        agent_name = result.get("agent_name")
                        if agent_name:
                            if agent_name not in agent_performance:
                                agent_performance[agent_name] = {
                                    "tasks": 0,
                                    "successes": 0,
                                    "total_time": 0.0,
                                }

                            agent_performance[agent_name]["tasks"] += 1
                            if result.get("success"):
                                agent_performance[agent_name]["successes"] += 1
                            agent_performance[agent_name]["total_time"] += result.get(
                                "execution_time", 0.0
                            )

        # Calculate statistics
        analysis = {
            "workflow_type": workflow_type,
            "total_workflows_analyzed": len(
                [w for w in historical_data if w.get("workflow_type") == workflow_type]
            ),
            "avg_execution_time": sum(execution_times) / len(execution_times)
            if execution_times
            else 0.0,
            "success_rate": sum(success_rates) / len(success_rates)
            if success_rates
            else 0.0,
            "agent_performance": {},
        }

        for agent_name, perf in agent_performance.items():
            analysis["agent_performance"][agent_name] = {
                "tasks_completed": perf["tasks"],
                "success_rate": perf["successes"] / perf["tasks"]
                if perf["tasks"] > 0
                else 0.0,
                "avg_time_per_task": perf["total_time"] / perf["tasks"]
                if perf["tasks"] > 0
                else 0.0,
            }

        return analysis

    def _identify_bottlenecks(self, analysis: Dict[str, Any]) -> List[str]:
        """Identify bottlenecks in workflow performance"""

        bottlenecks = []

        # Check overall success rate
        if analysis.get("success_rate", 1.0) < 0.8:
            bottlenecks.append(f"Low success rate: {analysis['success_rate']:.1%}")

        # Check execution time
        avg_time = analysis.get("avg_execution_time", 0)
        if avg_time > 300:  # More than 5 minutes
            bottlenecks.append(f"Long execution time: {avg_time:.1f} seconds")

        # Check agent performance
        for agent_name, perf in analysis.get("agent_performance", {}).items():
            if perf.get("success_rate", 1.0) < 0.7:
                bottlenecks.append(
                    f"Agent {agent_name} has low success rate: {perf['success_rate']:.1%}"
                )
            if perf.get("avg_time_per_task", 0) > 60:  # More than 1 minute per task
                bottlenecks.append(
                    f"Agent {agent_name} is slow: {perf['avg_time_per_task']:.1f} seconds per task"
                )

        return bottlenecks

    async def _generate_optimization_suggestions(
        self, workflow_type: str, bottlenecks: List[str], analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate optimization suggestions for workflow"""

        suggestions = {
            "workflow_type": workflow_type,
            "bottlenecks_identified": bottlenecks,
            "suggestions": [],
            "priority": "medium",
            "auto_apply": False,
        }

        if not bottlenecks:
            suggestions["suggestions"].append(
                "Workflow performance is good - no optimizations needed"
            )
            return suggestions

        # Generate suggestions based on bottlenecks
        for bottleneck in bottlenecks:
            if "low success rate" in bottleneck:
                suggestions["suggestions"].append(
                    "Improve error handling and retry logic for failed tasks"
                )
                suggestions["suggestions"].append(
                    "Add more comprehensive input validation"
                )

            if "long execution time" in bottleneck or "slow" in bottleneck:
                suggestions["suggestions"].append(
                    "Implement task parallelization for independent tasks"
                )
                suggestions["suggestions"].append(
                    "Add task timeouts and cancellation for stuck tasks"
                )
                suggestions["suggestions"].append(
                    "Cache frequently accessed data to reduce fetch times"
                )

            if "Agent" in bottleneck and "low success rate" in bottleneck:
                agent_name = bottleneck.split("Agent ")[1].split(" ")[0]
                suggestions["suggestions"].append(
                    f"Review and optimize {agent_name} configuration"
                )
                suggestions["suggestions"].append(
                    f"Add fallback mechanisms for {agent_name} failures"
                )

        # Determine priority
        critical_bottlenecks = [
            b
            for b in bottlenecks
            if any(
                word in b.lower() for word in ["critical", "failure", "error", "broken"]
            )
        ]

        if critical_bottlenecks:
            suggestions["priority"] = "high"
        elif len(bottlenecks) > 3:
            suggestions["priority"] = "medium"
        else:
            suggestions["priority"] = "low"
        # Decide on auto-apply
        suggestions["auto_apply"] = suggestions["priority"] == "high"
        return suggestions
