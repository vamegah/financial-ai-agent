# projects/04_agentic_alpha/src/multi_agent_rag/query_orchestrator.py
"""
Query orchestrator for multi-agent RAG system
Coordinates query decomposition, routing, and result aggregation
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import re
from collections import defaultdict

from .specialized_rag_agents import (
    EarningsReportAgent,
    SECFilingsAgent,
    NewsAnalysisAgent,
    ResearchReportAgent,
    CompanyPresentationAgent,
    RegulatoryAgent,
)
from .document_collections import DocumentCollectionManager
from .synthesis_engine import SynthesisEngine


class QueryType(str, Enum):
    """Types of financial queries"""

    EARNINGS_ANALYSIS = "earnings_analysis"
    FINANCIAL_METRICS = "financial_metrics"
    NEWS_SENTIMENT = "news_sentiment"
    REGULATORY_COMPLIANCE = "regulatory_compliance"
    COMPANY_RESEARCH = "company_research"
    MARKET_ANALYSIS = "market_analysis"
    COMPARATIVE_ANALYSIS = "comparative_analysis"
    FORECAST_PREDICTION = "forecast_prediction"
    RISK_ASSESSMENT = "risk_assessment"
    INVESTMENT_RECOMMENDATION = "investment_recommendation"


class QueryDecomposition(BaseModel):
    """Decomposed query components"""

    original_query: str
    query_type: QueryType
    sub_queries: List[Dict[str, Any]]
    entities: List[str] = Field(default_factory=list)
    time_periods: List[Dict[str, datetime]] = Field(default_factory=list)
    required_metrics: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class AgentAssignment(BaseModel):
    """Assignment of query components to agents"""

    query_component: Dict[str, Any]
    agent_type: str
    agent_id: str
    priority: int = Field(default=1, ge=1, le=10)
    timeout: timedelta = Field(default=timedelta(seconds=30))


class QueryExecutionPlan(BaseModel):
    """Plan for executing a query across multiple agents"""

    plan_id: str
    original_query: str
    decompositions: QueryDecomposition
    agent_assignments: List[AgentAssignment]
    execution_order: List[str]
    dependencies: List[Tuple[str, str]]
    expected_outputs: Dict[str, str]
    created_at: datetime = Field(default_factory=datetime.now)


class QueryExecutionResult(BaseModel):
    """Result of query execution"""

    plan_id: str
    original_query: str
    agent_results: Dict[str, Any]
    synthesized_result: Optional[Dict[str, Any]] = None
    execution_time: timedelta
    success: bool
    errors: List[str] = Field(default_factory=list)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=datetime.now)


class QueryOrchestrator:
    """
    Orchestrates queries across multiple specialized RAG agents
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Initialize document collection manager
        self.collection_manager = DocumentCollectionManager(
            config.get("chroma_path", "./chroma_db")
        )

        # Initialize specialized agents
        self.agents = self._initialize_agents()

        # Initialize synthesis engine
        self.synthesis_engine = SynthesisEngine(config)

        # Query cache
        self.query_cache: Dict[str, QueryExecutionResult] = {}
        self.cache_ttl = timedelta(minutes=config.get("cache_ttl_minutes", 30))

        # Performance metrics
        self.metrics = {
            "total_queries": 0,
            "cached_queries": 0,
            "decomposed_queries": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "avg_execution_time": timedelta(0),
            "agent_usage": {},
            "query_type_distribution": {},
        }

        # Query patterns for decomposition
        self.query_patterns = self._load_query_patterns()

    def _initialize_agents(self) -> Dict[str, Any]:
        """Initialize specialized RAG agents"""
        agents = {}

        # Earnings Report Agent
        agents["earnings_agent"] = EarningsReportAgent(
            agent_id="earnings_agent", collection_manager=self.collection_manager
        )

        # SEC Filings Agent
        agents["sec_agent"] = SECFilingsAgent(
            agent_id="sec_agent", collection_manager=self.collection_manager
        )

        # News Analysis Agent
        agents["news_agent"] = NewsAnalysisAgent(
            agent_id="news_agent", collection_manager=self.collection_manager
        )

        # Research Report Agent
        agents["research_agent"] = ResearchReportAgent(
            agent_id="research_agent", collection_manager=self.collection_manager
        )

        # Company Presentation Agent
        agents["presentation_agent"] = CompanyPresentationAgent(
            agent_id="presentation_agent", collection_manager=self.collection_manager
        )

        # Regulatory Agent
        agents["regulatory_agent"] = RegulatoryAgent(
            agent_id="regulatory_agent", collection_manager=self.collection_manager
        )

        return agents

    async def execute_query(
        self, query: str, context: Optional[Dict[str, Any]] = None
    ) -> QueryExecutionResult:
        """
        Execute a financial query using multi-agent RAG
        """
        start_time = datetime.now()

        try:
            # Check cache
            cache_key = self._generate_cache_key(query, context)
            cached_result = self._get_cached_result(cache_key)
            if cached_result:
                self.metrics["cached_queries"] += 1
                return cached_result

            self.metrics["total_queries"] += 1

            # Step 1: Decompose query
            decomposition = await self._decompose_query(query, context)
            self.metrics["decomposed_queries"] += 1

            # Update query type distribution
            query_type = decomposition.query_type.value
            self.metrics["query_type_distribution"][query_type] = (
                self.metrics["query_type_distribution"].get(query_type, 0) + 1
            )

            # Step 2: Create execution plan
            plan = await self._create_execution_plan(query, decomposition)

            # Step 3: Execute plan
            agent_results = await self._execute_plan(plan)

            # Step 4: Synthesize results
            synthesized_result = await self.synthesis_engine.synthesize_results(
                query, decomposition, agent_results
            )

            execution_time = datetime.now() - start_time

            # Create result
            result = QueryExecutionResult(
                plan_id=plan.plan_id,
                original_query=query,
                agent_results=agent_results,
                synthesized_result=synthesized_result,
                execution_time=execution_time,
                success=True,
                confidence_score=synthesized_result.get("confidence_score", 0.7),
            )

            # Cache result
            self._cache_result(cache_key, result)

            self.metrics["successful_queries"] += 1
            self._update_metrics(execution_time, decomposition)

            return result

        except Exception as e:
            execution_time = datetime.now() - start_time

            self.metrics["failed_queries"] += 1

            return QueryExecutionResult(
                plan_id="error",
                original_query=query,
                agent_results={},
                execution_time=execution_time,
                success=False,
                errors=[str(e)],
                confidence_score=0.0,
            )

    async def execute_batch_queries(
        self, queries: List[str], contexts: Optional[List[Dict[str, Any]]] = None
    ) -> List[QueryExecutionResult]:
        """
        Execute multiple queries in batch
        """
        tasks = []

        for i, query in enumerate(queries):
            context = contexts[i] if contexts and i < len(contexts) else None
            task = asyncio.create_task(self.execute_query(query, context))
            tasks.append(task)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        processed_results = []
        for result in results:
            if isinstance(result, Exception):
                processed_results.append(
                    QueryExecutionResult(
                        plan_id="batch_error",
                        original_query="unknown",
                        agent_results={},
                        execution_time=timedelta(0),
                        success=False,
                        errors=[str(result)],
                    )
                )
            else:
                processed_results.append(result)

        return processed_results

    async def refine_query(
        self, original_result: QueryExecutionResult, feedback: Dict[str, Any]
    ) -> QueryExecutionResult:
        """
        Refine a query based on feedback
        """
        try:
            # Extract information from feedback
            clarification = feedback.get("clarification", "")
            additional_context = feedback.get("additional_context", {})

            # Create refined query
            refined_query = f"{original_result.original_query} {clarification}".strip()

            # Add context from original result
            context = {
                **additional_context,
                "previous_result": original_result.dict(),
                "feedback": feedback,
            }

            # Execute refined query
            refined_result = await self.execute_query(refined_query, context)

            # Add refinement metadata
            if refined_result.synthesized_result:
                refined_result.synthesized_result["refinement_info"] = {
                    "original_confidence": original_result.confidence_score,
                    "feedback_applied": feedback,
                    "improvement": refined_result.confidence_score
                    - original_result.confidence_score,
                }

            return refined_result

        except Exception as e:
            return QueryExecutionResult(
                plan_id="refinement_error",
                original_query=original_result.original_query,
                agent_results={},
                execution_time=timedelta(0),
                success=False,
                errors=[f"Refinement failed: {str(e)}"],
                confidence_score=0.0,
            )

    async def _decompose_query(
        self, query: str, context: Optional[Dict[str, Any]]
    ) -> QueryDecomposition:
        """Decompose a query into components"""

        # Extract entities (companies, metrics, etc.)
        entities = self._extract_entities(query)

        # Extract time periods
        time_periods = self._extract_time_periods(query)

        # Determine query type
        query_type = self._determine_query_type(query, entities)

        # Generate sub-queries based on query type
        sub_queries = self._generate_sub_queries(
            query, query_type, entities, time_periods
        )

        # Extract required metrics
        required_metrics = self._extract_required_metrics(query)

        # Calculate confidence
        confidence = self._calculate_decomposition_confidence(
            query, entities, sub_queries
        )

        return QueryDecomposition(
            original_query=query,
            query_type=query_type,
            sub_queries=sub_queries,
            entities=entities,
            time_periods=time_periods,
            required_metrics=required_metrics,
            confidence=confidence,
        )

    async def _create_execution_plan(
        self, query: str, decomposition: QueryDecomposition
    ) -> QueryExecutionPlan:
        """Create execution plan for decomposed query"""

        plan_id = f"plan_{hash(query)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Assign agents to sub-queries
        agent_assignments = []
        for sub_query in decomposition.sub_queries:
            agent_type = self._determine_agent_for_subquery(sub_query)
            agent_id = self._get_agent_id_for_type(agent_type)

            assignment = AgentAssignment(
                query_component=sub_query,
                agent_type=agent_type,
                agent_id=agent_id,
                priority=sub_query.get("priority", 1),
                timeout=timedelta(seconds=sub_query.get("timeout", 30)),
            )
            agent_assignments.append(assignment)

        # Determine execution order based on dependencies
        execution_order, dependencies = self._determine_execution_order(
            decomposition, agent_assignments
        )

        # Define expected outputs
        expected_outputs = {}
        for assignment in agent_assignments:
            expected_outputs[assignment.agent_id] = assignment.query_component.get(
                "expected_output", "analysis"
            )

        return QueryExecutionPlan(
            plan_id=plan_id,
            original_query=query,
            decompositions=decomposition,
            agent_assignments=agent_assignments,
            execution_order=execution_order,
            dependencies=dependencies,
            expected_outputs=expected_outputs,
        )

    async def _execute_plan(self, plan: QueryExecutionPlan) -> Dict[str, Any]:
        """Execute the query execution plan"""

        agent_results = {}
        execution_tasks = {}

        # Execute agents based on dependencies
        for step in plan.execution_order:
            # Find agents for this step
            step_agents = [
                assignment
                for assignment in plan.agent_assignments
                if assignment.agent_id == step
            ]

            # Check dependencies
            dependencies_met = True
            for dep_from, dep_to in plan.dependencies:
                if dep_to == step and dep_from not in agent_results:
                    dependencies_met = False
                    break

            if not dependencies_met:
                continue

            # Execute agents
            for assignment in step_agents:
                agent = self.agents.get(assignment.agent_id)
                if agent:
                    # Prepare inputs
                    inputs = self._prepare_agent_inputs(assignment, agent_results)

                    # Execute agent
                    task = asyncio.create_task(
                        self._execute_agent_with_timeout(
                            agent, inputs, assignment.timeout
                        )
                    )
                    execution_tasks[assignment.agent_id] = task

        # Wait for all tasks to complete
        for agent_id, task in execution_tasks.items():
            try:
                result = await task
                agent_results[agent_id] = result

                # Update agent usage metrics
                self.metrics["agent_usage"][agent_id] = (
                    self.metrics["agent_usage"].get(agent_id, 0) + 1
                )

            except asyncio.TimeoutError:
                agent_results[agent_id] = {
                    "success": False,
                    "error": f"Agent {agent_id} timed out",
                    "execution_time": execution_tasks[agent_id].timeout,
                }
            except Exception as e:
                agent_results[agent_id] = {"success": False, "error": str(e)}

        return agent_results

    async def _execute_agent_with_timeout(
        self, agent: Any, inputs: Dict[str, Any], timeout: timedelta
    ) -> Dict[str, Any]:
        """Execute agent with timeout"""
        try:
            return await asyncio.wait_for(
                agent.analyze(inputs), timeout=timeout.total_seconds()
            )
        except asyncio.TimeoutError:
            raise
        except Exception as e:
            raise

    def _extract_entities(self, query: str) -> List[str]:
        """Extract entities from query"""
        entities = []

        # Extract stock symbols (pattern: uppercase letters, 1-5 chars)
        symbol_pattern = r"\b[A-Z]{1,5}\b"
        symbols = re.findall(symbol_pattern, query)
        entities.extend(symbols)

        # Extract company names (simple pattern for demo)
        # In production, use NER
        company_keywords = [
            "Apple",
            "Microsoft",
            "Google",
            "Amazon",
            "Tesla",
            "Facebook",
            "Netflix",
            "Nvidia",
            "Intel",
            "AMD",
        ]

        for keyword in company_keywords:
            if keyword.lower() in query.lower():
                entities.append(keyword)

        # Extract financial metrics
        metric_keywords = [
            "revenue",
            "earnings",
            "profit",
            "margin",
            "growth",
            "PE ratio",
            "EPS",
            "ROE",
            "ROA",
            "debt",
            "equity",
        ]

        for metric in metric_keywords:
            if metric.lower() in query.lower():
                entities.append(metric)

        return list(set(entities))

    def _extract_time_periods(self, query: str) -> List[Dict[str, datetime]]:
        """Extract time periods from query"""
        time_periods = []
        now = datetime.now()

        # Common time period patterns
        patterns = [
            (r"Q(\d) (\d{4})", "quarter"),
            (r"(\d{4}) Q(\d)", "quarter"),
            (r"(\d{4})", "year"),
            (r"last (\d+) (years?|months?|quarters?)", "relative"),
            (r"past (\d+) (years?|months?|quarters?)", "relative"),
            (r"recent", "recent"),
            (r"current", "current"),
        ]

        for pattern, period_type in patterns:
            matches = re.finditer(pattern, query, re.IGNORECASE)
            for match in matches:
                if period_type == "quarter":
                    quarter = int(match.group(1))
                    year = int(match.group(2))
                    # Calculate quarter start and end dates
                    quarter_start_month = (quarter - 1) * 3 + 1
                    start_date = datetime(year, quarter_start_month, 1)
                    if quarter == 4:
                        end_date = datetime(year + 1, 1, 1) - timedelta(days=1)
                    else:
                        end_date = datetime(
                            year, quarter_start_month + 3, 1
                        ) - timedelta(days=1)

                    time_periods.append(
                        {
                            "type": "quarter",
                            "quarter": quarter,
                            "year": year,
                            "start_date": start_date,
                            "end_date": end_date,
                        }
                    )

                elif period_type == "year":
                    year = int(match.group(1))
                    start_date = datetime(year, 1, 1)
                    end_date = datetime(year, 12, 31)

                    time_periods.append(
                        {
                            "type": "year",
                            "year": year,
                            "start_date": start_date,
                            "end_date": end_date,
                        }
                    )

                elif period_type == "relative":
                    amount = int(match.group(1))
                    unit = match.group(2).lower()

                    end_date = now
                    if "year" in unit:
                        start_date = now - timedelta(days=amount * 365)
                    elif "quarter" in unit:
                        start_date = now - timedelta(days=amount * 90)
                    elif "month" in unit:
                        start_date = now - timedelta(days=amount * 30)
                    else:
                        start_date = now - timedelta(days=amount * 7)

                    time_periods.append(
                        {
                            "type": "relative",
                            "amount": amount,
                            "unit": unit,
                            "start_date": start_date,
                            "end_date": end_date,
                        }
                    )

        # Default: last year if no specific period mentioned
        if not time_periods and ("year" in query.lower() or "annual" in query.lower()):
            start_date = datetime(now.year - 1, 1, 1)
            end_date = datetime(now.year - 1, 12, 31)
            time_periods.append(
                {"type": "default_year", "start_date": start_date, "end_date": end_date}
            )

        return time_periods

    def _determine_query_type(self, query: str, entities: List[str]) -> QueryType:
        """Determine the type of financial query"""
        query_lower = query.lower()

        # Check for earnings-related terms
        earnings_terms = ["earnings", "profit", "revenue", "eps", "income statement"]
        if any(term in query_lower for term in earnings_terms):
            return QueryType.EARNINGS_ANALYSIS

        # Check for financial metrics
        metric_terms = [
            "ratio",
            "margin",
            "return",
            "debt",
            "equity",
            "financial metric",
        ]
        if any(term in query_lower for term in metric_terms):
            return QueryType.FINANCIAL_METRICS

        # Check for news and sentiment
        news_terms = ["news", "sentiment", "coverage", "article", "headline"]
        if any(term in query_lower for term in news_terms):
            return QueryType.NEWS_SENTIMENT

        # Check for regulatory terms
        regulatory_terms = ["regulation", "compliance", "sec", "filing", "legal"]
        if any(term in query_lower for term in regulatory_terms):
            return QueryType.REGULATORY_COMPLIANCE

        # Check for company research
        research_terms = ["research", "analysis", "report", "fundamental", "technical"]
        if any(term in query_lower for term in research_terms):
            return QueryType.COMPANY_RESEARCH

        # Check for market analysis
        market_terms = ["market", "sector", "industry", "trend", "outlook"]
        if any(term in query_lower for term in market_terms):
            return QueryType.MARKET_ANALYSIS

        # Check for comparative analysis
        comparative_terms = ["compare", "versus", "vs", "difference", "better than"]
        if any(term in query_lower for term in comparative_terms):
            return QueryType.COMPARATIVE_ANALYSIS

        # Check for forecast/prediction
        forecast_terms = ["forecast", "prediction", "outlook", "expect", "project"]
        if any(term in query_lower for term in forecast_terms):
            return QueryType.FORECAST_PREDICTION

        # Check for risk assessment
        risk_terms = ["risk", "volatility", "uncertainty", "exposure"]
        if any(term in query_lower for term in risk_terms):
            return QueryType.RISK_ASSESSMENT

        # Check for investment recommendation
        investment_terms = [
            "invest",
            "buy",
            "sell",
            "hold",
            "recommend",
            "target price",
        ]
        if any(term in query_lower for term in investment_terms):
            return QueryType.INVESTMENT_RECOMMENDATION

        # Default to company research
        return QueryType.COMPANY_RESEARCH

    def _generate_sub_queries(
        self,
        query: str,
        query_type: QueryType,
        entities: List[str],
        time_periods: List[Dict[str, datetime]],
    ) -> List[Dict[str, Any]]:
        """Generate sub-queries based on query type"""
        sub_queries = []

        if query_type == QueryType.EARNINGS_ANALYSIS:
            for entity in entities:
                for period in time_periods:
                    sub_queries.append(
                        {
                            "type": "earnings_query",
                            "entity": entity,
                            "time_period": period,
                            "metrics": ["revenue", "eps", "net_income", "guidance"],
                            "priority": 1,
                            "timeout": 30,
                            "expected_output": "earnings_analysis",
                        }
                    )

        elif query_type == QueryType.FINANCIAL_METRICS:
            for entity in entities:
                sub_queries.append(
                    {
                        "type": "financial_metrics_query",
                        "entity": entity,
                        "metrics": self._extract_metric_names(query),
                        "time_periods": time_periods,
                        "priority": 2,
                        "timeout": 25,
                        "expected_output": "financial_metrics",
                    }
                )

        elif query_type == QueryType.NEWS_SENTIMENT:
            for entity in entities:
                sub_queries.append(
                    {
                        "type": "news_sentiment_query",
                        "entity": entity,
                        "time_period": time_periods[0] if time_periods else None,
                        "sentiment_analysis": True,
                        "topic_extraction": True,
                        "priority": 3,
                        "timeout": 20,
                        "expected_output": "news_sentiment",
                    }
                )

        elif query_type == QueryType.REGULATORY_COMPLIANCE:
            for entity in entities:
                sub_queries.append(
                    {
                        "type": "regulatory_query",
                        "entity": entity,
                        "document_types": ["SEC_FILING", "REGULATORY_DOCUMENT"],
                        "priority": 2,
                        "timeout": 40,
                        "expected_output": "regulatory_analysis",
                    }
                )

        elif query_type == QueryType.COMPANY_RESEARCH:
            for entity in entities:
                sub_queries.extend(
                    [
                        {
                            "type": "company_overview",
                            "entity": entity,
                            "priority": 1,
                            "timeout": 20,
                            "expected_output": "company_overview",
                        },
                        {
                            "type": "business_model",
                            "entity": entity,
                            "priority": 2,
                            "timeout": 25,
                            "expected_output": "business_model",
                        },
                        {
                            "type": "competitive_position",
                            "entity": entity,
                            "priority": 3,
                            "timeout": 30,
                            "expected_output": "competitive_analysis",
                        },
                    ]
                )

        elif query_type == QueryType.MARKET_ANALYSIS:
            sub_queries.append(
                {
                    "type": "market_overview",
                    "sectors": entities if entities else ["technology", "financials"],
                    "time_period": time_periods[0] if time_periods else None,
                    "priority": 1,
                    "timeout": 35,
                    "expected_output": "market_analysis",
                }
            )

        elif query_type == QueryType.COMPARATIVE_ANALYSIS:
            if len(entities) >= 2:
                sub_queries.append(
                    {
                        "type": "comparative_analysis",
                        "entities": entities[:2],  # Compare first two entities
                        "comparison_dimensions": [
                            "financial_metrics",
                            "growth",
                            "valuation",
                        ],
                        "time_period": time_periods[0] if time_periods else None,
                        "priority": 1,
                        "timeout": 45,
                        "expected_output": "comparative_analysis",
                    }
                )

        # Add context from original query
        for sub_query in sub_queries:
            sub_query["context"] = query

        return sub_queries

    def _extract_required_metrics(self, query: str) -> List[str]:
        """Extract required financial metrics from query"""
        metrics = []

        # Map query terms to financial metrics
        metric_mapping = {
            "revenue": ["revenue", "sales", "top line"],
            "eps": ["eps", "earnings per share"],
            "profit": ["profit", "net income", "bottom line"],
            "margin": ["margin", "profit margin"],
            "growth": ["growth", "increase", "decrease", "change"],
            "pe": ["pe ratio", "price to earnings"],
            "roe": ["roe", "return on equity"],
            "roa": ["roa", "return on assets"],
            "debt": ["debt", "leverage"],
            "cash": ["cash", "liquidity"],
        }

        query_lower = query.lower()
        for metric, terms in metric_mapping.items():
            if any(term in query_lower for term in terms):
                metrics.append(metric)

        return list(set(metrics))

    def _determine_agent_for_subquery(self, sub_query: Dict[str, Any]) -> str:
        """Determine which agent should handle a sub-query"""
        query_type = sub_query.get("type", "")

        if "earnings" in query_type:
            return "earnings_agent"
        elif "financial_metrics" in query_type:
            return "sec_agent"  # SEC filings contain detailed financials
        elif "news" in query_type:
            return "news_agent"
        elif "regulatory" in query_type:
            return "regulatory_agent"
        elif "company_overview" in query_type or "business_model" in query_type:
            return "presentation_agent"  # Company presentations
        elif "competitive" in query_type:
            return "research_agent"  # Research reports
        elif "market" in query_type:
            return "research_agent"  # Market analysis
        elif "comparative" in query_type:
            # Comparative analysis needs multiple agents
            return "research_agent"
        else:
            return "research_agent"  # Default

    def _get_agent_id_for_type(self, agent_type: str) -> str:
        """Get agent ID for agent type"""
        mapping = {
            "earnings_agent": "earnings_agent",
            "sec_agent": "sec_agent",
            "news_agent": "news_agent",
            "regulatory_agent": "regulatory_agent",
            "presentation_agent": "presentation_agent",
            "research_agent": "research_agent",
        }
        return mapping.get(agent_type, "research_agent")

    def _determine_execution_order(
        self, decomposition: QueryDecomposition, assignments: List[AgentAssignment]
    ) -> Tuple[List[str], List[Tuple[str, str]]]:
        """Determine execution order and dependencies"""

        # Simple dependency logic:
        # 1. Earnings and SEC data first (foundational)
        # 2. News and regulatory data next
        # 3. Company presentations and research reports last (synthesis)

        agent_priority = {
            "earnings_agent": 1,
            "sec_agent": 1,
            "news_agent": 2,
            "regulatory_agent": 2,
            "presentation_agent": 3,
            "research_agent": 3,
        }

        # Sort agents by priority
        sorted_agents = sorted(
            set(a.agent_id for a in assignments),
            key=lambda x: agent_priority.get(x, 99),
        )

        # Create dependencies: higher priority agents don't depend on lower priority
        dependencies = []
        for i, agent1 in enumerate(sorted_agents):
            for agent2 in sorted_agents[i + 1 :]:
                if agent_priority.get(agent1, 99) < agent_priority.get(agent2, 99):
                    dependencies.append((agent2, agent1))  # agent2 depends on agent1

        return sorted_agents, dependencies

    def _prepare_agent_inputs(
        self, assignment: AgentAssignment, previous_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Prepare inputs for an agent"""
        inputs = {
            "query_component": assignment.query_component,
            "context": assignment.query_component.get("context", ""),
        }

        # Add results from dependent agents
        for agent_id, result in previous_results.items():
            if result.get("success", False):
                inputs[f"previous_result_{agent_id}"] = result

        return inputs

    def _calculate_decomposition_confidence(
        self, query: str, entities: List[str], sub_queries: List[Dict[str, Any]]
    ) -> float:
        """Calculate confidence in query decomposition"""

        confidence_factors = []

        # Factor 1: Entity extraction
        if entities:
            confidence_factors.append(0.3)
        else:
            confidence_factors.append(0.1)

        # Factor 2: Number of sub-queries (appropriate complexity)
        optimal_subqueries = 3
        subquery_count = len(sub_queries)
        if 1 <= subquery_count <= 5:
            subquery_factor = (
                1.0 - abs(subquery_count - optimal_subqueries) / optimal_subqueries
            )
            confidence_factors.append(subquery_factor * 0.3)
        else:
            confidence_factors.append(0.1)

        # Factor 3: Query specificity
        query_length = len(query.split())
        if query_length >= 5:
            confidence_factors.append(0.4)
        elif query_length >= 3:
            confidence_factors.append(0.2)
        else:
            confidence_factors.append(0.1)

        return sum(confidence_factors) / len(confidence_factors)

    def _generate_cache_key(self, query: str, context: Optional[Dict[str, Any]]) -> str:
        """Generate cache key for query"""
        import hashlib

        cache_data = {"query": query, "context": context or {}}

        cache_str = json.dumps(cache_data, sort_keys=True)
        return hashlib.sha256(cache_str.encode()).hexdigest()[:16]

    def _get_cached_result(self, cache_key: str) -> Optional[QueryExecutionResult]:
        """Get cached result if available and not expired"""
        if cache_key in self.query_cache:
            result = self.query_cache[cache_key]

            # Check if cache is still valid
            cache_age = datetime.now() - result.timestamp
            if cache_age < self.cache_ttl:
                return result
            else:
                # Remove expired cache
                del self.query_cache[cache_key]

        return None

    def _cache_result(self, cache_key: str, result: QueryExecutionResult):
        """Cache query result"""
        # Limit cache size
        if len(self.query_cache) >= 1000:
            # Remove oldest entry
            oldest_key = min(
                self.query_cache.keys(), key=lambda k: self.query_cache[k].timestamp
            )
            del self.query_cache[oldest_key]

        self.query_cache[cache_key] = result

    def _update_metrics(
        self, execution_time: timedelta, decomposition: QueryDecomposition
    ):
        """Update performance metrics"""

        # Update average execution time
        current_avg = self.metrics["avg_execution_time"]
        total_queries = self.metrics["total_queries"]

        self.metrics["avg_execution_time"] = (
            current_avg * (total_queries - 1) + execution_time
        ) / total_queries

    def _load_query_patterns(self) -> Dict[str, Any]:
        """Load query patterns for decomposition"""
        # In production, this would load from a configuration file
        return {
            "earnings_analysis": {
                "patterns": [
                    r"earnings of (\w+)",
                    r"(\w+) earnings report",
                    r"Q\d earnings for (\w+)",
                ],
                "agents": ["earnings_agent", "sec_agent"],
            },
            "financial_metrics": {
                "patterns": [
                    r"(\w+) (revenue|profit|margin|ratio)",
                    r"financial metrics of (\w+)",
                ],
                "agents": ["sec_agent", "research_agent"],
            },
        }

    def _extract_metric_names(self, query: str) -> List[str]:
        """Extract specific metric names from query"""
        metrics = []

        metric_patterns = {
            "revenue": r"revenue|sales",
            "eps": r"eps|earnings per share",
            "profit": r"profit|net income",
            "margin": r"margin",
            "growth": r"growth|yoy|year over year",
            "pe_ratio": r"pe ratio|price to earnings",
            "roe": r"roe|return on equity",
            "roa": r"roa|return on assets",
        }

        query_lower = query.lower()
        for metric, pattern in metric_patterns.items():
            if re.search(pattern, query_lower):
                metrics.append(metric)

        return metrics

    def get_orchestrator_state(self) -> Dict[str, Any]:
        """Get current orchestrator state"""
        return {
            "total_agents": len(self.agents),
            "cache_size": len(self.query_cache),
            "metrics": {
                **self.metrics,
                "avg_execution_time_seconds": self.metrics[
                    "avg_execution_time"
                ].total_seconds(),
                "cache_hit_rate": (
                    self.metrics["cached_queries"] / self.metrics["total_queries"]
                    if self.metrics["total_queries"] > 0
                    else 0
                ),
            },
            "agent_status": {agent_id: "active" for agent_id in self.agents.keys()},
            "collection_manager_stats": {
                "total_collections": len(self.collection_manager.collections),
                "collections": list(self.collection_manager.collections.keys()),
            },
            "timestamp": datetime.now().isoformat(),
        }
