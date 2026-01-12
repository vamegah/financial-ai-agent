# projects/04_agentic_alpha/src/multi_agent_rag/synthesis_engine.py
"""
Synthesis engine for combining results from multiple RAG agents
Creates coherent, comprehensive answers from disparate sources
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import re
import numpy as np
from collections import defaultdict

from .query_orchestrator import QueryType, QueryDecomposition
from ..core.trading_framework import MarketData


class SynthesisMethod(str, Enum):
    """Methods for synthesizing results"""

    SUMMARIZATION = "summarization"
    INTEGRATION = "integration"
    COMPARISON = "comparison"
    CONTRAST = "contrast"
    EXTRAPOLATION = "extrapolation"
    INFERENCE = "inference"
    VALIDATION = "validation"


class SynthesisComponent(BaseModel):
    """Component of synthesized result"""

    component_type: str
    content: str
    source_agents: List[str]
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    contradictions: List[Dict[str, Any]] = Field(default_factory=list)


class SynthesizedResult(BaseModel):
    """Complete synthesized result"""

    query: str
    query_type: QueryType
    synthesis_method: SynthesisMethod
    components: List[SynthesisComponent]
    overall_analysis: str
    key_findings: List[str]
    recommendations: List[str]
    confidence_score: float = Field(ge=0.0, le=1.0)
    data_sources: List[str]
    contradictions_resolved: List[Dict[str, Any]] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.now)


class EvidenceQuality(BaseModel):
    """Quality assessment of evidence"""

    relevance: float = Field(ge=0.0, le=1.0)
    recency: float = Field(ge=0.0, le=1.0)
    source_credibility: float = Field(ge=0.0, le=1.0)
    consistency: float = Field(ge=0.0, le=1.0)
    completeness: float = Field(ge=0.0, le=1.0)
    overall_quality: float = Field(ge=0.0, le=1.0)


class SynthesisEngine:
    """
    Engine for synthesizing results from multiple RAG agents
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Synthesis templates
        self.templates = self._load_templates()

        # Quality assessment weights
        self.quality_weights = config.get(
            "quality_weights",
            {
                "relevance": 0.3,
                "recency": 0.2,
                "source_credibility": 0.2,
                "consistency": 0.15,
                "completeness": 0.15,
            },
        )

        # Source credibility scores
        self.source_credibility = config.get(
            "source_credibility",
            {
                "sec_edgar": 0.95,
                "bloomberg": 0.9,
                "reuters": 0.9,
                "financial_times": 0.85,
                "wall_street_journal": 0.85,
                "company_website": 0.8,
                "investor_relations": 0.85,
                "federal_reserve": 0.95,
                "imf": 0.9,
                "world_bank": 0.9,
            },
        )

        # Performance metrics
        self.metrics = {
            "total_syntheses": 0,
            "synthesis_time": timedelta(0),
            "avg_confidence": 0.0,
            "method_usage": {method.value: 0 for method in SynthesisMethod},
            "quality_scores": [],
        }

        # Cache for similar syntheses
        self.synthesis_cache: Dict[str, SynthesizedResult] = {}

    async def synthesize_results(
        self,
        query: str,
        decomposition: QueryDecomposition,
        agent_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Synthesize results from multiple agents into coherent answer
        """
        start_time = datetime.now()

        try:
            # Step 1: Extract and organize evidence
            evidence_by_topic = await self._organize_evidence(agent_results)

            # Step 2: Assess evidence quality
            quality_assessments = await self._assess_evidence_quality(evidence_by_topic)

            # Step 3: Detect and resolve contradictions
            contradictions = await self._detect_contradictions(evidence_by_topic)
            resolved_contradictions = await self._resolve_contradictions(contradictions)

            # Step 4: Determine synthesis method
            synthesis_method = self._determine_synthesis_method(
                decomposition, evidence_by_topic, contradictions
            )

            # Step 5: Create synthesis components
            components = await self._create_synthesis_components(
                decomposition, evidence_by_topic, quality_assessments
            )

            # Step 6: Generate overall analysis
            overall_analysis = await self._generate_overall_analysis(
                query, decomposition, components, synthesis_method
            )

            # Step 7: Extract key findings and recommendations
            key_findings = self._extract_key_findings(components, overall_analysis)
            recommendations = self._generate_recommendations(
                decomposition, components, overall_analysis
            )

            # Step 8: Calculate confidence score
            confidence_score = self._calculate_confidence_score(
                quality_assessments, contradictions, components
            )

            # Step 9: Identify data sources
            data_sources = self._identify_data_sources(agent_results)

            # Step 10: Identify limitations
            limitations = self._identify_limitations(evidence_by_topic, contradictions)

            execution_time = datetime.now() - start_time

            # Create synthesized result
            synthesized_result = SynthesizedResult(
                query=query,
                query_type=decomposition.query_type,
                synthesis_method=synthesis_method,
                components=components,
                overall_analysis=overall_analysis,
                key_findings=key_findings,
                recommendations=recommendations,
                confidence_score=confidence_score,
                data_sources=data_sources,
                contradictions_resolved=resolved_contradictions,
                limitations=limitations,
            )

            # Update metrics
            self._update_metrics(execution_time, confidence_score, synthesis_method)

            return synthesized_result.dict()

        except Exception as e:
            execution_time = datetime.now() - start_time

            # Return error result
            return {
                "query": query,
                "error": f"Synthesis failed: {str(e)}",
                "execution_time": execution_time.total_seconds(),
                "confidence_score": 0.0,
                "timestamp": datetime.now().isoformat(),
            }

    async def synthesize_with_context(
        self,
        query: str,
        decomposition: QueryDecomposition,
        agent_results: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Synthesize results with additional context
        """
        # Merge context into agent results
        enhanced_results = {**agent_results, "context": context}

        # Perform synthesis
        result = await self.synthesize_results(query, decomposition, enhanced_results)

        # Add context metadata
        if isinstance(result, dict):
            result["context_used"] = {
                "context_type": context.get("type", "unknown"),
                "context_relevance": self._assess_context_relevance(
                    context, decomposition
                ),
            }

        return result

    async def refine_synthesis(
        self, original_synthesis: Dict[str, Any], feedback: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Refine synthesis based on feedback
        """
        try:
            # Extract feedback components
            corrections = feedback.get("corrections", [])
            additional_info = feedback.get("additional_info", {})
            clarification = feedback.get("clarification", "")

            # Parse original synthesis
            original_query = original_synthesis.get("query", "")
            original_components = original_synthesis.get("components", [])

            # Apply corrections
            corrected_components = await self._apply_corrections(
                original_components, corrections
            )

            # Incorporate additional information
            enhanced_components = await self._incorporate_additional_info(
                corrected_components, additional_info
            )

            # Regenerate analysis with clarification
            refined_analysis = await self._regenerate_analysis(
                original_synthesis, clarification, enhanced_components
            )

            # Update confidence score
            refined_confidence = self._adjust_confidence_score(
                original_synthesis.get("confidence_score", 0.5),
                corrections,
                additional_info,
            )

            # Create refined result
            refined_result = {
                **original_synthesis,
                "components": [
                    c.dict() if hasattr(c, "dict") else c for c in enhanced_components
                ],
                "overall_analysis": refined_analysis,
                "confidence_score": refined_confidence,
                "refinement_info": {
                    "original_confidence": original_synthesis.get(
                        "confidence_score", 0.5
                    ),
                    "corrections_applied": len(corrections),
                    "additional_info_incorporated": len(additional_info) > 0,
                    "feedback_used": True,
                },
                "refined_at": datetime.now().isoformat(),
            }

            return refined_result

        except Exception as e:
            return {
                "error": f"Refinement failed: {str(e)}",
                "original_synthesis": original_synthesis,
                "timestamp": datetime.now().isoformat(),
            }

    async def _organize_evidence(
        self, agent_results: Dict[str, Any]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Organize evidence by topic/theme"""
        evidence_by_topic = defaultdict(list)

        for agent_id, result in agent_results.items():
            if isinstance(result, dict) and result.get("success", False):
                evidence = result.get("evidence", [])
                analysis = result.get("analysis", {})

                # Extract topics from analysis
                topics = analysis.get("topics", ["general"])

                for topic in topics:
                    evidence_by_topic[topic].append(
                        {
                            "agent_id": agent_id,
                            "evidence": evidence,
                            "analysis": analysis,
                            "timestamp": result.get(
                                "timestamp", datetime.now().isoformat()
                            ),
                        }
                    )

        # Convert to regular dict
        return dict(evidence_by_topic)

    async def _assess_evidence_quality(
        self, evidence_by_topic: Dict[str, List[Dict[str, Any]]]
    ) -> Dict[str, EvidenceQuality]:
        """Assess quality of evidence for each topic"""
        quality_assessments = {}

        for topic, evidence_list in evidence_by_topic.items():
            if not evidence_list:
                continue

            # Calculate quality metrics
            relevance_scores = []
            recency_scores = []
            credibility_scores = []
            consistency_scores = []
            completeness_scores = []

            for evidence_item in evidence_list:
                # Relevance (simplified)
                relevance = self._calculate_relevance(evidence_item, topic)
                relevance_scores.append(relevance)

                # Recency
                recency = self._calculate_recency(evidence_item)
                recency_scores.append(recency)

                # Source credibility
                credibility = self._calculate_credibility(evidence_item)
                credibility_scores.append(credibility)

                # Consistency (will be calculated across all evidence)
                consistency_scores.append(0.5)  # Placeholder

            # Calculate consistency (agreement between sources)
            consistency = self._calculate_consistency(evidence_list)
            consistency_scores = [consistency] * len(evidence_list)

            # Calculate completeness (coverage of the topic)
            completeness = self._calculate_completeness(evidence_list, topic)
            completeness_scores = [completeness] * len(evidence_list)

            # Calculate weighted average for each metric
            avg_relevance = np.mean(relevance_scores) if relevance_scores else 0.5
            avg_recency = np.mean(recency_scores) if recency_scores else 0.5
            avg_credibility = np.mean(credibility_scores) if credibility_scores else 0.5
            avg_consistency = np.mean(consistency_scores) if consistency_scores else 0.5
            avg_completeness = (
                np.mean(completeness_scores) if completeness_scores else 0.5
            )

            # Calculate overall quality
            overall_quality = (
                avg_relevance * self.quality_weights["relevance"]
                + avg_recency * self.quality_weights["recency"]
                + avg_credibility * self.quality_weights["source_credibility"]
                + avg_consistency * self.quality_weights["consistency"]
                + avg_completeness * self.quality_weights["completeness"]
            )

            quality_assessments[topic] = EvidenceQuality(
                relevance=avg_relevance,
                recency=avg_recency,
                source_credibility=avg_credibility,
                consistency=avg_consistency,
                completeness=avg_completeness,
                overall_quality=overall_quality,
            )

        return quality_assessments

    async def _detect_contradictions(
        self, evidence_by_topic: Dict[str, List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        """Detect contradictions between evidence sources"""
        contradictions = []

        for topic, evidence_list in evidence_by_topic.items():
            if len(evidence_list) < 2:
                continue

            # Compare each pair of evidence sources
            for i in range(len(evidence_list)):
                for j in range(i + 1, len(evidence_list)):
                    evidence1 = evidence_list[i]
                    evidence2 = evidence_list[j]

                    # Check for contradictions in key metrics
                    contradictions_found = self._find_metric_contradictions(
                        evidence1, evidence2
                    )

                    if contradictions_found:
                        contradictions.append(
                            {
                                "topic": topic,
                                "source1": evidence1["agent_id"],
                                "source2": evidence2["agent_id"],
                                "contradictions": contradictions_found,
                                "severity": self._assess_contradiction_severity(
                                    contradictions_found
                                ),
                            }
                        )

        return contradictions

    async def _resolve_contradictions(
        self, contradictions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Resolve detected contradictions"""
        resolved = []

        for contradiction in contradictions:
            resolution = await self._resolve_single_contradiction(contradiction)
            resolved.append(
                {
                    **contradiction,
                    "resolution": resolution,
                    "resolved_at": datetime.now().isoformat(),
                }
            )

        return resolved

    def _determine_synthesis_method(
        self,
        decomposition: QueryDecomposition,
        evidence_by_topic: Dict[str, List[Dict[str, Any]]],
        contradictions: List[Dict[str, Any]],
    ) -> SynthesisMethod:
        """Determine appropriate synthesis method"""

        query_type = decomposition.query_type

        if query_type == QueryType.COMPARATIVE_ANALYSIS:
            return SynthesisMethod.COMPARISON

        elif query_type == QueryType.FORECAST_PREDICTION:
            return SynthesisMethod.EXTRAPOLATION

        elif contradictions:
            return SynthesisMethod.CONTRAST

        elif len(evidence_by_topic) > 3:
            return SynthesisMethod.INTEGRATION

        elif query_type == QueryType.RISK_ASSESSMENT:
            return SynthesisMethod.VALIDATION

        else:
            return SynthesisMethod.SUMMARIZATION

    async def _create_synthesis_components(
        self,
        decomposition: QueryDecomposition,
        evidence_by_topic: Dict[str, List[Dict[str, Any]]],
        quality_assessments: Dict[str, EvidenceQuality],
    ) -> List[SynthesisComponent]:
        """Create synthesis components from organized evidence"""
        components = []

        for topic, evidence_list in evidence_by_topic.items():
            if not evidence_list:
                continue

            quality = quality_assessments.get(topic)

            # Extract content from evidence
            content = await self._extract_component_content(
                topic, evidence_list, decomposition
            )

            # Identify source agents
            source_agents = list(set([e["agent_id"] for e in evidence_list]))

            # Gather supporting evidence
            supporting_evidence = []
            for evidence_item in evidence_list:
                supporting_evidence.append(
                    {
                        "agent": evidence_item["agent_id"],
                        "key_points": evidence_item.get("analysis", {}).get(
                            "key_points", []
                        ),
                        "confidence": evidence_item.get("analysis", {}).get(
                            "confidence", 0.5
                        ),
                    }
                )

            # Create component
            component = SynthesisComponent(
                component_type=topic,
                content=content,
                source_agents=source_agents,
                confidence=quality.overall_quality if quality else 0.5,
                supporting_evidence=supporting_evidence,
            )

            components.append(component)

        # Sort components by confidence
        components.sort(key=lambda x: x.confidence, reverse=True)

        return components

    async def _generate_overall_analysis(
        self,
        query: str,
        decomposition: QueryDecomposition,
        components: List[SynthesisComponent],
        method: SynthesisMethod,
    ) -> str:
        """Generate overall analysis from components"""

        # Select template based on query type and method
        template = self._select_template(decomposition.query_type, method)

        # Prepare data for template
        template_data = {
            "query": query,
            "query_type": decomposition.query_type.value,
            "components": components,
            "entities": decomposition.entities,
            "time_periods": decomposition.time_periods,
            "timestamp": datetime.now().isoformat(),
        }

        # Fill template
        analysis = self._fill_template(template, template_data)

        return analysis

    def _extract_key_findings(
        self, components: List[SynthesisComponent], overall_analysis: str
    ) -> List[str]:
        """Extract key findings from components and analysis"""
        key_findings = []

        # Extract from high-confidence components
        high_confidence_components = [c for c in components if c.confidence >= 0.7]

        for component in high_confidence_components[:3]:  # Top 3 components
            # Extract key sentences from component content
            sentences = re.split(r"[.!?]+", component.content)
            key_sentences = [s.strip() for s in sentences if len(s.split()) >= 5]

            if key_sentences:
                key_findings.append(f"{component.component_type}: {key_sentences[0]}")

        # Add analysis summary
        analysis_sentences = re.split(r"[.!?]+", overall_analysis)
        if analysis_sentences:
            key_findings.append(f"Overall: {analysis_sentences[0]}")

        return key_findings[:5]  # Limit to 5 key findings

    def _generate_recommendations(
        self,
        decomposition: QueryDecomposition,
        components: List[SynthesisComponent],
        overall_analysis: str,
    ) -> List[str]:
        """Generate recommendations based on synthesis"""

        recommendations = []
        query_type = decomposition.query_type

        # Generate recommendations based on query type
        if query_type == QueryType.INVESTMENT_RECOMMENDATION:
            recommendations = self._generate_investment_recommendations(components)

        elif query_type == QueryType.RISK_ASSESSMENT:
            recommendations = self._generate_risk_recommendations(components)

        elif query_type == QueryType.COMPANY_RESEARCH:
            recommendations = self._generate_research_recommendations(components)

        else:
            # Default recommendations
            recommendations = [
                "Consider additional research on conflicting data points",
                "Monitor key metrics mentioned in the analysis",
                "Review recent developments for updated information",
            ]

        return recommendations

    def _calculate_confidence_score(
        self,
        quality_assessments: Dict[str, EvidenceQuality],
        contradictions: List[Dict[str, Any]],
        components: List[SynthesisComponent],
    ) -> float:
        """Calculate overall confidence score"""

        if not quality_assessments:
            return 0.5

        # Base confidence from quality assessments
        quality_scores = [q.overall_quality for q in quality_assessments.values()]
        base_confidence = np.mean(quality_scores) if quality_scores else 0.5

        # Adjust for contradictions
        contradiction_penalty = 0.0
        for contradiction in contradictions:
            severity = contradiction.get("severity", "low")
            if severity == "high":
                contradiction_penalty += 0.2
            elif severity == "medium":
                contradiction_penalty += 0.1
            else:
                contradiction_penalty += 0.05

        # Adjust for component confidence
        component_confidences = [c.confidence for c in components]
        component_confidence = (
            np.mean(component_confidences) if component_confidences else 0.5
        )

        # Calculate final confidence
        final_confidence = (
            base_confidence * 0.4
            + component_confidence * 0.4
            - contradiction_penalty * 0.2
        )

        # Ensure within bounds
        return max(0.0, min(1.0, final_confidence))

    def _identify_data_sources(self, agent_results: Dict[str, Any]) -> List[str]:
        """Identify data sources used in synthesis"""
        sources = set()

        for agent_id, result in agent_results.items():
            if isinstance(result, dict) and result.get("success", False):
                evidence_sources = result.get("sources", [])
                sources.update(evidence_sources)

        return list(sources)

    def _identify_limitations(
        self,
        evidence_by_topic: Dict[str, List[Dict[str, Any]]],
        contradictions: List[Dict[str, Any]],
    ) -> List[str]:
        """Identify limitations of the synthesis"""
        limitations = []

        # Check for limited evidence
        for topic, evidence_list in evidence_by_topic.items():
            if len(evidence_list) < 2:
                limitations.append(f"Limited evidence for {topic}")

        # Check for contradictions
        if contradictions:
            high_severity = [c for c in contradictions if c.get("severity") == "high"]
            if high_severity:
                limitations.append("Significant contradictions between data sources")

        # Check for recency
        current_time = datetime.now()
        for topic, evidence_list in evidence_by_topic.items():
            for evidence in evidence_list:
                timestamp_str = evidence.get("timestamp")
                if timestamp_str:
                    try:
                        timestamp = datetime.fromisoformat(
                            timestamp_str.replace("Z", "+00:00")
                        )
                        age_days = (current_time - timestamp).days
                        if age_days > 365:  # Older than 1 year
                            limitations.append(
                                f"Some data for {topic} is over 1 year old"
                            )
                            break
                    except:
                        pass

        # Default limitations
        if not limitations:
            limitations = [
                "Analysis based on available public information",
                "Market conditions may change rapidly",
            ]

        return limitations[:3]  # Limit to 3 limitations

    def _calculate_relevance(self, evidence_item: Dict[str, Any], topic: str) -> float:
        """Calculate relevance of evidence to topic"""
        # Simplified relevance calculation
        analysis = evidence_item.get("analysis", {})
        evidence_topics = analysis.get("topics", [])

        if topic in evidence_topics:
            return 0.9
        elif any(t in evidence_topics for t in ["general", "overview"]):
            return 0.6
        else:
            return 0.3

    def _calculate_recency(self, evidence_item: Dict[str, Any]) -> float:
        """Calculate recency of evidence"""
        timestamp_str = evidence_item.get("timestamp")
        if not timestamp_str:
            return 0.5

        try:
            timestamp = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
            current_time = datetime.now()
            age_days = (current_time - timestamp).days

            # Convert to score (0-1), newer is better
            if age_days <= 7:
                return 1.0
            elif age_days <= 30:
                return 0.8
            elif age_days <= 90:
                return 0.6
            elif age_days <= 365:
                return 0.4
            else:
                return 0.2
        except:
            return 0.5

    def _calculate_credibility(self, evidence_item: Dict[str, Any]) -> float:
        """Calculate source credibility"""
        agent_id = evidence_item.get("agent_id", "")

        # Map agent to typical sources
        agent_sources = {
            "earnings_agent": ["sec_edgar", "company_website"],
            "sec_agent": ["sec_edgar"],
            "news_agent": [
                "bloomberg",
                "reuters",
                "financial_times",
                "wall_street_journal",
            ],
            "research_agent": ["bloomberg", "reuters"],
            "presentation_agent": ["investor_relations", "company_website"],
            "regulatory_agent": ["federal_reserve", "imf", "world_bank"],
        }

        sources = agent_sources.get(agent_id, ["unknown"])
        credibility_scores = [self.source_credibility.get(s, 0.5) for s in sources]

        return np.mean(credibility_scores) if credibility_scores else 0.5

    def _calculate_consistency(self, evidence_list: List[Dict[str, Any]]) -> float:
        """Calculate consistency between evidence sources"""
        if len(evidence_list) < 2:
            return 1.0

        # Extract key metrics from each evidence source
        all_metrics = []
        for evidence in evidence_list:
            analysis = evidence.get("analysis", {})
            metrics = analysis.get("key_metrics", {})
            all_metrics.append(metrics)

        # Compare metrics (simplified)
        agreements = 0
        comparisons = 0

        for i in range(len(all_metrics)):
            for j in range(i + 1, len(all_metrics)):
                metrics1 = all_metrics[i]
                metrics2 = all_metrics[j]

                for key in set(metrics1.keys()) & set(metrics2.keys()):
                    val1 = metrics1[key]
                    val2 = metrics2[key]

                    if isinstance(val1, (int, float)) and isinstance(
                        val2, (int, float)
                    ):
                        # Numeric comparison (within 10%)
                        if abs(val1 - val2) / max(abs(val1), abs(val2), 1) <= 0.1:
                            agreements += 1
                        comparisons += 1

        if comparisons == 0:
            return 0.5

        return agreements / comparisons

    def _calculate_completeness(
        self, evidence_list: List[Dict[str, Any]], topic: str
    ) -> float:
        """Calculate completeness of evidence for a topic"""
        # Define expected aspects for each topic type
        expected_aspects = {
            "financial_metrics": ["revenue", "profit", "growth", "margins", "ratios"],
            "earnings": ["revenue", "eps", "guidance", "margins", "outlook"],
            "news": ["sentiment", "key_events", "market_reaction", "analyst_views"],
            "regulatory": ["compliance", "risks", "requirements", "changes"],
        }

        # Find matching aspects
        aspects_found = set()
        for evidence in evidence_list:
            analysis = evidence.get("analysis", {})
            topics = analysis.get("topics", [])
            key_points = analysis.get("key_points", [])

            # Check for aspect coverage
            for aspect in expected_aspects.get(topic, []):
                if any(aspect in point.lower() for point in key_points):
                    aspects_found.add(aspect)

        expected = expected_aspects.get(topic, [])
        if not expected:
            return 0.5

        return len(aspects_found) / len(expected)

    def _find_metric_contradictions(
        self, evidence1: Dict[str, Any], evidence2: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Find contradictions in metrics between two evidence sources"""
        contradictions = []

        analysis1 = evidence1.get("analysis", {})
        analysis2 = evidence2.get("analysis", {})

        metrics1 = analysis1.get("key_metrics", {})
        metrics2 = analysis2.get("key_metrics", {})

        # Compare common metrics
        common_keys = set(metrics1.keys()) & set(metrics2.keys())

        for key in common_keys:
            val1 = metrics1[key]
            val2 = metrics2[key]

            if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                # Check for significant difference (>20%)
                if abs(val1 - val2) / max(abs(val1), abs(val2), 1) > 0.2:
                    contradictions.append(
                        {
                            "metric": key,
                            "value1": val1,
                            "value2": val2,
                            "difference_pct": abs(val1 - val2)
                            / max(abs(val1), abs(val2), 1),
                        }
                    )

        return contradictions

    def _assess_contradiction_severity(
        self, contradictions: List[Dict[str, Any]]
    ) -> str:
        """Assess severity of contradictions"""
        if not contradictions:
            return "none"

        # Calculate average difference
        avg_difference = np.mean([c.get("difference_pct", 0) for c in contradictions])

        if avg_difference > 0.5:
            return "high"
        elif avg_difference > 0.3:
            return "medium"
        else:
            return "low"

    async def _resolve_single_contradiction(
        self, contradiction: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Resolve a single contradiction"""

        resolution_methods = {
            "high": "prioritize_recent_data",
            "medium": "calculate_average",
            "low": "note_difference",
        }

        severity = contradiction.get("severity", "low")
        method = resolution_methods.get(severity, "note_difference")

        resolution = {
            "method": method,
            "explanation": self._generate_resolution_explanation(contradiction, method),
            "applied": True,
        }

        return resolution

    def _generate_resolution_explanation(
        self, contradiction: Dict[str, Any], method: str
    ) -> str:
        """Generate explanation for contradiction resolution"""

        explanations = {
            "prioritize_recent_data": "Prioritized more recent data source due to significant contradiction",
            "calculate_average": "Used average of conflicting values as compromise",
            "note_difference": "Noted difference between sources for user consideration",
        }

        return explanations.get(method, "Contradiction resolved using standard method")

    async def _extract_component_content(
        self,
        topic: str,
        evidence_list: List[Dict[str, Any]],
        decomposition: QueryDecomposition,
    ) -> str:
        """Extract content for a synthesis component"""

        # Combine evidence from multiple sources
        combined_content = []

        for evidence in evidence_list:
            analysis = evidence.get("analysis", {})
            summary = analysis.get("summary", "")
            key_points = analysis.get("key_points", [])

            if summary:
                combined_content.append(f"From {evidence['agent_id']}: {summary}")
            elif key_points:
                combined_content.append(
                    f"From {evidence['agent_id']}: {' '.join(key_points[:2])}"
                )

        if combined_content:
            content = " ".join(combined_content)
        else:
            content = f"Analysis of {topic} based on available evidence."

        # Add context from decomposition
        if decomposition.entities:
            entities_str = ", ".join(decomposition.entities)
            content = f"Regarding {entities_str}: {content}"

        return content

    def _select_template(self, query_type: QueryType, method: SynthesisMethod) -> str:
        """Select appropriate template for analysis"""

        templates = {
            (
                QueryType.EARNINGS_ANALYSIS,
                SynthesisMethod.SUMMARIZATION,
            ): "Based on earnings reports and financial statements from {entities}, the analysis shows...",
            (
                QueryType.COMPARATIVE_ANALYSIS,
                SynthesisMethod.COMPARISON,
            ): "Comparing {entities} reveals key differences in...",
            (
                QueryType.INVESTMENT_RECOMMENDATION,
                SynthesisMethod.INTEGRATION,
            ): "Integrating data from multiple sources suggests the following investment considerations...",
            (
                QueryType.RISK_ASSESSMENT,
                SynthesisMethod.VALIDATION,
            ): "Risk assessment validated across {data_sources_count} data sources indicates...",
            (
                QueryType.FORECAST_PREDICTION,
                SynthesisMethod.EXTRAPOLATION,
            ): "Extrapolating from historical data and current trends, the forecast suggests...",
        }

        return templates.get(
            (query_type, method),
            "Analysis of {query} based on available financial data from multiple sources.",
        )

    def _fill_template(self, template: str, data: Dict[str, Any]) -> str:
        """Fill template with data"""

        # Replace placeholders
        result = template
        for key, value in data.items():
            if isinstance(value, list):
                if key == "entities" and value:
                    result = result.replace(f"{{{key}}}", ", ".join(value))
                elif key == "components":
                    # Handle components specially
                    component_summaries = [c.content[:100] + "..." for c in value[:2]]
                    result = result.replace(
                        f"{{{key}}}", "; ".join(component_summaries)
                    )
            else:
                result = result.replace(f"{{{key}}}", str(value))

        # Remove any remaining placeholders
        result = re.sub(r"\{[^}]+\}", "", result)

        return result

    def _generate_investment_recommendations(
        self, components: List[SynthesisComponent]
    ) -> List[str]:
        """Generate investment recommendations"""
        recommendations = []

        # Analyze components for investment signals
        for component in components:
            if component.confidence >= 0.7:
                content_lower = component.content.lower()

                if any(
                    word in content_lower
                    for word in ["strong", "growth", "improving", "positive"]
                ):
                    recommendations.append(
                        f"Consider {component.component_type} for potential growth opportunities"
                    )
                elif any(
                    word in content_lower
                    for word in ["weak", "declining", "negative", "risk"]
                ):
                    recommendations.append(
                        f"Exercise caution regarding {component.component_type}"
                    )

        # Default recommendations
        if not recommendations:
            recommendations = [
                "Conduct further due diligence before making investment decisions",
                "Diversify across multiple opportunities to manage risk",
                "Monitor key performance indicators regularly",
            ]

        return recommendations[:3]

    def _generate_risk_recommendations(
        self, components: List[SynthesisComponent]
    ) -> List[str]:
        """Generate risk management recommendations"""
        recommendations = []

        for component in components:
            if (
                "risk" in component.component_type.lower()
                and component.confidence >= 0.6
            ):
                recommendations.append(
                    f"Address {component.component_type} concerns identified in analysis"
                )

        if not recommendations:
            recommendations = [
                "Implement regular risk assessment processes",
                "Establish risk mitigation strategies for identified concerns",
                "Monitor risk indicators continuously",
            ]

        return recommendations

    def _generate_research_recommendations(
        self, components: List[SynthesisComponent]
    ) -> List[str]:
        """Generate research recommendations"""
        recommendations = []

        # Identify areas needing more research
        low_confidence_components = [c for c in components if c.confidence < 0.6]

        for component in low_confidence_components[:2]:
            recommendations.append(
                f"Further research needed on {component.component_type}"
            )

        if not recommendations:
            recommendations = [
                "Continue monitoring company developments and market trends",
                "Validate findings with additional data sources",
                "Update analysis quarterly to incorporate new information",
            ]

        return recommendations

    def _assess_context_relevance(
        self, context: Dict[str, Any], decomposition: QueryDecomposition
    ) -> float:
        """Assess relevance of context to query"""
        # Simplified relevance assessment
        context_type = context.get("type", "")
        query_type = decomposition.query_type.value

        # Map context types to query types
        relevance_map = {
            "portfolio": ["investment_recommendation", "risk_assessment"],
            "market_data": ["market_analysis", "forecast_prediction"],
            "previous_analysis": ["comparative_analysis", "company_research"],
        }

        for ctx_type, relevant_queries in relevance_map.items():
            if context_type == ctx_type and query_type in relevant_queries:
                return 0.8

        return 0.3

    async def _apply_corrections(
        self, components: List[SynthesisComponent], corrections: List[Dict[str, Any]]
    ) -> List[SynthesisComponent]:
        """Apply corrections to synthesis components"""
        corrected_components = []

        for component in components:
            corrected_component = (
                component.copy() if hasattr(component, "copy") else component
            )

            # Find corrections for this component
            component_corrections = [
                c
                for c in corrections
                if c.get("component_type") == component.component_type
            ]

            for correction in component_corrections:
                # Apply correction
                if "content" in correction:
                    corrected_component.content = correction["content"]
                if "confidence" in correction:
                    corrected_component.confidence = correction["confidence"]

            corrected_components.append(corrected_component)

        return corrected_components

    async def _incorporate_additional_info(
        self, components: List[SynthesisComponent], additional_info: Dict[str, Any]
    ) -> List[SynthesisComponent]:
        """Incorporate additional information into components"""
        if not additional_info:
            return components

        enhanced_components = []

        for component in components:
            enhanced_component = (
                component.copy() if hasattr(component, "copy") else component
            )

            # Check if additional info is relevant to this component
            info_for_component = additional_info.get(component.component_type, {})

            if info_for_component:
                # Update content
                if "additional_details" in info_for_component:
                    enhanced_component.content += f" Additional details: {info_for_component['additional_details']}"

                # Update confidence if new info is credible
                if info_for_component.get("source_credibility", 0) > 0.7:
                    enhanced_component.confidence = min(
                        1.0, enhanced_component.confidence + 0.1
                    )

            enhanced_components.append(enhanced_component)

        return enhanced_components

    async def _regenerate_analysis(
        self,
        original_synthesis: Dict[str, Any],
        clarification: str,
        components: List[SynthesisComponent],
    ) -> str:
        """Regenerate analysis with clarification"""

        if not clarification:
            return original_synthesis.get("overall_analysis", "")

        # Create new analysis incorporating clarification
        original_analysis = original_synthesis.get("overall_analysis", "")
        clarification_prefix = (
            f"Clarification requested: {clarification}. Updated analysis: "
        )

        # Simple regeneration - in production would use LLM
        new_analysis = f"{clarification_prefix}{original_analysis}"

        # Truncate if too long
        if len(new_analysis) > 1000:
            new_analysis = new_analysis[:997] + "..."

        return new_analysis

    def _adjust_confidence_score(
        self,
        original_confidence: float,
        corrections: List[Dict[str, Any]],
        additional_info: Dict[str, Any],
    ) -> float:
        """Adjust confidence score based on corrections and additional info"""

        adjustment = 0.0

        # Adjust for corrections
        if corrections:
            # Corrections typically increase confidence if they fix errors
            adjustment += 0.1 * len(corrections)

        # Adjust for additional info
        if additional_info:
            # Additional credible information increases confidence
            adjustment += 0.05

        new_confidence = original_confidence + adjustment

        # Ensure within bounds
        return max(0.0, min(1.0, new_confidence))

    def _load_templates(self) -> Dict[str, str]:
        """Load synthesis templates"""
        # In production, these would be loaded from files
        return {
            "earnings_summary": """
Based on earnings reports and financial statements from {entities} for {time_periods}, 
the analysis shows: {components}. Key financial metrics indicate {key_findings}.
""",
            "comparative_analysis": """
Comparing {entities} reveals: {components}. The main differences are in {key_findings}.
Based on this comparison, {recommendations}.
""",
            "investment_recommendation": """
Integrating data from multiple sources suggests: {components}. 
Overall assessment: {overall_analysis}. Investment recommendations: {recommendations}.
""",
        }

    def _update_metrics(
        self,
        execution_time: timedelta,
        confidence_score: float,
        method: SynthesisMethod,
    ):
        """Update performance metrics"""
        self.metrics["total_syntheses"] += 1

        # Update average synthesis time
        current_avg = self.metrics["synthesis_time"]
        total = self.metrics["total_syntheses"]

        self.metrics["synthesis_time"] = (
            current_avg * (total - 1) + execution_time
        ) / total

        # Update average confidence
        current_avg_confidence = self.metrics["avg_confidence"]
        self.metrics["avg_confidence"] = (
            current_avg_confidence * (total - 1) + confidence_score
        ) / total

        # Update method usage
        self.metrics["method_usage"][method.value] += 1

        # Update quality scores
        self.metrics["quality_scores"].append(confidence_score)
        if len(self.metrics["quality_scores"]) > 100:
            self.metrics["quality_scores"].pop(0)

    def get_synthesis_engine_state(self) -> Dict[str, Any]:
        """Get current synthesis engine state"""
        return {
            "total_syntheses": self.metrics["total_syntheses"],
            "avg_synthesis_time_seconds": self.metrics[
                "synthesis_time"
            ].total_seconds(),
            "avg_confidence_score": self.metrics["avg_confidence"],
            "method_distribution": self.metrics["method_usage"],
            "recent_quality_scores": (
                self.metrics["quality_scores"][-10:]
                if self.metrics["quality_scores"]
                else []
            ),
            "cache_size": len(self.synthesis_cache),
            "source_credibility_scores": self.source_credibility,
            "timestamp": datetime.now().isoformat(),
        }
