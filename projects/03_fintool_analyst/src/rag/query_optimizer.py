# src/rag/query_optimizer.py
from typing import List, Dict, Any, Optional, Tuple
import re
from dataclasses import dataclass
from datetime import datetime
import asyncio

import openai
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser

from src.models.conversation_models import OptimizedQuery
from src.utils.data_processors import QueryProcessor


@dataclass
class QueryAnalysis:
    """Analysis of a query for optimization"""

    original_query: str
    query_type: str  # factual, analytical, comparative, predictive
    complexity: str  # simple, moderate, complex
    domains: List[str]  # financial domains involved
    entities: List[str]  # companies, people, products mentioned
    time_constraints: Optional[str] = None  # time period mentioned
    intent: Optional[str] = None  # user intent


class QueryOptimizer:
    """Optimize queries for better retrieval and analysis"""

    def __init__(self, llm_model: str = "gpt-4", temperature: float = 0.1):
        self.llm_model = llm_model
        self.temperature = temperature
        self.query_processor = QueryProcessor()

        # Define query types for classification
        self.query_types = {
            "factual": ["what is", "who is", "when did", "where is"],
            "analytical": ["analyze", "compare", "evaluate", "assess"],
            "predictive": ["predict", "forecast", "outlook", "trend"],
            "comparative": ["vs", "versus", "compared to", "difference between"],
            "procedural": ["how to", "steps to", "process for"],
            "opinion": ["opinion on", "thoughts about", "view on"],
        }

    async def analyze_query(self, query: str) -> QueryAnalysis:
        """Analyze query to understand its structure and intent"""

        # Clean and preprocess query
        cleaned_query = self.query_processor.clean_query(query)

        # Determine query type
        query_type = self._classify_query_type(cleaned_query)

        # Extract entities
        entities = self._extract_entities(cleaned_query)

        # Determine complexity
        complexity = self._assess_complexity(cleaned_query)

        # Extract domains
        domains = self._extract_domains(cleaned_query)

        # Extract time constraints
        time_constraints = self._extract_time_constraints(cleaned_query)

        # Determine intent using LLM
        intent = await self._determine_intent(cleaned_query)

        return QueryAnalysis(
            original_query=query,
            query_type=query_type,
            complexity=complexity,
            domains=domains,
            entities=entities,
            time_constraints=time_constraints,
            intent=intent,
        )

    async def optimize_query(
        self, query: str, context: Optional[Dict[str, Any]] = None
    ) -> OptimizedQuery:
        """Optimize query for better retrieval and analysis"""

        # Analyze original query
        analysis = await self.analyze_query(query)

        # Generate optimized versions
        optimized_versions = await self._generate_optimized_versions(
            query, analysis, context
        )

        # Select best query
        best_query = await self._select_best_query(
            original=query, optimized_versions=optimized_versions, analysis=analysis
        )

        return OptimizedQuery(
            original_query=query,
            optimized_query=best_query["query"],
            optimization_strategy=best_query["strategy"],
            confidence_score=best_query["confidence"],
            alternative_queries=optimized_versions,
            query_analysis=analysis.__dict__,
        )

    async def expand_query(
        self, query: str, expansion_method: str = "synonym"
    ) -> List[str]:
        """Expand query with related terms and synonyms"""

        expansions = []

        if expansion_method == "synonym":
            # Generate synonym expansions
            expansions = await self._generate_synonym_expansions(query)

        elif expansion_method == "related":
            # Generate related concept expansions
            expansions = await self._generate_related_expansions(query)

        elif expansion_method == "decomposition":
            # Decompose complex query into simpler ones
            expansions = await self._decompose_query(query)

        elif expansion_method == "hybrid":
            # Combine multiple expansion methods
            synonym_exps = await self._generate_synonym_expansions(query)
            related_exps = await self._generate_related_expansions(query)
            decompositions = await self._decompose_query(query)

            expansions = list(set(synonym_exps + related_exps + decompositions))

        return expansions[:10]  # Limit to 10 expansions

    async def reformulate_for_retrieval(
        self, query: str, retrieval_system: str = "vector"
    ) -> List[str]:
        """Reformulate query specifically for retrieval systems"""

        reformulations = []

        if retrieval_system == "vector":
            # For vector similarity, create query variations that capture semantics
            reformulations = await self._reformulate_for_vector_search(query)

        elif retrieval_system == "keyword":
            # For keyword search, extract key terms and create Boolean queries
            reformulations = await self._reformulate_for_keyword_search(query)

        elif retrieval_system == "hybrid":
            # For hybrid search, create both semantic and keyword variations
            vector_reforms = await self._reformulate_for_vector_search(query)
            keyword_reforms = await self._reformulate_for_keyword_search(query)
            reformulations = list(set(vector_reforms + keyword_reforms))

        return reformulations

    async def generate_sub_queries(
        self, query: str, max_subqueries: int = 5
    ) -> List[Dict[str, Any]]:
        """Generate sub-queries for complex queries"""

        # Use LLM to break down complex query
        prompt = f"""
        Break down this complex financial query into logical sub-queries:
        
        Original Query: {query}
        
        Generate {max_subqueries} sub-queries that, when answered, will help answer the original query.
        Each sub-query should be independent and answerable.
        
        Return as a list of sub-queries with their purpose.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a financial query analysis expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=500,
            )

            # Parse response (simplified - in production would use structured output)
            content = response.choices[0].message.content
            subqueries = self._parse_subqueries(content)

            return subqueries[:max_subqueries]

        except Exception as e:
            print(f"Error generating sub-queries: {e}")
            # Fallback: simple decomposition
            return self._simple_decomposition(query, max_subqueries)

    async def adjust_query_for_context(
        self, query: str, conversation_history: List[Dict[str, Any]]
    ) -> str:
        """Adjust query based on conversation context"""

        if not conversation_history:
            return query

        # Extract relevant context from history
        relevant_context = self._extract_relevant_context(query, conversation_history)

        if not relevant_context:
            return query

        # Create context-aware query
        context_str = " ".join(
            [msg["content"] for msg in relevant_context[-3:]]
        )  # Last 3 messages

        prompt = f"""
        Based on the conversation context, rewrite the query to be more specific and context-aware.
        
        Conversation Context:
        {context_str}
        
        Current Query: {query}
        
        Rewrite the query to incorporate relevant context from the conversation.
        Make it more precise while keeping the original intent.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": "You are a query refinement expert."},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=200,
            )

            return response.choices[0].message.content.strip()

        except Exception:
            return query

    async def evaluate_query_quality(self, query: str) -> Dict[str, float]:
        """Evaluate the quality of a query"""

        scores = {
            "clarity": 0.0,
            "specificity": 0.0,
            "complexity": 0.0,
            "answerability": 0.0,
            "financial_relevance": 0.0,
        }

        # Calculate basic scores
        scores["clarity"] = self._calculate_clarity_score(query)
        scores["specificity"] = self._calculate_specificity_score(query)
        scores["complexity"] = self._calculate_complexity_score(query)

        # Use LLM for more nuanced evaluation
        llm_scores = await self._evaluate_with_llm(query)
        scores.update(llm_scores)

        # Calculate overall quality score
        weights = {
            "clarity": 0.25,
            "specificity": 0.25,
            "answerability": 0.30,
            "financial_relevance": 0.20,
        }

        overall_score = sum(scores[k] * weights.get(k, 0) for k in weights)
        scores["overall_quality"] = overall_score

        return scores

    # Helper methods

    def _classify_query_type(self, query: str) -> str:
        """Classify query type based on patterns"""
        query_lower = query.lower()

        for qtype, patterns in self.query_types.items():
            for pattern in patterns:
                if pattern in query_lower:
                    return qtype

        # Default to analytical if no pattern matches
        return "analytical"

    def _extract_entities(self, query: str) -> List[str]:
        """Extract entities from query"""
        # Simple entity extraction - in production would use NER
        entities = []

        # Look for ticker symbols
        ticker_pattern = r"\b[A-Z]{1,5}\b"
        potential_tickers = re.findall(ticker_pattern, query)
        entities.extend([t for t in potential_tickers if len(t) >= 2])

        # Look for company names (simplified)
        company_keywords = ["inc", "corp", "ltd", "llc", "co", "group"]
        words = query.split()
        for i, word in enumerate(words):
            if word.lower() in company_keywords and i > 0:
                entities.append(words[i - 1])

        return list(set(entities))

    def _assess_complexity(self, query: str) -> str:
        """Assess query complexity"""
        word_count = len(query.split())
        has_multiple_entities = len(self._extract_entities(query)) > 1

        if word_count > 15 or has_multiple_entities:
            return "complex"
        elif word_count > 8:
            return "moderate"
        else:
            return "simple"

    def _extract_domains(self, query: str) -> List[str]:
        """Extract financial domains from query"""
        domains = []
        query_lower = query.lower()

        domain_keywords = {
            "investing": ["stock", "invest", "portfolio", "asset"],
            "banking": ["bank", "loan", "deposit", "interest rate"],
            "markets": ["market", "trading", "exchange", "volatility"],
            "economics": ["gdp", "inflation", "unemployment", "economy"],
            "accounting": ["revenue", "expense", "balance sheet", "income statement"],
            "risk": ["risk", "volatility", "var", "stress test"],
        }

        for domain, keywords in domain_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                domains.append(domain)

        return list(set(domains))

    def _extract_time_constraints(self, query: str) -> Optional[str]:
        """Extract time constraints from query"""
        time_patterns = {
            r"\b\d{4}\b": "year",  # Year
            r"Q[1-4]": "quarter",  # Quarter
            r"\b(last|next|this)\s+(year|month|quarter)\b": "relative",
            r"\b\d+\s+(days?|months?|years?)\b": "duration",
        }

        for pattern, time_type in time_patterns.items():
            if re.search(pattern, query, re.IGNORECASE):
                return time_type

        return None

    async def _determine_intent(self, query: str) -> str:
        """Determine user intent using LLM"""
        prompt = f"""
        Analyze this financial query and determine the user's primary intent:
        
        Query: {query}
        
        Choose from these intent categories:
        1. Information seeking - looking for facts or data
        2. Analysis request - seeking interpretation or analysis
        3. Comparison - comparing multiple entities
        4. Prediction - asking for future outlook
        5. Recommendation - seeking advice or suggestions
        6. Explanation - asking for clarification or explanation
        
        Return only the intent category name.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a financial intent analysis expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=50,
            )

            return response.choices[0].message.content.strip()

        except Exception:
            return "Information seeking"

    async def _generate_optimized_versions(
        self, query: str, analysis: QueryAnalysis, context: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """Generate optimized query versions"""

        optimized_versions = []

        # Version 1: Clarify ambiguous terms
        if analysis.complexity in ["complex", "moderate"]:
            clarified = await self._clarify_query(query, analysis)
            if clarified and clarified != query:
                optimized_versions.append(
                    {"query": clarified, "strategy": "clarification", "confidence": 0.8}
                )

        # Version 2: Add financial context
        if analysis.domains:
            contextualized = await self._add_financial_context(query, analysis.domains)
            optimized_versions.append(
                {
                    "query": contextualized,
                    "strategy": "contextualization",
                    "confidence": 0.7,
                }
            )

        # Version 3: Decompose if complex
        if analysis.complexity == "complex":
            decomposed = await self._decompose_complex_query(query)
            if decomposed:
                optimized_versions.append(
                    {
                        "query": decomposed,
                        "strategy": "decomposition",
                        "confidence": 0.9,
                    }
                )

        # Version 4: Add time context if missing
        if not analysis.time_constraints and "financial" in analysis.domains:
            time_context = await self._add_time_context(query)
            optimized_versions.append(
                {"query": time_context, "strategy": "time_context", "confidence": 0.6}
            )

        # Version 5: Simplify if too complex
        if analysis.complexity == "complex":
            simplified = await self._simplify_query(query)
            optimized_versions.append(
                {"query": simplified, "strategy": "simplification", "confidence": 0.7}
            )

        return optimized_versions

    async def _select_best_query(
        self,
        original: str,
        optimized_versions: List[Dict[str, Any]],
        analysis: QueryAnalysis,
    ) -> Dict[str, Any]:
        """Select the best optimized query"""

        if not optimized_versions:
            return {"query": original, "strategy": "original", "confidence": 0.5}

        # Score each version
        scored_versions = []
        for version in optimized_versions:
            quality_scores = await self.evaluate_query_quality(version["query"])
            version["quality_score"] = quality_scores["overall_quality"]
            scored_versions.append(version)

        # Sort by combined score (confidence * quality)
        scored_versions.sort(
            key=lambda x: x["confidence"] * x.get("quality_score", 0.5), reverse=True
        )

        return scored_versions[0]

    # Individual optimization strategies

    async def _clarify_query(self, query: str, analysis: QueryAnalysis) -> str:
        """Clarify ambiguous terms in query"""
        prompt = f"""
        Clarify this financial query by making ambiguous terms more specific:
        
        Original Query: {query}
        
        Query Analysis:
        - Type: {analysis.query_type}
        - Domains: {', '.join(analysis.domains)}
        - Entities: {', '.join(analysis.entities)}
        
        Make the query more precise while preserving the original intent.
        Focus on clarifying financial terms and concepts.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a financial query clarification expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=200,
            )

            return response.choices[0].message.content.strip()

        except Exception:
            return query

    async def _add_financial_context(self, query: str, domains: List[str]) -> str:
        """Add relevant financial context to query"""

        domain_context = {
            "investing": "investment perspective, risk-return analysis",
            "markets": "market conditions, liquidity, volatility",
            "economics": "macroeconomic context, policy implications",
            "accounting": "GAAP/IFRS standards, financial reporting",
        }

        relevant_context = []
        for domain in domains:
            if domain in domain_context:
                relevant_context.append(domain_context[domain])

        if not relevant_context:
            return query

        context_str = ", ".join(relevant_context)
        return f"{query} Consider {context_str}."

    async def _decompose_complex_query(self, query: str) -> str:
        """Decompose complex query into clearer components"""
        prompt = f"""
        This financial query is complex. Decompose it into a clearer, more structured query:
        
        Complex Query: {query}
        
        Create a reformulated query that breaks down the complexity while maintaining 
        all the important elements. Make it easier to understand and process.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a query decomposition expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=250,
            )

            return response.choices[0].message.content.strip()

        except Exception:
            return query

    async def _add_time_context(self, query: str) -> str:
        """Add appropriate time context to financial query"""
        prompt = f"""
        Add appropriate time context to this financial query:
        
        Query: {query}
        
        If the query doesn't specify a time period, add a reasonable default 
        (e.g., "in the last year", "recent", "current").
        Keep the addition minimal and natural.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You add appropriate time context to financial queries.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=150,
            )

            return response.choices[0].message.content.strip()

        except Exception:
            return query

    async def _simplify_query(self, query: str) -> str:
        """Simplify overly complex query"""
        prompt = f"""
        Simplify this complex financial query while preserving its core intent:
        
        Complex Query: {query}
        
        Make it more concise and easier to understand. Remove unnecessary complexity 
        but keep all essential information.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You simplify complex financial queries.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=200,
            )

            return response.choices[0].message.content.strip()

        except Exception:
            return query

    # Additional helper methods for the main methods

    async def _generate_synonym_expansions(self, query: str) -> List[str]:
        """Generate synonym-based expansions"""
        # Simplified - in production would use proper thesaurus
        synonym_map = {
            "profit": ["earnings", "income", "revenue"],
            "risk": ["volatility", "uncertainty", "exposure"],
            "growth": ["expansion", "increase", "rise"],
            "analysis": ["evaluation", "assessment", "examination"],
        }

        expansions = [query]
        words = query.lower().split()

        for i, word in enumerate(words):
            if word in synonym_map:
                for synonym in synonym_map[word]:
                    new_words = words.copy()
                    new_words[i] = synonym
                    expansions.append(" ".join(new_words))

        return list(set(expansions))

    async def _generate_related_expansions(self, query: str) -> List[str]:
        """Generate related concept expansions"""
        prompt = f"""
        Generate related concepts and terms for this financial query:
        
        Query: {query}
        
        List 5-10 related financial concepts, terms, or aspects that could help 
        retrieve more relevant information. Return as a comma-separated list.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You generate related financial concepts.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=150,
            )

            content = response.choices[0].message.content.strip()
            related_terms = [
                term.strip() for term in content.split(",") if term.strip()
            ]

            # Create expansions by adding related terms
            expansions = [query]
            for term in related_terms[:5]:  # Use top 5 related terms
                expansions.append(f"{query} {term}")

            return expansions

        except Exception:
            return [query]

    async def _decompose_query(self, query: str) -> List[str]:
        """Decompose query into simpler components"""
        subqueries = await self.generate_sub_queries(query, max_subqueries=3)
        return [sq.get("query", "") for sq in subqueries if sq.get("query")]

    async def _reformulate_for_vector_search(self, query: str) -> List[str]:
        """Reformulate query for vector similarity search"""
        # For vector search, we want semantically rich queries
        reformulations = [
            query,
            query + " financial analysis",
            query + " market context",
            "Detailed analysis of " + query,
        ]

        # Add domain-specific formulations
        if any(word in query.lower() for word in ["stock", "equity", "share"]):
            reformulations.append(query + " equity research")

        if any(word in query.lower() for word in ["risk", "volatility", "var"]):
            reformulations.append(query + " risk assessment")

        return list(set(reformulations))

    async def _reformulate_for_keyword_search(self, query: str) -> List[str]:
        """Reformulate query for keyword search"""
        # Extract key terms
        stopwords = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
        }
        words = [w for w in query.lower().split() if w not in stopwords]

        # Create Boolean-like queries
        reformulations = [
            " ".join(words),  # Clean version
            " AND ".join(words[:3]) if len(words) >= 3 else " ".join(words),
        ]

        # Add quoted phrases for exact matches
        if len(words) >= 2:
            for i in range(len(words) - 1):
                phrase = f'"{words[i]} {words[i+1]}"'
                reformulations.append(phrase)

        return list(set(reformulations))

    def _parse_subqueries(self, content: str) -> List[Dict[str, Any]]:
        """Parse sub-queries from LLM response"""
        # Simple parsing - in production would use more robust method
        lines = content.split("\n")
        subqueries = []

        for line in lines:
            line = line.strip()
            if line and not line.startswith("#") and len(line) > 10:
                # Look for numbered items or bullet points
                if re.match(r"^\d+[\.\)]", line) or line.startswith("-"):
                    # Extract the query part
                    query_part = re.sub(r"^\d+[\.\)]\s*|^-\s*", "", line)
                    if query_part:
                        subqueries.append(
                            {
                                "query": query_part,
                                "purpose": "sub-query for decomposition",
                            }
                        )

        return subqueries

    def _simple_decomposition(
        self, query: str, max_subqueries: int
    ) -> List[Dict[str, Any]]:
        """Simple fallback decomposition"""
        # Split by conjunctions
        conjunctions = [" and ", " or ", " but ", " however ", " although "]

        subqueries = []
        current = query

        for conj in conjunctions:
            if conj in current.lower():
                parts = re.split(conj, current, flags=re.IGNORECASE)
                for part in parts:
                    if part.strip() and len(part.strip()) > 10:
                        subqueries.append(
                            {"query": part.strip(), "purpose": f"Component of: {query}"}
                        )

        if not subqueries and len(query.split()) > 8:
            # Try to split by commas or other punctuation
            parts = re.split(r"[,;]", query)
            for part in parts:
                if part.strip() and len(part.strip()) > 10:
                    subqueries.append(
                        {"query": part.strip(), "purpose": f"Component of: {query}"}
                    )

        return subqueries[:max_subqueries]

    def _extract_relevant_context(
        self, query: str, conversation_history: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Extract relevant context from conversation history"""
        relevant_messages = []

        # Look for messages that share entities or topics with current query
        query_entities = self._extract_entities(query)
        query_domains = self._extract_domains(query)

        for msg in conversation_history[-10:]:  # Last 10 messages
            msg_entities = self._extract_entities(msg["content"])
            msg_domains = self._extract_domains(msg["content"])

            # Check for overlap
            entity_overlap = set(query_entities) & set(msg_entities)
            domain_overlap = set(query_domains) & set(msg_domains)

            if entity_overlap or domain_overlap:
                relevant_messages.append(msg)

        return relevant_messages

    def _calculate_clarity_score(self, query: str) -> float:
        """Calculate clarity score for query"""
        # Simple heuristic - in production would be more sophisticated
        word_count = len(query.split())

        if word_count < 3:
            return 0.3  # Too short
        elif word_count > 25:
            return 0.4  # Too long
        elif 5 <= word_count <= 15:
            return 0.8  # Good length

        return 0.6  # Moderate

    def _calculate_specificity_score(self, query: str) -> float:
        """Calculate specificity score for query"""
        # Check for specific terms vs vague terms
        specific_terms = ["Q1", "2024", "AAPL", "revenue", "EPS", "P/E ratio"]
        vague_terms = ["good", "bad", "better", "worse", "things", "stuff"]

        query_lower = query.lower()

        specific_count = sum(
            1 for term in specific_terms if term.lower() in query_lower
        )
        vague_count = sum(1 for term in vague_terms if term in query_lower)

        if vague_count > 0:
            return max(0.1, 0.7 - (vague_count * 0.2))
        elif specific_count > 0:
            return min(1.0, 0.5 + (specific_count * 0.1))

        return 0.5

    def _calculate_complexity_score(self, query: str) -> float:
        """Calculate complexity score (higher = more complex)"""
        word_count = len(query.split())
        sentence_count = len(re.split(r"[.!?]", query))

        # Average words per sentence
        if sentence_count > 0:
            words_per_sentence = word_count / sentence_count
        else:
            words_per_sentence = word_count

        # Complexity heuristic
        if words_per_sentence > 20:
            return 0.9
        elif words_per_sentence > 15:
            return 0.7
        elif words_per_sentence > 10:
            return 0.5
        else:
            return 0.3

    async def _evaluate_with_llm(self, query: str) -> Dict[str, float]:
        """Evaluate query quality using LLM"""
        prompt = f"""
        Evaluate this financial query on the following dimensions (score 0-1):
        
        Query: {query}
        
        1. Answerability: Can this query be reasonably answered with financial information?
        2. Financial Relevance: How relevant is this to financial analysis/decision-making?
        
        Return scores as a JSON object with keys "answerability" and "financial_relevance".
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You evaluate financial query quality.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=100,
                response_format={"type": "json_object"},
            )

            scores = json.loads(response.choices[0].message.content)
            return {
                "answerability": float(scores.get("answerability", 0.5)),
                "financial_relevance": float(scores.get("financial_relevance", 0.5)),
            }

        except Exception:
            return {"answerability": 0.5, "financial_relevance": 0.5}
