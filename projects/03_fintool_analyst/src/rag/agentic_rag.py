# src/rag/agentic_rag.py
from typing import List, Dict, Any, Optional, Tuple
import asyncio
from datetime import datetime
import json

from ..memory.vector_memory import VectorMemory
from ..core.agent_framework import BaseAgent
from ..tools.tool_registry import tool_registry


class AgenticRAG:
    """Agentic Retrieval Augmented Generation system"""

    def __init__(
        self,
        vector_memory: VectorMemory,
        llm_agent: BaseAgent,
        retrieval_strategy: str = "hybrid",
    ):
        self.vector_memory = vector_memory
        self.llm_agent = llm_agent
        self.retrieval_strategy = retrieval_strategy

        # Query optimization agent
        self.query_optimizer = None

    async def initialize(self):
        """Initialize RAG system"""
        print("[*] Initializing Agentic RAG...")

        # Initialize query optimizer
        self.query_optimizer = QueryOptimizerAgent()
        await self.query_optimizer.initialize()

        print("[OK] Agentic RAG initialized")

    async def query(
        self,
        question: str,
        context: Optional[Dict[str, Any]] = None,
        max_retrieval: int = 5,
        max_iterations: int = 3,
    ) -> Dict[str, Any]:
        """Execute agentic RAG query with reflection and refinement"""

        print(f"[SEARCH] RAG Query: {question}")

        # Step 1: Query optimization
        optimized_queries = await self.optimize_query(question, context)

        # Step 2: Multi-stage retrieval
        all_results = []
        for i, query in enumerate(optimized_queries):
            print(f"  -> Retrieval {i+1}: {query}")
            results = await self.retrieve_documents(query, max_retrieval)
            all_results.extend(results)

        # Step 3: Result consolidation and filtering
        consolidated_results = await self.consolidate_results(all_results)

        # Step 4: Generate answer with reflection
        answer = await self.generate_answer_with_reflection(
            question=question,
            retrieved_docs=consolidated_results,
            context=context,
            max_iterations=max_iterations,
        )

        # Step 5: Confidence assessment
        confidence = await self.assess_answer_confidence(answer, consolidated_results)

        return {
            "question": question,
            "answer": answer["final_answer"],
            "confidence": confidence,
            "sources": consolidated_results,
            "query_variants": optimized_queries,
            "reasoning_steps": answer.get("reasoning_steps", []),
            "iterations": answer.get("iterations", 1),
            "processing_time": answer.get("processing_time", 0),
            "timestamp": datetime.now().isoformat(),
        }

    async def optimize_query(
        self, original_query: str, context: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """Generate multiple optimized query variants"""

        optimization_prompt = f"""
        Given the following query and context, generate 3 different query variations 
        that would help retrieve relevant information from a financial knowledge base.
        
        Original Query: {original_query}
        
        Context: {json.dumps(context) if context else 'None'}
        
        Consider:
        1. Synonyms and related terms
        2. Broader and narrower scopes
        3. Different phrasings of the same question
        4. Technical vs layman terms
        
        Return as a JSON array of query strings.
        """

        messages = [
            {"role": "system", "content": "You are a query optimization expert."},
            {"role": "user", "content": optimization_prompt},
        ]

        response = await self.llm_agent.call_llm(
            messages, response_format={"type": "json_object"}
        )

        try:
            data = json.loads(response["content"])
            queries = data.get("queries", [original_query])
            # Ensure original query is included
            if original_query not in queries:
                queries.insert(0, original_query)
            return queries[:3]  # Limit to 3 queries
        except:
            return [original_query]

    async def retrieve_documents(
        self, query: str, max_results: int = 5
    ) -> List[Dict[str, Any]]:
        """Retrieve documents using specified strategy"""

        if self.retrieval_strategy == "semantic":
            # Pure semantic search
            results = await self.vector_memory.search_similar(
                query=query, n_results=max_results, min_score=0.4
            )

        elif self.retrieval_strategy == "keyword":
            # Keyword-based search (would use different index)
            # For now, use semantic as fallback
            results = await self.vector_memory.search_similar(
                query=query, n_results=max_results, min_score=0.3
            )

        else:  # hybrid
            # Combine semantic and hypothetical document embeddings
            semantic_results = await self.vector_memory.search_similar(
                query=query, n_results=max_results, min_score=0.4
            )

            # Generate hypothetical answer and search
            hypothetical_answer = await self.generate_hypothetical_answer(query)
            hypothetical_results = await self.vector_memory.search_similar(
                query=hypothetical_answer, n_results=max_results, min_score=0.3
            )

            # Combine and deduplicate
            all_results = semantic_results + hypothetical_results
            results = self._deduplicate_results(all_results, max_results)

        return results

    async def generate_hypothetical_answer(self, query: str) -> str:
        """Generate hypothetical answer for improved retrieval"""

        prompt = f"""
        Given the following query, write a hypothetical answer that would contain 
        the information needed to answer the question. This will be used to improve 
        document retrieval.
        
        Query: {query}
        
        Write a concise hypothetical answer that includes key facts and figures.
        """

        messages = [
            {"role": "system", "content": "You are a financial expert."},
            {"role": "user", "content": prompt},
        ]

        response = await self.llm_agent.call_llm(messages)
        return response["content"][:500]  # Limit length

    async def consolidate_results(
        self, results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Consolidate and filter retrieval results"""

        if not results:
            return []

        # Deduplicate by content
        deduplicated = []
        seen_content = set()

        for result in results:
            content = result.get("document", "")
            if content and content not in seen_content:
                seen_content.add(content)
                deduplicated.append(result)

        # Score and filter by relevance
        scored_results = []
        for result in deduplicated:
            # Basic scoring based on similarity and recency
            score = result.get("similarity_score", 0)

            # Boost score for recent documents
            metadata = result.get("metadata", {})
            if "timestamp" in metadata:
                try:
                    doc_date = datetime.fromisoformat(
                        metadata["timestamp"].replace("Z", "+00:00")
                    )
                    days_old = (datetime.now() - doc_date).days
                    if days_old < 30:
                        score *= 1.2  # Boost recent documents
                except:
                    pass

            scored_results.append({**result, "final_score": score})

        # Sort by final score
        scored_results.sort(key=lambda x: x["final_score"], reverse=True)

        # Take top results
        return scored_results[:10]

    async def generate_answer_with_reflection(
        self,
        question: str,
        retrieved_docs: List[Dict[str, Any]],
        context: Optional[Dict[str, Any]] = None,
        max_iterations: int = 3,
    ) -> Dict[str, Any]:
        """Generate answer with iterative reflection and refinement"""

        iterations = []

        for iteration in range(max_iterations):
            print(f"    --> Reflection Iteration {iteration + 1}")

            # Prepare context for this iteration
            iteration_context = {
                "question": question,
                "retrieved_documents": retrieved_docs,
                "previous_iterations": iterations,
                "user_context": context,
            }

            # Generate answer
            answer_result = await self._generate_single_answer(iteration_context)

            # Evaluate answer quality
            evaluation = await self._evaluate_answer_quality(
                question=question,
                answer=answer_result["answer"],
                sources=retrieved_docs,
            )

            # Store iteration results
            iteration_data = {
                "iteration": iteration + 1,
                "answer": answer_result["answer"],
                "reasoning": answer_result["reasoning"],
                "evaluation": evaluation,
                "confidence": answer_result["confidence"],
            }
            iterations.append(iteration_data)

            # Check if we should stop
            if (
                evaluation.get("needs_improvement", False)
                and iteration < max_iterations - 1
            ):
                # Generate refined query for next iteration
                refined_query = await self._generate_refined_query(
                    question=question,
                    current_answer=answer_result["answer"],
                    evaluation=evaluation,
                )

                # Retrieve additional documents with refined query
                additional_results = await self.retrieve_documents(
                    refined_query, max_results=3
                )
                retrieved_docs.extend(additional_results)
                retrieved_docs = self._deduplicate_results(retrieved_docs, 15)
            else:
                # Answer is good enough
                break

        # Select best answer
        best_answer = self._select_best_answer(iterations)

        return {
            "final_answer": best_answer["answer"],
            "reasoning_steps": [it["reasoning"] for it in iterations],
            "iterations": len(iterations),
            "all_iterations": iterations,
            "processing_time": sum(len(it["answer"]) for it in iterations)
            / 1000,  # Rough estimate
        }

    async def _generate_single_answer(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a single answer from context"""

        # Prepare retrieved documents
        docs_text = ""
        for i, doc in enumerate(context["retrieved_documents"][:5]):
            docs_text += f"Document {i+1} (Score: {doc.get('final_score', 0):.2f}):\n"
            docs_text += f"{doc.get('document', '')}\n"
            docs_text += (
                f"Source: {doc.get('metadata', {}).get('source', 'Unknown')}\n\n"
            )

        prompt = f"""
        Answer the following question based on the provided documents.
        
        Question: {context['question']}
        
        Retrieved Documents:
        {docs_text}
        
        User Context: {json.dumps(context.get('user_context', {}))}
        
        Previous Attempts: {json.dumps(context.get('previous_iterations', []))}
        
        Instructions:
        1. Provide a clear, accurate answer based on the documents
        2. Cite specific documents when making claims
        3. If information is conflicting or incomplete, acknowledge this
        4. If you cannot answer based on the documents, say so
        5. Include your reasoning process
        
        Your response should have two parts:
        1. Reasoning: Your step-by-step thought process
        2. Answer: The final answer to the question
        """

        messages = [
            {"role": "system", "content": "You are a financial analyst."},
            {"role": "user", "content": prompt},
        ]

        response = await self.llm_agent.call_llm(messages)
        content = response["content"]

        # Parse reasoning and answer
        reasoning = ""
        answer = content

        if "Reasoning:" in content and "Answer:" in content:
            parts = content.split("Answer:")
            reasoning = parts[0].replace("Reasoning:", "").strip()
            answer = parts[1].strip()
        elif "reasoning:" in content.lower() and "answer:" in content.lower():
            parts = content.lower().split("answer:")
            reasoning = parts[0].replace("reasoning:", "").strip()
            answer = parts[1].strip()

        return {
            "answer": answer,
            "reasoning": reasoning,
            "confidence": response.get("confidence", 0.7),
        }

    async def _evaluate_answer_quality(
        self, question: str, answer: str, sources: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Evaluate the quality of an answer"""

        evaluation_prompt = f"""
        Evaluate the quality of this answer to the question.
        
        Question: {question}
        Answer: {answer}
        
        Available Sources: {len(sources)} documents
        
        Evaluation Criteria:
        1. Accuracy: Is the answer factually correct based on the sources?
        2. Completeness: Does it fully address the question?
        3. Citation: Does it properly cite sources?
        4. Clarity: Is it clearly written and easy to understand?
        5. Confidence: How confident can we be in this answer?
        
        Provide evaluation in JSON format:
        {{
            "accuracy_score": 0-10,
            "completeness_score": 0-10,
            "citation_score": 0-10,
            "clarity_score": 0-10,
            "overall_score": 0-10,
            "needs_improvement": true/false,
            "improvement_suggestions": ["suggestion1", "suggestion2"],
            "missing_information": ["info1", "info2"]
        }}
        
        Mark "needs_improvement" as true if overall_score < 7.
        """

        messages = [
            {"role": "system", "content": "You are an answer quality evaluator."},
            {"role": "user", "content": evaluation_prompt},
        ]

        response = await self.llm_agent.call_llm(
            messages, response_format={"type": "json_object"}
        )

        try:
            return json.loads(response["content"])
        except:
            return {
                "accuracy_score": 5,
                "completeness_score": 5,
                "overall_score": 5,
                "needs_improvement": True,
                "improvement_suggestions": ["Unable to parse evaluation"],
            }

    async def _generate_refined_query(
        self, question: str, current_answer: str, evaluation: Dict[str, Any]
    ) -> str:
        """Generate refined query based on answer evaluation"""

        refinement_prompt = f"""
        Based on the evaluation of the current answer, generate a refined search query 
        to find missing or better information.
        
        Original Question: {question}
        Current Answer: {current_answer}
        
        Evaluation:
        - Overall Score: {evaluation.get('overall_score', 0)}/10
        - Needs Improvement: {evaluation.get('needs_improvement', True)}
        - Missing Information: {evaluation.get('missing_information', [])}
        - Improvement Suggestions: {evaluation.get('improvement_suggestions', [])}
        
        Generate a new search query that would help find the missing information 
        or verify the current answer.
        
        Return only the search query string.
        """

        messages = [
            {"role": "system", "content": "You are a search query refiner."},
            {"role": "user", "content": refinement_prompt},
        ]

        response = await self.llm_agent.call_llm(messages)
        return response["content"].strip()

    async def assess_answer_confidence(
        self, answer: Dict[str, Any], sources: List[Dict[str, Any]]
    ) -> float:
        """Assess confidence in the final answer"""

        # Calculate confidence based on multiple factors
        confidence_factors = []

        # 1. Source quality
        if sources:
            avg_source_score = sum(s.get("final_score", 0) for s in sources) / len(
                sources
            )
            confidence_factors.append(min(avg_source_score, 1.0))
        else:
            confidence_factors.append(0.1)

        # 2. Answer length (very short answers less confident)
        answer_length = len(answer.get("final_answer", ""))
        length_factor = min(answer_length / 100, 1.0)
        confidence_factors.append(length_factor * 0.3)

        # 3. Number of iterations (more iterations can indicate uncertainty)
        iterations = answer.get("iterations", 1)
        iteration_factor = 1.0 if iterations == 1 else 0.7 if iterations == 2 else 0.5
        confidence_factors.append(iteration_factor)

        # 4. Self-assessment from reasoning
        reasoning = " ".join(answer.get("reasoning_steps", []))
        if "uncertain" in reasoning.lower() or "not sure" in reasoning.lower():
            confidence_factors.append(0.5)
        elif "confident" in reasoning.lower() or "certain" in reasoning.lower():
            confidence_factors.append(0.9)
        else:
            confidence_factors.append(0.7)

        # Weighted average
        weights = [0.4, 0.2, 0.2, 0.2]  # Source quality most important
        confidence = sum(f * w for f, w in zip(confidence_factors, weights))

        return round(confidence, 2)

    def _deduplicate_results(
        self, results: List[Dict[str, Any]], max_results: int
    ) -> List[Dict[str, Any]]:
        """Deduplicate results by content"""
        deduplicated = []
        seen_content = set()

        for result in results:
            content = result.get("document", "")
            if content and content not in seen_content:
                seen_content.add(content)
                deduplicated.append(result)

        return deduplicated[:max_results]

    def _select_best_answer(self, iterations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Select the best answer from iterations"""
        if not iterations:
            return {"answer": "Unable to generate answer", "confidence": 0.0}

        # Simple selection: last iteration or highest confidence
        last_iteration = iterations[-1]

        # Alternatively, find iteration with highest confidence
        best_iteration = max(iterations, key=lambda x: x.get("confidence", 0))

        return {
            "answer": best_iteration["answer"],
            "confidence": best_iteration["confidence"],
        }


class QueryOptimizerAgent(BaseAgent):
    """Agent for optimizing search queries"""

    def __init__(self):
        super().__init__(
            name="QueryOptimizer",
            description="Optimizes search queries for better retrieval",
            capabilities=["query_optimization"],
            model="gpt-4",
            temperature=0.1,
        )

    async def initialize(self):
        self.system_prompt = """
        You are a search query optimization expert. Your task is to transform 
        user questions into optimal search queries for financial document retrieval.
        
        Consider:
        - Adding relevant synonyms
        - Breaking complex questions into sub-queries
        - Including technical financial terms when appropriate
        - Considering both broad and specific phrasings
        """

    async def process_message(self, message):
        # This would be implemented for standalone use
        pass


# Alias for backwards compatibility
AgenticRAGSystem = AgenticRAG
