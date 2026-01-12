# main.py
import asyncio
import json
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime

from src.agents.fintool_analyst import FinToolAnalyst
from src.memory.memory_manager import MemoryManager
from src.evaluation.evaluator import AgentEvaluator
from src.evaluation.test_suites import FinancialTestSuites
from src.rag.agentic_rag import AgenticRAG
from src.rag.document_ingestion import DocumentIngestor


class FinToolApplication:
    """Main application class"""

    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.memory_manager: Optional[MemoryManager] = None
        self.analyst_agent: Optional[FinToolAnalyst] = None
        self.rag_system: Optional[AgenticRAG] = None

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load configuration"""
        default_config = {
            "memory": {
                "use_short_term": True,
                "use_long_term": True,
                "use_vector": True,
            },
            "agent": {"model": "gpt-4-1106-preview", "temperature": 0.1},
            "evaluation": {"enable": True, "test_suite": "basic"},
        }

        if config_path and Path(config_path).exists():
            try:
                with open(config_path, "r") as f:
                    user_config = json.load(f)
                # Merge with defaults
                default_config.update(user_config)
            except Exception as e:
                print(f"Warning: Failed to load config: {e}")

        return default_config

    async def initialize(self):
        """Initialize the application"""
        print("[*] Initializing FinTool Analyst Application...")

        # Initialize memory manager
        self.memory_manager = MemoryManager(
            user_id="application_user",
            agent_id="fintool_analyst",
            **self.config.get("memory", {}),
        )
        await self.memory_manager.initialize()

        # Initialize analyst agent
        self.analyst_agent = FinToolAnalyst(self.memory_manager)
        await self.analyst_agent.initialize()

        # Initialize RAG system if vector memory is enabled
        if self.config.get("memory", {}).get("use_vector", True):
            from src.rag.agentic_rag import AgenticRAG

            self.rag_system = AgenticRAG(
                vector_memory=self.memory_manager.vector_memory,
                llm_agent=self.analyst_agent,
            )
            await self.rag_system.initialize()

        print("[OK] Application initialized successfully")

    async def analyze_query(
        self, query: str, context: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """Analyze a financial query"""
        if not self.analyst_agent:
            raise RuntimeError("Application not initialized")

        print(f"\n[ANALYZE] {query}")

        # Process with agent
        message = {
            "id": "user_query",
            "sender": "user",
            "recipient": "FinTool Analyst",
            "content": query,
            "metadata": {"context": context},
            "requires_response": True,
        }

        response = await self.analyst_agent.process_message(message)

        # Store in memory
        if self.memory_manager:
            await self.memory_manager.store_conversation(
                conversation_id="current_session",
                user_message=query,
                agent_response=response.content,
                analysis_type="query_analysis",
            )

        return {
            "query": query,
            "response": response.content,
            "metadata": response.metadata,
            "reasoning": self.analyst_agent.get_reasoning_chain(),
        }

    async def evaluate_agent(self, test_suite: str = "basic"):
        """Evaluate agent performance"""
        if not self.analyst_agent:
            raise RuntimeError("Application not initialized")

        print(f"\n[TEST] Running evaluation with {test_suite} test suite...")

        # Get test suite
        test_suites = FinancialTestSuites.get_all_test_suites()
        test_cases = test_suites.get(test_suite, test_suites["basic"])

        # Create evaluator
        evaluator = AgentEvaluator(self.analyst_agent)

        # Add test cases
        for test_case in test_cases:
            evaluator.add_test_case(test_case)

        # Run evaluation
        results = await evaluator.evaluate_batch(parallel=True)

        # Generate report
        report = evaluator.generate_report(results)

        print("\n" + "=" * 60)
        print("EVALUATION REPORT")
        print("=" * 60)
        print(report)

        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = f"evaluation_report_{timestamp}.txt"
        results_file = f"evaluation_results_{timestamp}.json"

        with open(report_file, "w") as f:
            f.write(report)

        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n[REPORTS] Reports saved:")
        print(f"   Text report: {report_file}")
        print(f"   JSON results: {results_file}")

        return results

    async def ingest_documents(self, directory_path: str):
        """Ingest documents for RAG"""
        if not self.memory_manager or not self.memory_manager.vector_memory:
            raise RuntimeError("Vector memory not enabled")

        print(f"\n[INGEST] Ingesting documents from: {directory_path}")

        ingestor = DocumentIngestor(self.memory_manager.vector_memory)
        results = await ingestor.ingest_directory(directory_path)

        print(f"[OK] Ingested {results['successful']} documents")
        print(f"[ERROR] Failed: {results['failed']} documents")

        if results["errors"]:
            print("\nErrors:")
            for error in results["errors"][:5]:  # Show first 5 errors
                print(f"  - {error['file']}: {error['error']}")

        return results

    async def rag_query(self, question: str):
        """Query using RAG system"""
        if not self.rag_system:
            raise RuntimeError("RAG system not initialized")

        print(f"\n[SEARCH] RAG Query: {question}")

        results = await self.rag_system.query(question)

        print(f"\nAnswer (Confidence: {results['confidence']:.0%}):")
        print("-" * 40)
        print(results["answer"])

        if results["sources"]:
            print(f"\nSources used ({len(results['sources'])}):")
            for i, source in enumerate(results["sources"][:3], 1):
                print(f"{i}. [Score: {source.get('final_score', 0):.2f}]")
                print(f"   {source.get('document', '')[:200]}...")

        return results

    async def get_system_status(self):
        """Get system status"""
        status = {
            "agent": self.analyst_agent.get_status() if self.analyst_agent else None,
            "memory": (
                await self.memory_manager.get_memory_stats()
                if self.memory_manager
                else None
            ),
            "rag": self.rag_system is not None,
        }

        print("\n[STATUS] SYSTEM STATUS:")
        print(json.dumps(status, indent=2))

        return status

    async def cleanup(self):
        """Cleanup application resources"""
        print("\n[*] Cleaning up resources...")

        if self.analyst_agent:
            await self.analyst_agent.cleanup()

        if self.memory_manager:
            await self.memory_manager.cleanup()

        print("[OK] Cleanup complete")

    async def interactive_session(self):
        """Start interactive session"""
        if not self.analyst_agent:
            raise RuntimeError("Application not initialized")

        print("\n" + "=" * 60)
        print("[*] FINTOOL ANALYST - INTERACTIVE SESSION")
        print("=" * 60)
        print("Commands:")
        print("  /help     - Show commands")
        print("  /status   - Show system status")
        print("  /eval     - Run evaluation")
        print("  /rag      - Use RAG system")
        print("  /exit     - Exit session")
        print("=" * 60)

        conversation_id = "interactive_session"

        while True:
            try:
                user_input = input("\n> You: ").strip()
                if not user_input:
                    continue

                if user_input.startswith("/"):
                    await self._handle_command(user_input[1:])
                    continue

                print("[*] Analyzing...")
                response = await self.analyze_query(
                    user_input, {"conversation_id": conversation_id}
                )
                print(f"\n[ANALYST] {response['response']}")

            except KeyboardInterrupt:
                print("\n\n[*] Goodbye!")
                break
            except Exception as e:
                print(f"\n[ERROR] Error: {str(e)}")

    async def _handle_command(self, command: str):
        """Handle interactive session commands"""
        command = command.lower().strip()

        if command == "help":
            print("\nAvailable commands:")
            print("  /help     - Show commands")
            print("  /status   - Show system status")
            print("  /eval     - Run evaluation")
            print("  /rag      - Use RAG system")
            print("  /exit     - Exit session")
        elif command == "status":
            await self.get_system_status()
        elif command == "eval":
            suite = input("Test suite (basic/market/portfolio/calc/advanced): ").lower()
            await self.evaluate_agent(suite)
        elif command == "rag":
            question = input("RAG question: ")
            await self.rag_query(question)
        elif command == "exit":
            print("[*] Goodbye!")
            raise KeyboardInterrupt
        else:
            print(f"[ERROR] Unknown command: {command}")


async def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="FinTool Analyst Application")
    parser.add_argument("--config", help="Configuration file path")
    parser.add_argument("--eval", action="store_true", help="Run evaluation")
    parser.add_argument("--suite", default="basic", help="Test suite for evaluation")
    parser.add_argument("--ingest", help="Directory to ingest documents from")
    parser.add_argument("--rag", help="RAG query")
    parser.add_argument(
        "--interactive", action="store_true", help="Start interactive session"
    )

    args = parser.parse_args()
    app = FinToolApplication(args.config)

    try:
        await app.initialize()

        if args.eval:
            await app.evaluate_agent(args.suite)
        elif args.ingest:
            await app.ingest_documents(args.ingest)
        elif args.rag:
            await app.rag_query(args.rag)
        elif args.interactive:
            await app.interactive_session()
        else:
            await app.get_system_status()
            print(
                "\n[TIP] Tip: Use --interactive for interactive session or --help for options"
            )

    except KeyboardInterrupt:
        print("\n\n[*] Application interrupted")
    except Exception as e:
        print(f"\n[ERROR] Application error: {str(e)}")
        import traceback

        traceback.print_exc()
    finally:
        await app.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
