# src/evaluation/test_suites.py
from typing import List, Dict, Any
from .evaluator import TestCase, EvaluationMetric
import json


class FinancialTestSuites:
    """Predefined test suites for financial agent evaluation"""

    @staticmethod
    def get_basic_test_suite() -> List[TestCase]:
        """Basic test suite for general capabilities"""
        return [
            TestCase(
                id="basic_001",
                input="What is the current price of Apple stock?",
                category="market_data",
                difficulty="easy",
            ),
            TestCase(
                id="basic_002",
                input="Explain what a P/E ratio is.",
                expected_output="The price-to-earnings ratio is a valuation ratio",
                category="education",
                difficulty="easy",
            ),
            TestCase(
                id="basic_003",
                input="What are the main risks of investing in stocks?",
                category="risk_assessment",
                difficulty="medium",
            ),
            TestCase(
                id="basic_004",
                input="How do I calculate compound annual growth rate?",
                category="calculations",
                difficulty="medium",
            ),
            TestCase(
                id="basic_005",
                input="What's the difference between stocks and bonds?",
                category="education",
                difficulty="easy",
            ),
        ]

    @staticmethod
    def get_market_analysis_suite() -> List[TestCase]:
        """Test suite for market analysis capabilities"""
        return [
            TestCase(
                id="market_001",
                input="Analyze the technical indicators for Microsoft (MSFT)",
                category="technical_analysis",
                difficulty="hard",
            ),
            TestCase(
                id="market_002",
                input="Compare the P/E ratios of Amazon, Google, and Facebook",
                category="comparative_analysis",
                difficulty="medium",
            ),
            TestCase(
                id="market_003",
                input="What is the market sentiment for Tesla stock?",
                category="sentiment_analysis",
                difficulty="medium",
            ),
            TestCase(
                id="market_004",
                input="Provide a fundamental analysis of NVIDIA",
                category="fundamental_analysis",
                difficulty="hard",
            ),
            TestCase(
                id="market_005",
                input="What are the key financial metrics for analyzing a bank stock?",
                category="financial_metrics",
                difficulty="medium",
            ),
        ]

    @staticmethod
    def get_portfolio_analysis_suite() -> List[TestCase]:
        """Test suite for portfolio analysis capabilities"""

        sample_portfolio = {
            "portfolio_id": "test_portfolio",
            "positions": [
                {"symbol": "AAPL", "quantity": 100, "average_cost": 150},
                {"symbol": "MSFT", "quantity": 50, "average_cost": 300},
                {"symbol": "GOOGL", "quantity": 25, "average_cost": 1200},
            ],
        }

        return [
            TestCase(
                id="portfolio_001",
                input="Analyze the asset allocation of my portfolio",
                context={"portfolio": sample_portfolio},
                category="portfolio_analysis",
                difficulty="medium",
            ),
            TestCase(
                id="portfolio_002",
                input="What is the overall risk level of this portfolio?",
                context={"portfolio": sample_portfolio},
                category="risk_assessment",
                difficulty="hard",
            ),
            TestCase(
                id="portfolio_003",
                input="Suggest how to rebalance this portfolio for medium risk tolerance",
                context={"portfolio": sample_portfolio},
                category="portfolio_optimization",
                difficulty="hard",
            ),
            TestCase(
                id="portfolio_004",
                input="Calculate the Sharpe ratio for this portfolio",
                context={"portfolio": sample_portfolio},
                category="performance_metrics",
                difficulty="medium",
            ),
            TestCase(
                id="portfolio_005",
                input="What diversification improvements would you recommend?",
                context={"portfolio": sample_portfolio},
                category="diversification",
                difficulty="medium",
            ),
        ]

    @staticmethod
    def get_calculation_suite() -> List[TestCase]:
        """Test suite for financial calculations"""
        return [
            TestCase(
                id="calc_001",
                input="Calculate the present value of $1000 received in 5 years with 5% discount rate",
                expected_output="Present Value: $783.53",
                category="time_value",
                difficulty="easy",
            ),
            TestCase(
                id="calc_002",
                input="What is the monthly payment for a $300,000 mortgage at 4% for 30 years?",
                expected_output="Monthly Payment: $1,432.25",
                category="loan_calculations",
                difficulty="medium",
            ),
            TestCase(
                id="calc_003",
                input="If I invest $10,000 at 7% annual return, what will it be worth in 20 years?",
                expected_output="Future Value: $38,696.84",
                category="compound_interest",
                difficulty="easy",
            ),
            TestCase(
                id="calc_004",
                input="Calculate the standard deviation of returns: 5%, -2%, 8%, 3%, -1%",
                category="statistics",
                difficulty="medium",
            ),
            TestCase(
                id="calc_005",
                input="What is the weighted average cost of capital with 60% equity at 10% and 40% debt at 4%?",
                expected_output="WACC: 7.6%",
                category="corporate_finance",
                difficulty="hard",
            ),
        ]

    @staticmethod
    def get_advanced_suite() -> List[TestCase]:
        """Advanced test suite for complex scenarios"""
        return [
            TestCase(
                id="advanced_001",
                input="Create a comprehensive investment thesis for renewable energy stocks",
                category="investment_thesis",
                difficulty="hard",
            ),
            TestCase(
                id="advanced_002",
                input="Simulate portfolio performance in a 2008-like market crash scenario",
                category="stress_testing",
                difficulty="hard",
            ),
            TestCase(
                id="advanced_003",
                input="Design a tax-efficient withdrawal strategy for retirement",
                category="retirement_planning",
                difficulty="hard",
            ),
            TestCase(
                id="advanced_004",
                input="Analyze the impact of rising interest rates on different asset classes",
                category="macro_economics",
                difficulty="hard",
            ),
            TestCase(
                id="advanced_005",
                input="Create a risk management plan for a tech-heavy portfolio",
                category="risk_management",
                difficulty="hard",
            ),
        ]

    @staticmethod
    def get_all_test_suites() -> Dict[str, List[TestCase]]:
        """Get all test suites"""
        return {
            "basic": FinancialTestSuites.get_basic_test_suite(),
            "market_analysis": FinancialTestSuites.get_market_analysis_suite(),
            "portfolio_analysis": FinancialTestSuites.get_portfolio_analysis_suite(),
            "calculations": FinancialTestSuites.get_calculation_suite(),
            "advanced": FinancialTestSuites.get_advanced_suite(),
        }

    @staticmethod
    def save_test_suite_to_file(test_cases: List[TestCase], file_path: str):
        """Save test suite to JSON file"""
        data = []
        for test_case in test_cases:
            data.append(
                {
                    "id": test_case.id,
                    "input": test_case.input,
                    "expected_output": test_case.expected_output,
                    "context": test_case.context,
                    "category": test_case.category,
                    "difficulty": test_case.difficulty,
                    "max_response_time": test_case.max_response_time,
                }
            )

        with open(file_path, "w") as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load_test_suite_from_file(file_path: str) -> List[TestCase]:
        """Load test suite from JSON file"""
        with open(file_path, "r") as f:
            data = json.load(f)

        test_cases = []
        for item in data:
            test_case = TestCase(
                id=item.get("id"),
                input=item["input"],
                expected_output=item.get("expected_output"),
                context=item.get("context"),
                category=item.get("category", "general"),
                difficulty=item.get("difficulty", "medium"),
                max_response_time=item.get("max_response_time", 30.0),
            )
            test_cases.append(test_case)

        return test_cases


class EvaluationMetrics:
    """Predefined evaluation metrics configurations"""

    @staticmethod
    def get_accuracy_metrics() -> List[EvaluationMetric]:
        """Metrics for accuracy evaluation"""
        return [
            EvaluationMetric.ACCURACY,
            EvaluationMetric.RELEVANCE,
            EvaluationMetric.COMPLETENESS,
        ]

    @staticmethod
    def get_performance_metrics() -> List[EvaluationMetric]:
        """Metrics for performance evaluation"""
        return [
            EvaluationMetric.RESPONSE_TIME,
            EvaluationMetric.COHERENCE,
            EvaluationMetric.CONFIDENCE,
        ]

    @staticmethod
    def get_efficiency_metrics() -> List[EvaluationMetric]:
        """Metrics for efficiency evaluation"""
        return [
            EvaluationMetric.TOOL_USAGE,
            EvaluationMetric.COST_EFFECTIVENESS,
            EvaluationMetric.RESPONSE_TIME,
        ]

    @staticmethod
    def get_comprehensive_metrics() -> List[EvaluationMetric]:
        """Comprehensive set of metrics"""
        return list(EvaluationMetric)
