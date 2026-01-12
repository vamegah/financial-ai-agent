# src/utils/report_generators.py
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import pandas as pd
from jinja2 import Template
import base64
from io import StringIO, BytesIO
import pdfkit
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors

from src.utils.visualization import PortfolioVisualizer, FinancialChartGenerator


@dataclass
class ReportSection:
    """Report section definition"""

    title: str
    content: str
    level: int = 2  # Heading level
    charts: List[Dict[str, Any]] = field(default_factory=list)
    tables: List[pd.DataFrame] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


class ReportGenerator:
    """Base report generator"""

    def __init__(
        self, template_path: Optional[str] = None, include_charts: bool = True
    ):
        self.template_path = template_path
        self.include_charts = include_charts
        self.sections: List[ReportSection] = []

    def add_section(self, section: ReportSection):
        """Add a section to the report"""
        self.sections.append(section)

    def generate_html_report(self) -> str:
        """Generate HTML report"""

        html_template = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>{{ title }}</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                h1 { color: #2c3e50; border-bottom: 2px solid #3498db; }
                h2 { color: #34495e; margin-top: 30px; }
                h3 { color: #7f8c8d; }
                .section { margin-bottom: 30px; }
                .chart { margin: 20px 0; text-align: center; }
                .metric-card {
                    background: #f8f9fa;
                    border-left: 4px solid #3498db;
                    padding: 15px;
                    margin: 10px 0;
                    border-radius: 4px;
                }
                table {
                    border-collapse: collapse;
                    width: 100%;
                    margin: 20px 0;
                }
                th, td {
                    border: 1px solid #ddd;
                    padding: 12px;
                    text-align: left;
                }
                th {
                    background-color: #3498db;
                    color: white;
                }
                tr:nth-child(even) {
                    background-color: #f2f2f2;
                }
                .footer {
                    margin-top: 50px;
                    padding-top: 20px;
                    border-top: 1px solid #ddd;
                    color: #7f8c8d;
                    font-size: 0.9em;
                }
            </style>
        </head>
        <body>
            <h1>{{ title }}</h1>
            <div class="metadata">
                <p><strong>Generated:</strong> {{ generated_at }}</p>
                <p><strong>Report ID:</strong> {{ report_id }}</p>
            </div>
            
            {% for section in sections %}
            <div class="section">
                <h{{ section.level }}>{{ section.title }}</h{{ section.level }}>
                <div class="content">{{ section.content | safe }}</div>
                
                {% if section.metrics %}
                <div class="metrics">
                    <h{{ section.level + 1 }}>Key Metrics</h{{ section.level + 1 }}>
                    {% for key, value in section.metrics.items() %}
                    <div class="metric-card">
                        <strong>{{ key | replace('_', ' ') | title }}:</strong> {{ value }}
                    </div>
                    {% endfor %}
                </div>
                {% endif %}
                
                {% if section.charts and include_charts %}
                <div class="charts">
                    <h{{ section.level + 1 }}>Visualizations</h{{ section.level + 1 }}>
                    {% for chart in section.charts %}
                    <div class="chart">
                        <h4>{{ chart.title }}</h4>
                        <img src="data:image/png;base64,{{ chart.image_base64 }}" 
                             alt="{{ chart.title }}" 
                             style="max-width: 100%; height: auto;">
                    </div>
                    {% endfor %}
                </div>
                {% endif %}
                
                {% if section.tables %}
                <div class="tables">
                    <h{{ section.level + 1 }}>Data Tables</h{{ section.level + 1 }}>
                    {% for table in section.tables %}
                    {{ table.to_html(classes='data-table') | safe }}
                    {% endfor %}
                </div>
                {% endif %}
            </div>
            {% endfor %}
            
            <div class="footer">
                <p>Report generated by FinTool Analyst</p>
                <p>Confidential - For internal use only</p>
            </div>
        </body>
        </html>
        """

        template = Template(html_template)

        # Prepare chart images
        sections_with_charts = []
        for section in self.sections:
            section_dict = {
                "title": section.title,
                "content": section.content,
                "level": section.level,
                "metrics": section.metrics,
                "tables": section.tables,
            }

            if self.include_charts and section.charts:
                chart_list = []
                for chart_data in section.charts:
                    if "image_base64" in chart_data:
                        chart_list.append(
                            {
                                "title": chart_data.get("title", "Chart"),
                                "image_base64": chart_data["image_base64"],
                            }
                        )
                section_dict["charts"] = chart_list

            sections_with_charts.append(section_dict)

        html_content = template.render(
            title="Financial Analysis Report",
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            report_id=f"RPT-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            sections=sections_with_charts,
            include_charts=self.include_charts,
        )

        return html_content

    def generate_pdf_report(self, output_path: str) -> bool:
        """Generate PDF report using ReportLab"""

        try:
            doc = SimpleDocTemplate(
                output_path,
                pagesize=letter,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=18,
            )

            styles = getSampleStyleSheet()
            title_style = styles["Title"]
            heading1_style = styles["Heading1"]
            heading2_style = styles["Heading2"]
            normal_style = styles["Normal"]

            # Create story (content)
            story = []

            # Title
            story.append(Paragraph("Financial Analysis Report", title_style))
            story.append(Spacer(1, 12))

            # Metadata
            metadata = f"""
            Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}<br/>
            Report ID: RPT-{datetime.now().strftime("%Y%m%d-%H%M%S")}
            """
            story.append(Paragraph(metadata, normal_style))
            story.append(Spacer(1, 24))

            # Sections
            for section in self.sections:
                # Section title
                if section.level == 1:
                    story.append(Paragraph(section.title, heading1_style))
                else:
                    story.append(Paragraph(section.title, heading2_style))

                story.append(Spacer(1, 12))

                # Section content
                story.append(Paragraph(section.content, normal_style))
                story.append(Spacer(1, 12))

                # Metrics
                if section.metrics:
                    story.append(Paragraph("Key Metrics:", heading2_style))
                    story.append(Spacer(1, 6))

                    # Create metrics table
                    metric_data = [["Metric", "Value"]]
                    for key, value in section.metrics.items():
                        metric_name = key.replace("_", " ").title()
                        metric_data.append([metric_name, str(value)])

                    metric_table = Table(metric_data)
                    metric_table.setStyle(
                        TableStyle(
                            [
                                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                                ("FONTSIZE", (0, 0), (-1, 0), 14),
                                ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                                ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                            ]
                        )
                    )

                    story.append(metric_table)
                    story.append(Spacer(1, 12))

                # Tables
                if section.tables:
                    story.append(Paragraph("Data Tables:", heading2_style))
                    story.append(Spacer(1, 6))

                    for table_df in section.tables:
                        # Convert DataFrame to list for ReportLab table
                        table_data = [table_df.columns.tolist()]
                        table_data.extend(table_df.values.tolist())

                        data_table = Table(table_data)
                        data_table.setStyle(
                            TableStyle(
                                [
                                    ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                                    ("FONTSIZE", (0, 0), (-1, 0), 12),
                                    ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                                    ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                                    ("GRID", (0, 0), (-1, -1), 1, colors.black),
                                ]
                            )
                        )

                        story.append(data_table)
                        story.append(Spacer(1, 12))

            # Footer
            story.append(Spacer(1, 24))
            footer = Paragraph(
                "Report generated by FinTool Analyst<br/>"
                "Confidential - For internal use only",
                ParagraphStyle(
                    name="Footer",
                    parent=styles["Normal"],
                    fontSize=10,
                    textColor=colors.grey,
                ),
            )
            story.append(footer)

            # Build PDF
            doc.build(story)
            return True

        except Exception as e:
            print(f"Error generating PDF: {e}")
            return False

    def generate_json_report(self) -> Dict[str, Any]:
        """Generate JSON report"""

        report_data = {
            "report_id": f"RPT-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            "generated_at": datetime.now().isoformat(),
            "title": "Financial Analysis Report",
            "sections": [],
            "summary": {},
        }

        for section in self.sections:
            section_data = {
                "title": section.title,
                "content": section.content,
                "level": section.level,
                "metrics": section.metrics,
            }

            if section.tables:
                section_data["tables"] = [
                    table.to_dict(orient="records") for table in section.tables
                ]

            if section.charts:
                section_data["charts"] = [
                    {
                        "title": chart.get("title", "Chart"),
                        "type": chart.get("type", "plotly"),
                        "data_available": True,
                    }
                    for chart in section.charts
                ]

            report_data["sections"].append(section_data)

        # Generate summary
        all_metrics = {}
        for section in self.sections:
            all_metrics.update(section.metrics)

        report_data["summary"] = {
            "total_sections": len(self.sections),
            "total_metrics": len(all_metrics),
            "generation_time": datetime.now().isoformat(),
        }

        return report_data


class AnalysisReportGenerator(ReportGenerator):
    """Specialized report generator for financial analysis"""

    def generate_company_report(
        self, analysis_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate company analysis report"""

        self.sections = []  # Clear existing sections

        # Section 1: Executive Summary
        exec_summary = ReportSection(
            title="Executive Summary",
            content=self._generate_executive_summary(analysis_results),
            level=1,
            metrics=self._extract_key_metrics(analysis_results),
        )
        self.add_section(exec_summary)

        # Section 2: Financial Analysis
        if "financial_analysis" in analysis_results:
            financial_section = ReportSection(
                title="Financial Analysis",
                content=self._generate_financial_analysis_content(
                    analysis_results["financial_analysis"]
                ),
                level=2,
                metrics=analysis_results["financial_analysis"].get(
                    "summary_metrics", {}
                ),
                tables=self._create_financial_tables(
                    analysis_results["financial_analysis"]
                ),
            )
            self.add_section(financial_section)

        # Section 3: Risk Assessment
        if "risk_assessment" in analysis_results:
            risk_section = ReportSection(
                title="Risk Assessment",
                content=self._generate_risk_assessment_content(
                    analysis_results["risk_assessment"]
                ),
                level=2,
                metrics=analysis_results["risk_assessment"].get("risk_metrics", {}),
                charts=self._create_risk_charts(analysis_results["risk_assessment"]),
            )
            self.add_section(risk_section)

        # Section 4: Investment Recommendation
        recommendation_section = ReportSection(
            title="Investment Recommendation",
            content=self._generate_recommendation_content(analysis_results),
            level=2,
            metrics={
                "recommendation": analysis_results.get("recommendation", {}).get(
                    "action", "HOLD"
                ),
                "confidence": analysis_results.get("recommendation", {}).get(
                    "confidence", 0.5
                ),
                "time_horizon": analysis_results.get("recommendation", {}).get(
                    "time_horizon", "Medium"
                ),
            },
        )
        self.add_section(recommendation_section)

        # Generate report in multiple formats
        report = {
            "html": self.generate_html_report(),
            "json": self.generate_json_report(),
            "sections": len(self.sections),
            "generated_at": datetime.now().isoformat(),
            "report_id": f"COMP-{analysis_results.get('ticker', 'UNKNOWN')}-{datetime.now().strftime('%Y%m%d')}",
        }

        return report

    def _generate_executive_summary(self, analysis_results: Dict[str, Any]) -> str:
        """Generate executive summary"""

        ticker = analysis_results.get("ticker", "Unknown")
        company_name = analysis_results.get("company_name", ticker)

        financial_analysis = analysis_results.get("financial_analysis", {})
        risk_assessment = analysis_results.get("risk_assessment", {})
        recommendation = analysis_results.get("recommendation", {})

        summary_parts = []

        # Company overview
        summary_parts.append(
            f"This report provides a comprehensive analysis of {company_name} ({ticker}). "
        )

        # Financial performance
        if financial_analysis:
            revenue_growth = financial_analysis.get("revenue_growth", 0)
            profit_margin = financial_analysis.get("net_margin", 0)

            performance = []
            if revenue_growth > 0.1:
                performance.append(f"strong revenue growth ({revenue_growth*100:.1f}%)")
            elif revenue_growth > 0:
                performance.append(
                    f"moderate revenue growth ({revenue_growth*100:.1f}%)"
                )
            else:
                performance.append(f"declining revenue ({revenue_growth*100:.1f}%)")

            if profit_margin > 0.15:
                performance.append(
                    f"high profitability ({profit_margin*100:.1f}% net margin)"
                )
            elif profit_margin > 0.05:
                performance.append(
                    f"reasonable profitability ({profit_margin*100:.1f}% net margin)"
                )
            else:
                performance.append(
                    f"low profitability ({profit_margin*100:.1f}% net margin)"
                )

            if performance:
                summary_parts.append(f"The company shows {', '.join(performance)}. ")

        # Risk assessment
        if risk_assessment:
            overall_risk = risk_assessment.get("overall_risk", "medium")
            summary_parts.append(f"Overall risk assessment is {overall_risk.upper()}. ")

        # Recommendation
        if recommendation:
            action = recommendation.get("action", "HOLD")
            confidence = recommendation.get("confidence", 0.5)

            confidence_level = "low"
            if confidence > 0.7:
                confidence_level = "high"
            elif confidence > 0.5:
                confidence_level = "medium"

            summary_parts.append(
                f"Recommendation: {action} with {confidence_level} confidence."
            )

        return " ".join(summary_parts)

    def _extract_key_metrics(self, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """Extract key metrics for summary"""

        metrics = {
            "ticker": analysis_results.get("ticker", "Unknown"),
            "analysis_date": datetime.now().strftime("%Y-%m-%d"),
        }

        # Financial metrics
        financial = analysis_results.get("financial_analysis", {})
        if financial:
            metrics.update(
                {
                    "revenue_growth_pct": financial.get("revenue_growth", 0) * 100,
                    "net_margin_pct": financial.get("net_margin", 0) * 100,
                    "roe_pct": financial.get("return_on_equity", 0) * 100,
                    "current_ratio": financial.get("current_ratio", 0),
                }
            )

        # Risk metrics
        risk = analysis_results.get("risk_assessment", {})
        if risk:
            metrics.update(
                {
                    "overall_risk": risk.get("overall_risk", "medium"),
                    "volatility": risk.get("volatility", 0),
                    "beta": risk.get("beta", 1.0),
                }
            )

        # Valuation metrics
        valuation = analysis_results.get("valuation", {})
        if valuation:
            metrics.update(
                {
                    "pe_ratio": valuation.get("pe_ratio", 0),
                    "market_cap": valuation.get("market_cap", 0),
                }
            )

        return metrics

    def _generate_financial_analysis_content(
        self, financial_data: Dict[str, Any]
    ) -> str:
        """Generate financial analysis content"""

        content_parts = []

        # Revenue analysis
        revenue_growth = financial_data.get("revenue_growth", 0)
        if revenue_growth > 0.1:
            content_parts.append(
                f"Revenue growth is strong at {revenue_growth*100:.1f}%, indicating healthy business expansion."
            )
        elif revenue_growth > 0:
            content_parts.append(
                f"Revenue is growing moderately at {revenue_growth*100:.1f}%."
            )
        else:
            content_parts.append(
                f"Revenue is declining at {revenue_growth*100:.1f}%, which is a concern."
            )

        # Profitability analysis
        net_margin = financial_data.get("net_margin", 0)
        if net_margin > 0.15:
            content_parts.append(
                f"Profitability is excellent with a net margin of {net_margin*100:.1f}%."
            )
        elif net_margin > 0.05:
            content_parts.append(
                f"Profitability is reasonable with a net margin of {net_margin*100:.1f}%."
            )
        elif net_margin > 0:
            content_parts.append(
                f"Profitability is low with a net margin of {net_margin*100:.1f}%."
            )
        else:
            content_parts.append("The company is not profitable.")

        # Efficiency analysis
        roe = financial_data.get("return_on_equity", 0)
        if roe > 0.15:
            content_parts.append(
                f"Return on equity is strong at {roe*100:.1f}%, indicating efficient use of shareholder capital."
            )
        elif roe > 0.08:
            content_parts.append(f"Return on equity is acceptable at {roe*100:.1f}%.")
        else:
            content_parts.append(
                f"Return on equity is low at {roe*100:.1f}%, suggesting inefficient capital allocation."
            )

        return " ".join(content_parts)

    def _create_financial_tables(
        self, financial_data: Dict[str, Any]
    ) -> List[pd.DataFrame]:
        """Create financial data tables"""

        tables = []

        # Income statement summary
        if "income_statement" in financial_data:
            inc_stmt = financial_data["income_statement"]
            if isinstance(inc_stmt, dict):
                df_income = pd.DataFrame([inc_stmt])
                tables.append(df_income)

        # Ratio table
        ratios = financial_data.get("ratios", {})
        if ratios:
            df_ratios = pd.DataFrame([ratios])
            tables.append(df_ratios)

        return tables

    def _generate_risk_assessment_content(self, risk_data: Dict[str, Any]) -> str:
        """Generate risk assessment content"""

        content_parts = []

        overall_risk = risk_data.get("overall_risk", "medium")
        volatility = risk_data.get("volatility", 0)
        beta = risk_data.get("beta", 1.0)

        content_parts.append(f"Overall risk level: {overall_risk.upper()}")

        if volatility > 0.3:
            content_parts.append(
                f"High volatility ({volatility*100:.1f}%) indicates significant price fluctuations."
            )
        elif volatility > 0.15:
            content_parts.append(
                f"Moderate volatility ({volatility*100:.1f}%) suggests typical market movements."
            )
        else:
            content_parts.append(
                f"Low volatility ({volatility*100:.1f}%) indicates relative price stability."
            )

        if beta > 1.5:
            content_parts.append(
                f"High beta ({beta:.2f}) means the stock is more volatile than the market."
            )
        elif beta > 0.8:
            content_parts.append(
                f"Market-like beta ({beta:.2f}) suggests movement in line with the overall market."
            )
        else:
            content_parts.append(
                f"Low beta ({beta:.2f}) indicates defensive characteristics."
            )

        return " ".join(content_parts)

    def _create_risk_charts(self, risk_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create risk assessment charts"""

        charts = []

        # Risk metrics radar chart
        radar_chart = PortfolioVisualizer.create_risk_metrics_chart(risk_data)
        if "error" not in radar_chart:
            charts.append({"title": "Risk Metrics Profile", **radar_chart})

        return charts

    def _generate_recommendation_content(self, analysis_results: Dict[str, Any]) -> str:
        """Generate investment recommendation content"""

        recommendation = analysis_results.get("recommendation", {})

        action = recommendation.get("action", "HOLD")
        confidence = recommendation.get("confidence", 0.5)
        time_horizon = recommendation.get("time_horizon", "Medium")
        rationale = recommendation.get("rationale", "")

        content = f"Investment Recommendation: {action}\n\n"

        if confidence > 0.7:
            content += f"Confidence: HIGH ({confidence*100:.0f}%)\n"
        elif confidence > 0.5:
            content += f"Confidence: MEDIUM ({confidence*100:.0f}%)\n"
        else:
            content += f"Confidence: LOW ({confidence*100:.0f}%)\n"

        content += f"Time Horizon: {time_horizon}\n\n"

        if rationale:
            content += f"Rationale: {rationale}\n"

        # Key factors
        key_factors = recommendation.get("key_factors", [])
        if key_factors:
            content += "\nKey Factors:\n"
            for factor in key_factors[:5]:  # Top 5 factors
                content += f"• {factor}\n"

        return content


class PortfolioReportGenerator(ReportGenerator):
    """Specialized report generator for portfolio analysis"""

    def generate_portfolio_report(
        self, portfolio_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate portfolio analysis report"""

        self.sections = []

        # Section 1: Portfolio Overview
        overview_section = ReportSection(
            title="Portfolio Overview",
            content=self._generate_portfolio_overview(portfolio_data),
            level=1,
            metrics=self._extract_portfolio_metrics(portfolio_data),
        )
        self.add_section(overview_section)

        # Section 2: Performance Analysis
        if "performance" in portfolio_data:
            perf_section = ReportSection(
                title="Performance Analysis",
                content=self._generate_performance_analysis(
                    portfolio_data["performance"]
                ),
                level=2,
                metrics=portfolio_data["performance"].get("summary_metrics", {}),
                charts=self._create_performance_charts(portfolio_data["performance"]),
            )
            self.add_section(perf_section)

        # Section 3: Holdings Analysis
        if "holdings" in portfolio_data:
            holdings_section = ReportSection(
                title="Holdings Analysis",
                content=self._generate_holdings_analysis(portfolio_data["holdings"]),
                level=2,
                tables=[pd.DataFrame(portfolio_data["holdings"])],
                charts=self._create_allocation_charts(portfolio_data["holdings"]),
            )
            self.add_section(holdings_section)

        # Section 4: Risk Assessment
        if "risk_metrics" in portfolio_data:
            risk_section = ReportSection(
                title="Risk Assessment",
                content=self._generate_portfolio_risk_analysis(
                    portfolio_data["risk_metrics"]
                ),
                level=2,
                metrics=portfolio_data["risk_metrics"],
            )
            self.add_section(risk_section)

        # Section 5: Recommendations
        if "recommendations" in portfolio_data:
            rec_section = ReportSection(
                title="Recommendations",
                content=self._generate_portfolio_recommendations(
                    portfolio_data["recommendations"]
                ),
                level=2,
            )
            self.add_section(rec_section)

        # Generate report
        report = {
            "html": self.generate_html_report(),
            "json": self.generate_json_report(),
            "pdf_available": False,  # Would generate PDF if needed
            "sections": len(self.sections),
            "generated_at": datetime.now().isoformat(),
            "portfolio_id": portfolio_data.get("portfolio_id", "Unknown"),
        }

        return report

    def _generate_portfolio_overview(self, portfolio_data: Dict[str, Any]) -> str:
        """Generate portfolio overview"""

        portfolio_id = portfolio_data.get("portfolio_id", "Unknown")
        portfolio_name = portfolio_data.get("name", portfolio_id)
        current_value = portfolio_data.get("current_value", 0)
        total_return = portfolio_data.get("total_return_pct", 0)

        content = f"Portfolio: {portfolio_name} ({portfolio_id})\n\n"
        content += f"Current Value: ${current_value:,.2f}\n"
        content += f"Total Return: {total_return:.2f}%\n\n"

        if "strategy" in portfolio_data:
            content += f"Strategy: {portfolio_data['strategy']}\n"

        if "risk_tolerance" in portfolio_data:
            content += f"Risk Tolerance: {portfolio_data['risk_tolerance']}\n"

        return content

    def _extract_portfolio_metrics(
        self, portfolio_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Extract portfolio metrics"""

        metrics = {
            "portfolio_id": portfolio_data.get("portfolio_id", "Unknown"),
            "current_value": portfolio_data.get("current_value", 0),
            "total_return_pct": portfolio_data.get("total_return_pct", 0),
            "holdings_count": len(portfolio_data.get("holdings", [])),
        }

        if "performance" in portfolio_data:
            perf = portfolio_data["performance"]
            metrics.update(
                {
                    "ytd_return": perf.get("ytd_return", 0),
                    "annualized_return": perf.get("annualized_return", 0),
                    "sharpe_ratio": perf.get("sharpe_ratio", 0),
                }
            )

        return metrics

    def _generate_performance_analysis(self, performance_data: Dict[str, Any]) -> str:
        """Generate performance analysis content"""

        content = ""

        annualized_return = performance_data.get("annualized_return", 0)
        sharpe_ratio = performance_data.get("sharpe_ratio", 0)
        max_drawdown = performance_data.get("max_drawdown_pct", 0)

        if annualized_return > 0.1:
            content += f"Strong annualized return of {annualized_return*100:.1f}%. "
        elif annualized_return > 0:
            content += f"Positive annualized return of {annualized_return*100:.1f}%. "
        else:
            content += f"Negative annualized return of {annualized_return*100:.1f}%. "

        if sharpe_ratio > 1.0:
            content += f"Excellent risk-adjusted returns (Sharpe: {sharpe_ratio:.2f}). "
        elif sharpe_ratio > 0.5:
            content += f"Good risk-adjusted returns (Sharpe: {sharpe_ratio:.2f}). "
        else:
            content += f"Poor risk-adjusted returns (Sharpe: {sharpe_ratio:.2f}). "

        if max_drawdown > 0.20:
            content += f"High maximum drawdown of {max_drawdown*100:.1f}% indicates significant risk."
        elif max_drawdown > 0.10:
            content += f"Moderate maximum drawdown of {max_drawdown*100:.1f}%."
        else:
            content += f"Low maximum drawdown of {max_drawdown*100:.1f}%."

        return content

    def _create_performance_charts(
        self, performance_data: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Create performance charts"""

        charts = []

        # Performance history chart
        if "history" in performance_data:
            perf_chart = PortfolioVisualizer.create_performance_chart(
                performance_data["history"]
            )
            if "error" not in perf_chart:
                charts.append({"title": "Performance History", **perf_chart})

        return charts

    def _generate_holdings_analysis(self, holdings: List[Dict[str, Any]]) -> str:
        """Generate holdings analysis content"""

        if not holdings:
            return "No holdings in portfolio."

        total_value = sum(h.get("current_value", 0) for h in holdings)

        content = f"Total Holdings: {len(holdings)}\n"
        content += f"Portfolio Value: ${total_value:,.2f}\n\n"

        # Top holdings
        sorted_holdings = sorted(
            holdings, key=lambda x: x.get("current_value", 0), reverse=True
        )
        top_holdings = sorted_holdings[:5]

        content += "Top 5 Holdings:\n"
        for i, holding in enumerate(top_holdings, 1):
            ticker = holding.get("ticker", "Unknown")
            value = holding.get("current_value", 0)
            weight = (value / total_value * 100) if total_value > 0 else 0
            content += f"{i}. {ticker}: ${value:,.2f} ({weight:.1f}%)\n"

        # Concentration analysis
        if len(holdings) > 0:
            top_5_weight = (
                sum(
                    (h.get("current_value", 0) / total_value * 100)
                    for h in top_holdings
                )
                if total_value > 0
                else 0
            )

            if top_5_weight > 60:
                content += (
                    f"\nHigh concentration in top 5 holdings ({top_5_weight:.1f}%)."
                )
            elif top_5_weight > 40:
                content += (
                    f"\nModerate concentration in top 5 holdings ({top_5_weight:.1f}%)."
                )
            else:
                content += f"\nGood diversification with top 5 holdings at {top_5_weight:.1f}%."

        return content

    def _create_allocation_charts(
        self, holdings: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Create allocation charts"""

        charts = []

        # Allocation pie chart
        allocation_chart = PortfolioVisualizer.create_portfolio_allocation_chart(
            holdings
        )
        if "error" not in allocation_chart:
            charts.append({"title": "Portfolio Allocation", **allocation_chart})

        # Holdings performance chart
        perf_data = []
        for holding in holdings:
            if "ticker" in holding and "return_pct" in holding:
                perf_data.append(
                    {"ticker": holding["ticker"], "return_pct": holding["return_pct"]}
                )

        if perf_data:
            holdings_chart = PortfolioVisualizer.create_holdings_performance_chart(
                perf_data
            )
            if "error" not in holdings_chart:
                charts.append({"title": "Holdings Performance", **holdings_chart})

        return charts

    def _generate_portfolio_risk_analysis(self, risk_metrics: Dict[str, Any]) -> str:
        """Generate portfolio risk analysis"""

        content = ""

        volatility = risk_metrics.get("volatility", 0)
        var_95 = risk_metrics.get("var_95", 0)
        beta = risk_metrics.get("beta", 1.0)

        if volatility > 0.25:
            content += f"High portfolio volatility ({volatility*100:.1f}%). "
        elif volatility > 0.15:
            content += f"Moderate portfolio volatility ({volatility*100:.1f}%). "
        else:
            content += f"Low portfolio volatility ({volatility*100:.1f}%). "

        content += f"\n95% Value at Risk: {var_95*100:.1f}% "
        if var_95 > 0.05:
            content += "(High risk of significant losses)"
        elif var_95 > 0.03:
            content += "(Moderate risk)"
        else:
            content += "(Low risk)"

        content += f"\nPortfolio Beta: {beta:.2f} "
        if beta > 1.2:
            content += "(More volatile than market)"
        elif beta > 0.8:
            content += "(Market-like volatility)"
        else:
            content += "(Less volatile than market)"

        return content

    def _generate_portfolio_recommendations(
        self, recommendations: List[Dict[str, Any]]
    ) -> str:
        """Generate portfolio recommendations"""

        if not recommendations:
            return "No specific recommendations at this time."

        content = "Recommended Actions:\n\n"

        for i, rec in enumerate(recommendations, 1):
            action = rec.get("action", "")
            reason = rec.get("reason", "")
            priority = rec.get("priority", "medium")

            priority_symbol = {"high": "[HIGH]", "medium": "[MED]", "low": "[LOW]"}.get(
                priority, "[NONE]"
            )

            content += f"{priority_symbol} {i}. {action}\n"
            content += f"   Reason: {reason}\n\n"

        return content


class ResearchReportGenerator(ReportGenerator):
    """Specialized report generator for research"""

    def generate_market_research_report(
        self, research_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate market research report"""

        self.sections = []

        # Section 1: Executive Summary
        exec_section = ReportSection(
            title="Executive Summary",
            content=research_data.get("executive_summary", ""),
            level=1,
            metrics=self._extract_research_metrics(research_data),
        )
        self.add_section(exec_section)

        # Section 2: Market Overview
        if "market_data" in research_data:
            market_section = ReportSection(
                title="Market Overview",
                content=self._generate_market_overview(research_data["market_data"]),
                level=2,
                metrics=research_data["market_data"].get("key_metrics", {}),
            )
            self.add_section(market_section)

        # Section 3: Trend Analysis
        if "trend_analysis" in research_data:
            trend_section = ReportSection(
                title="Trend Analysis",
                content=research_data["trend_analysis"].get("analysis", ""),
                level=2,
                charts=self._create_trend_charts(research_data["trend_analysis"]),
            )
            self.add_section(trend_section)

        # Section 4: Competitive Landscape
        if "competition_analysis" in research_data:
            comp_section = ReportSection(
                title="Competitive Landscape",
                content=self._generate_competition_analysis(
                    research_data["competition_analysis"]
                ),
                level=2,
                tables=self._create_competition_tables(
                    research_data["competition_analysis"]
                ),
            )
            self.add_section(comp_section)

        # Section 5: Investment Thesis
        if "investment_thesis" in research_data:
            thesis_section = ReportSection(
                title="Investment Thesis",
                content=self._generate_investment_thesis(
                    research_data["investment_thesis"]
                ),
                level=2,
            )
            self.add_section(thesis_section)

        # Generate report
        report = {
            "html": self.generate_html_report(),
            "json": self.generate_json_report(),
            "report_id": research_data.get(
                "research_id", f"RES-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            ),
            "topic": research_data.get("topic", "Unknown"),
            "sections": len(self.sections),
            "generated_at": datetime.now().isoformat(),
        }

        return report

    def _extract_research_metrics(
        self, research_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Extract research metrics"""

        metrics = {
            "topic": research_data.get("topic", "Unknown"),
            "region": research_data.get("region", "Global"),
            "time_frame": research_data.get("time_frame", "N/A"),
        }

        if "market_data" in research_data:
            market = research_data["market_data"]
            metrics.update(
                {
                    "market_size": market.get("market_size"),
                    "growth_rate": (
                        market.get("growth_rate", 0) * 100
                        if market.get("growth_rate")
                        else None
                    ),
                }
            )

        if "investment_thesis" in research_data:
            thesis = research_data["investment_thesis"]
            metrics.update(
                {
                    "recommendation": thesis.get("recommendation", "NEUTRAL"),
                    "confidence": thesis.get("confidence", 0.5) * 100,
                }
            )

        return metrics

    def _generate_market_overview(self, market_data: Dict[str, Any]) -> str:
        """Generate market overview content"""

        content = ""

        market_size = market_data.get("market_size")
        growth_rate = market_data.get("growth_rate", 0)

        if market_size:
            content += f"Market Size: ${market_size:,.0f}\n"

        if growth_rate > 0.1:
            content += f"High growth market ({growth_rate*100:.1f}% CAGR)\n"
        elif growth_rate > 0.05:
            content += f"Growing market ({growth_rate*100:.1f}% CAGR)\n"
        elif growth_rate > 0:
            content += f"Slow growth market ({growth_rate*100:.1f}% CAGR)\n"
        else:
            content += f"Declining market ({growth_rate*100:.1f}% CAGR)\n"

        if "key_drivers" in market_data:
            drivers = market_data["key_drivers"]
            if drivers:
                content += f"\nKey Market Drivers:\n"
                for driver in drivers[:3]:
                    content += f"• {driver}\n"

        return content

    def _create_trend_charts(self, trend_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create trend analysis charts"""

        charts = []

        # Trend visualization
        trend_viz = create_trend_visualization(trend_data)
        if "error" not in trend_viz:
            charts.append({"title": "Trend Analysis", **trend_viz})

        return charts

    def _generate_competition_analysis(self, competition_data: Dict[str, Any]) -> str:
        """Generate competition analysis"""

        if not competition_data:
            return "No competition data available."

        content = ""

        competitors = competition_data.get("competitors", [])
        market_share = competition_data.get("market_share", {})

        content += f"Number of major competitors: {len(competitors)}\n\n"

        if market_share:
            content += "Market Share Distribution:\n"
            for company, share in list(market_share.items())[:5]:
                content += f"• {company}: {share:.1f}%\n"

        if "competitive_advantages" in competition_data:
            advantages = competition_data["competitive_advantages"]
            if advantages:
                content += "\nKey Competitive Advantages in Market:\n"
                for advantage in advantages[:3]:
                    content += f"• {advantage}\n"

        return content

    def _create_competition_tables(
        self, competition_data: Dict[str, Any]
    ) -> List[pd.DataFrame]:
        """Create competition analysis tables"""

        tables = []

        if "competitors" in competition_data:
            competitors = competition_data["competitors"]
            if competitors:
                df_competitors = pd.DataFrame(competitors)
                tables.append(df_competitors)

        return tables

    def _generate_investment_thesis(self, thesis_data: Dict[str, Any]) -> str:
        """Generate investment thesis"""

        content = ""

        recommendation = thesis_data.get("recommendation", "NEUTRAL")
        confidence = thesis_data.get("confidence", 0.5)
        rationale = thesis_data.get("rationale", "")
        time_horizon = thesis_data.get("time_horizon", "Medium")

        content += f"Recommendation: {recommendation}\n"
        content += f"Confidence: {confidence*100:.0f}%\n"
        content += f"Time Horizon: {time_horizon}\n\n"

        if rationale:
            content += f"Rationale:\n{rationale}\n\n"

        if "key_risks" in thesis_data:
            risks = thesis_data["key_risks"]
            if risks:
                content += "Key Risks:\n"
                for risk in risks[:5]:
                    content += f"• {risk}\n"

        if "catalysts" in thesis_data:
            catalysts = thesis_data["catalysts"]
            if catalysts:
                content += "\nPotential Catalysts:\n"
                for catalyst in catalysts[:3]:
                    content += f"• {catalyst}\n"

        return content


def generate_citation_report(sources: List[Dict[str, Any]]) -> str:
    """Generate citation report for research sources"""

    if not sources:
        return "No sources cited."

    report = "Citations:\n\n"

    for i, source in enumerate(sources, 1):
        title = source.get("title", "Untitled")
        url = source.get("url", "No URL")
        credibility = source.get("credibility", 0.5)

        credibility_str = ""
        if credibility > 0.8:
            credibility_str = " (High credibility)"
        elif credibility > 0.6:
            credibility_str = " (Medium credibility)"
        else:
            credibility_str = " (Low credibility)"

        report += f"{i}. {title}{credibility_str}\n"
        report += f"   Source: {url}\n\n"

    return report


def generate_rebalancing_report(rebalance_data: Dict[str, Any]) -> Dict[str, Any]:
    """Generate rebalancing execution report"""

    report = {
        "rebalancing_id": rebalance_data.get("rebalancing_id", "Unknown"),
        "portfolio_id": rebalance_data.get("portfolio_id", "Unknown"),
        "execution_date": datetime.now().strftime("%Y-%m-%d"),
        "summary": rebalance_data.get("execution_summary", {}),
        "transactions": [],
    }

    if "transactions" in rebalance_data:
        for txn in rebalance_data["transactions"]:
            report["transactions"].append(
                {
                    "ticker": txn.get("ticker"),
                    "action": txn.get("transaction_type"),
                    "quantity": txn.get("quantity"),
                    "price": txn.get("price"),
                    "amount": txn.get("total_amount"),
                    "notes": txn.get("notes", ""),
                }
            )

    return report
