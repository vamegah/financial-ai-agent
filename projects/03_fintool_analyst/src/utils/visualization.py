# src/utils/visualization.py
from typing import Dict, List, Any, Optional, Tuple
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import base64
from io import BytesIO


class PortfolioVisualizer:
    """Visualization utilities for portfolio data"""

    @staticmethod
    def create_portfolio_allocation_chart(
        holdings: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Create pie chart for portfolio allocation"""

        if not holdings:
            return {"error": "No holdings data provided"}

        # Prepare data
        df = pd.DataFrame(holdings)

        # Calculate current values if not present
        if "current_value" not in df.columns and all(
            col in df.columns for col in ["quantity", "current_price"]
        ):
            df["current_value"] = df["quantity"] * df["current_price"]
        elif "current_value" not in df.columns:
            df["current_value"] = df.get("quantity", 1) * df.get("average_cost", 1)

        # Group by sector if available
        if "sector" in df.columns:
            sector_data = df.groupby("sector")["current_value"].sum().reset_index()
            labels = sector_data["sector"]
            values = sector_data["current_value"]
            title = "Portfolio Allocation by Sector"
        elif "asset_class" in df.columns:
            asset_data = df.groupby("asset_class")["current_value"].sum().reset_index()
            labels = asset_data["asset_class"]
            values = asset_data["current_value"]
            title = "Portfolio Allocation by Asset Class"
        else:
            # Use tickers
            labels = df["ticker"]
            values = df["current_value"]
            title = "Portfolio Allocation by Holding"

        # Create pie chart
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.3,
                    textinfo="label+percent",
                    insidetextorientation="radial",
                )
            ]
        )

        fig.update_layout(title=title, showlegend=True, height=500)

        return PortfolioVisualizer._figure_to_dict(fig)

    @staticmethod
    def create_performance_chart(
        performance_data: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Create performance line chart"""

        if not performance_data:
            return {"error": "No performance data provided"}

        df = pd.DataFrame(performance_data)

        # Ensure date column is datetime
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            x_col = "date"
            x_title = "Date"
        elif "period" in df.columns:
            df["period"] = pd.to_datetime(df["period"])
            x_col = "period"
            x_title = "Period"
        else:
            # Use index
            df["index"] = range(len(df))
            x_col = "index"
            x_title = "Period"

        # Create figure with secondary y-axis
        fig = make_subplots(specs=[[{"secondary_y": True}]])

        # Add value line
        if "value" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df[x_col],
                    y=df["value"],
                    mode="lines+markers",
                    name="Portfolio Value",
                    line=dict(color="blue", width=2),
                ),
                secondary_y=False,
            )

        # Add benchmark if available
        if "benchmark_value" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df[x_col],
                    y=df["benchmark_value"],
                    mode="lines",
                    name="Benchmark",
                    line=dict(color="gray", width=1, dash="dash"),
                ),
                secondary_y=False,
            )

        # Add returns if available
        if "return_pct" in df.columns:
            fig.add_trace(
                go.Bar(
                    x=df[x_col],
                    y=df["return_pct"],
                    name="Daily Return %",
                    marker_color=[
                        "green" if x >= 0 else "red" for x in df["return_pct"]
                    ],
                    opacity=0.3,
                ),
                secondary_y=True,
            )

        # Update layout
        fig.update_layout(
            title="Portfolio Performance",
            xaxis_title=x_title,
            yaxis_title="Value ($)",
            hovermode="x unified",
            height=500,
        )

        fig.update_yaxes(title_text="Value ($)", secondary_y=False)
        fig.update_yaxes(title_text="Return %", secondary_y=True)

        return PortfolioVisualizer._figure_to_dict(fig)

    @staticmethod
    def create_risk_metrics_chart(risk_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Create radar chart for risk metrics"""

        if not risk_metrics:
            return {"error": "No risk metrics provided"}

        # Extract metrics for radar chart
        metrics = [
            "volatility",
            "sharpe_ratio",
            "max_drawdown",
            "value_at_risk",
            "beta",
            "alpha",
        ]

        values = []
        labels = []

        for metric in metrics:
            if metric in risk_metrics:
                value = risk_metrics[metric]
                if isinstance(value, (int, float)):
                    # Normalize values for radar chart
                    if metric == "max_drawdown":
                        # Convert to positive and scale
                        normalized = min(abs(value) * 10, 100)
                    elif metric == "sharpe_ratio":
                        normalized = min(max(value * 20, 0), 100)
                    elif metric == "beta":
                        normalized = min(abs(value - 1) * 50, 100)
                    else:
                        normalized = min(abs(value) * 100, 100)

                    values.append(normalized)
                    labels.append(metric.replace("_", " ").title())

        if len(values) < 3:
            return {"error": "Insufficient metrics for radar chart"}

        # Create radar chart
        fig = go.Figure(
            data=go.Scatterpolar(
                r=values + [values[0]],  # Close the shape
                theta=labels + [labels[0]],
                fill="toself",
                line=dict(color="blue", width=2),
                marker=dict(size=8),
            )
        )

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            title="Risk Metrics Profile",
            showlegend=False,
            height=500,
        )

        return PortfolioVisualizer._figure_to_dict(fig)

    @staticmethod
    def create_correlation_matrix(
        returns_data: Dict[str, List[float]],
    ) -> Dict[str, Any]:
        """Create correlation matrix heatmap"""

        if not returns_data or len(returns_data) < 2:
            return {"error": "Need at least 2 assets for correlation matrix"}

        # Convert to DataFrame
        df = pd.DataFrame(returns_data)

        # Calculate correlation matrix
        corr_matrix = df.corr()

        # Create heatmap
        fig = go.Figure(
            data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.index,
                colorscale="RdBu",
                zmid=0,
                text=np.round(corr_matrix.values, 2),
                texttemplate="%{text}",
                textfont={"size": 10},
            )
        )

        fig.update_layout(
            title="Returns Correlation Matrix",
            xaxis_title="Assets",
            yaxis_title="Assets",
            height=500,
            width=600,
        )

        return PortfolioVisualizer._figure_to_dict(fig)

    @staticmethod
    def create_holdings_performance_chart(
        holdings_performance: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Create bar chart for individual holdings performance"""

        if not holdings_performance:
            return {"error": "No holdings performance data"}

        df = pd.DataFrame(holdings_performance)

        # Sort by performance
        if "return_pct" in df.columns:
            df = df.sort_values("return_pct", ascending=True)

            fig = go.Figure(
                data=[
                    go.Bar(
                        x=df["return_pct"],
                        y=df["ticker"],
                        orientation="h",
                        marker_color=[
                            "red" if x < 0 else "green" for x in df["return_pct"]
                        ],
                        text=[f"{x:.1f}%" for x in df["return_pct"]],
                        textposition="auto",
                    )
                ]
            )

            fig.update_layout(
                title="Holdings Performance",
                xaxis_title="Return %",
                yaxis_title="Ticker",
                height=max(300, len(df) * 30),
                showlegend=False,
            )

            return PortfolioVisualizer._figure_to_dict(fig)

        return {"error": "Missing return data"}

    @staticmethod
    def _figure_to_dict(fig: go.Figure) -> Dict[str, Any]:
        """Convert Plotly figure to dictionary for JSON serialization"""

        # Convert to JSON
        fig_dict = fig.to_dict()

        # Also create HTML representation
        html = fig.to_html(full_html=False, include_plotlyjs="cdn")

        # Create base64 encoded image for static display
        img_bytes = fig.to_image(format="png", width=800, height=500)
        img_base64 = base64.b64encode(img_bytes).decode("utf-8")

        return {
            "plotly_json": fig_dict,
            "html": html,
            "image_base64": img_base64,
            "image_format": "png",
            "generated_at": datetime.now().isoformat(),
        }


class FinancialChartGenerator:
    """Generate financial charts and visualizations"""

    @staticmethod
    def create_candlestick_chart(
        ohlc_data: List[Dict[str, Any]], title: str = "Price Chart"
    ) -> Dict[str, Any]:
        """Create candlestick chart from OHLC data"""

        if not ohlc_data:
            return {"error": "No OHLC data provided"}

        df = pd.DataFrame(ohlc_data)

        # Ensure required columns
        required_cols = ["date", "open", "high", "low", "close"]
        for col in required_cols:
            if col not in df.columns:
                return {"error": f"Missing required column: {col}"}

        df["date"] = pd.to_datetime(df["date"])

        # Create candlestick chart
        fig = go.Figure(
            data=[
                go.Candlestick(
                    x=df["date"],
                    open=df["open"],
                    high=df["high"],
                    low=df["low"],
                    close=df["close"],
                    name="Price",
                )
            ]
        )

        # Add volume if available
        if "volume" in df.columns:
            # Create separate subplot for volume
            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                row_heights=[0.7, 0.3],
            )

            # Add candlestick to first subplot
            fig.add_trace(
                go.Candlestick(
                    x=df["date"],
                    open=df["open"],
                    high=df["high"],
                    low=df["low"],
                    close=df["close"],
                    name="Price",
                ),
                row=1,
                col=1,
            )

            # Add volume bars to second subplot
            colors = [
                "red" if close < open else "green"
                for close, open in zip(df["close"], df["open"])
            ]

            fig.add_trace(
                go.Bar(
                    x=df["date"], y=df["volume"], name="Volume", marker_color=colors
                ),
                row=2,
                col=1,
            )

            fig.update_layout(
                title=title,
                yaxis_title="Price",
                yaxis2_title="Volume",
                xaxis2_title="Date",
                height=600,
                showlegend=False,
            )

            # Hide rangeslider
            fig.update_xaxes(rangeslider_visible=False)
            fig.update_xaxes(rangeslider_visible=False, row=2, col=1)

        else:
            fig.update_layout(
                title=title,
                yaxis_title="Price",
                xaxis_title="Date",
                height=500,
                showlegend=False,
            )
            fig.update_xaxes(rangeslider_visible=True)

        return PortfolioVisualizer._figure_to_dict(fig)

    @staticmethod
    def create_technical_indicators_chart(
        price_data: List[Dict[str, Any]], indicators: Dict[str, List[float]]
    ) -> Dict[str, Any]:
        """Create chart with technical indicators"""

        if not price_data:
            return {"error": "No price data provided"}

        df = pd.DataFrame(price_data)
        df["date"] = pd.to_datetime(df["date"])

        # Create subplots
        num_indicators = len(indicators)
        fig = make_subplots(
            rows=num_indicators + 1,  # +1 for price chart
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=["Price"] + list(indicators.keys()),
        )

        # Add price line
        if "close" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["date"],
                    y=df["close"],
                    mode="lines",
                    name="Price",
                    line=dict(color="blue", width=1),
                ),
                row=1,
                col=1,
            )

        # Add each indicator
        for i, (indicator_name, values) in enumerate(indicators.items(), start=2):
            if len(values) == len(df):
                fig.add_trace(
                    go.Scatter(
                        x=df["date"],
                        y=values,
                        mode="lines",
                        name=indicator_name,
                        line=dict(width=1),
                    ),
                    row=i,
                    col=1,
                )

        fig.update_layout(
            title="Technical Analysis",
            height=300 * (num_indicators + 1),
            showlegend=True,
            hovermode="x unified",
        )

        return PortfolioVisualizer._figure_to_dict(fig)

    @staticmethod
    def create_financial_ratio_chart(
        ratios: Dict[str, List[float]], periods: List[str]
    ) -> Dict[str, Any]:
        """Create chart for financial ratios over time"""

        if not ratios or not periods:
            return {"error": "No ratio data provided"}

        # Create subplots for different ratio categories
        categories = {
            "Profitability": ["roa", "roe", "roic", "gross_margin", "net_margin"],
            "Liquidity": ["current_ratio", "quick_ratio", "cash_ratio"],
            "Leverage": ["debt_to_equity", "debt_to_assets", "interest_coverage"],
            "Efficiency": [
                "asset_turnover",
                "inventory_turnover",
                "receivables_turnover",
            ],
        }

        # Filter categories that have data
        active_categories = []
        for category, ratio_list in categories.items():
            if any(ratio in ratios for ratio in ratio_list):
                active_categories.append(category)

        if not active_categories:
            return {"error": "No valid ratio data found"}

        fig = make_subplots(
            rows=len(active_categories),
            cols=1,
            shared_xaxes=True,
            subplot_titles=active_categories,
            vertical_spacing=0.1,
        )

        for row, category in enumerate(active_categories, start=1):
            for ratio in categories[category]:
                if ratio in ratios and len(ratios[ratio]) == len(periods):
                    fig.add_trace(
                        go.Scatter(
                            x=periods,
                            y=ratios[ratio],
                            mode="lines+markers",
                            name=ratio.upper(),
                            showlegend=(row == 1),  # Only show legend for first subplot
                        ),
                        row=row,
                        col=1,
                    )

            # Add zero line for reference
            fig.add_hline(
                y=0, line_dash="dash", line_color="gray", opacity=0.5, row=row, col=1
            )

        fig.update_layout(
            title="Financial Ratios Over Time",
            height=300 * len(active_categories),
            showlegend=True,
            hovermode="x unified",
        )

        return PortfolioVisualizer._figure_to_dict(fig)

    @staticmethod
    def create_waterfall_chart(
        financial_statement: Dict[str, float],
        title: str = "Financial Statement Waterfall",
    ) -> Dict[str, Any]:
        """Create waterfall chart for financial statement"""

        if not financial_statement:
            return {"error": "No financial statement data"}

        # Prepare data for waterfall
        categories = []
        values = []
        measures = []

        # Common income statement structure
        income_statement_order = [
            "revenue",
            "cogs",
            "gross_profit",
            "operating_expenses",
            "operating_income",
            "interest_expense",
            "tax_expense",
            "net_income",
        ]

        for item in income_statement_order:
            if item in financial_statement:
                value = financial_statement[item]

                categories.append(item.replace("_", " ").title())
                values.append(abs(value))

                if item == "revenue":
                    measures.append("absolute")  # Starting point
                elif item in [
                    "cogs",
                    "operating_expenses",
                    "interest_expense",
                    "tax_expense",
                ]:
                    measures.append("relative")  # Negative contributions
                else:
                    measures.append("total")  # Subtotals

        if len(values) < 3:
            return {"error": "Insufficient data for waterfall chart"}

        fig = go.Figure(
            go.Waterfall(
                name="",
                orientation="v",
                measure=measures,
                x=categories,
                y=values,
                textposition="outside",
                text=[f"${v:,.0f}" for v in values],
                connector={"line": {"color": "rgb(63, 63, 63)"}},
            )
        )

        # Color code
        colors = []
        for i, (cat, meas) in enumerate(zip(categories, measures)):
            if meas == "relative":
                colors.append("red")  # Expenses
            elif cat == "Net Income":
                colors.append("green" if values[i] >= 0 else "red")
            else:
                colors.append("blue")

        fig.update_traces(marker_color=colors)

        fig.update_layout(
            title=title,
            showlegend=False,
            height=500,
            yaxis_title="Amount ($)",
            xaxis_title="Category",
        )

        return PortfolioVisualizer._figure_to_dict(fig)


class ReportVisualizer:
    """Create visualizations for reports"""

    @staticmethod
    def create_executive_dashboard(data: Dict[str, Any]) -> Dict[str, Any]:
        """Create executive dashboard with multiple visualizations"""

        dashboard = {
            "visualizations": [],
            "metrics": {},
            "generated_at": datetime.now().isoformat(),
        }

        # Extract key metrics
        if "portfolio_metrics" in data:
            metrics = data["portfolio_metrics"]
            dashboard["metrics"] = {
                "total_value": metrics.get("current_value"),
                "total_return": metrics.get("total_return_pct"),
                "sharpe_ratio": metrics.get("sharpe_ratio"),
                "max_drawdown": metrics.get("max_drawdown_pct"),
            }

        # Create allocation chart if holdings data available
        if "holdings" in data:
            allocation_chart = PortfolioVisualizer.create_portfolio_allocation_chart(
                data["holdings"]
            )
            if "error" not in allocation_chart:
                dashboard["visualizations"].append(
                    {
                        "type": "allocation",
                        "title": "Portfolio Allocation",
                        "data": allocation_chart,
                    }
                )

        # Create performance chart if performance data available
        if "performance_history" in data:
            perf_chart = PortfolioVisualizer.create_performance_chart(
                data["performance_history"]
            )
            if "error" not in perf_chart:
                dashboard["visualizations"].append(
                    {
                        "type": "performance",
                        "title": "Performance History",
                        "data": perf_chart,
                    }
                )

        # Create risk metrics chart
        if "risk_metrics" in data:
            risk_chart = PortfolioVisualizer.create_risk_metrics_chart(
                data["risk_metrics"]
            )
            if "error" not in risk_chart:
                dashboard["visualizations"].append(
                    {
                        "type": "risk_metrics",
                        "title": "Risk Profile",
                        "data": risk_chart,
                    }
                )

        # Create holdings performance chart
        if "holdings_performance" in data:
            holdings_chart = PortfolioVisualizer.create_holdings_performance_chart(
                data["holdings_performance"]
            )
            if "error" not in holdings_chart:
                dashboard["visualizations"].append(
                    {
                        "type": "holdings_performance",
                        "title": "Holdings Performance",
                        "data": holdings_chart,
                    }
                )

        return dashboard

    @staticmethod
    def create_company_analysis_charts(company_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create charts for company analysis"""

        charts = {
            "financials": {},
            "valuation": {},
            "generated_at": datetime.now().isoformat(),
        }

        # Financial statement charts
        if "income_statement" in company_data:
            # Create waterfall chart for latest income statement
            latest_income = (
                company_data["income_statement"][0]
                if company_data["income_statement"]
                else {}
            )
            waterfall = FinancialChartGenerator.create_waterfall_chart(
                latest_income, "Income Statement Analysis"
            )
            if "error" not in waterfall:
                charts["financials"]["income_statement"] = waterfall

        # Ratio trends
        if "ratios" in company_data and "periods" in company_data:
            ratio_chart = FinancialChartGenerator.create_financial_ratio_chart(
                company_data["ratios"], company_data["periods"]
            )
            if "error" not in ratio_chart:
                charts["financials"]["ratios"] = ratio_chart

        # Stock price chart if available
        if "price_history" in company_data:
            price_chart = FinancialChartGenerator.create_candlestick_chart(
                company_data["price_history"],
                f"{company_data.get('ticker', 'Stock')} Price Chart",
            )
            if "error" not in price_chart:
                charts["valuation"]["price_chart"] = price_chart

        return charts

    @staticmethod
    def create_industry_comparison_chart(
        companies_data: List[Dict[str, Any]], metric: str = "pe_ratio"
    ) -> Dict[str, Any]:
        """Create comparison chart for multiple companies"""

        if not companies_data:
            return {"error": "No company data provided"}

        # Extract data for chart
        companies = []
        values = []
        colors = []

        for company in companies_data:
            ticker = company.get("ticker", "Unknown")
            value = company.get(metric)

            if value is not None:
                companies.append(ticker)
                values.append(value)

                # Color code based on value
                if metric == "pe_ratio":
                    if value < 15:
                        colors.append("green")
                    elif value < 25:
                        colors.append("yellow")
                    else:
                        colors.append("red")
                else:
                    colors.append("blue")

        if not values:
            return {"error": f"No data for metric: {metric}"}

        # Create bar chart
        fig = go.Figure(
            data=[
                go.Bar(
                    x=companies,
                    y=values,
                    marker_color=colors,
                    text=[f"{v:.2f}" for v in values],
                    textposition="auto",
                )
            ]
        )

        metric_name = metric.replace("_", " ").upper()
        fig.update_layout(
            title=f"Industry Comparison - {metric_name}",
            xaxis_title="Company",
            yaxis_title=metric_name,
            height=400,
            showlegend=False,
        )

        return PortfolioVisualizer._figure_to_dict(fig)


def create_industry_trend_chart(industry_data: Dict[str, Any]) -> Dict[str, Any]:
    """Create trend chart for industry analysis"""

    if "trends" not in industry_data:
        return {"error": "No trend data available"}

    trends = industry_data["trends"]

    # Create line chart for multiple trends
    fig = go.Figure()

    for trend_name, trend_data in trends.items():
        if isinstance(trend_data, list) and len(trend_data) > 0:
            periods = list(range(len(trend_data)))
            fig.add_trace(
                go.Scatter(
                    x=periods,
                    y=trend_data,
                    mode="lines+markers",
                    name=trend_name.replace("_", " ").title(),
                )
            )

    fig.update_layout(
        title="Industry Trends",
        xaxis_title="Period",
        yaxis_title="Value",
        hovermode="x unified",
        height=400,
    )

    return PortfolioVisualizer._figure_to_dict(fig)


def create_trend_visualization(trend_data: Dict[str, Any]) -> Dict[str, Any]:
    """Create visualization for trend analysis"""

    if "direction" not in trend_data:
        return {"error": "No trend direction data"}

    # Create gauge chart for trend strength
    trend_strength = trend_data.get("strength", 0.5)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=trend_strength * 100,
            title={"text": "Trend Strength"},
            domain={"x": [0, 1], "y": [0, 1]},
            gauge={
                "axis": {"range": [None, 100]},
                "bar": {"color": "darkblue"},
                "steps": [
                    {"range": [0, 33], "color": "lightgray"},
                    {"range": [33, 66], "color": "gray"},
                    {"range": [66, 100], "color": "darkgray"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": 80,
                },
            },
        )
    )

    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))

    return PortfolioVisualizer._figure_to_dict(fig)
