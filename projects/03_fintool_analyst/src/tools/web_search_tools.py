# src/tools/web_search_tools.py
import requests
import json
from typing import Dict, Any, List, Optional
from datetime import datetime
import asyncio
from bs4 import BeautifulSoup
import re

from .tool_registry import tool_registry, ToolCategory
from config.settings import settings


class WebSearchTools:
    """Web search and data extraction tools"""

    def __init__(self):
        self.serper_api_key = settings.serper_api_key
        self.headers = (
            {"X-API-KEY": self.serper_api_key, "Content-Type": "application/json"}
            if self.serper_api_key
            else {}
        )

    @tool_registry.register_tool(
        name="search_web",
        description="Search the web for financial news and information",
        category=ToolCategory.WEB_SEARCH,
        tags=["search", "news", "research"],
        requires_auth=True,
    )
    async def search_web(
        self,
        query: str,
        num_results: int = 10,
        search_type: str = "news",  # "news", "search", "financial"
    ) -> Dict[str, Any]:
        """Search the web using Serper API"""
        try:
            if not self.serper_api_key:
                return {"error": "Serper API key not configured"}

            # Prepare search parameters
            params = {"q": query, "num": num_results}

            # Adjust for different search types
            if search_type == "news":
                params["tbm"] = "nws"
            elif search_type == "financial":
                params["q"] = f"financial {query}"

            # Make request
            response = requests.post(
                "https://google.serper.dev/search", headers=self.headers, json=params
            )

            if response.status_code != 200:
                return {"error": f"Search failed: {response.status_code}"}

            results = response.json()

            # Process results
            processed_results = []
            if search_type == "news":
                for item in results.get("news", [])[:num_results]:
                    processed_results.append(
                        {
                            "title": item.get("title", ""),
                            "snippet": item.get("snippet", ""),
                            "link": item.get("link", ""),
                            "date": item.get("date", ""),
                            "source": item.get("source", ""),
                        }
                    )
            else:
                for item in results.get("organic", [])[:num_results]:
                    processed_results.append(
                        {
                            "title": item.get("title", ""),
                            "snippet": item.get("snippet", ""),
                            "link": item.get("link", ""),
                            "source": self._extract_source(item.get("link", "")),
                        }
                    )

            return {
                "query": query,
                "search_type": search_type,
                "results": processed_results,
                "total_found": len(processed_results),
                "timestamp": datetime.now().isoformat(),
            }

        except Exception as e:
            return {"error": f"Web search failed: {str(e)}"}

    @tool_registry.register_tool(
        name="get_financial_news",
        description="Get latest financial news for specific symbols or topics",
        category=ToolCategory.WEB_SEARCH,
        tags=["news", "financial", "market"],
        requires_auth=True,
    )
    async def get_financial_news(
        self,
        symbol: Optional[str] = None,
        topic: Optional[str] = None,
        num_articles: int = 5,
    ) -> Dict[str, Any]:
        """Get financial news"""
        try:
            # Build query
            query_parts = []
            if symbol:
                query_parts.append(f"{symbol} stock")
            if topic:
                query_parts.append(topic)

            if not query_parts:
                query_parts.append("financial markets")

            query = " ".join(query_parts)

            return await self.search_web(
                query=query, num_results=num_articles, search_type="news"
            )

        except Exception as e:
            return {"error": f"Failed to get financial news: {str(e)}"}

    @tool_registry.register_tool(
        name="extract_web_content",
        description="Extract and summarize content from a webpage",
        category=ToolCategory.WEB_SEARCH,
        tags=["extract", "scrape", "summarize"],
    )
    async def extract_web_content(
        self,
        url: str,
        extract_type: str = "summary",  # "summary", "full", "financial_data"
    ) -> Dict[str, Any]:
        """Extract content from webpage"""
        try:
            # Fetch webpage
            response = requests.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                },
                timeout=10,
            )

            if response.status_code != 200:
                return {"error": f"Failed to fetch page: {response.status_code}"}

            # Parse HTML
            soup = BeautifulSoup(response.content, "html.parser")

            # Remove unwanted elements
            for element in soup(["script", "style", "nav", "footer", "header"]):
                element.decompose()

            # Extract text
            text = soup.get_text()
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = "\n".join(chunk for chunk in chunks if chunk)

            # Extract based on type
            if extract_type == "summary":
                # Simple summary (first 500 chars)
                summary = text[:500] + "..." if len(text) > 500 else text
                content = summary
            elif extract_type == "financial_data":
                # Try to extract financial data
                content = self._extract_financial_data(text)
            else:
                content = text[:2000] + "..." if len(text) > 2000 else text

            # Extract metadata
            title = soup.title.string if soup.title else ""

            # Try to find date
            date_patterns = [
                r"\d{1,2}/\d{1,2}/\d{4}",
                r"\d{4}-\d{1,2}-\d{1,2}",
                r"[A-Z][a-z]+ \d{1,2}, \d{4}",
            ]

            date_found = None
            for pattern in date_patterns:
                match = re.search(pattern, text[:1000])
                if match:
                    date_found = match.group()
                    break

            return {
                "url": url,
                "title": title,
                "date": date_found,
                "content": content,
                "content_length": len(text),
                "extract_type": extract_type,
                "timestamp": datetime.now().isoformat(),
            }

        except Exception as e:
            return {"error": f"Failed to extract content: {str(e)}"}

    def _extract_source(self, url: str) -> str:
        """Extract source domain from URL"""
        import urllib.parse

        parsed = urllib.parse.urlparse(url)
        return parsed.netloc

    def _extract_financial_data(self, text: str) -> Dict[str, Any]:
        """Extract financial data from text"""
        # Look for common financial patterns
        patterns = {
            "revenue": r"(?:revenue|sales)[:\s\$]*([\d,\.]+)\s*(?:million|billion|M|B|USD)?",
            "profit": r"(?:profit|net income)[:\s\$]*([\d,\.]+)\s*(?:million|billion|M|B|USD)?",
            "eps": r"(?:EPS|earnings per share)[:\s\$]*([\d,\.]+)",
            "dividend": r"(?:dividend)[:\s\$]*([\d,\.]+)",
            "market_cap": r"(?:market cap|market capitalization)[:\s\$]*([\d,\.]+)\s*(?:million|billion|M|B|USD)?",
        }

        extracted = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                extracted[key] = match.group(1)

        return extracted


# Create instance and register tools
web_search_tools = WebSearchTools()

# Alias for backwards compatibility
WebSearchAgent = WebSearchTools
