"""Web search tool with Tavily and SearchXNG fallback.

This module provides a unified web search interface that automatically handles
failover between search providers. Complexity of API differences, error handling,
and rate limiting is hidden behind a simple search interface.

Design philosophy:
- Deep module: Complex provider logic hidden behind simple search() method
- Define errors out of existence: Auto-fallback means partial failures don't propagate
- Information hiding: Callers don't know or care which provider is used
"""

import asyncio
import logging
from types import TracebackType
from typing import Optional, Type

import httpx
from tavily import TavilyClient

from ..models import Source

logger = logging.getLogger(__name__)


class WebSearchTool:
    """Unified web search tool with automatic provider fallback.

    This tool attempts to use Tavily first (when API key is available),
    then falls back to SearchXNG if Tavily fails or is unavailable.

    Design rationale: By handling fallback logic internally, we prevent
    every caller from needing to implement retry/fallback logic. This
    pulls complexity downward into the module.
    """

    def __init__(
        self,
        tavily_api_key: Optional[str] = None,
        searchxng_url: str = "https://search.sapti.me",
    ):
        """Initialize the web search tool.

        Args:
            tavily_api_key: Tavily API key (optional, will use SearchXNG if not provided)
            searchxng_url: Base URL for SearchXNG instance (default: public instance)

        Note: searchxng_url default is a public instance. For production use,
        consider hosting your own SearchXNG instance for better reliability.
        """
        self._tavily_client = TavilyClient(api_key=tavily_api_key) if tavily_api_key else None
        self._searchxng_url = searchxng_url
        self._http_client = httpx.AsyncClient(timeout=30.0)

    async def search(
        self,
        query: str,
        max_results: int = 10,
        search_depth: str = "advanced",
    ) -> list[Source]:
        """Perform a web search and return structured results.

        This method tries Tavily first (if available), then falls back to
        SearchXNG if needed. The caller doesn't need to know which provider
        was used - they just get back a list of Sources.

        Design: This is the core interface of the module. Simple signature,
        powerful functionality. All error handling and provider switching
        is internal.

        Args:
            query: Search query string
            max_results: Maximum number of results to return (default: 10)
            search_depth: Search depth for Tavily ("basic" or "advanced")

        Returns:
            List of Source objects with search results. Returns empty list
            if both providers fail (defining failure out of existence - an
            empty result set is valid, not an error).
        """
        # Try Tavily first
        if self._tavily_client:
            try:
                # Tavily client is synchronous, so we run it in a thread pool
                results = await asyncio.to_thread(
                    self._search_tavily, query, max_results, search_depth
                )
                if results:
                    logger.info(f"Tavily search successful: {len(results)} results")
                    return results
            except Exception as e:
                logger.warning(f"Tavily search failed: {e}. Falling back to SearchXNG.")

        # Fallback to SearchXNG
        try:
            results = await self._search_searchxng(query, max_results)
            logger.info(f"SearchXNG search successful: {len(results)} results")
            return results
        except Exception as e:
            logger.error(f"SearchXNG search failed: {e}")
            # Return empty list rather than raising - defines error out of existence
            return []

    def _search_tavily(
        self,
        query: str,
        max_results: int,
        search_depth: str,
    ) -> list[Source]:
        """Search using Tavily API.

        This is a synchronous method because Tavily client is synchronous.
        It's wrapped with asyncio.to_thread() when called from async context.

        Why private: Implementation detail. Callers use search(), not this method.

        Args:
            query: Search query
            max_results: Max results to return
            search_depth: "basic" or "advanced"

        Returns:
            List of Source objects

        Raises:
            Exception: If Tavily API call fails
        """
        # Tavily client is synchronous
        response = self._tavily_client.search(
            query=query,
            max_results=max_results,
            search_depth=search_depth,
            include_answer=False,  # We'll generate our own summaries
        )

        sources = []
        for result in response.get("results", []):
            source = Source(
                title=result.get("title", "Untitled"),
                url=result.get("url", ""),
                summary=result.get("content", ""),
                relevance_score=result.get("score"),
                source_type="web",
            )
            sources.append(source)

        return sources

    async def _search_searchxng(
        self,
        query: str,
        max_results: int,
    ) -> list[Source]:
        """Search using SearchXNG API.

        Why private: Implementation detail. Callers use search(), not this method.

        SearchXNG is an open-source metasearch engine that aggregates results
        from multiple search engines without tracking users.

        Args:
            query: Search query
            max_results: Max results to return

        Returns:
            List of Source objects

        Raises:
            Exception: If SearchXNG API call fails
        """
        params = {
            "q": query,
            "format": "json",
            "pageno": 1,
        }

        response = await self._http_client.get(
            f"{self._searchxng_url}/search",
            params=params,
        )
        response.raise_for_status()

        data = response.json()
        sources = []

        for result in data.get("results", [])[:max_results]:
            # SearchXNG doesn't provide relevance scores
            # We could implement our own scoring based on position, but
            # for now we'll leave it as None
            source = Source(
                title=result.get("title", "Untitled"),
                url=result.get("url", ""),
                summary=result.get("content", result.get("description", "")),
                relevance_score=None,
                source_type="web",
            )
            sources.append(source)

        return sources

    async def close(self) -> None:
        """Close HTTP client connections.

        Call this when done with the search tool to clean up resources.
        This follows proper resource management patterns.
        """
        await self._http_client.aclose()

    async def __aenter__(self) -> "WebSearchTool":
        """Async context manager entry."""
        return self

    async def __aexit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        """Async context manager exit - ensures cleanup."""
        await self.close()
