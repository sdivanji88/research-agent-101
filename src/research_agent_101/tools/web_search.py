"""Search using only explicitly configured web providers."""

import asyncio
import logging
from types import TracebackType
from typing import Optional, Type

import httpx
from tavily import TavilyClient

from ..models import Source
from ..utils.config import https_endpoint

logger = logging.getLogger(__name__)


class WebSearchTool:
    """Try Tavily first and use SearXNG only when its URL is configured."""

    def __init__(
        self,
        tavily_api_key: Optional[str] = None,
        searchxng_url: Optional[str] = None,
    ):
        self._searchxng_url = https_endpoint(searchxng_url)
        key = (tavily_api_key or "").strip()
        self._tavily_client = TavilyClient(api_key=key) if key else None
        self._http_client = httpx.AsyncClient(timeout=30.0) if self._searchxng_url else None

    @property
    def enabled(self) -> bool:
        return self._tavily_client is not None or self._searchxng_url is not None

    async def search(
        self,
        query: str,
        max_results: int = 10,
        search_depth: str = "advanced",
    ) -> list[Source]:
        """Return sources from configured providers, or an empty list if unavailable."""
        if self._tavily_client:
            try:
                # Tavily client is synchronous, so we run it in a thread pool
                results = await asyncio.to_thread(
                    self._search_tavily, query, max_results, search_depth
                )
                if results:
                    logger.info(f"Tavily search successful: {len(results)} results")
                    return results
            except Exception:
                logger.warning("Tavily search failed")

        if not self._searchxng_url:
            return []

        try:
            results = await self._search_searchxng(query, max_results)
            logger.info(f"SearXNG search successful: {len(results)} results")
            return results
        except Exception:
            logger.error("SearXNG search failed")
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
        """Search using SearXNG API.

        Why private: Implementation detail. Callers use search(), not this method.

        SearXNG is an open-source metasearch engine that aggregates results
        from multiple search engines.

        Args:
            query: Search query
            max_results: Max results to return

        Returns:
            List of Source objects

        Raises:
            Exception: If SearXNG API call fails
        """
        if self._http_client is None:
            return []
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
            # SearXNG doesn't provide relevance scores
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
        if self._http_client is not None:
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
