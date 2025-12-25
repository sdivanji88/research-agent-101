"""Arxiv search tool for finding academic papers.

This module provides a clean interface for searching Arxiv, hiding the complexity
of the Arxiv API, result parsing, and error handling.

Design philosophy:
- Deep module: Arxiv API complexity hidden behind simple search interface
- Information hiding: Callers don't need to understand Arxiv API structure
- Pull complexity downward: Date formatting, author parsing, etc. handled internally
"""

import asyncio
import logging
from datetime import datetime
from typing import Optional

import arxiv

from ..models import Source

logger = logging.getLogger(__name__)


class ArxivSearchTool:
    """Tool for searching academic papers on Arxiv.

    This tool provides a simple interface for searching Arxiv and returning
    results in our standard Source format. It handles API quirks, rate limiting,
    and result parsing internally.

    Design: Deep module with minimal interface. Callers just provide a query
    and get back Sources - they don't need to know about arxiv.Client,
    arxiv.Search, or result parsing.
    """

    def __init__(
        self,
        max_results_default: int = 10,
        sort_by: arxiv.SortCriterion = arxiv.SortCriterion.Relevance,
    ):
        """Initialize the Arxiv search tool.

        Args:
            max_results_default: Default maximum results if not specified in search()
            sort_by: Default sort criterion (Relevance, LastUpdatedDate, SubmittedDate)

        Note on sort_by: Relevance is best for research tasks. LastUpdatedDate
        might be useful for finding recent papers, but may miss highly relevant
        older papers.
        """
        self._client = arxiv.Client()
        self._max_results_default = max_results_default
        self._sort_by = sort_by

    async def search(
        self,
        query: str,
        max_results: Optional[int] = None,
        category: Optional[str] = None,
    ) -> list[Source]:
        """Search Arxiv for academic papers.

        This method searches Arxiv and returns results in our standard Source
        format. It handles query formatting, API calls, and result parsing.

        Design: Simple interface hiding complex Arxiv API. Callers get structured
        Sources without needing to understand Arxiv's data model.

        Args:
            query: Search query (can include field prefixes like "ti:quantum")
            max_results: Maximum results to return (uses default if not specified)
            category: Optional category filter (e.g., "cs.AI", "physics.quantum-ph")

        Returns:
            List of Source objects with paper information. Returns empty list
            if search fails (defines error out of existence - empty results are valid).

        Example queries:
            - "machine learning transformers"
            - "ti:quantum AND au:Einstein"  (title contains quantum, author is Einstein)
            - "cat:cs.AI AND abs:neural networks"  (AI category, abstract mentions neural networks)
        """
        if max_results is None:
            max_results = self._max_results_default

        # Add category filter to query if specified
        # This hides the complexity of Arxiv query syntax from callers
        if category:
            query = f"cat:{category} AND ({query})"

        try:
            # Arxiv client is synchronous, so we run it in a thread pool
            sources = await asyncio.to_thread(
                self._search_sync, query, max_results
            )
            logger.info(f"Arxiv search successful: {len(sources)} results")
            return sources

        except Exception as e:
            logger.error(f"Arxiv search failed: {e}")
            # Return empty list rather than raising - defines error out of existence
            return []

    def _search_sync(self, query: str, max_results: int) -> list[Source]:
        """Synchronous helper for searching Arxiv.

        This is a private helper that performs the actual synchronous Arxiv API call.
        It's wrapped with asyncio.to_thread() when called from async context.

        Args:
            query: Search query
            max_results: Maximum results to return

        Returns:
            List of Source objects
        """
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=self._sort_by,
        )

        sources = []
        for result in self._client.results(search):
            source = self._convert_to_source(result)
            sources.append(source)

        return sources

    def _convert_to_source(self, result: arxiv.Result) -> Source:
        """Convert an Arxiv result to our Source model.

        Why private: This is an implementation detail. Callers don't need to
        know about the conversion process or Arxiv's data structure.

        This method pulls complexity downward by handling:
        - Author name extraction and formatting
        - Date parsing and formatting
        - URL construction
        - Summary text cleaning

        Args:
            result: Arxiv Result object

        Returns:
            Source object in our standard format
        """
        # Extract author names (Arxiv provides Author objects)
        authors = [author.name for author in result.authors] if result.authors else None

        # Format publication date as ISO string
        # Arxiv provides datetime objects, we normalize to string
        pub_date = None
        if result.published:
            pub_date = result.published.strftime("%Y-%m-%d")

        # Clean up the summary (Arxiv summaries often have extra whitespace)
        summary = " ".join(result.summary.split()) if result.summary else None

        # Arxiv doesn't provide relevance scores - that's determined by sort order
        # We could assign synthetic scores based on position (1.0 for first, decreasing)
        # but None is more honest

        return Source(
            title=result.title,
            url=result.entry_id,  # This is the abs URL like "http://arxiv.org/abs/1234.5678"
            authors=authors,
            publication_date=pub_date,
            source_type="arxiv",
            relevance_score=None,
            summary=summary,
        )

    async def get_paper_details(self, arxiv_id: str) -> Optional[Source]:
        """Fetch detailed information about a specific paper by Arxiv ID.

        This is useful when you have an Arxiv ID (like "2103.12345") and want
        to get full paper details. It's a convenience method that wraps the
        Arxiv API's ID-based lookup.

        Args:
            arxiv_id: Arxiv paper ID (e.g., "2103.12345" or "2103.12345v2")

        Returns:
            Source object with paper details, or None if not found.
        """
        try:
            # Arxiv client is synchronous, so we run it in a thread pool
            return await asyncio.to_thread(self._get_paper_details_sync, arxiv_id)

        except Exception as e:
            logger.error(f"Failed to fetch paper {arxiv_id}: {e}")
            return None

    def _get_paper_details_sync(self, arxiv_id: str) -> Optional[Source]:
        """Synchronous helper for fetching paper details by ID.

        This is a private helper that performs the actual synchronous Arxiv API call.
        It's wrapped with asyncio.to_thread() when called from async context.

        Args:
            arxiv_id: Arxiv paper ID

        Returns:
            Source object with paper details, or None if not found
        """
        search = arxiv.Search(id_list=[arxiv_id])
        results = list(self._client.results(search))

        if results:
            return self._convert_to_source(results[0])
        else:
            logger.warning(f"No paper found for ID: {arxiv_id}")
            return None
