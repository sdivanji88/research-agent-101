"""Citation manager for consolidating and formatting sources.

This module handles source deduplication, organization, and citation formatting.
It pulls citation complexity into a single module rather than scattering it
across multiple agents.

Design philosophy:
- Single responsibility: Only manages citations, not research or synthesis
- Information hiding: Hides deduplication logic and citation formatting complexity
- Deep module: Simple interface (sources in, formatted citations out)
"""

import logging
from collections import defaultdict
from typing import Optional
from urllib.parse import urlparse

from ..models import Source

logger = logging.getLogger(__name__)


class CitationManager:
    """Manages sources and citations across multiple research agents.

    This class consolidates sources from different agents (WebSearch, Arxiv),
    removes duplicates, organizes them, and provides formatted citations.

    Design: Central authority for citation management. By consolidating citation
    logic here, we avoid duplication and ensure consistent formatting across
    the entire research output.

    Why not an agent: This doesn't interact with Claude or perform research.
    It's a pure data processing utility. Making it an agent would add unnecessary
    complexity (API clients, task handling, etc.).
    """

    def __init__(self):
        """Initialize the citation manager.

        Stateless design: Each method operates on the sources passed to it.
        No hidden state makes behavior predictable and testable.
        """
        pass

    def consolidate_sources(self, sources: list[Source]) -> list[Source]:
        """Consolidate sources from multiple agents, removing duplicates.

        This method:
        1. Removes duplicate sources (same URL)
        2. Merges information for duplicate URLs (keeping best data)
        3. Sorts by relevance score (if available)

        Design: Pulls deduplication complexity into a single place. Callers
        don't need to worry about duplicate detection or merging logic.

        Args:
            sources: List of sources from multiple agents

        Returns:
            Deduplicated and sorted list of sources
        """
        if not sources:
            return []

        # Group by URL (deduplication key)
        url_to_sources: dict[str, list[Source]] = defaultdict(list)
        for source in sources:
            # Normalize URL (remove fragments, ensure consistent formatting)
            normalized_url = self._normalize_url(source.url)
            url_to_sources[normalized_url].append(source)

        # For each URL, merge duplicates and keep the best version
        consolidated = []
        for url, source_list in url_to_sources.items():
            if len(source_list) == 1:
                consolidated.append(source_list[0])
            else:
                # Merge multiple sources with same URL
                merged = self._merge_sources(source_list)
                consolidated.append(merged)

        # Sort by relevance score (highest first), then by title
        # Sources without scores go to the end
        consolidated.sort(
            key=lambda s: (
                s.relevance_score if s.relevance_score is not None else -1,
                s.title,
            ),
            reverse=True,
        )

        logger.info(
            f"Consolidated {len(sources)} sources into {len(consolidated)} unique sources"
        )
        return consolidated

    def format_bibliography(
        self,
        sources: list[Source],
        style: str = "apa",
    ) -> str:
        """Format a bibliography section from sources.

        This generates a markdown-formatted bibliography that can be appended
        to research output. Citations are numbered for easy reference.

        Design: Centralizes bibliography formatting. Different citation styles
        can be supported without changing any agent code.

        Args:
            sources: List of sources to include in bibliography
            style: Citation style ("apa" is currently the only supported value)

        Returns:
            Markdown-formatted bibliography section
        """
        if not sources:
            return "## References\n\nNo sources cited."

        bibliography = "## References\n\n"

        for i, source in enumerate(sources, start=1):
            citation = source.to_citation(style=style)
            bibliography += f"{i}. {citation}\n\n"

        return bibliography

    def organize_by_type(
        self, sources: list[Source]
    ) -> dict[str, list[Source]]:
        """Organize sources by type (web, arxiv, etc.).

        This is useful for displaying sources in categorized sections
        (e.g., "Academic Papers" vs. "Web Sources").

        Design: Simple utility that pulls categorization logic into one place.

        Args:
            sources: List of sources to organize

        Returns:
            Dictionary mapping source_type to list of sources
        """
        organized: dict[str, list[Source]] = defaultdict(list)

        for source in sources:
            organized[source.source_type].append(source)

        return dict(organized)

    def _normalize_url(self, url: str) -> str:
        """Normalize a URL for deduplication.

        This removes URL fragments (#section) and query parameters that don't
        affect content (like tracking parameters), while preserving meaningful
        parameters.

        Why private: Implementation detail. URL normalization rules may change
        without affecting the public interface.

        Args:
            url: URL to normalize

        Returns:
            Normalized URL for comparison
        """
        try:
            parsed = urlparse(url)
            # Remove fragment and reconstruct URL
            # Keep netloc, path, and params (but could filter params in the future)
            normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"

            # Special case: Arxiv URLs often have version numbers (v1, v2)
            # Normalize to canonical form without version
            if "arxiv.org" in parsed.netloc:
                # Remove version suffix if present
                normalized = normalized.replace(".pdf", "").split("v")[0]

            return normalized.lower().rstrip("/")

        except Exception as e:
            logger.warning(f"Failed to normalize URL {url}: {e}")
            return url.lower().rstrip("/")

    def _merge_sources(self, source_list: list[Source]) -> Source:
        """Merge multiple Source objects with the same URL.

        This combines information from duplicate sources, keeping the best
        available data for each field.

        Strategy:
        - Keep the longest/most detailed summary
        - Merge author lists (deduplicate)
        - Keep the highest relevance score
        - Prefer more specific publication dates

        Why private: Implementation detail of consolidation logic.

        Args:
            source_list: List of Source objects with the same URL

        Returns:
            Single merged Source object
        """
        if len(source_list) == 1:
            return source_list[0]

        # Start with the first source as base
        merged = source_list[0]

        for source in source_list[1:]:
            # Keep longer summary
            if source.summary and (
                not merged.summary or len(source.summary) > len(merged.summary)
            ):
                merged.summary = source.summary

            # Merge authors (deduplicate)
            if source.authors:
                if merged.authors:
                    merged.authors = list(set(merged.authors + source.authors))
                else:
                    merged.authors = source.authors

            # Keep higher relevance score
            if source.relevance_score is not None:
                if (
                    merged.relevance_score is None
                    or source.relevance_score > merged.relevance_score
                ):
                    merged.relevance_score = source.relevance_score

            # Prefer more specific publication date (longer string usually means more detail)
            if source.publication_date and (
                not merged.publication_date
                or len(source.publication_date) > len(merged.publication_date)
            ):
                merged.publication_date = source.publication_date

        return merged
