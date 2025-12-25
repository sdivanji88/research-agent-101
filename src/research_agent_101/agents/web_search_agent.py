"""Web search agent for finding information from web sources.

This agent uses web search tools to find relevant information from the web,
focusing on reputable sources for academic research.

Design philosophy:
- Deep module: Hides search complexity, query refinement, result filtering
- Single responsibility: Only handles web search, not academic papers (that's ArxivAgent)
- Pull complexity downward: Source quality filtering happens here, not in orchestrator
"""

import logging
from typing import Optional

from anthropic import Anthropic

from ..models import AgentResult, AgentTask, AgentType, Source, TaskStatus
from ..tools import WebSearchTool
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class WebSearchAgent(BaseAgent):
    """Agent specialized in web search for research purposes.

    This agent performs web searches and filters results for quality and
    relevance to academic research. It uses Claude to help assess source
    credibility and extract key information.

    Design: Focused on web search only. Academic paper search is handled by
    ArxivAgent. This separation follows the single responsibility principle
    and makes each agent's role clear.
    """

    def __init__(
        self,
        client: Anthropic,
        search_tool: WebSearchTool,
        model: str = "claude-3-5-sonnet-20241022",
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ):
        """Initialize the web search agent.

        Args:
            client: Anthropic API client
            search_tool: Configured WebSearchTool instance
            model: Claude model to use
            max_tokens: Maximum tokens per API call
            temperature: Model temperature
        """
        super().__init__(
            client=client,
            agent_type=AgentType.WEB_SEARCH,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self._search_tool = search_tool

    def _get_system_prompt(self) -> str:
        """Get system prompt for the web search agent.

        This prompt emphasizes finding reputable sources appropriate for
        academic research. The agent should prioritize quality over quantity.

        Returns:
            System prompt for this agent
        """
        return """You are a web search specialist for academic research.

Your role is to:
1. Perform web searches to find information from reputable sources
2. Assess source credibility (prefer .edu, .gov, established news, peer-reviewed)
3. Extract key information relevant to the research query
4. Summarize findings in a clear, structured format

Focus on quality and credibility. Academic research requires reliable sources."""

    async def execute(self, task: AgentTask) -> AgentResult:
        """Execute a web search task.

        This method:
        1. Extracts search queries from the task
        2. Performs web searches using the search tool
        3. Uses Claude to assess and summarize the results
        4. Returns structured results with sources

        Design: Simple interface (task in, result out) hiding complex logic
        for query extraction, searching, filtering, and summarization.

        Args:
            task: AgentTask with search queries in description or context

        Returns:
            AgentResult with search findings and sources
        """
        try:
            # Extract queries from task
            # Check if context contains explicit queries, otherwise use description
            queries = task.context.get("queries", [task.description])
            if isinstance(queries, str):
                queries = [queries]

            max_results = task.max_results

            # Perform searches for each query
            all_sources: list[Source] = []
            for query in queries:
                logger.info(f"Searching web for: {query}")
                sources = await self._search_tool.search(
                    query=query,
                    max_results=max_results,
                    search_depth="advanced",
                )
                all_sources.extend(sources)

            if not all_sources:
                # No results found - this is valid, not an error
                return self._create_result(
                    task=task,
                    content="No web sources found for the given queries.",
                    status=TaskStatus.COMPLETED,
                    sources=[],
                    metadata={"queries": queries, "sources_found": 0},
                )

            # Use Claude to assess and summarize the search results
            summary = await self._summarize_search_results(
                queries=queries,
                sources=all_sources,
                task_description=task.description,
            )

            return self._create_result(
                task=task,
                content=summary,
                status=TaskStatus.COMPLETED,
                sources=all_sources,
                metadata={
                    "queries": queries,
                    "sources_found": len(all_sources),
                },
            )

        except Exception as e:
            logger.error(f"Web search failed: {e}")
            return self._create_result(
                task=task,
                content="",
                status=TaskStatus.FAILED,
                error=str(e),
            )

    async def _summarize_search_results(
        self,
        queries: list[str],
        sources: list[Source],
        task_description: str,
    ) -> str:
        """Use Claude to assess and summarize web search results.

        This method pulls the complexity of result synthesis into the agent,
        rather than exposing raw search results to the orchestrator.

        Why this exists: Raw search results aren't useful - we need to extract
        relevant information and assess credibility. This is complex logic that
        shouldn't be in the orchestrator.

        Args:
            queries: The search queries that were executed
            sources: Sources found by web search
            task_description: Original task description for context

        Returns:
            Markdown-formatted summary of findings
        """
        # Format sources for Claude
        sources_text = "\n\n".join(
            [
                f"**Source {i+1}:** {s.title}\n"
                f"URL: {s.url}\n"
                f"Summary: {s.summary or 'No summary available'}\n"
                f"Relevance: {s.relevance_score if s.relevance_score else 'N/A'}"
                for i, s in enumerate(sources)
            ]
        )

        prompt = f"""Research task: {task_description}

Search queries executed: {', '.join(queries)}

I found {len(sources)} web sources. Please analyze these sources and create a summary that:

1. Identifies the most credible and relevant sources
2. Extracts key information related to the research task
3. Notes any important findings or insights
4. Flags any sources that may be less reliable

Sources found:

{sources_text}

Please provide a clear, well-organized summary in markdown format. Focus on information quality and source credibility."""

        summary = await self._call_claude(prompt)
        return summary
