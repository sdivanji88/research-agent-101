"""Arxiv search agent for finding academic papers.

This agent searches Arxiv for relevant academic papers and provides structured
summaries of findings, focusing on peer-reviewed research.

Design philosophy:
- Single responsibility: Only handles Arxiv, not general web search
- Deep module: Hides Arxiv API complexity and paper analysis
- Pull complexity downward: Paper relevance assessment happens here
"""

import logging
from typing import Optional

from anthropic import Anthropic

from ..models import AgentResult, AgentTask, AgentType, Source, TaskStatus
from ..tools import ArxivSearchTool
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class ArxivAgent(BaseAgent):
    """Agent specialized in searching academic papers on Arxiv.

    This agent performs Arxiv searches and uses Claude to assess paper
    relevance and extract key findings. It focuses on academic rigor
    and peer-reviewed research.

    Design: Complementary to WebSearchAgent. This agent handles academic
    papers, WebSearchAgent handles general web sources. Clear separation
    reduces complexity.
    """

    def __init__(
        self,
        client: Anthropic,
        arxiv_tool: ArxivSearchTool,
        model: str = "claude-3-5-sonnet-20241022",
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ):
        """Initialize the Arxiv search agent.

        Args:
            client: Anthropic API client
            arxiv_tool: Configured ArxivSearchTool instance
            model: Claude model to use
            max_tokens: Maximum tokens per API call
            temperature: Model temperature
        """
        super().__init__(
            client=client,
            agent_type=AgentType.ARXIV,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self._arxiv_tool = arxiv_tool

    def _get_system_prompt(self) -> str:
        """Get system prompt for the Arxiv agent.

        This prompt emphasizes academic rigor, proper citation of papers,
        and critical evaluation of research findings.

        Returns:
            System prompt for this agent
        """
        return """You are an academic research specialist focusing on peer-reviewed papers from Arxiv.

Your role is to:
1. Search Arxiv for relevant academic papers
2. Assess paper quality and relevance to the research question
3. Extract key findings, methodologies, and conclusions
4. Identify important authors and influential works in the field
5. Present findings in a structured, academically rigorous format

Focus on research quality, methodological soundness, and academic credibility."""

    async def execute(self, task: AgentTask) -> AgentResult:
        """Execute an Arxiv search task.

        This method:
        1. Extracts search queries from the task
        2. Performs Arxiv searches using the arxiv tool
        3. Uses Claude to assess papers and extract key findings
        4. Returns structured results with paper citations

        Design: Simple interface hiding complex paper search, filtering,
        and academic analysis logic.

        Args:
            task: AgentTask with search queries and optional category filters

        Returns:
            AgentResult with academic paper findings and citations
        """
        try:
            # Extract queries from task
            queries = task.context.get("queries", [task.description])
            if isinstance(queries, str):
                queries = [queries]

            # Optional category filter (e.g., "cs.AI", "physics.quant-ph")
            category = task.context.get("arxiv_category")

            max_results = task.max_results

            # Perform searches for each query
            all_sources: list[Source] = []
            for query in queries:
                logger.info(f"Searching Arxiv for: {query}")
                sources = await self._arxiv_tool.search(
                    query=query,
                    max_results=max_results,
                    category=category,
                )
                all_sources.extend(sources)

            if not all_sources:
                # No papers found - this is valid, not an error
                return self._create_result(
                    task=task,
                    content="No academic papers found on Arxiv for the given queries.",
                    status=TaskStatus.COMPLETED,
                    sources=[],
                    metadata={
                        "queries": queries,
                        "category": category,
                        "papers_found": 0,
                    },
                )

            # Use Claude to assess and summarize the papers
            summary = await self._summarize_papers(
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
                    "category": category,
                    "papers_found": len(all_sources),
                },
            )

        except Exception as e:
            logger.error(f"Arxiv search failed: {e}")
            return self._create_result(
                task=task,
                content="",
                status=TaskStatus.FAILED,
                error=str(e),
            )

    async def _summarize_papers(
        self,
        queries: list[str],
        sources: list[Source],
        task_description: str,
    ) -> str:
        """Use Claude to analyze and summarize academic papers.

        This method pulls the complexity of academic paper analysis into
        the agent. It assesses relevance, extracts key findings, and
        structures information for academic research.

        Why this exists: Academic papers require different analysis than
        web sources - we need to extract methodology, results, conclusions,
        and assess academic rigor. This complexity shouldn't leak to callers.

        Args:
            queries: The search queries that were executed
            sources: Papers found on Arxiv
            task_description: Original task description for context

        Returns:
            Markdown-formatted academic summary with proper citations
        """
        # Format papers for Claude
        papers_text = "\n\n".join(
            [
                f"**Paper {i+1}:** {s.title}\n"
                f"Authors: {', '.join(s.authors) if s.authors else 'Unknown'}\n"
                f"Published: {s.publication_date or 'Unknown date'}\n"
                f"URL: {s.url}\n"
                f"Abstract: {s.summary or 'No abstract available'}"
                for i, s in enumerate(sources)
            ]
        )

        prompt = f"""Research task: {task_description}

Search queries executed: {', '.join(queries)}

I found {len(sources)} academic papers on Arxiv. Please analyze these papers and create a summary that:

1. Identifies the most relevant and high-quality papers
2. Extracts key findings, methodologies, and conclusions
3. Notes important authors and seminal works
4. Highlights research trends or consensus in the field
5. Identifies any contradictions or debates between papers

Papers found:

{papers_text}

Please provide a well-structured academic summary in markdown format. Use proper citations and emphasize research quality."""

        summary = await self._call_claude(prompt)
        return summary
