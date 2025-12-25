"""Summarizer agent for synthesizing research findings into a draft.

This agent takes results from multiple research agents (WebSearch, Arxiv) and
synthesizes them into a coherent, well-structured research draft.

Design philosophy:
- Deep module: Hides complexity of synthesis, deduplication, organization
- Single responsibility: Only synthesizes, doesn't search or edit
- Pull complexity downward: Structure and organization logic is internal
"""

import logging

from anthropic import Anthropic

from ..models import AgentResult, AgentTask, AgentType, Source, TaskStatus
from .base_agent import BaseAgent
from .citation_manager import CitationManager

logger = logging.getLogger(__name__)


class SummarizerAgent(BaseAgent):
    """Agent specialized in synthesizing research findings into a draft.

    This agent takes research results from multiple sources and creates a
    well-structured, coherent draft. It handles:
    - Information synthesis from multiple sources
    - Deduplication of overlapping information
    - Logical organization and flow
    - Proper citation of sources

    Design: This is a "deep" agent - the complexity of synthesis, organization,
    and citation management is hidden behind a simple execute() interface.
    """

    def __init__(
        self,
        client: Anthropic,
        citation_manager: CitationManager,
        model: str = "claude-3-5-sonnet-20241022",
        max_tokens: int = 16384,  # Increased to prevent truncation
        temperature: float = 0.7,
    ):
        """Initialize the summarizer agent.

        Args:
            client: Anthropic API client
            citation_manager: CitationManager for handling sources
            model: Claude model to use
            max_tokens: Maximum tokens (higher for draft generation)
            temperature: Model temperature
        """
        super().__init__(
            client=client,
            agent_type=AgentType.SUMMARIZER,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self._citation_manager = citation_manager

    def _get_system_prompt(self) -> str:
        """Get system prompt for the summarizer agent.

        This prompt emphasizes synthesis, organization, and academic writing.
        The agent should create a coherent narrative from disparate sources.

        Returns:
            System prompt for this agent
        """
        return """You are an expert research synthesizer and academic writer.

Your role is to:
1. Synthesize information from multiple research sources into a coherent narrative
2. Organize information logically with clear sections and flow
3. Integrate findings from both academic papers and reputable web sources
4. Maintain academic rigor and proper attribution with explicit in-text citations
5. Identify and resolve contradictions between sources
6. Create a well-structured, readable research draft

CRITICAL: You MUST cite sources explicitly in the text using [Source N] format where N is the source number from the provided list. Every factual claim, statistic, or finding must be attributed to a specific source. Do not rely solely on a bibliography - readers must be able to trace each claim to its source directly from the text.

Focus on creating a comprehensive, well-organized draft that addresses the research question thoroughly while maintaining academic standards."""

    async def execute(self, task: AgentTask) -> AgentResult:
        """Execute synthesis of research findings into a draft.

        This method:
        1. Consolidates sources from multiple search results
        2. Synthesizes information into a structured draft
        3. Adds proper citations and bibliography
        4. Returns a complete markdown draft

        Design: Simple interface (task with research results in) → (draft out).
        All synthesis complexity is hidden.

        Args:
            task: AgentTask containing research results in context

        Returns:
            AgentResult with synthesized draft and consolidated sources
        """
        try:
            # Extract research results from context
            # Expected format: context contains "research_results" key with
            # list of AgentResult objects from WebSearch and Arxiv agents
            research_results = task.context.get("research_results", [])

            if not research_results:
                return self._create_result(
                    task=task,
                    content="No research results provided for summarization.",
                    status=TaskStatus.FAILED,
                    error="Missing research_results in task context",
                )

            # Extract and consolidate all sources
            all_sources: list[Source] = []
            research_content = []

            for result in research_results:
                # result could be an AgentResult object or dict (from model_dump())
                if isinstance(result, dict):
                    # Reconstruct Source objects from dicts
                    sources_data = result.get("sources", [])
                    for source_data in sources_data:
                        if isinstance(source_data, dict):
                            all_sources.append(Source(**source_data))
                        else:
                            all_sources.append(source_data)
                    research_content.append(result.get("content", ""))
                else:
                    all_sources.extend(result.sources)
                    research_content.append(result.content)

            # Consolidate sources (deduplicate, sort)
            consolidated_sources = self._citation_manager.consolidate_sources(
                all_sources
            )

            logger.info(
                f"Synthesizing draft from {len(research_results)} research results "
                f"with {len(consolidated_sources)} unique sources"
            )

            # Generate the draft
            draft = await self._generate_draft(
                task_description=task.description,
                research_content=research_content,
                sources=consolidated_sources,
            )

            # Add bibliography
            bibliography = self._citation_manager.format_bibliography(
                consolidated_sources
            )
            full_draft = f"{draft}\n\n{bibliography}"

            return self._create_result(
                task=task,
                content=full_draft,
                status=TaskStatus.COMPLETED,
                sources=consolidated_sources,
                metadata={
                    "sources_count": len(consolidated_sources),
                    "research_results_count": len(research_results),
                },
            )

        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            return self._create_result(
                task=task,
                content="",
                status=TaskStatus.FAILED,
                error=str(e),
            )

    async def _generate_draft(
        self,
        task_description: str,
        research_content: list[str],
        sources: list[Source],
    ) -> str:
        """Generate a research draft from multiple research results.

        This method uses Claude to synthesize information from multiple sources
        into a coherent, well-structured draft. It handles the complexity of:
        - Combining information from different sources
        - Organizing information logically
        - Resolving contradictions
        - Maintaining academic tone and rigor

        Why private: Implementation detail. The exact synthesis strategy may
        evolve without changing the public execute() interface.

        Args:
            task_description: Original research question/task
            research_content: List of research summaries from different agents
            sources: Consolidated list of unique sources

        Returns:
            Markdown-formatted research draft
        """
        # Format sources by type for context
        sources_by_type = self._citation_manager.organize_by_type(sources)
        web_sources_count = len(sources_by_type.get("web", []))
        arxiv_sources_count = len(sources_by_type.get("arxiv", []))

        # Combine research content
        combined_research = "\n\n---\n\n".join(
            [f"**Research Finding {i+1}:**\n{content}" for i, content in enumerate(research_content)]
        )

        # Create a numbered source list for citation
        source_list = "\n".join(
            [f"[Source {i+1}] {source.title or source.url}" for i, source in enumerate(sources)]
        )

        prompt = f"""Research question: {task_description}

I have gathered research from multiple sources:
- {web_sources_count} web sources
- {arxiv_sources_count} academic papers from Arxiv

Total unique sources: {len(sources)}

**Source List (for citation):**
{source_list}

Research findings:

{combined_research}

Please synthesize this research into a comprehensive, well-structured draft that:

1. Addresses the research question thoroughly
2. Organizes information into logical sections with clear headings
3. Synthesizes findings from all sources into a coherent narrative
4. Highlights key findings, trends, and consensus in the field
5. Notes any contradictions or debates between sources
6. Maintains academic rigor and proper tone
7. Is formatted in clean markdown with appropriate structure
8. **CRITICAL: Includes explicit in-text citations using [Source N] format for every factual claim, statistic, or finding**

IMPORTANT: You MUST cite sources throughout the text. When you reference a finding, statistic, or claim from the research, immediately follow it with [Source N] where N corresponds to the source number from the list above. Do not write a paragraph without citations. Readers must be able to verify every claim by following the citation numbers.

The draft should be comprehensive but focused, emphasizing quality and relevance over length. Do NOT include the bibliography section - that will be added separately."""

        draft = await self._call_claude(prompt)
        return draft
