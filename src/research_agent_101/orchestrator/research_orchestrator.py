"""Research orchestrator for coordinating multi-agent workflows.

This module implements the central orchestrator that coordinates all research
agents to execute complex research tasks. It manages the workflow, handles
iteration loops, and ensures agents work together effectively.

Design philosophy:
- Deep module: Hides workflow complexity behind simple research() interface
- Pull complexity downward: Workflow logic, error handling, iteration all internal
- Single responsibility: Only coordinates workflow, doesn't do research
"""

import logging
from typing import Optional

from anthropic import AsyncAnthropic

from ..agents import (
    ArxivAgent,
    CitationManager,
    EditorAgent,
    PlannerAgent,
    SummarizerAgent,
    WebSearchAgent,
)
from ..models import AgentResult, AgentTask, AgentType, ResearchPlan, TaskStatus
from ..utils.config import anthropic_endpoint
from ..tools import ArxivSearchTool, ReflectionTool, WebSearchTool

logger = logging.getLogger(__name__)


class ResearchOrchestrator:
    """Orchestrator for multi-agent research workflows.

    This class coordinates the entire research process:
    1. Planning: Planner analyzes request and creates strategy
    2. Research: WebSearch and Arxiv agents gather information
    3. Synthesis: Summarizer creates first draft
    4. Editing: Editor critiques and refines (with iteration loop)

    Design: This is a deep module. Callers just call research() with a question
    and get back a final report. All agent coordination, error handling, and
    iteration logic is hidden.
    """

    def __init__(
        self,
        anthropic_api_key: str,
        tavily_api_key: Optional[str] = None,
        max_refinement_iterations: int = 3,
        model: str = "claude-3-5-sonnet-20241022",
        verify_ssl: bool = True,
        *,
        searxng_url: str | None = None,
    ):
        """Initialize the research orchestrator.

        This sets up all agents and tools needed for the research workflow.
        By centralizing initialization here, we hide setup complexity from callers.

        Args:
            anthropic_api_key: Anthropic API key
            tavily_api_key: Optional Tavily API key
            max_refinement_iterations: Maximum editor refinement loops (default: 3)
            model: Claude model to use for all agents
            verify_ssl: Legacy argument. Only True is accepted.
            searxng_url: Optional HTTPS endpoint for SearXNG.
        """
        self._max_refinement_iterations = max_refinement_iterations
        self._model = model

        if verify_ssl is not True:
            raise ValueError("TLS verification cannot be disabled")
        base_url = anthropic_endpoint()
        self._web_search_tool = WebSearchTool(
            tavily_api_key=tavily_api_key, searchxng_url=searxng_url
        )
        self._client = AsyncAnthropic(api_key=anthropic_api_key, base_url=base_url)

        # Initialize tools
        self._reflection_tool = ReflectionTool(client=self._client, model=model)
        self._arxiv_tool = ArxivSearchTool()
        self._citation_manager = CitationManager()

        # Initialize agents
        self._planner = PlannerAgent(
            client=self._client,
            reflection_tool=self._reflection_tool,
            model=model,
        )

        self._web_search_agent = WebSearchAgent(
            client=self._client,
            search_tool=self._web_search_tool,
            model=model,
        )

        self._arxiv_agent = ArxivAgent(
            client=self._client,
            arxiv_tool=self._arxiv_tool,
            model=model,
        )

        self._summarizer = SummarizerAgent(
            client=self._client,
            citation_manager=self._citation_manager,
            model=model,
        )

        self._editor = EditorAgent(
            client=self._client,
            reflection_tool=self._reflection_tool,
            model=model,
        )

    async def research(
        self,
        research_question: str,
        additional_context: Optional[str] = None,
        max_sources_per_query: int = 5,
    ) -> AgentResult:
        """Execute a complete research workflow.

        This is the main interface to the orchestrator. It handles the entire
        research process from planning to final output.

        Design: Simple interface hiding complex multi-agent coordination.
        Callers don't need to know about agents, tasks, or workflow steps.

        Args:
            research_question: The research question to answer
            additional_context: Optional additional context or constraints
            max_sources_per_query: Maximum sources per search query

        Returns:
            AgentResult with final research report and all sources
        """
        try:
            logger.info(f"Starting research for: {research_question}")

            # Step 1: Planning
            plan_result = await self._execute_planning(
                research_question, additional_context
            )

            if plan_result.status == TaskStatus.FAILED:
                return plan_result

            # Reconstruct ResearchPlan from dict (planner stores as dict in metadata)
            # Design: Pydantic models are serialized as dicts in metadata for compatibility.
            # This is the single point where we reconstruct the plan for typed access.
            research_plan_dict = plan_result.metadata.get("research_plan")
            if not research_plan_dict:
                logger.error("Planner did not produce a research plan in metadata")
                return self._create_error_result(
                    "Planner did not produce a research plan",
                    research_question,
                )

            try:
                research_plan: ResearchPlan = ResearchPlan(**research_plan_dict)
            except Exception as e:
                logger.error(f"Failed to reconstruct ResearchPlan: {e}", exc_info=True)
                return self._create_error_result(
                    f"Invalid research plan format: {e}",
                    research_question,
                )

            # Step 2: Execute research (web + arxiv in parallel conceptually)
            research_results = await self._execute_research(
                plan=research_plan,
                max_sources=max_sources_per_query,
            )

            if not research_results:
                return self._create_error_result(
                    "Research phase produced no results",
                    research_question,
                )

            # Step 3: Synthesize into draft
            draft_result = await self._execute_synthesis(
                research_question=research_question,
                research_results=research_results,
            )

            if draft_result.status == TaskStatus.FAILED:
                return draft_result

            # Step 4: Edit and refine (with iteration loop)
            final_result = await self._execute_editing_loop(
                draft_result=draft_result,
                research_question=research_question,
                research_results=research_results,
            )

            logger.info("Research completed successfully")
            return final_result

        except Exception as e:
            logger.error(f"Research orchestration failed: {e}")
            return self._create_error_result(str(e), research_question)

    async def _execute_planning(
        self,
        research_question: str,
        additional_context: Optional[str],
    ) -> AgentResult:
        """Execute the planning phase.

        Why private: Internal workflow step. Callers use research(), not this.

        Args:
            research_question: Research question
            additional_context: Optional context

        Returns:
            AgentResult from PlannerAgent
        """
        logger.info("Phase 1: Planning research strategy")

        task = AgentTask(
            agent_type=AgentType.PLANNER,
            description=research_question,
            context={"additional_context": additional_context or ""},
        )

        return await self._planner.execute(task)

    async def _execute_research(
        self,
        plan: ResearchPlan,
        max_sources: int,
    ) -> list[AgentResult]:
        """Execute the research phase (web + arxiv searches).

        This runs WebSearch and Arxiv agents to gather information based
        on the research plan.

        Why private: Internal workflow step.

        Args:
            plan: Research plan from Planner
            max_sources: Max sources per query

        Returns:
            List of AgentResults from research agents
        """
        logger.info("Phase 2: Gathering research from web and academic sources")

        results = []

        if self._web_search_tool.enabled:
            web_task = AgentTask(
                agent_type=AgentType.WEB_SEARCH,
                description="Search web sources for research information",
                context={"queries": plan.queries},
                max_results=max_sources,
            )
            web_result = await self._web_search_agent.execute(web_task)
            if web_result.status == TaskStatus.COMPLETED:
                results.append(web_result)

        # Execute Arxiv search
        arxiv_task = AgentTask(
            agent_type=AgentType.ARXIV,
            description="Search academic papers on Arxiv",
            context={"queries": plan.queries},
            max_results=max_sources,
        )
        arxiv_result = await self._arxiv_agent.execute(arxiv_task)
        if arxiv_result.status == TaskStatus.COMPLETED:
            results.append(arxiv_result)

        return results

    async def _execute_synthesis(
        self,
        research_question: str,
        research_results: list[AgentResult],
    ) -> AgentResult:
        """Execute the synthesis phase to create a first draft.

        Why private: Internal workflow step.

        Args:
            research_question: Original question
            research_results: Results from research agents

        Returns:
            AgentResult from SummarizerAgent with draft
        """
        logger.info("Phase 3: Synthesizing research into draft")

        task = AgentTask(
            agent_type=AgentType.SUMMARIZER,
            description=research_question,
            context={"research_results": [r.model_dump() for r in research_results]},
        )

        return await self._summarizer.execute(task)

    async def _execute_editing_loop(
        self,
        draft_result: AgentResult,
        research_question: str,
        research_results: list[AgentResult],
    ) -> AgentResult:
        """Execute the editing phase with refinement iteration loop.

        This implements the iterative refinement loop:
        1. Editor critiques draft
        2. If not approved and iterations remain, refine and repeat
        3. If approved or max iterations reached, return final draft

        Why private: Internal workflow step with complex iteration logic.

        Args:
            draft_result: Initial draft from Summarizer
            research_question: Original question
            research_results: Research results (in case more research is needed)

        Returns:
            Final AgentResult with approved draft or best effort after max iterations
        """
        logger.info("Phase 4: Editorial review and refinement")

        current_draft = draft_result.content
        current_sources = draft_result.sources
        iteration = 0

        while iteration < self._max_refinement_iterations:
            iteration += 1
            logger.info(f"Editorial iteration {iteration}/{self._max_refinement_iterations}")

            # Execute editorial review
            edit_task = AgentTask(
                agent_type=AgentType.EDITOR,
                description="Review and critique research draft",
                context={
                    "draft": current_draft,
                    "original_request": research_question,
                    "sources_count": len(current_sources),
                    "refine_draft": True,  # Request refinement if needed
                },
            )

            edit_result = await self._editor.execute(edit_task)

            if edit_result.status == TaskStatus.FAILED:
                logger.warning("Editor failed, returning current draft")
                break

            # Check if approved
            approved = edit_result.metadata.get("approved", False)

            if approved:
                logger.info(f"Draft approved on iteration {iteration}")
                # Return the approved draft
                return AgentResult(
                    task_id=draft_result.task_id,
                    agent_type=AgentType.SUMMARIZER,  # Final output is a synthesis
                    status=TaskStatus.COMPLETED,
                    content=current_draft,
                    sources=current_sources,
                    metadata={
                        "refinement_iterations": iteration,
                        "editor_approved": True,
                        "final_editor_feedback": edit_result.metadata.get("editor_feedback"),
                    },
                )

            # Not approved - extract refined draft if available
            # The editor includes refined draft in its content if refine_draft=True
            if "Refined Draft" in edit_result.content:
                # Extract refined draft from editor output
                parts = edit_result.content.split("## Refined Draft")
                if len(parts) > 1:
                    current_draft = parts[1].strip()
                    logger.info("Using refined draft for next iteration")

            # Check if we should request more research
            missing_topics = edit_result.metadata.get("missing_topics", [])
            if missing_topics and iteration < self._max_refinement_iterations:
                logger.info(f"Editor identified missing topics: {missing_topics}")
                # Could implement additional research here, but for now we'll
                # rely on the editor's refinement with existing information

        # Max iterations reached without approval
        logger.warning(
            f"Max refinement iterations ({self._max_refinement_iterations}) reached without approval"
        )

        return AgentResult(
            task_id=draft_result.task_id,
            agent_type=AgentType.SUMMARIZER,
            status=TaskStatus.COMPLETED,
            content=current_draft,
            sources=current_sources,
            metadata={
                "refinement_iterations": iteration,
                "editor_approved": False,
                "max_iterations_reached": True,
            },
        )

    def _create_error_result(self, error: str, research_question: str) -> AgentResult:
        """Create an error result.

        Why private: Internal utility method.

        Args:
            error: Error message
            research_question: Original question

        Returns:
            AgentResult with FAILED status
        """
        return AgentResult(
            task_id=f"error_{research_question[:20]}",
            agent_type=AgentType.PLANNER,  # Arbitrary
            status=TaskStatus.FAILED,
            content="",
            error=error,
        )

    async def cleanup(self) -> None:
        """Clean up resources (close HTTP clients, etc.).

        Call this when done with the orchestrator to ensure proper cleanup.
        """
        await self._web_search_tool.close()
        await self._client.close()
        logger.info("Orchestrator cleanup complete")
