"""Planner agent for analyzing user requests and creating research plans.

This agent uses reflection to understand user intent and create effective
research strategies. It decides what to search for and how to structure
the research process.

Design philosophy:
- Deep module: Hides complexity of query formulation and planning
- Uses ReflectionTool for chain-of-thought reasoning
- Single responsibility: Only plans, doesn't execute (that's the Orchestrator)
"""

import logging

from anthropic import Anthropic

from ..models import AgentResult, AgentTask, AgentType, ResearchPlan, TaskStatus
from ..tools import ReflectionTool
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class PlannerAgent(BaseAgent):
    """Agent specialized in understanding requests and creating research plans.

    This agent analyzes user research requests and creates structured plans
    specifying:
    - What queries to execute
    - What sources to prioritize
    - What focus areas to emphasize
    - Any constraints or filters to apply

    Design: Separates "what to do" (planning) from "how to do it" (orchestration).
    This follows the single responsibility principle.
    """

    def __init__(
        self,
        client: Anthropic,
        reflection_tool: ReflectionTool,
        model: str = "claude-3-5-sonnet-20241022",
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ):
        """Initialize the planner agent.

        Args:
            client: Anthropic API client
            reflection_tool: ReflectionTool for structured planning
            model: Claude model to use
            max_tokens: Maximum tokens
            temperature: Model temperature
        """
        super().__init__(
            client=client,
            agent_type=AgentType.PLANNER,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self._reflection_tool = reflection_tool

    def _get_system_prompt(self) -> str:
        """Get system prompt for the planner agent.

        This prompt emphasizes understanding user intent and creating
        effective research strategies.

        Returns:
            System prompt for this agent
        """
        return """You are an expert research strategist and planner.

Your role is to:
1. Deeply understand user research requests and identify core questions
2. Develop comprehensive research strategies
3. Formulate effective search queries for both web and academic sources
4. Identify key concepts, topics, and related areas to explore
5. Set appropriate constraints and focus areas
6. Anticipate information needs and potential challenges

Focus on creating thorough, well-reasoned research plans that will yield high-quality, relevant results."""

    async def execute(self, task: AgentTask) -> AgentResult:
        """Execute research planning for a user request.

        This method:
        1. Uses reflection to deeply understand the request
        2. Formulates effective search queries
        3. Identifies focus areas and constraints
        4. Creates a structured research plan

        Design: Simple interface (request in, plan out) hiding complex
        query formulation and strategy development logic.

        Args:
            task: AgentTask containing user's research request

        Returns:
            AgentResult with structured ResearchPlan
        """
        try:
            user_request = task.description
            context = task.context.get("additional_context", "")

            logger.info(f"Planning research for: {user_request}")

            # Use reflection to analyze the request and develop strategy
            reflection_result = await self._reflection_tool.reflect_on_planning(
                user_request=user_request,
                context=context,
            )

            # Parse the reflection into a structured plan
            plan = await self._create_research_plan(
                user_request=user_request,
                reflection_conclusion=reflection_result.conclusion,
                reasoning=reflection_result.thinking,
            )

            # Format the plan as markdown for display
            plan_markdown = self._format_plan(plan, reflection_result.thinking)

            return self._create_result(
                task=task,
                content=plan_markdown,
                status=TaskStatus.COMPLETED,
                metadata={
                    "research_plan": plan.model_dump(),
                    "queries_count": len(plan.queries),
                    "focus_areas_count": len(plan.focus_areas),
                    "reasoning_steps": reflection_result.reasoning_steps,
                    "confidence": reflection_result.confidence,
                },
            )

        except Exception as e:
            logger.error(f"Research planning failed: {type(e).__name__}: {e}", exc_info=True)
            return self._create_result(
                task=task,
                content="",
                status=TaskStatus.FAILED,
                error=f"{type(e).__name__}: {str(e)}",
            )

    async def _create_research_plan(
        self,
        user_request: str,
        reflection_conclusion: str,
        reasoning: str,
    ) -> ResearchPlan:
        """Create a structured research plan from reflection output.

        This method parses the reflection conclusion and extracts:
        - Specific search queries
        - Key focus areas
        - Any constraints or filters

        Why private: Implementation detail. Plan extraction strategy may evolve.

        Args:
            user_request: Original user request
            reflection_conclusion: Reflection conclusion with strategy
            reasoning: Chain-of-thought reasoning

        Returns:
            Structured ResearchPlan object
        """
        # Use Claude to structure the plan
        prompt = f"""Based on this research strategy, create a structured plan:

USER REQUEST: {user_request}

STRATEGY:
{reflection_conclusion}

Please extract:
1. Specific search queries (3-7 queries that cover different aspects)
2. Key focus areas or topics to emphasize
3. Any constraints (date ranges, source types, etc.)

Format your response as:
QUERIES:
- (list each query)

FOCUS AREAS:
- (list each focus area)

CONSTRAINTS:
- (list any constraints, or "None" if no specific constraints)"""

        response = await self._call_claude(prompt)

        # Parse response
        queries = []
        focus_areas = []
        constraints_dict = {}

        lines = response.split("\n")
        current_section = None

        for line in lines:
            line = line.strip()

            if line.startswith("QUERIES:"):
                current_section = "queries"
                continue
            elif line.startswith("FOCUS AREAS:") or line.startswith("FOCUS:"):
                current_section = "focus"
                continue
            elif line.startswith("CONSTRAINTS:"):
                current_section = "constraints"
                continue

            if line and line.startswith("-"):
                clean_line = line.lstrip("-•* ").strip()
                if current_section == "queries" and clean_line:
                    queries.append(clean_line)
                elif current_section == "focus" and clean_line:
                    focus_areas.append(clean_line)
                elif current_section == "constraints" and clean_line.lower() != "none":
                    # For now, just collect constraints as a list
                    # Could parse more structured constraints later
                    if "constraints_list" not in constraints_dict:
                        constraints_dict["constraints_list"] = []
                    constraints_dict["constraints_list"].append(clean_line)

        # Ensure we have at least one query
        if not queries:
            queries = [user_request]

        return ResearchPlan(
            queries=queries,
            focus_areas=focus_areas,
            constraints=constraints_dict,
            reasoning=reasoning,
        )

    def _format_plan(self, plan: ResearchPlan, reflection: str) -> str:
        """Format a research plan for display.

        Args:
            plan: Structured research plan
            reflection: Chain-of-thought reasoning

        Returns:
            Markdown-formatted plan
        """
        result = f"""# Research Plan

## Strategy Overview
The research will focus on the following areas with {len(plan.queries)} targeted search queries.

## Search Queries
{chr(10).join([f'{i+1}. {query}' for i, query in enumerate(plan.queries)])}

## Focus Areas
{chr(10).join([f'- {area}' for area in plan.focus_areas]) if plan.focus_areas else 'General research across all relevant areas'}

## Constraints
{chr(10).join([f'- {c}' for c in plan.constraints.get('constraints_list', [])]) if plan.constraints.get('constraints_list') else 'No specific constraints'}

## Reasoning
<details>
<summary>View detailed reasoning</summary>

{plan.reasoning}
</details>
"""

        return result
