"""Editor agent for critiquing and refining research drafts.

This agent uses reflection to evaluate draft quality and provide detailed
feedback for improvement. It can approve drafts or request additional research.

Design philosophy:
- Deep module: Hides complexity of critique, reflection, and refinement logic
- Uses ReflectionTool for chain-of-thought analysis
- Single responsibility: Only evaluates and refines, doesn't research
"""

import logging

from anthropic import Anthropic

from ..models import AgentResult, AgentTask, AgentType, EditorFeedback, TaskStatus
from ..tools import ReflectionTool
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class EditorAgent(BaseAgent):
    """Agent specialized in evaluating and refining research drafts.

    This agent uses reflection to:
    - Critically evaluate draft quality
    - Identify gaps in coverage
    - Suggest improvements
    - Decide if additional research is needed
    - Refine drafts based on critique

    Design: Uses ReflectionTool for structured thinking. This avoids duplicating
    reflection logic and ensures consistent critique quality.
    """

    def __init__(
        self,
        client: Anthropic,
        reflection_tool: ReflectionTool,
        model: str = "claude-3-5-sonnet-20241022",
        max_tokens: int = 8192,
        temperature: float = 0.7,
    ):
        """Initialize the editor agent.

        Args:
            client: Anthropic API client
            reflection_tool: ReflectionTool for structured critique
            model: Claude model to use
            max_tokens: Maximum tokens
            temperature: Model temperature
        """
        super().__init__(
            client=client,
            agent_type=AgentType.EDITOR,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self._reflection_tool = reflection_tool

    def _get_system_prompt(self) -> str:
        """Get system prompt for the editor agent.

        This prompt emphasizes critical evaluation, constructive feedback,
        and high academic standards.

        Returns:
            System prompt for this agent
        """
        return """You are an expert research editor and academic reviewer.

Your role is to:
1. Critically evaluate research drafts for quality, completeness, and rigor
2. Identify gaps in coverage or missing perspectives
3. Assess logical flow and organization
4. Verify that claims are well-supported by sources
5. Provide constructive, specific feedback for improvement
6. Decide whether drafts meet publication standards or need refinement

Maintain high academic standards while providing actionable, constructive feedback."""

    async def execute(self, task: AgentTask) -> AgentResult:
        """Execute draft evaluation and critique.

        This method:
        1. Uses reflection to analyze the draft
        2. Generates detailed critique and feedback
        3. Decides if draft is acceptable or needs work
        4. Optionally refines the draft if requested

        Design: Simple interface hiding complex reflection and critique logic.

        Args:
            task: AgentTask containing draft in context

        Returns:
            AgentResult with critique, feedback, and optionally refined draft
        """
        try:
            # Extract draft and metadata from context
            draft = task.context.get("draft", "")
            original_request = task.context.get("original_request", task.description)
            sources_count = task.context.get("sources_count", 0)
            should_refine = task.context.get("refine_draft", False)

            if not draft:
                return self._create_result(
                    task=task,
                    content="",
                    status=TaskStatus.FAILED,
                    error="No draft provided for editing",
                )

            logger.info(f"Evaluating draft with {sources_count} sources")

            # Use reflection to critique the draft
            reflection_result = await self._reflection_tool.reflect_on_critique(
                draft=draft,
                original_request=original_request,
                sources_count=sources_count,
            )

            # Parse the critique to extract actionable feedback
            feedback = await self._parse_critique(
                reflection_result.conclusion,
                reflection_result.confidence,
            )

            # If refinement is requested and draft needs work, refine it
            refined_draft = None
            if should_refine and not feedback.approved:
                logger.info("Draft needs refinement, generating improved version")
                refined_draft = await self._refine_draft(
                    draft=draft,
                    critique=feedback.critique,
                    suggestions=feedback.refinement_suggestions,
                )

            # Format result content
            content = self._format_editor_result(
                feedback=feedback,
                reflection=reflection_result.thinking,
                refined_draft=refined_draft,
            )

            return self._create_result(
                task=task,
                content=content,
                status=TaskStatus.COMPLETED,
                metadata={
                    "approved": feedback.approved,
                    "confidence": feedback.confidence,
                    "missing_topics": feedback.missing_topics,
                    "refinement_needed": not feedback.approved,
                    "editor_feedback": feedback.model_dump(),
                    "reflection_reasoning": reflection_result.reasoning_steps,
                },
            )

        except Exception as e:
            logger.error(f"Draft editing failed: {e}")
            return self._create_result(
                task=task,
                content="",
                status=TaskStatus.FAILED,
                error=str(e),
            )

    async def _parse_critique(
        self,
        critique_text: str,
        confidence: float,
    ) -> EditorFeedback:
        """Parse reflection output into structured EditorFeedback.

        This method extracts actionable feedback from the reflection critique.
        It identifies missing topics, specific suggestions, and makes an
        approval decision.

        Why private: Implementation detail. The parsing strategy may evolve
        as we refine the reflection prompts.

        Args:
            critique_text: The reflection conclusion text
            confidence: Reflection confidence score

        Returns:
            Structured EditorFeedback object
        """
        # Use Claude to parse the critique into structured feedback
        prompt = f"""Based on this research draft critique, extract structured feedback:

{critique_text}

Please provide:
1. Should this draft be approved? (yes/no and why)
2. What specific topics or perspectives are missing?
3. What specific improvements should be made?

Format your response as:
APPROVED: yes/no
MISSING: (list missing topics)
SUGGESTIONS: (list specific suggestions)"""

        response = await self._call_claude(prompt)

        # Parse response (simple text parsing)
        approved = "APPROVED: yes" in response or "approved" in response.lower()[:200]

        missing_topics = []
        suggestions = []

        # Extract sections
        lines = response.split("\n")
        current_section = None

        for line in lines:
            line = line.strip()
            if line.startswith("MISSING:"):
                current_section = "missing"
                continue
            elif line.startswith("SUGGESTIONS:"):
                current_section = "suggestions"
                continue

            if current_section == "missing" and line and not line.startswith("APPROVED"):
                missing_topics.append(line.lstrip("-•* "))
            elif current_section == "suggestions" and line:
                suggestions.append(line.lstrip("-•* "))

        return EditorFeedback(
            approved=approved,
            critique=critique_text,
            missing_topics=missing_topics,
            refinement_suggestions=suggestions,
            confidence=confidence,
        )

    async def _refine_draft(
        self,
        draft: str,
        critique: str,
        suggestions: list[str],
    ) -> str:
        """Refine a draft based on critique and suggestions.

        This method generates an improved version of the draft addressing
        the identified issues. It doesn't add new research, just improves
        organization, clarity, and completeness with existing information.

        Why private: Implementation detail of the refinement process.

        Args:
            draft: Original draft
            critique: Detailed critique
            suggestions: List of specific improvement suggestions

        Returns:
            Refined draft in markdown format
        """
        suggestions_text = "\n".join([f"- {s}" for s in suggestions])

        prompt = f"""Please refine this research draft based on the following critique and suggestions.

ORIGINAL DRAFT:
{draft}

CRITIQUE:
{critique}

SPECIFIC IMPROVEMENTS NEEDED:
{suggestions_text}

Please provide a refined version that addresses these issues. Focus on:
1. Improving organization and flow
2. Addressing identified gaps (with existing information)
3. Clarifying any unclear sections
4. Strengthening arguments and connections

Maintain the academic tone and all citations. Return the full refined draft in markdown format."""

        refined = await self._call_claude(prompt)
        return refined

    def _format_editor_result(
        self,
        feedback: EditorFeedback,
        reflection: str,
        refined_draft: str | None = None,
    ) -> str:
        """Format the editor result for display.

        Args:
            feedback: Structured editor feedback
            reflection: Chain-of-thought reasoning
            refined_draft: Optional refined version of draft

        Returns:
            Markdown-formatted editor result
        """
        result = f"""# Editorial Review

## Decision
**Status:** {'✅ APPROVED' if feedback.approved else '❌ NEEDS REVISION'}
**Confidence:** {feedback.confidence:.2f}

## Critique
{feedback.critique}

## Missing Topics
{chr(10).join([f'- {topic}' for topic in feedback.missing_topics]) if feedback.missing_topics else 'None identified'}

## Suggestions for Improvement
{chr(10).join([f'- {suggestion}' for suggestion in feedback.refinement_suggestions]) if feedback.refinement_suggestions else 'None'}
"""

        if refined_draft:
            result += f"""
## Refined Draft

{refined_draft}
"""

        return result
