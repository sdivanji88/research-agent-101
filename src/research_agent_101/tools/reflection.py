"""Reflection tool for structured thinking and self-critique.

This tool provides chain-of-thought reasoning capabilities that can be shared
across multiple agents (Planner, Editor). By centralizing reflection logic,
we avoid information leakage and ensure consistent reasoning quality.

Design: This is a "deep module" - it hides the complexity of prompt engineering,
XML parsing, and error handling behind a simple interface. Callers just provide
a task and get back structured reasoning.
"""

from typing import Optional

from anthropic import AsyncAnthropic
from pydantic import BaseModel, Field


class ReflectionResult(BaseModel):
    """Result of a reflection/thinking process.

    Why structured: Allows callers to programmatically access reasoning steps
    while preserving the natural language richness of the thought process.
    """

    thinking: str = Field(
        description="Chain-of-thought reasoning process (detailed, step-by-step)"
    )
    conclusion: str = Field(
        description="Final conclusion or decision after reflection"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in the conclusion (0.0 to 1.0)",
    )
    reasoning_steps: list[str] = Field(
        default_factory=list,
        description="Key reasoning steps extracted from the thinking process",
    )


class ReflectionTool:
    """Tool for enabling agents to perform structured reflection and critique.

    This tool uses Claude's extended thinking capabilities to perform
    chain-of-thought reasoning. It's designed to be shared across multiple
    agents to ensure consistent reflection quality.

    Design rationale:
    - Single responsibility: Only handles reflection, not execution
    - Stateless: Each reflection is independent (no hidden state complexity)
    - Deep module: Hides prompt engineering and parsing complexity
    """

    def __init__(self, client: AsyncAnthropic, model: str = "claude-3-5-sonnet-20241022"):
        """Initialize the reflection tool.

        Args:
            client: Async Anthropic client for API calls
            model: Claude model to use for reflection
        """
        self._client = client
        self._model = model

    async def reflect_on_planning(
        self,
        user_request: str,
        context: Optional[str] = None,
    ) -> ReflectionResult:
        """Use reflection to analyze a user request and create a research strategy.

        This method helps the Planner agent think through:
        - What the user is really asking for
        - What information sources would be most valuable
        - How to structure the research queries
        - What constraints or focus areas to apply

        Design: Pulls the complexity of planning prompts into this tool rather
        than duplicating prompt engineering in the Planner agent.

        Args:
            user_request: The user's research request
            context: Optional additional context or constraints

        Returns:
            ReflectionResult containing the reasoning and research strategy
        """
        system_prompt = """You are a research planning expert. Your task is to think carefully about the user's research request and develop an effective research strategy.

Use the <thinking> tags to work through your reasoning step by step:
1. What is the user really asking for?
2. What are the key concepts and topics involved?
3. What types of sources would be most valuable (academic papers, recent news, etc.)?
4. What specific search queries would capture the most relevant information?
5. Are there any constraints or focus areas to consider?

After your thinking, provide a clear conclusion with your research strategy."""

        user_message = f"""Research request: {user_request}"""
        if context:
            user_message += f"\n\nAdditional context: {context}"

        user_message += "\n\nPlease think through this carefully and develop an effective research strategy."

        # Use async API
        try:
            response = await self._client.messages.create(
                model=self._model,
                max_tokens=4000,
                temperature=0.7,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
            )
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"Anthropic API call failed: {type(e).__name__}: {e}", exc_info=True)
            raise

        # Extract thinking and conclusion from response
        # Claude includes thinking in content blocks
        thinking = ""
        conclusion = ""

        for block in response.content:
            if block.type == "text":
                text = block.text
                # Simple extraction - in production, might use XML parsing
                if "<thinking>" in text and "</thinking>" in text:
                    start = text.find("<thinking>") + len("<thinking>")
                    end = text.find("</thinking>")
                    thinking = text[start:end].strip()
                    # Conclusion is everything after </thinking>
                    conclusion = text[end + len("</thinking>"):].strip()
                else:
                    # No explicit thinking tags, treat it all as conclusion
                    conclusion = text
                    thinking = "No explicit thinking provided"

        # Extract reasoning steps from thinking (split on numbered lines)
        reasoning_steps = self._extract_reasoning_steps(thinking)

        # Estimate confidence based on reasoning quality
        # This is a heuristic - more sophisticated logic could be added
        confidence = self._estimate_confidence(thinking, reasoning_steps)

        return ReflectionResult(
            thinking=thinking,
            conclusion=conclusion,
            confidence=confidence,
            reasoning_steps=reasoning_steps,
        )

    async def reflect_on_critique(
        self,
        draft: str,
        original_request: str,
        sources_count: int,
    ) -> ReflectionResult:
        """Use reflection to critique and evaluate a research draft.

        This method helps the Editor agent think through:
        - Does the draft address the original request?
        - Is the information well-organized and coherent?
        - Are there gaps in coverage or missing perspectives?
        - Is the quality sufficient or does it need refinement?

        Design: Centralizes critique logic to avoid duplication in Editor agent.

        Args:
            draft: The draft document to critique
            original_request: The original user request
            sources_count: Number of sources cited in the draft

        Returns:
            ReflectionResult containing the critique and recommendations
        """
        system_prompt = """You are a research editor and critic. Your task is to carefully evaluate a research draft and provide thoughtful, constructive feedback.

Use the <thinking> tags to work through your evaluation step by step:
1. **CRITICAL CHECK - Completeness:** Does the draft appear complete, or is it truncated mid-section or mid-sentence? Check the end of the draft for abrupt cutoffs.
2. **CRITICAL CHECK - Citations:** Does the draft include explicit in-text citations (e.g., [Source 1], [Source 2]) for factual claims? Or are sources only listed in the bibliography without in-text attribution?
3. Does this draft fully address the original research request?
4. Is the information well-organized and easy to follow?
5. Are there factual claims that seem unsupported or questionable?
6. What important topics or perspectives are missing?
7. Is the depth of coverage appropriate for an academic audience?
8. What specific improvements would make this draft stronger?

IMPORTANT: A draft MUST be rejected if it is truncated or lacks proper in-text citations, even if the content quality is otherwise good. These are critical academic standards.

After your thinking, provide a clear conclusion with your assessment and recommendations."""

        user_message = f"""Original research request: {original_request}

Draft to evaluate (with {sources_count} sources cited):

{draft}

Please evaluate this draft carefully and provide your critique."""

        response = await self._client.messages.create(
            model=self._model,
            max_tokens=4000,
            temperature=0.7,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )

        # Extract thinking and conclusion
        thinking = ""
        conclusion = ""

        for block in response.content:
            if block.type == "text":
                text = block.text
                if "<thinking>" in text and "</thinking>" in text:
                    start = text.find("<thinking>") + len("<thinking>")
                    end = text.find("</thinking>")
                    thinking = text[start:end].strip()
                    conclusion = text[end + len("</thinking>"):].strip()
                else:
                    conclusion = text
                    thinking = "No explicit thinking provided"

        reasoning_steps = self._extract_reasoning_steps(thinking)
        confidence = self._estimate_confidence(thinking, reasoning_steps)

        return ReflectionResult(
            thinking=thinking,
            conclusion=conclusion,
            confidence=confidence,
            reasoning_steps=reasoning_steps,
        )

    def _extract_reasoning_steps(self, thinking: str) -> list[str]:
        """Extract numbered or bulleted reasoning steps from thinking text.

        Why private: This is an implementation detail. Callers don't need
        to know how we parse reasoning steps.

        Args:
            thinking: The chain-of-thought text

        Returns:
            List of extracted reasoning steps
        """
        steps = []
        lines = thinking.split("\n")

        for line in lines:
            line = line.strip()
            # Look for numbered steps (1., 2., etc.) or bullet points
            if (
                line
                and len(line) > 0
                and (
                    line[0].isdigit()
                    or line.startswith("-")
                    or line.startswith("•")
                    or line.startswith("*")
                )
            ):
                # Clean up the step text
                cleaned = line.lstrip("0123456789.-•* ").strip()
                if cleaned:
                    steps.append(cleaned)

        return steps if steps else ["See thinking for details"]

    def _estimate_confidence(
        self, thinking: str, reasoning_steps: list[str]
    ) -> float:
        """Estimate confidence based on reasoning quality.

        This is a heuristic that considers:
        - Length and detail of thinking (more detail = higher confidence)
        - Number of reasoning steps (more steps = more thorough)
        - Presence of uncertainty markers ("might", "possibly", "unclear")

        Why private: Implementation detail that may change as we refine
        confidence estimation. Callers don't need to know the heuristic.

        Args:
            thinking: The chain-of-thought text
            reasoning_steps: Extracted reasoning steps

        Returns:
            Confidence score between 0.0 and 1.0
        """
        # Start with base confidence
        confidence = 0.6

        # Increase confidence for detailed thinking
        if len(thinking) > 500:
            confidence += 0.1
        if len(thinking) > 1000:
            confidence += 0.1

        # Increase confidence for multiple reasoning steps
        if len(reasoning_steps) >= 3:
            confidence += 0.1
        if len(reasoning_steps) >= 5:
            confidence += 0.1

        # Decrease confidence if uncertainty markers present
        uncertainty_markers = ["might", "possibly", "unclear", "uncertain", "maybe"]
        uncertainty_count = sum(
            1 for marker in uncertainty_markers if marker in thinking.lower()
        )
        confidence -= min(0.2, uncertainty_count * 0.05)

        # Clamp to valid range
        return max(0.0, min(1.0, confidence))
