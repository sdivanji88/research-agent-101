"""Base agent class providing common functionality for all agents.

This module defines the base class that all specialized agents inherit from.
It provides shared functionality like API client management, conversation history,
and a consistent interface for task execution.

Design philosophy:
- Pull complexity downward: Common logic (API calls, history management) is here
- Deep module: Subclasses only implement execute(), everything else is handled
- Information hiding: Subclasses don't need to manage API clients or state
"""

from abc import ABC, abstractmethod
from typing import Optional

from anthropic import AsyncAnthropic

from ..models import AgentResult, AgentTask, AgentType, TaskStatus


class BaseAgent(ABC):
    """Abstract base class for all research agents.

    This class provides common functionality needed by all agents:
    - Anthropic API client management
    - System prompt construction
    - Conversation history tracking
    - Standard result formatting

    Design: This is a "deep" base class that handles all the boilerplate,
    allowing subclasses to focus only on their specific task logic. Subclasses
    just implement execute() - everything else is provided.

    Why abstract: Forces all agents to implement execute() with a consistent
    signature, ensuring uniform behavior across the system.
    """

    def __init__(
        self,
        client: AsyncAnthropic,
        agent_type: AgentType,
        model: str = "claude-3-5-sonnet-20241022",
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ):
        """Initialize the base agent.

        Args:
            client: Async Anthropic API client (shared across agents to manage rate limits)
            agent_type: Type of this agent (for result metadata)
            model: Claude model to use
            max_tokens: Maximum tokens per API call
            temperature: Model temperature (0.0 = deterministic, 1.0 = creative)
        """
        self._client = client
        self._agent_type = agent_type
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature

    @abstractmethod
    async def execute(self, task: AgentTask) -> AgentResult:
        """Execute a task and return results.

        This is the core interface that all agents must implement. Each agent
        defines how it processes its specific type of task.

        Design: Abstract method ensures all agents have a consistent interface.
        The orchestrator can treat all agents uniformly without knowing their
        internal implementation.

        Args:
            task: The task to execute (includes description, context, constraints)

        Returns:
            AgentResult with task outcome (content, sources, metadata, status)
        """
        pass

    def _get_system_prompt(self) -> str:
        """Get the system prompt for this agent.

        Subclasses can override this to provide agent-specific system prompts.
        Default implementation provides a generic prompt.

        Why method (not attribute): Allows dynamic prompt construction based
        on agent state or task context.

        Returns:
            System prompt string
        """
        return f"You are a helpful AI assistant acting as a {self._agent_type.value} agent."

    async def _call_claude(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Call Claude API and return the response text.

        This method handles the actual API call, pulling complexity downward
        so subclasses don't need to know about message formatting, error handling,
        or response parsing.

        Design: Private method (implementation detail). Subclasses call this
        instead of directly using self._client, which hides API complexity.

        Args:
            user_message: The message to send to Claude
            system_prompt: Optional system prompt (uses _get_system_prompt() if not provided)

        Returns:
            Claude's response as a string

        Raises:
            Exception: If API call fails (callers should handle this)
        """
        if system_prompt is None:
            system_prompt = self._get_system_prompt()

        response = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )

        # Extract text from response
        # Claude returns a list of content blocks, we want the text
        text_content = ""
        for block in response.content:
            if block.type == "text":
                text_content += block.text

        return text_content

    def _create_result(
        self,
        task: AgentTask,
        content: str,
        status: TaskStatus = TaskStatus.COMPLETED,
        sources: Optional[list] = None,
        metadata: Optional[dict] = None,
        error: Optional[str] = None,
    ) -> AgentResult:
        """Create a standardized AgentResult.

        This helper method pulls result construction complexity into the base class.
        Subclasses just call this with their data instead of manually constructing
        AgentResult objects.

        Design: Convenience method that ensures consistent result formatting
        across all agents.

        Args:
            task: The original task
            content: Result content (markdown formatted)
            status: Task status (default: COMPLETED)
            sources: List of Source objects (default: empty list)
            metadata: Additional metadata dict (default: empty dict)
            error: Error message if status is FAILED

        Returns:
            Properly formatted AgentResult
        """
        return AgentResult(
            task_id=task.task_id,
            agent_type=self._agent_type,
            status=status,
            content=content,
            sources=sources or [],
            metadata=metadata or {},
            error=error,
        )
