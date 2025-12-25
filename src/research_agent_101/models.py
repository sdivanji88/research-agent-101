"""Core data models for agent communication.

This module defines the hybrid data format used for inter-agent communication:
- Structured metadata for routing, validation, and type safety
- Natural language content for flexible agent-to-agent communication

Design rationale: A hybrid approach allows us to maintain type safety and
validation while preserving the flexibility of natural language processing.
This reduces cognitive load by providing clear contracts between agents.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class AgentType(str, Enum):
    """Types of agents in the system.

    Why enum: Provides compile-time safety and prevents typos in agent routing.
    """

    PLANNER = "planner"
    WEB_SEARCH = "web_search"
    ARXIV = "arxiv"
    SUMMARIZER = "summarizer"
    EDITOR = "editor"


class TaskStatus(str, Enum):
    """Execution status of a task.

    Why these states: Represents all meaningful states in the agent lifecycle
    without creating excessive complexity. "cancelled" is omitted because we
    define cancellation out of existence - tasks either succeed or fail.
    """

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class Source(BaseModel):
    """A single source of information (web page, paper, etc.).

    Design: This model hides the complexity of different source types
    (web vs. academic) behind a unified interface. Callers don't need
    to know the source type to work with citations.
    """

    title: str
    url: str
    authors: Optional[list[str]] = None
    publication_date: Optional[str] = None
    source_type: str = Field(
        default="web", description="Type: 'web', 'arxiv', 'pdf', etc."
    )
    relevance_score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Relevance score if available"
    )
    summary: Optional[str] = Field(
        default=None, description="Brief summary of the source content"
    )

    def to_citation(self, style: str = "apa") -> str:
        """Convert source to formatted citation.

        Why this method exists: Pulls citation formatting complexity into the
        Source model rather than forcing every caller to handle it. Currently
        only supports APA; can be extended without changing the interface.

        Args:
            style: Citation style ('apa' is currently the only supported value)

        Returns:
            Formatted citation string
        """
        # Simple APA format for now
        # More sophisticated formatting can be added without changing this interface
        if self.authors and len(self.authors) > 0:
            author_str = ", ".join(self.authors[:3])
            if len(self.authors) > 3:
                author_str += ", et al."
        else:
            author_str = "Unknown Author"

        year = self.publication_date if self.publication_date else "n.d."
        return f"{author_str} ({year}). {self.title}. Retrieved from {self.url}"


class AgentTask(BaseModel):
    """A task to be executed by an agent.

    Design philosophy: This is the core interface between the orchestrator
    and individual agents. It's intentionally simple - agents receive a
    description and context, execute, and return a result. All complexity
    of task parsing, validation, and routing is hidden in the orchestrator.
    """

    task_id: str = Field(
        default_factory=lambda: f"task_{datetime.now().timestamp()}",
        description="Unique identifier for this task",
    )
    agent_type: AgentType
    description: str = Field(
        description="Natural language description of what the agent should do"
    )
    context: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured context (previous results, constraints, etc.)",
    )
    max_results: int = Field(
        default=10, description="Maximum number of results to return (for search agents)"
    )

    model_config = ConfigDict(use_enum_values=True)


class AgentResult(BaseModel):
    """Result returned by an agent after executing a task.

    Design: Hybrid format combining structured metadata with natural language.
    - status, sources, metadata: Structured for programmatic access
    - content: Natural language for flexibility and LLM consumption

    Why this design: Allows agents to communicate richly while maintaining
    type safety. The orchestrator can route based on status/metadata without
    parsing natural language.
    """

    task_id: str
    agent_type: AgentType
    status: TaskStatus
    content: str = Field(
        description="Natural language result content (markdown formatted)"
    )
    sources: list[Source] = Field(
        default_factory=list, description="Sources cited in this result"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional structured data (token count, confidence, etc.)",
    )
    error: Optional[str] = Field(
        default=None, description="Error message if status is FAILED"
    )
    timestamp: datetime = Field(default_factory=datetime.now)

    model_config = ConfigDict(use_enum_values=True)


class ResearchPlan(BaseModel):
    """A research plan created by the Planner agent.

    Why this exists: Separates "what to research" from "how to execute."
    The Planner creates this structured plan; the Orchestrator executes it.
    This follows the single responsibility principle.
    """

    queries: list[str] = Field(
        description="Search queries to execute (for both web and academic sources)"
    )
    focus_areas: list[str] = Field(
        default_factory=list,
        description="Key topics or areas to emphasize in the research",
    )
    constraints: dict[str, Any] = Field(
        default_factory=dict,
        description="Constraints like date ranges, source types, etc.",
    )
    reasoning: str = Field(
        description="Chain-of-thought reasoning explaining the research strategy"
    )


class EditorFeedback(BaseModel):
    """Feedback from the Editor agent on a draft.

    Design: Structured to enable programmatic decision-making by the
    Orchestrator while preserving detailed natural language feedback.
    """

    approved: bool = Field(
        description="Whether the draft meets quality standards"
    )
    critique: str = Field(
        description="Detailed critique and suggestions for improvement"
    )
    missing_topics: list[str] = Field(
        default_factory=list,
        description="Topics that should be researched further",
    )
    refinement_suggestions: list[str] = Field(
        default_factory=list,
        description="Specific suggestions for improving the draft",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in the assessment (0.0 to 1.0)",
    )
