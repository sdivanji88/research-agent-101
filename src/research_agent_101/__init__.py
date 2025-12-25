"""Research Agent 101: A multi-agent research system.

This package provides a clean, modular framework for building intelligent
research agents that work collaboratively to gather, synthesize, and refine
academic research from multiple sources.
"""

from .models import (
    AgentResult,
    AgentTask,
    AgentType,
    EditorFeedback,
    ResearchPlan,
    Source,
    TaskStatus,
)

__version__ = "0.1.0"

__all__ = [
    "AgentTask",
    "AgentResult",
    "AgentType",
    "TaskStatus",
    "Source",
    "ResearchPlan",
    "EditorFeedback",
]
