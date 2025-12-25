"""Tests for core data models.

These tests verify that our data models work correctly and follow
the expected contracts.
"""

import pytest

from research_agent_101.models import (
    AgentTask,
    AgentType,
    EditorFeedback,
    ResearchPlan,
    Source,
    TaskStatus,
)


def test_source_creation():
    """Test that Source objects can be created with required fields."""
    source = Source(
        title="Test Paper",
        url="https://example.com/paper",
        source_type="web",
    )

    assert source.title == "Test Paper"
    assert source.url == "https://example.com/paper"
    assert source.source_type == "web"
    assert source.authors is None
    assert source.relevance_score is None


def test_source_with_authors():
    """Test Source with author information."""
    source = Source(
        title="Research Paper",
        url="https://arxiv.org/abs/1234.5678",
        authors=["John Doe", "Jane Smith"],
        publication_date="2024-01-01",
        source_type="arxiv",
    )

    assert len(source.authors) == 2
    assert "John Doe" in source.authors
    assert source.publication_date == "2024-01-01"


def test_source_citation():
    """Test citation formatting."""
    source = Source(
        title="Machine Learning Advances",
        url="https://example.com",
        authors=["Alice", "Bob", "Charlie"],
        publication_date="2024",
        source_type="web",
    )

    citation = source.to_citation(style="apa")

    assert "Alice, Bob, Charlie" in citation
    assert "2024" in citation
    assert "Machine Learning Advances" in citation
    assert source.url in citation


def test_agent_task_creation():
    """Test creating an AgentTask."""
    task = AgentTask(
        agent_type=AgentType.WEB_SEARCH,
        description="Search for machine learning papers",
        max_results=5,
    )

    assert task.agent_type == AgentType.WEB_SEARCH
    assert task.description == "Search for machine learning papers"
    assert task.max_results == 5
    assert task.context == {}
    assert task.task_id.startswith("task_")


def test_research_plan_creation():
    """Test creating a ResearchPlan."""
    plan = ResearchPlan(
        queries=["machine learning", "deep learning"],
        focus_areas=["transformers", "attention mechanisms"],
        reasoning="Focus on recent advances in neural architectures",
    )

    assert len(plan.queries) == 2
    assert len(plan.focus_areas) == 2
    assert "neural architectures" in plan.reasoning


def test_editor_feedback_creation():
    """Test creating EditorFeedback."""
    feedback = EditorFeedback(
        approved=True,
        critique="Well-structured and comprehensive",
        confidence=0.9,
    )

    assert feedback.approved is True
    assert feedback.confidence == 0.9
    assert len(feedback.missing_topics) == 0
    assert len(feedback.refinement_suggestions) == 0


def test_editor_feedback_with_suggestions():
    """Test EditorFeedback with suggestions."""
    feedback = EditorFeedback(
        approved=False,
        critique="Needs more depth",
        missing_topics=["recent research", "benchmarks"],
        refinement_suggestions=["Add more citations", "Expand methodology section"],
        confidence=0.7,
    )

    assert feedback.approved is False
    assert len(feedback.missing_topics) == 2
    assert len(feedback.refinement_suggestions) == 2
    assert "recent research" in feedback.missing_topics


def test_relevance_score_validation():
    """Test that relevance score is validated to be between 0 and 1."""
    # Valid scores
    source = Source(title="Test", url="http://example.com", relevance_score=0.5)
    assert source.relevance_score == 0.5

    source = Source(title="Test", url="http://example.com", relevance_score=0.0)
    assert source.relevance_score == 0.0

    source = Source(title="Test", url="http://example.com", relevance_score=1.0)
    assert source.relevance_score == 1.0

    # Invalid scores should raise validation error
    with pytest.raises(Exception):  # Pydantic ValidationError
        Source(title="Test", url="http://example.com", relevance_score=1.5)

    with pytest.raises(Exception):  # Pydantic ValidationError
        Source(title="Test", url="http://example.com", relevance_score=-0.1)


def test_task_status_enum():
    """Test TaskStatus enum values."""
    assert TaskStatus.PENDING.value == "pending"
    assert TaskStatus.IN_PROGRESS.value == "in_progress"
    assert TaskStatus.COMPLETED.value == "completed"
    assert TaskStatus.FAILED.value == "failed"


def test_agent_type_enum():
    """Test AgentType enum values."""
    assert AgentType.PLANNER.value == "planner"
    assert AgentType.WEB_SEARCH.value == "web_search"
    assert AgentType.ARXIV.value == "arxiv"
    assert AgentType.SUMMARIZER.value == "summarizer"
    assert AgentType.EDITOR.value == "editor"
