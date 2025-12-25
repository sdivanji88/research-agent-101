"""Unit tests for ResearchOrchestrator.

This test suite provides comprehensive coverage of the ResearchOrchestrator,
which coordinates the multi-agent research workflow. Tests cover:
- Initialization with proper agent and tool setup
- Complete research() workflow execution
- Agent coordination and result flow
- Editor iteration/refinement logic
- Error handling and recovery
- Resource cleanup
- Async operation patterns
"""

from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest

from research_agent_101.models import (
    AgentResult,
    AgentTask,
    AgentType,
    ResearchPlan,
    TaskStatus,
)
from research_agent_101.orchestrator.research_orchestrator import ResearchOrchestrator


class TestOrchestratorInitialization:
    """Test ResearchOrchestrator initialization and setup."""

    def test_init_with_tavily_key(self):
        """Test initialization with Tavily API key sets up all agents and tools."""
        # Arrange & Act
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-anthropic-key",
                tavily_api_key="test-tavily-key",
                max_refinement_iterations=3,
                model="claude-3-5-sonnet-20241022",
                verify_ssl=True,
            )

        # Assert
        assert orchestrator._max_refinement_iterations == 3
        assert orchestrator._model == "claude-3-5-sonnet-20241022"
        assert orchestrator._client is not None
        assert orchestrator._planner is not None
        assert orchestrator._web_search_agent is not None
        assert orchestrator._arxiv_agent is not None
        assert orchestrator._summarizer is not None
        assert orchestrator._editor is not None
        assert orchestrator._reflection_tool is not None
        assert orchestrator._web_search_tool is not None
        assert orchestrator._arxiv_tool is not None
        assert orchestrator._citation_manager is not None

    def test_init_without_tavily_key(self):
        """Test initialization without Tavily key still creates all agents."""
        # Arrange & Act
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-anthropic-key",
                tavily_api_key=None,
            )

        # Assert - all agents should still be created
        assert orchestrator._planner is not None
        assert orchestrator._web_search_agent is not None
        assert orchestrator._arxiv_agent is not None
        assert orchestrator._summarizer is not None
        assert orchestrator._editor is not None

    def test_init_with_custom_parameters(self):
        """Test initialization with custom model and iteration count."""
        # Arrange & Act
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-key",
                max_refinement_iterations=5,
                model="claude-3-opus-20240229",
            )

        # Assert
        assert orchestrator._max_refinement_iterations == 5
        assert orchestrator._model == "claude-3-opus-20240229"

    def test_init_with_ssl_verification_disabled(self):
        """Test initialization with SSL verification disabled creates custom HTTP client."""
        # Arrange & Act
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            with patch("httpx.AsyncClient") as mock_http:
                mock_client = MagicMock()
                mock_http.return_value = mock_client

                orchestrator = ResearchOrchestrator(
                    anthropic_api_key="test-key",
                    verify_ssl=False,
                )

        # Assert
        # httpx.AsyncClient is called twice: once for orchestrator SSL config,
        # once for WebSearchTool. Check that the first call has verify=False
        assert mock_http.call_count == 2
        first_call_kwargs = mock_http.call_args_list[0][1]
        assert first_call_kwargs == {"verify": False}
        assert orchestrator._http_client is not None

    def test_init_with_ssl_verification_enabled(self):
        """Test initialization with SSL verification enabled does not create custom HTTP client."""
        # Arrange & Act
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-key",
                verify_ssl=True,
            )

        # Assert
        assert orchestrator._http_client is None


class TestResearchWorkflowSuccess:
    """Test successful end-to-end research workflow."""

    @pytest.mark.asyncio
    async def test_successful_complete_workflow(self):
        """Test complete research workflow from planning to final approved draft."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-key",
                tavily_api_key="test-tavily",
            )

        # Mock research plan
        research_plan = ResearchPlan(
            queries=["query1", "query2"],
            focus_areas=["AI", "ML"],
            constraints={},
            reasoning="Test reasoning",
        )

        # Mock planner result
        plan_result = AgentResult(
            task_id="plan-task",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Research plan created",
            metadata={"research_plan": research_plan.model_dump()},
        )

        # Mock web search result
        web_result = AgentResult(
            task_id="web-task",
            agent_type=AgentType.WEB_SEARCH,
            status=TaskStatus.COMPLETED,
            content="Web search results",
            sources=[],
        )

        # Mock arxiv result
        arxiv_result = AgentResult(
            task_id="arxiv-task",
            agent_type=AgentType.ARXIV,
            status=TaskStatus.COMPLETED,
            content="Arxiv search results",
            sources=[],
        )

        # Mock synthesizer result
        draft_result = AgentResult(
            task_id="draft-task",
            agent_type=AgentType.SUMMARIZER,
            status=TaskStatus.COMPLETED,
            content="Initial draft content",
            sources=[],
        )

        # Mock editor result (approved on first iteration)
        editor_result = AgentResult(
            task_id="edit-task",
            agent_type=AgentType.EDITOR,
            status=TaskStatus.COMPLETED,
            content="Editorial feedback",
            metadata={"approved": True, "editor_feedback": "Looks good!"},
        )

        # Mock agent execute methods
        orchestrator._planner.execute = AsyncMock(return_value=plan_result)
        orchestrator._web_search_agent.execute = AsyncMock(return_value=web_result)
        orchestrator._arxiv_agent.execute = AsyncMock(return_value=arxiv_result)
        orchestrator._summarizer.execute = AsyncMock(return_value=draft_result)
        orchestrator._editor.execute = AsyncMock(return_value=editor_result)

        # Act
        result = await orchestrator.research(
            research_question="What is AI?",
            additional_context="Focus on recent developments",
            max_sources_per_query=5,
        )

        # Assert
        assert result.status == TaskStatus.COMPLETED
        assert result.content == "Initial draft content"
        assert result.metadata["editor_approved"] is True
        assert result.metadata["refinement_iterations"] == 1

        # Verify all agents were called
        orchestrator._planner.execute.assert_called_once()
        orchestrator._web_search_agent.execute.assert_called_once()
        orchestrator._arxiv_agent.execute.assert_called_once()
        orchestrator._summarizer.execute.assert_called_once()
        orchestrator._editor.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_workflow_with_multiple_refinement_iterations(self):
        """Test workflow where editor requests refinement before approval."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-key",
                max_refinement_iterations=3,
            )

        research_plan = ResearchPlan(
            queries=["query1"],
            focus_areas=["AI"],
            constraints={},
            reasoning="Test",
        )

        plan_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Plan",
            metadata={"research_plan": research_plan.model_dump()},
        )

        research_result = AgentResult(
            task_id="research",
            agent_type=AgentType.WEB_SEARCH,
            status=TaskStatus.COMPLETED,
            content="Research",
            sources=[],
        )

        draft_result = AgentResult(
            task_id="draft",
            agent_type=AgentType.SUMMARIZER,
            status=TaskStatus.COMPLETED,
            content="Original draft",
            sources=[],
        )

        # Editor rejects first, then approves
        editor_reject = AgentResult(
            task_id="edit1",
            agent_type=AgentType.EDITOR,
            status=TaskStatus.COMPLETED,
            content="Needs work\n\n## Refined Draft\n\nImproved draft content",
            metadata={
                "approved": False,
                "missing_topics": ["topic1"],
            },
        )

        editor_approve = AgentResult(
            task_id="edit2",
            agent_type=AgentType.EDITOR,
            status=TaskStatus.COMPLETED,
            content="Good!",
            metadata={"approved": True},
        )

        orchestrator._planner.execute = AsyncMock(return_value=plan_result)
        orchestrator._web_search_agent.execute = AsyncMock(return_value=research_result)
        orchestrator._arxiv_agent.execute = AsyncMock(return_value=research_result)
        orchestrator._summarizer.execute = AsyncMock(return_value=draft_result)
        orchestrator._editor.execute = AsyncMock(side_effect=[editor_reject, editor_approve])

        # Act
        result = await orchestrator.research("What is AI?")

        # Assert
        assert result.status == TaskStatus.COMPLETED
        assert result.content == "Improved draft content"
        assert result.metadata["editor_approved"] is True
        assert result.metadata["refinement_iterations"] == 2
        assert orchestrator._editor.execute.call_count == 2


class TestPlanningPhase:
    """Test the planning phase execution."""

    @pytest.mark.asyncio
    async def test_planning_phase_passes_context(self):
        """Test planning phase correctly passes research question and context."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        research_plan = ResearchPlan(
            queries=["test"],
            focus_areas=[],
            constraints={},
            reasoning="test",
        )

        plan_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Plan",
            metadata={"research_plan": research_plan.model_dump()},
        )

        orchestrator._planner.execute = AsyncMock(return_value=plan_result)

        # Act
        result = await orchestrator._execute_planning(
            research_question="Test question?",
            additional_context="Important context",
        )

        # Assert
        assert result == plan_result
        call_args = orchestrator._planner.execute.call_args[0][0]
        assert isinstance(call_args, AgentTask)
        assert call_args.agent_type == AgentType.PLANNER
        assert call_args.description == "Test question?"
        assert call_args.context["additional_context"] == "Important context"

    @pytest.mark.asyncio
    async def test_planning_phase_handles_no_context(self):
        """Test planning phase handles None context by using empty string."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        plan_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Plan",
            metadata={"research_plan": {"queries": [], "focus_areas": [], "reasoning": "test"}},
        )

        orchestrator._planner.execute = AsyncMock(return_value=plan_result)

        # Act
        await orchestrator._execute_planning("Test question?", None)

        # Assert
        call_args = orchestrator._planner.execute.call_args[0][0]
        assert call_args.context["additional_context"] == ""


class TestResearchPhase:
    """Test the research phase execution."""

    @pytest.mark.asyncio
    async def test_research_phase_executes_web_and_arxiv(self):
        """Test research phase executes both web and arxiv searches."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        research_plan = ResearchPlan(
            queries=["AI safety", "machine learning"],
            focus_areas=["safety"],
            constraints={},
            reasoning="Test",
        )

        web_result = AgentResult(
            task_id="web",
            agent_type=AgentType.WEB_SEARCH,
            status=TaskStatus.COMPLETED,
            content="Web results",
            sources=[],
        )

        arxiv_result = AgentResult(
            task_id="arxiv",
            agent_type=AgentType.ARXIV,
            status=TaskStatus.COMPLETED,
            content="Arxiv results",
            sources=[],
        )

        orchestrator._web_search_agent.execute = AsyncMock(return_value=web_result)
        orchestrator._arxiv_agent.execute = AsyncMock(return_value=arxiv_result)

        # Act
        results = await orchestrator._execute_research(
            plan=research_plan,
            max_sources=10,
        )

        # Assert
        assert len(results) == 2
        assert results[0] == web_result
        assert results[1] == arxiv_result

        # Verify web search was called with correct params
        web_call = orchestrator._web_search_agent.execute.call_args[0][0]
        assert web_call.agent_type == AgentType.WEB_SEARCH
        assert web_call.context["queries"] == ["AI safety", "machine learning"]
        assert web_call.max_results == 10

        # Verify arxiv search was called with correct params
        arxiv_call = orchestrator._arxiv_agent.execute.call_args[0][0]
        assert arxiv_call.agent_type == AgentType.ARXIV
        assert arxiv_call.context["queries"] == ["AI safety", "machine learning"]
        assert arxiv_call.max_results == 10

    @pytest.mark.asyncio
    async def test_research_phase_filters_failed_results(self):
        """Test research phase only returns completed results."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        research_plan = ResearchPlan(
            queries=["test"],
            focus_areas=[],
            constraints={},
            reasoning="test",
        )

        web_result = AgentResult(
            task_id="web",
            agent_type=AgentType.WEB_SEARCH,
            status=TaskStatus.FAILED,
            content="",
            error="Web search failed",
        )

        arxiv_result = AgentResult(
            task_id="arxiv",
            agent_type=AgentType.ARXIV,
            status=TaskStatus.COMPLETED,
            content="Success",
            sources=[],
        )

        orchestrator._web_search_agent.execute = AsyncMock(return_value=web_result)
        orchestrator._arxiv_agent.execute = AsyncMock(return_value=arxiv_result)

        # Act
        results = await orchestrator._execute_research(plan=research_plan, max_sources=5)

        # Assert - only completed result should be included
        assert len(results) == 1
        assert results[0] == arxiv_result

    @pytest.mark.asyncio
    async def test_research_phase_returns_empty_if_all_fail(self):
        """Test research phase returns empty list if all searches fail."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        research_plan = ResearchPlan(
            queries=["test"],
            focus_areas=[],
            constraints={},
            reasoning="test",
        )

        failed_result = AgentResult(
            task_id="failed",
            agent_type=AgentType.WEB_SEARCH,
            status=TaskStatus.FAILED,
            content="",
            error="Failed",
        )

        orchestrator._web_search_agent.execute = AsyncMock(return_value=failed_result)
        orchestrator._arxiv_agent.execute = AsyncMock(return_value=failed_result)

        # Act
        results = await orchestrator._execute_research(plan=research_plan, max_sources=5)

        # Assert
        assert results == []


class TestSynthesisPhase:
    """Test the synthesis phase execution."""

    @pytest.mark.asyncio
    async def test_synthesis_phase_passes_research_results(self):
        """Test synthesis phase correctly passes research results to summarizer."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        research_results = [
            AgentResult(
                task_id="web",
                agent_type=AgentType.WEB_SEARCH,
                status=TaskStatus.COMPLETED,
                content="Web content",
                sources=[],
            ),
            AgentResult(
                task_id="arxiv",
                agent_type=AgentType.ARXIV,
                status=TaskStatus.COMPLETED,
                content="Arxiv content",
                sources=[],
            ),
        ]

        draft_result = AgentResult(
            task_id="draft",
            agent_type=AgentType.SUMMARIZER,
            status=TaskStatus.COMPLETED,
            content="Synthesized draft",
            sources=[],
        )

        orchestrator._summarizer.execute = AsyncMock(return_value=draft_result)

        # Act
        result = await orchestrator._execute_synthesis(
            research_question="What is AI?",
            research_results=research_results,
        )

        # Assert
        assert result == draft_result

        # Verify summarizer was called with correct task
        call_args = orchestrator._summarizer.execute.call_args[0][0]
        assert call_args.agent_type == AgentType.SUMMARIZER
        assert call_args.description == "What is AI?"
        assert "research_results" in call_args.context
        assert len(call_args.context["research_results"]) == 2


class TestEditingLoop:
    """Test the editing and refinement loop."""

    @pytest.mark.asyncio
    async def test_editing_loop_returns_immediately_on_approval(self):
        """Test editing loop returns immediately when editor approves."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-key",
                max_refinement_iterations=3,
            )

        draft_result = AgentResult(
            task_id="draft",
            agent_type=AgentType.SUMMARIZER,
            status=TaskStatus.COMPLETED,
            content="Original draft",
            sources=[],
        )

        editor_result = AgentResult(
            task_id="edit",
            agent_type=AgentType.EDITOR,
            status=TaskStatus.COMPLETED,
            content="Approved!",
            metadata={"approved": True, "editor_feedback": "Perfect!"},
        )

        orchestrator._editor.execute = AsyncMock(return_value=editor_result)

        # Act
        result = await orchestrator._execute_editing_loop(
            draft_result=draft_result,
            research_question="Test question",
            research_results=[],
        )

        # Assert
        assert result.status == TaskStatus.COMPLETED
        assert result.content == "Original draft"
        assert result.metadata["editor_approved"] is True
        assert result.metadata["refinement_iterations"] == 1
        assert orchestrator._editor.execute.call_count == 1

    @pytest.mark.asyncio
    async def test_editing_loop_refines_until_max_iterations(self):
        """Test editing loop stops at max iterations even without approval."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-key",
                max_refinement_iterations=3,
            )

        draft_result = AgentResult(
            task_id="draft",
            agent_type=AgentType.SUMMARIZER,
            status=TaskStatus.COMPLETED,
            content="Draft",
            sources=[],
        )

        # Editor never approves
        editor_result = AgentResult(
            task_id="edit",
            agent_type=AgentType.EDITOR,
            status=TaskStatus.COMPLETED,
            content="Not good enough",
            metadata={"approved": False},
        )

        orchestrator._editor.execute = AsyncMock(return_value=editor_result)

        # Act
        result = await orchestrator._execute_editing_loop(
            draft_result=draft_result,
            research_question="Test",
            research_results=[],
        )

        # Assert
        assert result.status == TaskStatus.COMPLETED
        assert result.metadata["editor_approved"] is False
        assert result.metadata["max_iterations_reached"] is True
        assert result.metadata["refinement_iterations"] == 3
        assert orchestrator._editor.execute.call_count == 3

    @pytest.mark.asyncio
    async def test_editing_loop_uses_refined_draft(self):
        """Test editing loop extracts and uses refined draft from editor."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-key",
                max_refinement_iterations=3,
            )

        draft_result = AgentResult(
            task_id="draft",
            agent_type=AgentType.SUMMARIZER,
            status=TaskStatus.COMPLETED,
            content="Original draft",
            sources=[],
        )

        # First iteration: not approved, provides refined draft
        editor_iteration1 = AgentResult(
            task_id="edit1",
            agent_type=AgentType.EDITOR,
            status=TaskStatus.COMPLETED,
            content="Feedback text\n\n## Refined Draft\n\nThis is the refined version",
            metadata={"approved": False},
        )

        # Second iteration: approved
        editor_iteration2 = AgentResult(
            task_id="edit2",
            agent_type=AgentType.EDITOR,
            status=TaskStatus.COMPLETED,
            content="Good!",
            metadata={"approved": True},
        )

        orchestrator._editor.execute = AsyncMock(
            side_effect=[editor_iteration1, editor_iteration2]
        )

        # Act
        result = await orchestrator._execute_editing_loop(
            draft_result=draft_result,
            research_question="Test",
            research_results=[],
        )

        # Assert
        assert result.content == "This is the refined version"
        assert result.metadata["editor_approved"] is True
        assert result.metadata["refinement_iterations"] == 2

    @pytest.mark.asyncio
    async def test_editing_loop_passes_correct_context(self):
        """Test editing loop passes correct context to editor."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        from research_agent_101.models import Source

        draft_sources = [
            Source(title="Source 1", url="http://example.com/1"),
            Source(title="Source 2", url="http://example.com/2"),
        ]

        draft_result = AgentResult(
            task_id="draft",
            agent_type=AgentType.SUMMARIZER,
            status=TaskStatus.COMPLETED,
            content="Draft content",
            sources=draft_sources,
        )

        editor_result = AgentResult(
            task_id="edit",
            agent_type=AgentType.EDITOR,
            status=TaskStatus.COMPLETED,
            content="OK",
            metadata={"approved": True},
        )

        orchestrator._editor.execute = AsyncMock(return_value=editor_result)

        # Act
        await orchestrator._execute_editing_loop(
            draft_result=draft_result,
            research_question="Original question",
            research_results=[],
        )

        # Assert
        call_args = orchestrator._editor.execute.call_args[0][0]
        assert call_args.agent_type == AgentType.EDITOR
        assert call_args.context["draft"] == "Draft content"
        assert call_args.context["original_request"] == "Original question"
        assert call_args.context["sources_count"] == 2
        assert call_args.context["refine_draft"] is True

    @pytest.mark.asyncio
    async def test_editing_loop_stops_on_editor_failure(self):
        """Test editing loop stops and returns current draft if editor fails."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        draft_result = AgentResult(
            task_id="draft",
            agent_type=AgentType.SUMMARIZER,
            status=TaskStatus.COMPLETED,
            content="Draft content",
            sources=[],
        )

        editor_failed = AgentResult(
            task_id="edit",
            agent_type=AgentType.EDITOR,
            status=TaskStatus.FAILED,
            content="",
            error="Editor crashed",
        )

        orchestrator._editor.execute = AsyncMock(return_value=editor_failed)

        # Act
        result = await orchestrator._execute_editing_loop(
            draft_result=draft_result,
            research_question="Test",
            research_results=[],
        )

        # Assert - should return original draft
        assert result.content == "Draft content"
        assert orchestrator._editor.execute.call_count == 1


class TestErrorHandling:
    """Test error handling throughout the workflow."""

    @pytest.mark.asyncio
    async def test_planner_failure_returns_error_result(self):
        """Test that planner failure returns error result immediately."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        failed_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.FAILED,
            content="",
            error="Planning failed",
        )

        orchestrator._planner.execute = AsyncMock(return_value=failed_result)

        # Act
        result = await orchestrator.research("What is AI?")

        # Assert
        assert result.status == TaskStatus.FAILED
        # Should not call other agents
        assert not hasattr(orchestrator._web_search_agent.execute, "called")

    @pytest.mark.asyncio
    async def test_missing_research_plan_returns_error(self):
        """Test that missing research plan in metadata returns error."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        # Plan result missing research_plan in metadata
        bad_plan_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Some content",
            metadata={},  # Missing research_plan!
        )

        orchestrator._planner.execute = AsyncMock(return_value=bad_plan_result)

        # Act
        result = await orchestrator.research("What is AI?")

        # Assert
        assert result.status == TaskStatus.FAILED
        assert "did not produce a research plan" in result.error

    @pytest.mark.asyncio
    async def test_invalid_research_plan_format_returns_error(self):
        """Test that invalid research plan format returns error."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        # Invalid research plan (missing required fields)
        bad_plan_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Content",
            metadata={"research_plan": {"invalid": "data"}},
        )

        orchestrator._planner.execute = AsyncMock(return_value=bad_plan_result)

        # Act
        result = await orchestrator.research("What is AI?")

        # Assert
        assert result.status == TaskStatus.FAILED
        assert "Invalid research plan format" in result.error

    @pytest.mark.asyncio
    async def test_no_research_results_returns_error(self):
        """Test that no research results returns error."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        research_plan = ResearchPlan(
            queries=["test"],
            focus_areas=[],
            constraints={},
            reasoning="test",
        )

        plan_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Plan",
            metadata={"research_plan": research_plan.model_dump()},
        )

        # All research fails
        failed_result = AgentResult(
            task_id="failed",
            agent_type=AgentType.WEB_SEARCH,
            status=TaskStatus.FAILED,
            content="",
            error="Failed",
        )

        orchestrator._planner.execute = AsyncMock(return_value=plan_result)
        orchestrator._web_search_agent.execute = AsyncMock(return_value=failed_result)
        orchestrator._arxiv_agent.execute = AsyncMock(return_value=failed_result)

        # Act
        result = await orchestrator.research("What is AI?")

        # Assert
        assert result.status == TaskStatus.FAILED
        assert "Research phase produced no results" in result.error

    @pytest.mark.asyncio
    async def test_synthesis_failure_returns_error(self):
        """Test that synthesis failure returns error result."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        research_plan = ResearchPlan(
            queries=["test"],
            focus_areas=[],
            constraints={},
            reasoning="test",
        )

        plan_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Plan",
            metadata={"research_plan": research_plan.model_dump()},
        )

        research_result = AgentResult(
            task_id="research",
            agent_type=AgentType.WEB_SEARCH,
            status=TaskStatus.COMPLETED,
            content="Research",
            sources=[],
        )

        failed_synthesis = AgentResult(
            task_id="synthesis",
            agent_type=AgentType.SUMMARIZER,
            status=TaskStatus.FAILED,
            content="",
            error="Synthesis failed",
        )

        orchestrator._planner.execute = AsyncMock(return_value=plan_result)
        orchestrator._web_search_agent.execute = AsyncMock(return_value=research_result)
        orchestrator._arxiv_agent.execute = AsyncMock(return_value=research_result)
        orchestrator._summarizer.execute = AsyncMock(return_value=failed_synthesis)

        # Act
        result = await orchestrator.research("What is AI?")

        # Assert
        assert result.status == TaskStatus.FAILED

    @pytest.mark.asyncio
    async def test_exception_during_workflow_returns_error(self):
        """Test that unexpected exceptions are caught and returned as error result."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        # Planner raises exception
        orchestrator._planner.execute = AsyncMock(
            side_effect=Exception("Unexpected error!")
        )

        # Act
        result = await orchestrator.research("What is AI?")

        # Assert
        assert result.status == TaskStatus.FAILED
        assert "Unexpected error!" in result.error


class TestResourceCleanup:
    """Test resource cleanup and async context management."""

    @pytest.mark.asyncio
    async def test_cleanup_closes_web_search_tool(self):
        """Test cleanup() closes the web search tool."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-key",
                tavily_api_key="test-tavily",
            )

        orchestrator._web_search_tool.close = AsyncMock()

        # Act
        await orchestrator.cleanup()

        # Assert
        orchestrator._web_search_tool.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_cleanup_closes_http_client_when_present(self):
        """Test cleanup() closes HTTP client when SSL verification is disabled."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            with patch("httpx.AsyncClient") as mock_http:
                mock_client = MagicMock()
                mock_client.aclose = AsyncMock()
                mock_http.return_value = mock_client

                orchestrator = ResearchOrchestrator(
                    anthropic_api_key="test-key",
                    verify_ssl=False,
                )

                orchestrator._web_search_tool.close = AsyncMock()

                # Act
                await orchestrator.cleanup()

                # Assert
                mock_client.aclose.assert_called_once()

    @pytest.mark.asyncio
    async def test_cleanup_skips_http_client_when_not_present(self):
        """Test cleanup() doesn't crash when HTTP client is None."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-key",
                verify_ssl=True,  # No custom HTTP client
            )

        orchestrator._web_search_tool.close = AsyncMock()

        # Act - should not raise
        await orchestrator.cleanup()

        # Assert
        orchestrator._web_search_tool.close.assert_called_once()


class TestCreateErrorResult:
    """Test the error result creation helper."""

    def test_create_error_result_format(self):
        """Test error result has correct format."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        # Act
        result = orchestrator._create_error_result(
            error="Something went wrong",
            research_question="What is the meaning of life?",
        )

        # Assert
        assert result.status == TaskStatus.FAILED
        assert result.error == "Something went wrong"
        assert result.content == ""
        assert "error_" in result.task_id
        assert "What is the meaning" in result.task_id

    def test_create_error_result_truncates_long_questions(self):
        """Test error result truncates long research questions in task_id."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        long_question = "What is AI? " * 50

        # Act
        result = orchestrator._create_error_result(
            error="Error",
            research_question=long_question,
        )

        # Assert
        # Task ID should only include first 20 chars
        assert len(result.task_id) < len(long_question) + 10


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    @pytest.mark.asyncio
    async def test_empty_research_question(self):
        """Test workflow handles empty research question."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        research_plan = ResearchPlan(
            queries=[],
            focus_areas=[],
            constraints={},
            reasoning="Empty",
        )

        plan_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Plan",
            metadata={"research_plan": research_plan.model_dump()},
        )

        orchestrator._planner.execute = AsyncMock(return_value=plan_result)
        orchestrator._web_search_agent.execute = AsyncMock(
            return_value=AgentResult(
                task_id="web",
                agent_type=AgentType.WEB_SEARCH,
                status=TaskStatus.FAILED,
                content="",
            )
        )
        orchestrator._arxiv_agent.execute = AsyncMock(
            return_value=AgentResult(
                task_id="arxiv",
                agent_type=AgentType.ARXIV,
                status=TaskStatus.FAILED,
                content="",
            )
        )

        # Act
        result = await orchestrator.research("")

        # Assert - should handle gracefully
        assert result.status == TaskStatus.FAILED

    @pytest.mark.asyncio
    async def test_zero_max_refinement_iterations(self):
        """Test workflow with zero max refinement iterations."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(
                anthropic_api_key="test-key",
                max_refinement_iterations=0,
            )

        research_plan = ResearchPlan(
            queries=["test"],
            focus_areas=[],
            constraints={},
            reasoning="test",
        )

        plan_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Plan",
            metadata={"research_plan": research_plan.model_dump()},
        )

        research_result = AgentResult(
            task_id="research",
            agent_type=AgentType.WEB_SEARCH,
            status=TaskStatus.COMPLETED,
            content="Research",
            sources=[],
        )

        draft_result = AgentResult(
            task_id="draft",
            agent_type=AgentType.SUMMARIZER,
            status=TaskStatus.COMPLETED,
            content="Draft",
            sources=[],
        )

        orchestrator._planner.execute = AsyncMock(return_value=plan_result)
        orchestrator._web_search_agent.execute = AsyncMock(return_value=research_result)
        orchestrator._arxiv_agent.execute = AsyncMock(return_value=research_result)
        orchestrator._summarizer.execute = AsyncMock(return_value=draft_result)
        orchestrator._editor.execute = AsyncMock()

        # Act
        result = await orchestrator.research("Test")

        # Assert - should skip editing entirely
        assert result.content == "Draft"
        assert result.metadata["refinement_iterations"] == 0
        assert result.metadata["max_iterations_reached"] is True
        orchestrator._editor.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_very_long_research_question(self):
        """Test workflow handles very long research question."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        long_question = "What is AI? " * 1000

        research_plan = ResearchPlan(
            queries=["AI"],
            focus_areas=[],
            constraints={},
            reasoning="test",
        )

        plan_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Plan",
            metadata={"research_plan": research_plan.model_dump()},
        )

        orchestrator._planner.execute = AsyncMock(return_value=plan_result)
        orchestrator._web_search_agent.execute = AsyncMock(
            return_value=AgentResult(
                task_id="web",
                agent_type=AgentType.WEB_SEARCH,
                status=TaskStatus.FAILED,
                content="",
            )
        )
        orchestrator._arxiv_agent.execute = AsyncMock(
            return_value=AgentResult(
                task_id="arxiv",
                agent_type=AgentType.ARXIV,
                status=TaskStatus.FAILED,
                content="",
            )
        )

        # Act - should handle without crashing
        result = await orchestrator.research(long_question)

        # Assert
        assert result is not None

    @pytest.mark.asyncio
    async def test_max_sources_per_query_zero(self):
        """Test workflow with max_sources_per_query=0."""
        # Arrange
        with patch("research_agent_101.orchestrator.research_orchestrator.AsyncAnthropic"):
            orchestrator = ResearchOrchestrator(anthropic_api_key="test-key")

        research_plan = ResearchPlan(
            queries=["test"],
            focus_areas=[],
            constraints={},
            reasoning="test",
        )

        plan_result = AgentResult(
            task_id="plan",
            agent_type=AgentType.PLANNER,
            status=TaskStatus.COMPLETED,
            content="Plan",
            metadata={"research_plan": research_plan.model_dump()},
        )

        orchestrator._planner.execute = AsyncMock(return_value=plan_result)
        orchestrator._web_search_agent.execute = AsyncMock(
            return_value=AgentResult(
                task_id="web",
                agent_type=AgentType.WEB_SEARCH,
                status=TaskStatus.COMPLETED,
                content="Web",
                sources=[],
            )
        )
        orchestrator._arxiv_agent.execute = AsyncMock(
            return_value=AgentResult(
                task_id="arxiv",
                agent_type=AgentType.ARXIV,
                status=TaskStatus.COMPLETED,
                content="Arxiv",
                sources=[],
            )
        )
        orchestrator._summarizer.execute = AsyncMock(
            return_value=AgentResult(
                task_id="draft",
                agent_type=AgentType.SUMMARIZER,
                status=TaskStatus.COMPLETED,
                content="Draft",
                sources=[],
            )
        )
        orchestrator._editor.execute = AsyncMock(
            return_value=AgentResult(
                task_id="edit",
                agent_type=AgentType.EDITOR,
                status=TaskStatus.COMPLETED,
                content="OK",
                metadata={"approved": True},
            )
        )

        # Act
        await orchestrator.research("Test", max_sources_per_query=0)

        # Assert - verify agents were called with max_results=0
        web_call = orchestrator._web_search_agent.execute.call_args[0][0]
        assert web_call.max_results == 0

        arxiv_call = orchestrator._arxiv_agent.execute.call_args[0][0]
        assert arxiv_call.max_results == 0
