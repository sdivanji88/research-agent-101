"""Tests for ArxivSearchTool.

These tests verify the Arxiv search functionality including:
- Successful searches with results
- Empty result handling
- Category filtering
- Result conversion to Source format
- Error handling
- Paper detail fetching by ID
"""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import arxiv
import pytest

from research_agent_101.models import Source
from research_agent_101.tools.arxiv_search import ArxivSearchTool


class MockArxivAuthor:
    """Mock Arxiv Author object."""

    def __init__(self, name: str):
        self.name = name


class MockArxivResult:
    """Mock Arxiv Result object with realistic structure."""

    def __init__(
        self,
        title: str = "Test Paper",
        entry_id: str = "http://arxiv.org/abs/2103.12345",
        authors: list[str] | None = None,
        published: datetime | None = datetime(2024, 1, 15),
        summary: str = "Test summary",
    ):
        self.title = title
        self.entry_id = entry_id
        self.authors = (
            [MockArxivAuthor(name) for name in authors] if authors else []
        )
        self.published = published
        self.summary = summary


@pytest.fixture
def arxiv_tool():
    """Create an ArxivSearchTool instance for testing."""
    return ArxivSearchTool(max_results_default=10)


@pytest.fixture
def mock_arxiv_client():
    """Create a mock arxiv.Client."""
    with patch("research_agent_101.tools.arxiv_search.arxiv.Client") as mock:
        yield mock


class TestArxivSearchToolInitialization:
    """Test ArxivSearchTool initialization."""

    def test_default_initialization(self):
        """Test tool initializes with default parameters."""
        tool = ArxivSearchTool()

        assert tool._max_results_default == 10
        assert tool._sort_by == arxiv.SortCriterion.Relevance
        assert tool._client is not None

    def test_custom_initialization(self):
        """Test tool initializes with custom parameters."""
        tool = ArxivSearchTool(
            max_results_default=20,
            sort_by=arxiv.SortCriterion.LastUpdatedDate,
        )

        assert tool._max_results_default == 20
        assert tool._sort_by == arxiv.SortCriterion.LastUpdatedDate


class TestSearchMethod:
    """Test the search() method."""

    async def test_successful_search_with_results(self, arxiv_tool, mock_arxiv_client):
        """Test successful search returns converted Source objects."""
        # Arrange
        mock_results = [
            MockArxivResult(
                title="Machine Learning Paper",
                entry_id="http://arxiv.org/abs/2103.12345",
                authors=["Alice Smith", "Bob Jones"],
                published=datetime(2024, 1, 15),
                summary="A paper about machine learning with   extra   spaces",
            ),
            MockArxivResult(
                title="Deep Learning Paper",
                entry_id="http://arxiv.org/abs/2103.67890",
                authors=["Charlie Brown"],
                published=datetime(2024, 2, 20),
                summary="Deep learning advances",
            ),
        ]

        mock_client_instance = Mock()
        mock_client_instance.results.return_value = mock_results
        mock_arxiv_client.return_value = mock_client_instance
        arxiv_tool._client = mock_client_instance

        # Act
        sources = await arxiv_tool.search("machine learning")

        # Assert
        assert len(sources) == 2

        # Check first source
        assert sources[0].title == "Machine Learning Paper"
        assert sources[0].url == "http://arxiv.org/abs/2103.12345"
        assert sources[0].authors == ["Alice Smith", "Bob Jones"]
        assert sources[0].publication_date == "2024-01-15"
        assert sources[0].source_type == "arxiv"
        assert sources[0].relevance_score is None
        # Verify summary whitespace is cleaned
        assert sources[0].summary == "A paper about machine learning with extra spaces"

        # Check second source
        assert sources[1].title == "Deep Learning Paper"
        assert sources[1].authors == ["Charlie Brown"]
        assert sources[1].publication_date == "2024-02-20"

    async def test_search_with_no_results(self, arxiv_tool):
        """Test search with no results returns empty list."""
        # Arrange
        mock_client_instance = Mock()
        mock_client_instance.results.return_value = []
        arxiv_tool._client = mock_client_instance

        # Act
        sources = await arxiv_tool.search("nonexistent query xyz123")

        # Assert
        assert sources == []
        assert isinstance(sources, list)

    async def test_search_with_custom_max_results(self, arxiv_tool):
        """Test search respects custom max_results parameter."""
        # Arrange
        mock_results = [MockArxivResult() for _ in range(3)]
        mock_client_instance = Mock()
        mock_client_instance.results.return_value = mock_results
        arxiv_tool._client = mock_client_instance

        with patch("research_agent_101.tools.arxiv_search.arxiv.Search") as mock_search:
            # Act
            await arxiv_tool.search("test query", max_results=5)

            # Assert
            mock_search.assert_called_once()
            call_kwargs = mock_search.call_args[1]
            assert call_kwargs["max_results"] == 5
            assert call_kwargs["query"] == "test query"

    async def test_search_with_default_max_results(self, arxiv_tool):
        """Test search uses default max_results when not specified."""
        # Arrange
        mock_results = []
        mock_client_instance = Mock()
        mock_client_instance.results.return_value = mock_results
        arxiv_tool._client = mock_client_instance

        with patch("research_agent_101.tools.arxiv_search.arxiv.Search") as mock_search:
            # Act
            await arxiv_tool.search("test query")

            # Assert
            call_kwargs = mock_search.call_args[1]
            assert call_kwargs["max_results"] == 10  # Default value

    async def test_search_with_category_filter(self, arxiv_tool):
        """Test category filter is correctly added to query."""
        # Arrange
        mock_client_instance = Mock()
        mock_client_instance.results.return_value = []
        arxiv_tool._client = mock_client_instance

        with patch("research_agent_101.tools.arxiv_search.arxiv.Search") as mock_search:
            # Act
            await arxiv_tool.search(
                "machine learning",
                category="cs.AI",
            )

            # Assert
            call_kwargs = mock_search.call_args[1]
            # Category should be added to query using Arxiv syntax
            assert call_kwargs["query"] == "cat:cs.AI AND (machine learning)"

    async def test_search_error_handling_returns_empty_list(self, arxiv_tool):
        """Test that API errors return empty list instead of raising."""
        # Arrange
        mock_client_instance = Mock()
        mock_client_instance.results.side_effect = Exception("API Error")
        arxiv_tool._client = mock_client_instance

        # Act
        sources = await arxiv_tool.search("test query")

        # Assert
        # Should not raise, should return empty list
        assert sources == []
        assert isinstance(sources, list)

    async def test_search_uses_configured_sort_criterion(self, arxiv_tool):
        """Test search uses the sort criterion from initialization."""
        # Arrange
        tool = ArxivSearchTool(sort_by=arxiv.SortCriterion.SubmittedDate)
        mock_client_instance = Mock()
        mock_client_instance.results.return_value = []
        tool._client = mock_client_instance

        with patch("research_agent_101.tools.arxiv_search.arxiv.Search") as mock_search:
            # Act
            await tool.search("test query")

            # Assert
            call_kwargs = mock_search.call_args[1]
            assert call_kwargs["sort_by"] == arxiv.SortCriterion.SubmittedDate


class TestResultConversion:
    """Test the _convert_to_source() method."""

    def test_convert_complete_result(self, arxiv_tool):
        """Test conversion of a complete Arxiv result."""
        # Arrange
        mock_result = MockArxivResult(
            title="Complete Paper",
            entry_id="http://arxiv.org/abs/2103.12345v2",
            authors=["Author One", "Author Two", "Author Three"],
            published=datetime(2024, 6, 15, 10, 30, 0),
            summary="This is a   multi-line\nsummary with  weird    spacing",
        )

        # Act
        source = arxiv_tool._convert_to_source(mock_result)

        # Assert
        assert isinstance(source, Source)
        assert source.title == "Complete Paper"
        assert source.url == "http://arxiv.org/abs/2103.12345v2"
        assert source.authors == ["Author One", "Author Two", "Author Three"]
        assert source.publication_date == "2024-06-15"
        assert source.source_type == "arxiv"
        assert source.relevance_score is None
        # Summary should have cleaned whitespace
        assert source.summary == "This is a multi-line summary with weird spacing"

    def test_convert_result_without_authors(self, arxiv_tool):
        """Test conversion of result with no authors."""
        # Arrange
        mock_result = MockArxivResult(
            title="No Author Paper",
            authors=None,
        )

        # Act
        source = arxiv_tool._convert_to_source(mock_result)

        # Assert
        assert source.authors is None

    def test_convert_result_without_published_date(self, arxiv_tool):
        """Test conversion of result with no publication date."""
        # Arrange
        mock_result = MockArxivResult(
            title="No Date Paper",
            published=None,
        )

        # Act
        source = arxiv_tool._convert_to_source(mock_result)

        # Assert
        assert source.publication_date is None

    def test_convert_result_without_summary(self, arxiv_tool):
        """Test conversion of result with no summary."""
        # Arrange
        mock_result = MockArxivResult(
            title="No Summary Paper",
            summary=None,
        )

        # Act
        source = arxiv_tool._convert_to_source(mock_result)

        # Assert
        assert source.summary is None

    def test_convert_result_with_empty_author_list(self, arxiv_tool):
        """Test conversion of result with empty author list."""
        # Arrange
        mock_result = MockArxivResult(
            title="Empty Authors Paper",
            authors=[],
        )

        # Act
        source = arxiv_tool._convert_to_source(mock_result)

        # Assert
        assert source.authors is None

    def test_date_formatting(self, arxiv_tool):
        """Test that dates are formatted correctly to ISO format."""
        # Arrange - test various date formats
        test_cases = [
            (datetime(2024, 1, 1), "2024-01-01"),
            (datetime(2024, 12, 31), "2024-12-31"),
            (datetime(2020, 6, 15, 14, 30, 45), "2020-06-15"),  # Time ignored
        ]

        for dt, expected in test_cases:
            mock_result = MockArxivResult(published=dt)

            # Act
            source = arxiv_tool._convert_to_source(mock_result)

            # Assert
            assert source.publication_date == expected


class TestGetPaperDetails:
    """Test the get_paper_details() method."""

    async def test_get_existing_paper(self, arxiv_tool):
        """Test fetching details for an existing paper."""
        # Arrange
        mock_result = MockArxivResult(
            title="Specific Paper",
            entry_id="http://arxiv.org/abs/2103.12345",
            authors=["John Doe"],
            published=datetime(2024, 3, 10),
            summary="Paper details",
        )

        mock_client_instance = Mock()
        mock_client_instance.results.return_value = [mock_result]
        arxiv_tool._client = mock_client_instance

        with patch("research_agent_101.tools.arxiv_search.arxiv.Search") as mock_search:
            # Act
            source = await arxiv_tool.get_paper_details("2103.12345")

            # Assert
            assert source is not None
            assert source.title == "Specific Paper"
            assert source.url == "http://arxiv.org/abs/2103.12345"
            assert source.authors == ["John Doe"]

            # Verify Search was called with id_list
            mock_search.assert_called_once()
            call_kwargs = mock_search.call_args[1]
            assert call_kwargs["id_list"] == ["2103.12345"]

    async def test_get_paper_with_version(self, arxiv_tool):
        """Test fetching paper with version number."""
        # Arrange
        mock_result = MockArxivResult(
            title="Versioned Paper",
            entry_id="http://arxiv.org/abs/2103.12345v2",
        )

        mock_client_instance = Mock()
        mock_client_instance.results.return_value = [mock_result]
        arxiv_tool._client = mock_client_instance

        # Act
        source = await arxiv_tool.get_paper_details("2103.12345v2")

        # Assert
        assert source is not None
        assert source.title == "Versioned Paper"

    async def test_get_nonexistent_paper(self, arxiv_tool):
        """Test fetching details for a paper that doesn't exist."""
        # Arrange
        mock_client_instance = Mock()
        mock_client_instance.results.return_value = []  # No results
        arxiv_tool._client = mock_client_instance

        # Act
        source = await arxiv_tool.get_paper_details("9999.99999")

        # Assert
        assert source is None

    async def test_get_paper_details_api_error(self, arxiv_tool):
        """Test that API errors return None instead of raising."""
        # Arrange
        mock_client_instance = Mock()
        mock_client_instance.results.side_effect = Exception("API Error")
        arxiv_tool._client = mock_client_instance

        # Act
        source = await arxiv_tool.get_paper_details("2103.12345")

        # Assert
        assert source is None


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    async def test_search_empty_query(self, arxiv_tool):
        """Test search with empty string query."""
        # Arrange
        mock_client_instance = Mock()
        mock_client_instance.results.return_value = []
        arxiv_tool._client = mock_client_instance

        # Act
        sources = await arxiv_tool.search("")

        # Assert
        # Should handle gracefully, return empty list
        assert sources == []

    async def test_search_very_long_query(self, arxiv_tool):
        """Test search with very long query string."""
        # Arrange
        long_query = "machine learning " * 100
        mock_client_instance = Mock()
        mock_client_instance.results.return_value = []
        arxiv_tool._client = mock_client_instance

        # Act
        sources = await arxiv_tool.search(long_query)

        # Assert
        # Should handle without error
        assert isinstance(sources, list)

    async def test_result_with_special_characters_in_title(self, arxiv_tool):
        """Test conversion of result with special characters."""
        # Arrange
        mock_result = MockArxivResult(
            title="Paper with 'Quotes' and \"Double Quotes\" & Symbols <>#",
            summary="Summary with unicode: ∀x ∈ ℝ, α ≤ β",
        )

        # Act
        source = arxiv_tool._convert_to_source(mock_result)

        # Assert
        assert "Quotes" in source.title
        assert "&" in source.title
        assert "unicode" in source.summary
        assert "∀" in source.summary

    async def test_max_results_zero(self, arxiv_tool):
        """Test search with max_results=0."""
        # Arrange
        mock_client_instance = Mock()
        mock_client_instance.results.return_value = []
        arxiv_tool._client = mock_client_instance

        with patch("research_agent_101.tools.arxiv_search.arxiv.Search") as mock_search:
            # Act
            await arxiv_tool.search("test", max_results=0)

            # Assert
            call_kwargs = mock_search.call_args[1]
            assert call_kwargs["max_results"] == 0

    async def test_category_with_special_characters(self, arxiv_tool):
        """Test category filter with dots and special chars."""
        # Arrange
        mock_client_instance = Mock()
        mock_client_instance.results.return_value = []
        arxiv_tool._client = mock_client_instance

        with patch("research_agent_101.tools.arxiv_search.arxiv.Search") as mock_search:
            # Act
            await arxiv_tool.search("test", category="physics.quantum-ph")

            # Assert
            call_kwargs = mock_search.call_args[1]
            assert "cat:physics.quantum-ph" in call_kwargs["query"]

    def test_convert_result_preserves_entry_id_format(self, arxiv_tool):
        """Test that various entry_id formats are preserved."""
        # Arrange
        test_ids = [
            "http://arxiv.org/abs/2103.12345",
            "http://arxiv.org/abs/2103.12345v1",
            "https://arxiv.org/abs/1234.5678",
            "http://arxiv.org/abs/cs/0601001",  # Old-style ID
        ]

        for entry_id in test_ids:
            mock_result = MockArxivResult(entry_id=entry_id)

            # Act
            source = arxiv_tool._convert_to_source(mock_result)

            # Assert
            assert source.url == entry_id


class TestIntegration:
    """Integration-style tests for complete workflows."""

    async def test_search_workflow_with_multiple_filters(self, arxiv_tool):
        """Test complete search workflow with category filter and custom params."""
        # Arrange
        mock_results = [
            MockArxivResult(
                title="AI Paper 1",
                entry_id="http://arxiv.org/abs/2103.11111",
                authors=["Alice"],
                published=datetime(2024, 1, 1),
                summary="AI research",
            ),
            MockArxivResult(
                title="AI Paper 2",
                entry_id="http://arxiv.org/abs/2103.22222",
                authors=["Bob", "Charlie"],
                published=datetime(2024, 2, 1),
                summary="More AI research",
            ),
        ]

        mock_client_instance = Mock()
        mock_client_instance.results.return_value = mock_results
        arxiv_tool._client = mock_client_instance

        # Act
        sources = await arxiv_tool.search(
            query="neural networks",
            max_results=2,
            category="cs.AI",
        )

        # Assert
        assert len(sources) == 2
        assert all(isinstance(s, Source) for s in sources)
        assert all(s.source_type == "arxiv" for s in sources)
        assert sources[0].authors == ["Alice"]
        assert sources[1].authors == ["Bob", "Charlie"]

    async def test_error_recovery_workflow(self, arxiv_tool):
        """Test that errors don't break the tool and it can recover."""
        # Arrange
        mock_client_instance = Mock()
        # First call fails
        mock_client_instance.results.side_effect = [
            Exception("Network error"),
            [MockArxivResult(title="Success Paper")],
        ]
        arxiv_tool._client = mock_client_instance

        # Act - First search fails
        sources1 = await arxiv_tool.search("query1")

        # Assert - Returns empty list
        assert sources1 == []

        # Act - Second search succeeds
        sources2 = await arxiv_tool.search("query2")

        # Assert - Tool recovered and works
        assert len(sources2) == 1
        assert sources2[0].title == "Success Paper"
