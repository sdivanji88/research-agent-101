"""Unit tests for WebSearchTool.

This test suite covers the automatic Tavily → SearchXNG fallback logic,
result formatting, error handling, and resource cleanup.
"""

from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest

from research_agent_101.models import Source
from research_agent_101.tools.web_search import WebSearchTool


class TestWebSearchToolInitialization:
    """Test WebSearchTool initialization with various configurations."""

    def test_init_with_tavily_key(self):
        """Test initialization with Tavily API key creates Tavily client."""
        with patch("research_agent_101.tools.web_search.TavilyClient") as mock_tavily:
            tool = WebSearchTool(tavily_api_key="test-key")

            mock_tavily.assert_called_once_with(api_key="test-key")
            assert tool._tavily_client is not None
            assert tool._searchxng_url is None

    def test_init_without_tavily_key(self):
        """Test initialization without Tavily API key skips Tavily client creation."""
        tool = WebSearchTool()

        assert tool._tavily_client is None
        assert tool._searchxng_url is None

    def test_init_with_custom_searchxng_url(self):
        """Test initialization with custom SearchXNG URL."""
        custom_url = "https://custom.search.engine"
        tool = WebSearchTool(searchxng_url=custom_url)

        assert tool._searchxng_url == custom_url

    def test_http_client_created(self):
        """Test that HTTP client is created with proper timeout."""
        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_client:
            WebSearchTool(searchxng_url="https://search.example")

            mock_client.assert_called_once_with(timeout=30.0)


class TestWebSearchSuccessfulTavilySearch:
    """Test successful search using Tavily provider."""

    @pytest.mark.asyncio
    async def test_successful_tavily_search(self):
        """Test successful search using Tavily returns formatted Source objects."""
        # Arrange
        mock_tavily_response = {
            "results": [
                {
                    "title": "Test Result 1",
                    "url": "https://example.com/1",
                    "content": "This is the first test result content",
                    "score": 0.95,
                },
                {
                    "title": "Test Result 2",
                    "url": "https://example.com/2",
                    "content": "This is the second test result content",
                    "score": 0.87,
                },
            ]
        }

        with patch("research_agent_101.tools.web_search.TavilyClient") as mock_tavily_class:
            mock_tavily_client = MagicMock()
            mock_tavily_client.search = MagicMock(return_value=mock_tavily_response)
            mock_tavily_class.return_value = mock_tavily_client

            tool = WebSearchTool(tavily_api_key="test-key")

            # Act
            results = await tool.search(
                query="test query", max_results=5, search_depth="advanced"
            )

            # Assert
            assert len(results) == 2
            assert all(isinstance(result, Source) for result in results)

            # Check first result
            assert results[0].title == "Test Result 1"
            assert results[0].url == "https://example.com/1"
            assert results[0].summary == "This is the first test result content"
            assert results[0].relevance_score == 0.95
            assert results[0].source_type == "web"

            # Check second result
            assert results[1].title == "Test Result 2"
            assert results[1].url == "https://example.com/2"
            assert results[1].summary == "This is the second test result content"
            assert results[1].relevance_score == 0.87
            assert results[1].source_type == "web"

            # Verify Tavily was called with correct parameters
            mock_tavily_client.search.assert_called_once_with(
                query="test query",
                max_results=5,
                search_depth="advanced",
                include_answer=False,
            )

    @pytest.mark.asyncio
    async def test_tavily_missing_fields_handled(self):
        """Test that missing fields in Tavily response are handled gracefully."""
        # Arrange
        mock_tavily_response = {
            "results": [
                {
                    # Missing title, url, content, and score
                }
            ]
        }

        with patch("research_agent_101.tools.web_search.TavilyClient") as mock_tavily_class:
            mock_tavily_client = MagicMock()
            mock_tavily_client.search = MagicMock(return_value=mock_tavily_response)
            mock_tavily_class.return_value = mock_tavily_client

            tool = WebSearchTool(tavily_api_key="test-key")

            # Act
            results = await tool.search(query="test query")

            # Assert
            assert len(results) == 1
            assert results[0].title == "Untitled"
            assert results[0].url == ""
            assert results[0].summary == ""
            assert results[0].relevance_score is None

    @pytest.mark.asyncio
    async def test_tavily_empty_results(self):
        """Test that empty results from Tavily triggers SearchXNG fallback."""
        # Arrange
        mock_tavily_response = {"results": []}
        mock_searchxng_response = {
            "results": [
                {
                    "title": "SearchXNG Result",
                    "url": "https://example.com/searchxng",
                    "content": "Content from SearchXNG",
                }
            ]
        }

        with patch("research_agent_101.tools.web_search.TavilyClient") as mock_tavily_class:
            mock_tavily_client = MagicMock()
            mock_tavily_client.search = MagicMock(return_value=mock_tavily_response)
            mock_tavily_class.return_value = mock_tavily_client

            with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
                mock_http_client = MagicMock()
                mock_response = MagicMock()
                mock_response.json.return_value = mock_searchxng_response
                mock_http_client.get = AsyncMock(return_value=mock_response)
                mock_http_class.return_value = mock_http_client

                tool = WebSearchTool(tavily_api_key="test-key", searchxng_url="https://search.example")

                # Act
                results = await tool.search(query="test query")

                # Assert - Should get SearchXNG results due to fallback
                assert len(results) == 1
                assert results[0].title == "SearchXNG Result"


class TestWebSearchFallbackToSearchXNG:
    """Test fallback to SearchXNG when Tavily fails or is unavailable."""

    @pytest.mark.asyncio
    async def test_fallback_when_tavily_raises_exception(self):
        """Test fallback to SearchXNG when Tavily raises an exception."""
        # Arrange
        mock_searchxng_response = {
            "results": [
                {
                    "title": "SearchXNG Fallback Result",
                    "url": "https://example.com/fallback",
                    "content": "Fallback content from SearchXNG",
                }
            ]
        }

        with patch("research_agent_101.tools.web_search.TavilyClient") as mock_tavily_class:
            mock_tavily_client = MagicMock()
            mock_tavily_client.search = MagicMock(
                side_effect=Exception("Tavily API error")
            )
            mock_tavily_class.return_value = mock_tavily_client

            with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
                mock_http_client = MagicMock()
                mock_response = MagicMock()
                mock_response.json.return_value = mock_searchxng_response
                mock_http_client.get = AsyncMock(return_value=mock_response)
                mock_http_class.return_value = mock_http_client

                tool = WebSearchTool(tavily_api_key="test-key", searchxng_url="https://search.example")

                # Act
                results = await tool.search(query="test query", max_results=10)

                # Assert
                assert len(results) == 1
                assert results[0].title == "SearchXNG Fallback Result"
                assert results[0].url == "https://example.com/fallback"
                assert results[0].summary == "Fallback content from SearchXNG"
                # SearchXNG doesn't provide relevance scores
                assert results[0].relevance_score is None

    @pytest.mark.asyncio
    async def test_no_tavily_key_uses_searchxng_directly(self):
        """Test that SearchXNG is used directly when no Tavily API key is provided."""
        # Arrange
        mock_searchxng_response = {
            "results": [
                {
                    "title": "SearchXNG Direct Result",
                    "url": "https://example.com/direct",
                    "description": "Description field fallback",
                }
            ]
        }

        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.json.return_value = mock_searchxng_response
            mock_http_client.get = AsyncMock(return_value=mock_response)
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")  # No Tavily API key

            # Act
            results = await tool.search(query="test query", max_results=10)

            # Assert
            assert len(results) == 1
            assert results[0].title == "SearchXNG Direct Result"
            assert results[0].url == "https://example.com/direct"
            # Should use description field when content is not available
            assert results[0].summary == "Description field fallback"

            # Verify SearchXNG was called with correct parameters
            mock_http_client.get.assert_called_once()
            call_args = mock_http_client.get.call_args
            assert call_args[0][0] == "https://search.example/search"
            assert call_args[1]["params"]["q"] == "test query"
            assert call_args[1]["params"]["format"] == "json"
            assert call_args[1]["params"]["pageno"] == 1


class TestWebSearchSearchXNGResultFormatting:
    """Test SearchXNG result formatting and field handling."""

    @pytest.mark.asyncio
    async def test_searchxng_max_results_limiting(self):
        """Test that SearchXNG results are limited to max_results."""
        # Arrange
        mock_searchxng_response = {
            "results": [
                {"title": f"Result {i}", "url": f"https://example.com/{i}", "content": f"Content {i}"}
                for i in range(20)
            ]
        }

        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.json.return_value = mock_searchxng_response
            mock_http_client.get = AsyncMock(return_value=mock_response)
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            results = await tool.search(query="test query", max_results=5)

            # Assert
            assert len(results) == 5
            assert results[0].title == "Result 0"
            assert results[4].title == "Result 4"

    @pytest.mark.asyncio
    async def test_searchxng_content_fallback_to_description(self):
        """Test that SearchXNG uses description field when content is missing."""
        # Arrange
        mock_searchxng_response = {
            "results": [
                {
                    "title": "Test Result",
                    "url": "https://example.com",
                    "description": "Description text",
                    # No content field
                }
            ]
        }

        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.json.return_value = mock_searchxng_response
            mock_http_client.get = AsyncMock(return_value=mock_response)
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            results = await tool.search(query="test query")

            # Assert
            assert results[0].summary == "Description text"

    @pytest.mark.asyncio
    async def test_searchxng_prefers_content_over_description(self):
        """Test that SearchXNG prefers content field over description."""
        # Arrange
        mock_searchxng_response = {
            "results": [
                {
                    "title": "Test Result",
                    "url": "https://example.com",
                    "content": "Content text",
                    "description": "Description text",
                }
            ]
        }

        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.json.return_value = mock_searchxng_response
            mock_http_client.get = AsyncMock(return_value=mock_response)
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            results = await tool.search(query="test query")

            # Assert
            assert results[0].summary == "Content text"

    @pytest.mark.asyncio
    async def test_searchxng_missing_fields_handled(self):
        """Test that missing fields in SearchXNG response are handled gracefully."""
        # Arrange
        mock_searchxng_response = {
            "results": [
                {
                    # All fields missing
                }
            ]
        }

        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.json.return_value = mock_searchxng_response
            mock_http_client.get = AsyncMock(return_value=mock_response)
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            results = await tool.search(query="test query")

            # Assert
            assert len(results) == 1
            assert results[0].title == "Untitled"
            assert results[0].url == ""
            assert results[0].summary == ""


class TestWebSearchBothProvidersFailing:
    """Test behavior when both Tavily and SearchXNG fail."""

    @pytest.mark.asyncio
    async def test_both_providers_fail_returns_empty_list(self):
        """Test that an empty list is returned when both providers fail."""
        # Arrange
        with patch("research_agent_101.tools.web_search.TavilyClient") as mock_tavily_class:
            mock_tavily_client = MagicMock()
            mock_tavily_client.search = MagicMock(
                side_effect=Exception("Tavily API error")
            )
            mock_tavily_class.return_value = mock_tavily_client

            with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
                mock_http_client = MagicMock()
                mock_http_client.get = MagicMock(
                    side_effect=httpx.HTTPError("SearchXNG error")
                )
                mock_http_class.return_value = mock_http_client

                tool = WebSearchTool(tavily_api_key="test-key", searchxng_url="https://search.example")

                # Act
                results = await tool.search(query="test query")

                # Assert - Should return empty list, not raise exception
                assert results == []
                assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_searchxng_http_error_returns_empty_list(self):
        """Test that HTTP errors from SearchXNG result in empty list."""
        # Arrange
        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.raise_for_status = MagicMock(
                side_effect=httpx.HTTPStatusError(
                    "500 Server Error",
                    request=Mock(),
                    response=Mock(status_code=500),
                )
            )
            mock_http_client.get.return_value = mock_response
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            results = await tool.search(query="test query")

            # Assert
            assert results == []

    @pytest.mark.asyncio
    async def test_searchxng_json_decode_error_returns_empty_list(self):
        """Test that JSON decode errors from SearchXNG result in empty list."""
        # Arrange
        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.raise_for_status = MagicMock()  # No HTTP error
            mock_response.json = MagicMock(side_effect=ValueError("Invalid JSON"))
            mock_http_client.get.return_value = mock_response
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            results = await tool.search(query="test query")

            # Assert
            assert results == []


class TestWebSearchResourceManagement:
    """Test resource cleanup and context manager usage."""

    @pytest.mark.asyncio
    async def test_close_method_closes_http_client(self):
        """Test that close() method closes the HTTP client."""
        # Arrange
        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_http_client.aclose = AsyncMock()
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            await tool.close()

            # Assert
            mock_http_client.aclose.assert_called_once()

    @pytest.mark.asyncio
    async def test_context_manager_enter_returns_self(self):
        """Test that __aenter__ returns the tool instance."""
        # Arrange & Act
        tool = WebSearchTool(searchxng_url="https://search.example")

        # Assert
        result = await tool.__aenter__()
        assert result is tool

    @pytest.mark.asyncio
    async def test_context_manager_exit_closes_client(self):
        """Test that __aexit__ calls close() to clean up resources."""
        # Arrange
        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_http_client.aclose = AsyncMock()
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            await tool.__aexit__(None, None, None)

            # Assert
            mock_http_client.aclose.assert_called_once()

    @pytest.mark.asyncio
    async def test_context_manager_full_usage(self):
        """Test complete async context manager usage pattern."""
        # Arrange & Act
        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_http_client.aclose = AsyncMock()
            mock_http_class.return_value = mock_http_client

            async with WebSearchTool(searchxng_url="https://search.example") as tool:
                assert tool is not None
                assert tool._http_client is not None

            # Assert - aclose should be called when exiting context
            mock_http_client.aclose.assert_called_once()


class TestWebSearchEdgeCases:
    """Test edge cases and boundary conditions."""

    @pytest.mark.asyncio
    async def test_empty_query_string(self):
        """Test behavior with empty query string."""
        # Arrange
        mock_searchxng_response = {"results": []}

        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.json.return_value = mock_searchxng_response
            mock_http_client.get = AsyncMock(return_value=mock_response)
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            results = await tool.search(query="")

            # Assert
            assert results == []
            # Verify the empty query was still passed to the search engine
            call_args = mock_http_client.get.call_args
            assert call_args[1]["params"]["q"] == ""

    @pytest.mark.asyncio
    async def test_zero_max_results(self):
        """Test behavior with max_results=0."""
        # Arrange
        mock_searchxng_response = {
            "results": [
                {"title": "Result 1", "url": "https://example.com/1", "content": "Content 1"}
            ]
        }

        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.json.return_value = mock_searchxng_response
            mock_http_client.get = AsyncMock(return_value=mock_response)
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            results = await tool.search(query="test", max_results=0)

            # Assert - Should return empty list due to slicing [:0]
            assert results == []

    @pytest.mark.asyncio
    async def test_very_large_max_results(self):
        """Test behavior with very large max_results value."""
        # Arrange
        mock_searchxng_response = {
            "results": [
                {"title": f"Result {i}", "url": f"https://example.com/{i}", "content": f"Content {i}"}
                for i in range(10)
            ]
        }

        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.json.return_value = mock_searchxng_response
            mock_http_client.get = AsyncMock(return_value=mock_response)
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            results = await tool.search(query="test", max_results=1000)

            # Assert - Should return all available results (10)
            assert len(results) == 10

    @pytest.mark.asyncio
    async def test_special_characters_in_query(self):
        """Test handling of special characters in query."""
        # Arrange
        mock_searchxng_response = {"results": []}

        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.json.return_value = mock_searchxng_response
            mock_http_client.get = AsyncMock(return_value=mock_response)
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url="https://search.example")

            # Act
            special_query = "test & query with <special> chars?"
            results = await tool.search(query=special_query)

            # Assert
            assert results == []
            # Verify the special characters were preserved in the query
            call_args = mock_http_client.get.call_args
            assert call_args[1]["params"]["q"] == special_query

    @pytest.mark.asyncio
    async def test_custom_searchxng_url(self):
        """Test that custom SearchXNG URL is used correctly."""
        # Arrange
        custom_url = "https://my-custom-search.local"
        mock_searchxng_response = {"results": []}

        with patch("research_agent_101.tools.web_search.httpx.AsyncClient") as mock_http_class:
            mock_http_client = MagicMock()
            mock_response = MagicMock()
            mock_response.json.return_value = mock_searchxng_response
            mock_http_client.get = AsyncMock(return_value=mock_response)
            mock_http_class.return_value = mock_http_client

            tool = WebSearchTool(searchxng_url=custom_url)

            # Act
            await tool.search(query="test")

            # Assert
            call_args = mock_http_client.get.call_args
            assert call_args[0][0] == f"{custom_url}/search"

    @pytest.mark.asyncio
    async def test_different_search_depths(self):
        """Test that different search_depth values are passed to Tavily."""
        # Arrange
        mock_tavily_response = {"results": []}

        with patch("research_agent_101.tools.web_search.TavilyClient") as mock_tavily_class:
            mock_tavily_client = MagicMock()
            mock_tavily_client.search = MagicMock(return_value=mock_tavily_response)
            mock_tavily_class.return_value = mock_tavily_client

            tool = WebSearchTool(tavily_api_key="test-key")

            # Act - Test "basic" depth
            await tool.search(query="test", search_depth="basic")

            # Assert
            call_args = mock_tavily_client.search.call_args
            assert call_args[1]["search_depth"] == "basic"

            # Act - Test "advanced" depth
            await tool.search(query="test", search_depth="advanced")

            # Assert
            call_args = mock_tavily_client.search.call_args
            assert call_args[1]["search_depth"] == "advanced"


@pytest.mark.parametrize("url", ["http://example.org", "https://", "example.org", "https://a@b/"])
def test_direct_http_rejected(url):
    with pytest.raises(ValueError):
        WebSearchTool(searchxng_url=url)


async def test_blank_providers():
    with patch("httpx.AsyncClient") as client:
        tool = WebSearchTool(tavily_api_key=" ", searchxng_url=" ")
        assert not tool.enabled
        assert await tool.search("test") == []
        client.assert_not_called()


@pytest.mark.parametrize("error", [None, RuntimeError("unavailable")])
async def test_no_implicit_fallback(error):
    tool = WebSearchTool(tavily_api_key="test-key")
    with patch.object(tool, "_search_tavily", return_value=[], side_effect=error), patch.object(
        tool, "_search_searchxng", new_callable=AsyncMock
    ) as fallback:
        assert await tool.search("test") == []
        fallback.assert_not_awaited()


@pytest.mark.parametrize("delimiter", ["?", "#"])
def test_empty_delimiter_cannot_change_search_path(delimiter):
    with pytest.raises(ValueError, match="HTTPS"):
        WebSearchTool(searchxng_url="https://search.example/base" + delimiter)
