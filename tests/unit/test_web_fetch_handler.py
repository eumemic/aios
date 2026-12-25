"""Unit tests for the web_fetch tool handler."""

from __future__ import annotations

import socket
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from aios.tools.invoke import ToolBail
from aios.tools.tavily import WebToolError
from aios.tools.web_fetch import WebFetchArgumentError, web_fetch_handler


@pytest.fixture
def mock_tavily() -> Any:
    """Patch tavily_request for web_fetch."""
    with patch("aios.tools.web_fetch.tavily_request", new_callable=AsyncMock) as m:
        yield m


@pytest.fixture
def mock_safe_url() -> Any:
    """Patch why_unsafe for web_fetch."""
    with patch("aios.tools.web_fetch.why_unsafe") as m:
        m.return_value = None
        yield m


class TestWebFetchHandler:
    async def test_valid_url_derives_title_from_first_heading(
        self, mock_tavily: AsyncMock, mock_safe_url: Any
    ) -> None:
        """Tavily's /extract returns only url + raw_content (no title field —
        that belongs to /search), so the title is derived from the markdown's
        first heading. The mock uses the REAL /extract shape (no title key)."""
        mock_tavily.return_value = {
            "results": [
                {
                    "url": "https://example.com",
                    "raw_content": "# Hello World\n\nSome content.",
                }
            ]
        }
        result = await web_fetch_handler("sess_01TEST", {"url": "https://example.com"})
        assert result["url"] == "https://example.com"
        assert result["title"] == "Hello World"
        assert result["content"] == "# Hello World\n\nSome content."
        mock_tavily.assert_awaited_once()

    async def test_no_heading_yields_empty_title(
        self, mock_tavily: AsyncMock, mock_safe_url: Any
    ) -> None:
        """Best-effort: content with no markdown heading yields an empty title
        rather than crashing or fabricating one."""
        mock_tavily.return_value = {
            "results": [{"url": "https://example.com", "raw_content": "plain body, no heading"}]
        }
        result = await web_fetch_handler("sess_01TEST", {"url": "https://example.com"})
        assert result["title"] == ""
        assert result["content"] == "plain body, no heading"

    async def test_ssrf_blocked_url_returns_error(
        self, mock_tavily: AsyncMock, mock_safe_url: Any
    ) -> None:
        # Post-#1680: an expected fetch failure raises ``ToolBail`` (one typed
        # failure channel) rather than returning a bare ``{"error": ...}`` dict.
        mock_safe_url.return_value = "URL targets a private/internal address"
        with pytest.raises(ToolBail) as excinfo:
            await web_fetch_handler("sess_01TEST", {"url": "http://169.254.169.254/metadata"})
        assert "private/internal" in excinfo.value.message
        mock_tavily.assert_not_awaited()

    async def test_page_that_turns_away_the_plain_request(
        self, mock_tavily: AsyncMock, mock_safe_url: Any
    ) -> None:
        """Of 64 pages that had failed for agents, a second try with the thorough mode
        could read 15."""
        url = "https://example.com/jobs"
        mock_tavily.side_effect = [
            {"results": [], "failed_results": [{"url": url, "error": "Failed to fetch url"}]},
            {"results": [{"url": url, "raw_content": "# Jobs"}], "failed_results": []},
        ]
        assert (await web_fetch_handler("sess_01TEST", {"url": url}))["content"] == "# Jobs"
        assert [call.args[1]["extract_depth"] for call in mock_tavily.await_args_list] == [
            "basic",
            "advanced",
        ]

    async def test_says_why_there_is_no_content(
        self, mock_tavily: AsyncMock, mock_safe_url: Any
    ) -> None:
        url = "https://example.com/gone"
        for answer, reason in (
            (
                {"failed_results": [{"url": url, "error": "404 page not found"}]},
                "404 page not found",
            ),
            ({"results": []}, "no reason given"),
        ):
            mock_tavily.return_value = answer
            with pytest.raises(ToolBail) as excinfo:
                await web_fetch_handler("sess_01TEST", {"url": url})
            assert excinfo.value.message == f"No content returned for URL: {reason}"

    async def test_unknown_host_is_not_called_private(self, mock_tavily: AsyncMock) -> None:
        with (
            patch("aios.tools.url_safety.socket.getaddrinfo", side_effect=socket.gaierror),
            pytest.raises(ToolBail) as excinfo,
        ):
            await web_fetch_handler("sess_01TEST", {"url": "https://no-such-host.example/"})
        assert excinfo.value.message == "Blocked: no address found for host 'no-such-host.example'"
        mock_tavily.assert_not_awaited()

    async def test_missing_url_raises(self):
        with pytest.raises(WebFetchArgumentError):
            await web_fetch_handler("sess_01TEST", {})

    async def test_empty_url_raises(self):
        with pytest.raises(WebFetchArgumentError):
            await web_fetch_handler("sess_01TEST", {"url": ""})

    async def test_tavily_error_returns_error_dict(
        self, mock_tavily: AsyncMock, mock_safe_url: Any
    ) -> None:
        mock_tavily.side_effect = WebToolError("TAVILY_API_KEY not set")
        with pytest.raises(WebToolError):
            await web_fetch_handler("sess_01TEST", {"url": "https://example.com"})

    async def test_content_truncation(self, mock_tavily: AsyncMock, mock_safe_url: Any) -> None:
        long_content = "x" * 200_000
        mock_tavily.return_value = {
            "results": [
                {
                    "url": "https://example.com",
                    "title": "Big Page",
                    "raw_content": long_content,
                }
            ]
        }
        result = await web_fetch_handler("sess_01TEST", {"url": "https://example.com"})
        assert len(result["content"]) == 100_000
        # A cut page is flagged so the model never mistakes it for a complete one.
        assert result["truncated"] is True

    async def test_complete_content_has_no_truncated_flag(
        self, mock_tavily: AsyncMock, mock_safe_url: Any
    ) -> None:
        """The flag is opt-in: present ONLY when cut. Exactly-at-cap content is
        complete (``>`` is strict), so no ``truncated`` key appears."""
        exact = "y" * 100_000
        mock_tavily.return_value = {
            "results": [{"url": "https://example.com", "raw_content": exact}]
        }
        result = await web_fetch_handler("sess_01TEST", {"url": "https://example.com"})
        assert len(result["content"]) == 100_000
        assert "truncated" not in result

    async def test_empty_raw_content_yields_empty_content(
        self, mock_tavily: AsyncMock, mock_safe_url: Any
    ) -> None:
        """/extract carries only raw_content (no 'content' field — that's a
        /search field). An empty/absent raw_content yields empty content and an
        empty title, with no crash; there is no phantom 'content' to fall back to."""
        mock_tavily.return_value = {"results": [{"url": "https://example.com", "raw_content": ""}]}
        result = await web_fetch_handler("sess_01TEST", {"url": "https://example.com"})
        assert result["content"] == ""
        assert result["title"] == ""
