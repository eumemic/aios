"""Unit tests for tool confirmation helpers."""

from __future__ import annotations

from aios.models.agents import ToolSpec, resolve_permission


class TestResolvePermission:
    def test_builtin_with_permission(self) -> None:
        tools = [
            ToolSpec(type="bash", permission="always_ask"),
            ToolSpec(type="read"),
        ]
        assert resolve_permission("bash", tools) == "always_ask"

    def test_builtin_without_permission(self) -> None:
        tools = [ToolSpec(type="bash")]
        assert resolve_permission("bash", tools) is None

    def test_custom_tool(self) -> None:
        tools = [
            ToolSpec(
                type="custom",
                name="get_weather",
                description="weather",
                input_schema={"type": "object"},
                permission="always_ask",
            ),
        ]
        assert resolve_permission("get_weather", tools) == "always_ask"

    def test_unknown_tool_returns_none(self) -> None:
        tools = [ToolSpec(type="bash")]
        assert resolve_permission("nonexistent", tools) is None

    def test_empty_tools(self) -> None:
        assert resolve_permission("bash", []) is None
