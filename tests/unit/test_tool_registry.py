"""Unit tests for the tool registry + OpenAI schema translator.

Pure in-memory — no Postgres, no Docker. Uses a fresh registry per test
via ``registry.clear()`` so tests don't poison each other.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any, ClassVar

import pytest

from aios.models.agents import ToolSpec as AgentToolSpec
from aios.tools.registry import (
    DuplicateToolError,
    ToolNotFoundError,
    registry,
    to_openai_tools,
)


async def _noop_handler(session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"ok": True}


@pytest.fixture(autouse=True)
def _reset_registry() -> Generator[None]:
    """Snapshot the registry before each test and restore after.

    The real aios package imports ``aios.tools`` at worker startup
    which registers the built-in bash tool. Some tests need a clean
    slate; others want to assert against the registered built-ins.
    We snapshot and restore to keep both paths happy.
    """
    snapshot = dict(registry._tools)
    try:
        yield
    finally:
        registry._tools = snapshot


class TestRegister:
    def test_register_stores_definition(self) -> None:
        registry.clear()
        registry.register(
            name="dummy",
            description="A dummy tool.",
            parameters_schema={"type": "object"},
            handler=_noop_handler,
        )
        assert registry.has("dummy")
        defn = registry.get("dummy")
        assert defn.name == "dummy"
        assert defn.description == "A dummy tool."

    def test_register_rejects_duplicate_name(self) -> None:
        registry.clear()
        registry.register(
            name="dup",
            description="first",
            parameters_schema={"type": "object"},
            handler=_noop_handler,
        )
        with pytest.raises(DuplicateToolError):
            registry.register(
                name="dup",
                description="second",
                parameters_schema={"type": "object"},
                handler=_noop_handler,
            )

    def test_get_unknown_raises(self) -> None:
        registry.clear()
        with pytest.raises(ToolNotFoundError):
            registry.get("nonexistent")

    def test_names_returns_sorted(self) -> None:
        registry.clear()
        for name in ["zebra", "apple", "mango"]:
            registry.register(
                name=name,
                description=name,
                parameters_schema={"type": "object"},
                handler=_noop_handler,
            )
        assert registry.names() == ["apple", "mango", "zebra"]


class TestBashToolRegistered:
    """The bash tool should be registered after importing aios.tools."""

    def test_bash_is_registered(self) -> None:
        # Trigger the side-effect import if it hasn't run yet.
        import aios.tools  # noqa: F401

        assert registry.has("bash")
        defn = registry.get("bash")
        assert defn.name == "bash"
        # Parameters schema shape sanity.
        params = defn.parameters_schema
        assert params["type"] == "object"
        assert "command" in params["properties"]
        assert params["required"] == ["command"]


class TestToOpenaiTools:
    def test_empty_tools_returns_empty_list(self) -> None:
        result = to_openai_tools([])
        assert result == []

    def test_single_tool_translated(self) -> None:
        # Make sure bash is registered (via side-effect import).
        import aios.tools  # noqa: F401

        result = to_openai_tools([AgentToolSpec(type="bash")])
        assert len(result) == 1
        entry = result[0]
        assert entry["type"] == "function"
        assert entry["function"]["name"] == "bash"
        assert "description" in entry["function"]
        assert entry["function"]["parameters"]["type"] == "object"
        assert "command" in entry["function"]["parameters"]["properties"]

    def test_unknown_tool_raises(self) -> None:
        registry.clear()
        # Register a tool that isn't 'bash' so the bash entry is absent.
        registry.register(
            name="something",
            description="x",
            parameters_schema={"type": "object"},
            handler=_noop_handler,
        )
        with pytest.raises(ToolNotFoundError):
            to_openai_tools([AgentToolSpec(type="bash")])

    def test_disabled_tool_excluded(self) -> None:
        """Tools with enabled=False are not included in the output."""
        import aios.tools  # noqa: F401

        result = to_openai_tools(
            [
                AgentToolSpec(type="bash"),
                AgentToolSpec(type="bash", enabled=False),
            ]
        )
        # Only 1 entry — the enabled one.
        assert len(result) == 1
        assert result[0]["function"]["name"] == "bash"

    def test_all_disabled_returns_empty(self) -> None:
        """If all tools are disabled, result is empty."""
        import aios.tools  # noqa: F401

        result = to_openai_tools(
            [
                AgentToolSpec(type="bash", enabled=False),
            ]
        )
        assert result == []

    def test_disabled_custom_tool_excluded(self) -> None:
        """Custom tools with enabled=False are also excluded."""
        result = to_openai_tools(
            [
                AgentToolSpec(
                    type="custom",
                    name="get_weather",
                    description="Get weather",
                    input_schema={"type": "object"},
                    enabled=False,
                ),
            ]
        )
        assert result == []

    def test_enabled_custom_tool_included(self) -> None:
        """Custom tools with enabled=True (default) are included."""
        result = to_openai_tools(
            [
                AgentToolSpec(
                    type="custom",
                    name="get_weather",
                    description="Get weather",
                    input_schema={"type": "object"},
                ),
            ]
        )
        assert len(result) == 1
        assert result[0]["function"]["name"] == "get_weather"


class TestParallelSafe:
    """#149: ``parallel_safe`` is a harness-internal registry attribute."""

    def test_defaults_true_and_override_stored(self) -> None:
        from aios.tools.registry import tool_parallel_safe

        registry.clear()
        registry.register(name="safe", description="", parameters_schema={}, handler=_noop_handler)
        registry.register(
            name="unsafe",
            description="",
            parameters_schema={},
            handler=_noop_handler,
            parallel_safe=False,
        )
        assert registry.get("safe").parallel_safe is True
        assert registry.get("unsafe").parallel_safe is False
        assert tool_parallel_safe("safe") is True
        assert tool_parallel_safe("unsafe") is False
        assert tool_parallel_safe("never_registered") is True

    _BROWSER: ClassVar[set[str]] = {
        f"browser_{action}"
        for action in (
            "snapshot",
            "navigate",
            "click",
            "click_xy",
            "type",
            "press_key",
            "scroll",
            "drag",
            "hover",
            "select_option",
            "screenshot",
        )
    }

    def test_known_unsafe_set(self) -> None:
        import aios.tools  # noqa: F401

        unsafe = {
            "bash",
            "edit",
            "write",
            "switch_channel",
            "schedule_wake",
            "wake_session",
            "wake_self",
            "trigger_create",
            "trigger_update",
            "trigger_remove",
            "create_workflow",
            "update_workflow",
            "archive_workflow",
            "unarchive_workflow",
            "archive_run",
            "resume_gate",
        }
        actual = {n for n in registry.names() if not registry.get(n).parallel_safe}
        assert actual == unsafe | self._BROWSER

    def test_known_lanes(self) -> None:
        import aios.tools  # noqa: F401
        from aios.tools.registry import tool_lane

        assert {n for n in registry.names() if tool_lane(n) == "browser"} == self._BROWSER
        sandbox = {n for n in registry.names() if tool_lane(n) == "sandbox"}
        assert sandbox == {"bash", "edit", "glob", "grep", "read", "write"}
        assert tool_lane("switch_channel") is None
        assert tool_lane("never_registered") is None

    def test_not_in_model_facing_payload(self) -> None:
        import aios.tools  # noqa: F401

        entries = to_openai_tools([AgentToolSpec(type="bash")])
        assert entries == [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": registry.get("bash").description,
                    "parameters": registry.get("bash").parameters_schema,
                },
            }
        ]
