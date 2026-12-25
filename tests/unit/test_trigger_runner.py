from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from aios.db import queries
from aios.harness import runtime, trigger_runner
from aios.models.triggers import SandboxCommandAction, WakeOwnerAction
from aios.sandbox.tool_broker import ToolBroker


@pytest.mark.asyncio
async def test_sandbox_observation_is_finished_on_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = ToolBroker()
    registry = Mock()
    registry.get_or_provision.side_effect = asyncio.CancelledError

    monkeypatch.setattr(runtime, "require_pool", Mock(return_value=Mock()))
    monkeypatch.setattr(runtime, "require_sandbox_registry", Mock(return_value=registry))
    monkeypatch.setattr(runtime, "require_tool_broker", Mock(return_value=broker))

    trigger = SimpleNamespace(
        id="trigger-1",
        owner=queries.SessionOwner(session_id="session-1", archived_at=None, parent_run_id=None),
    )
    action = SandboxCommandAction(command="true")

    with pytest.raises(asyncio.CancelledError):
        await trigger_runner._run_sandbox_command(trigger, action)  # type: ignore[arg-type]

    assert broker._trigger_observations == {}


@pytest.mark.asyncio
async def test_what_a_scheduled_command_writes_to_memory_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It stayed on the host's disk only: not searchable, without history, and lost if
    the mount was ever rebuilt from the database."""
    steps: list[object] = []

    @asynccontextmanager
    async def recorded(session_id: str, *, seen_by_model: bool) -> AsyncIterator[list[str]]:
        steps.append(("before", session_id, seen_by_model))
        yield []
        steps.append("recorded")

    async def execute(*_args: object, **_kwargs: object) -> SimpleNamespace:
        steps.append("ran")
        return SimpleNamespace(timed_out=False, exit_code=0, stdout="", stderr="")

    registry = Mock(get_or_provision=AsyncMock(), exec=execute)
    monkeypatch.setattr(runtime, "require_pool", Mock(return_value=Mock()))
    monkeypatch.setattr(runtime, "require_sandbox_registry", Mock(return_value=registry))
    monkeypatch.setattr(runtime, "require_tool_broker", Mock(return_value=ToolBroker()))
    monkeypatch.setattr(trigger_runner, "recorded_memory_writes", recorded)
    trigger = SimpleNamespace(
        id="trigger-1",
        name="tidy-notes",
        owner=queries.SessionOwner(session_id="session-1", archived_at=None, parent_run_id=None),
    )

    status, *_ = await trigger_runner._run_sandbox_command(
        trigger,  # type: ignore[arg-type]
        SandboxCommandAction(command="true"),
    )

    assert status == "ok"
    assert steps == [("before", "session-1", False), "ran", "recorded"]


@pytest.mark.asyncio
async def test_observation_reader_failure_does_not_fail_completed_wake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Connection:
        @asynccontextmanager
        async def transaction(self):
            yield self

    class Pool:
        @asynccontextmanager
        async def acquire(self):
            yield Connection()

    trigger = SimpleNamespace(
        id="trigger-1",
        source="cron",
        action=WakeOwnerAction(content="wake"),
        enabled=True,
        owner=queries.SessionOwner(session_id="owner", archived_at=None, parent_run_id=None),
        account_archived_at=None,
        account_id="account",
        name="watchdog",
        source_spec={},
    )
    deliver = AsyncMock(return_value=("ok", None, None))

    monkeypatch.setattr(runtime, "require_pool", Mock(return_value=Pool()))
    monkeypatch.setattr(queries, "unscoped_get_trigger_row", AsyncMock(return_value=trigger))
    monkeypatch.setattr(trigger_runner, "_run_wake_owner", deliver)
    monkeypatch.setattr(queries, "record_trigger_fire", AsyncMock(return_value=0))
    monkeypatch.setattr(trigger_runner, "_record_timer_audit", AsyncMock(return_value="audit"))
    monkeypatch.setattr(trigger_runner, "_append_fire_event", AsyncMock())
    monkeypatch.setattr(
        queries,
        "list_recent_trigger_wake_outcomes",
        AsyncMock(side_effect=RuntimeError("telemetry reader unavailable")),
    )

    await trigger_runner.run_trigger_step("trigger-1")

    deliver.assert_awaited_once()


@pytest.mark.asyncio
async def test_observed_warning_failure_does_not_fail_completed_wake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Connection:
        @asynccontextmanager
        async def transaction(self):
            yield self

    class Pool:
        @asynccontextmanager
        async def acquire(self):
            yield Connection()

    trigger = SimpleNamespace(
        id="trigger-1",
        source="cron",
        action=WakeOwnerAction(content="wake"),
        enabled=True,
        owner=queries.SessionOwner(session_id="owner", archived_at=None, parent_run_id=None),
        account_archived_at=None,
        account_id="account",
        name="watchdog",
        source_spec={},
    )
    deliver = AsyncMock(return_value=("ok", None, None))
    surface_warning = AsyncMock(side_effect=RuntimeError("warning delivery unavailable"))

    monkeypatch.setattr(runtime, "require_pool", Mock(return_value=Pool()))
    monkeypatch.setattr(queries, "unscoped_get_trigger_row", AsyncMock(return_value=trigger))
    monkeypatch.setattr(trigger_runner, "_run_wake_owner", deliver)
    monkeypatch.setattr(queries, "record_trigger_fire", AsyncMock(return_value=0))
    monkeypatch.setattr(trigger_runner, "_record_timer_audit", AsyncMock(return_value="audit"))
    monkeypatch.setattr(trigger_runner, "_append_fire_event", AsyncMock())
    monkeypatch.setattr(
        queries,
        "list_recent_trigger_wake_outcomes",
        AsyncMock(return_value=[True]),
    )
    monkeypatch.setattr(trigger_runner, "_surface_failure", surface_warning)

    await trigger_runner.run_trigger_step("trigger-1")

    deliver.assert_awaited_once()
    surface_warning.assert_awaited_once()
