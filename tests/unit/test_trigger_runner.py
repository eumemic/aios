from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from aios.db import queries
from aios.harness import runtime, trigger_runner
from aios.models.environments import UnrestrictedNetworking
from aios.models.memory_stores import MemoryStoreResourceEcho
from aios.models.triggers import SandboxCommandAction, WakeOwnerAction
from aios.sandbox.backends.base import CommandResult, Mount, SandboxSpec
from aios.sandbox.registry import SandboxRegistry
from aios.sandbox.spec import ProvisioningPlan
from aios.sandbox.tool_broker import ToolBroker
from tests.helpers.sandbox import FakeBackend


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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session is idle, as it is for most scheduled jobs: no sandbox, and nothing
    in this worker that says it has a memory mount."""
    session_id = "sess_01IDLE"
    echo = MemoryStoreResourceEcho(
        memory_store_id="memstore_1",
        access="read_write",
        instructions="",
        name="notes",
        description="",
        mount_path="/mnt/memory/notes",
    )
    (tmp_path / ".materialized").touch()

    class Backend(FakeBackend):
        async def exec(self, *_args: object, **_kwargs: object) -> CommandResult:
            (tmp_path / "digest.md").write_text("three new tickets")
            for n in range(100):
                (tmp_path / f"chart-{n}.png").write_bytes(b"\x89PNG")
            return CommandResult(0, "", "", timed_out=False, truncated=False)

    plan = ProvisioningPlan(
        spec=SandboxSpec(
            session_id=session_id,
            instance_id="inst_TEST",
            workspace=Mount(host_path=tmp_path, sandbox_path="/workspace"),
            extra_mounts=(),
            environment={},
            labels={},
            network_policy=UnrestrictedNetworking(),
            host_gateway_alias=None,
            image="aios-sandbox:test",
        ),
        env_config=None,
        memory_echoes=[echo],
        github_echoes=[],
        git_proxy=None,
        env_var_credentials=(),
    )
    registry = SandboxRegistry(backend=Backend())
    create = AsyncMock(return_value=Mock(content_sha256="sha"))
    reconcile = "aios.tools.bash_memory_reconcile."
    for target, value in {
        "aios.sandbox.registry.build_spec_from_session": AsyncMock(return_value=plan),
        "aios.sandbox.registry.install_egress_ca": AsyncMock(),
        "aios.sandbox.registry.install_packages": AsyncMock(),
        "aios.services.sessions.append_event": AsyncMock(),
        reconcile + "memory_store_host_dir": Mock(return_value=tmp_path),
        reconcile + "sessions_service.load_session_account_id": AsyncMock(return_value="acc_1"),
        reconcile + "memory_service.get_memory_by_path": AsyncMock(return_value=None),
        reconcile + "memory_service.create_memory": create,
    }.items():
        monkeypatch.setattr(target, value)
    monkeypatch.setattr(registry, "_publish_session_egress", AsyncMock())
    monkeypatch.setattr(runtime, "require_pool", Mock(return_value=Mock()))
    monkeypatch.setattr(runtime, "require_sandbox_registry", Mock(return_value=registry))
    monkeypatch.setattr(runtime, "require_tool_broker", Mock(return_value=ToolBroker()))
    monkeypatch.setattr(runtime, "_session_memory_mounts", {})
    trigger = SimpleNamespace(
        id="trigger-1",
        name="daily-digest",
        owner=queries.SessionOwner(session_id=session_id, archived_at=None, parent_run_id=None),
    )

    status, note, *_ = await trigger_runner._run_sandbox_command(
        trigger,  # type: ignore[arg-type]
        SandboxCommandAction(command="true"),
    )

    assert status == "ok"
    assert note is not None
    assert "in store memstore_1: binary file cannot be stored as memory" in note
    assert len(note) <= 1000
    create.assert_awaited_once()
    assert create.await_args is not None
    assert create.await_args.kwargs["path"] == "/digest.md"
    assert create.await_args.kwargs["content"] == "three new tickets"
    # The model has not seen it, so it may not overwrite it without reading it.
    assert runtime.get_read_sha(session_id, "memstore_1", "/digest.md") is None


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
