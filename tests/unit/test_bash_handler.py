"""Unit tests for the bash tool handler (with mocked container).

Exercises argument validation and result shaping. The sandbox registry
is stubbed so tests don't touch Docker.
"""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from structlog.testing import capture_logs

from aios.config import get_settings
from aios.harness import runtime
from aios.sandbox.backends.base import CommandResult, SandboxHandle
from aios.tools.bash import BashArgumentError, bash_handler


class _StubRegistry:
    """Minimal stand-in for SandboxRegistry used by handler tests."""

    def __init__(self, handle: SandboxHandle, result: CommandResult) -> None:
        self._handle = handle
        self.get_or_provision_calls: list[str] = []
        self.exec = AsyncMock(return_value=result)

    async def get_or_provision(self, session_id: str, **_kwargs: Any) -> SandboxHandle:
        self.get_or_provision_calls.append(session_id)
        return self._handle


@pytest.fixture
def stub_handle(**kwargs: Any) -> SandboxHandle:
    """A SandboxHandle with run_command mocked out."""
    handle = SandboxHandle(
        owner_id="sess_01TEST",
        sandbox_id="container_abc123",
        workspace_path=Path("/tmp/aios-test-workspace"),
    )
    return handle


@pytest.fixture
def canned_result() -> CommandResult:
    return CommandResult(
        exit_code=0,
        stdout="hello world\n",
        stderr="",
        timed_out=False,
        truncated=False,
    )


@pytest.fixture
def stub_registry(
    stub_handle: SandboxHandle, canned_result: CommandResult, **kwargs: Any
) -> Generator[_StubRegistry]:
    """Install a stub sandbox registry on the runtime module, restore after.

    Also pins ``resolve_bash_timeout_ceiling`` to the global default so the
    handler's per-env timeout lookup (issue #725) doesn't try to read a
    real session row off the MagicMock pool. Tests that exercise the
    per-env ceiling patch this themselves (see ``TestPerEnvTimeoutCeiling``).
    """
    from unittest.mock import MagicMock

    from aios.config import get_settings

    prev_registry = runtime.sandbox_registry
    prev_pool = runtime.pool
    stub = _StubRegistry(stub_handle, canned_result)
    runtime.sandbox_registry = stub  # type: ignore[assignment]
    runtime.pool = MagicMock()
    default_ceiling = get_settings().bash_default_timeout_seconds
    with patch(
        "aios.tools.bash.resolve_bash_timeout_ceiling",
        new_callable=AsyncMock,
        return_value=default_ceiling,
    ):
        try:
            yield stub
        finally:
            runtime.sandbox_registry = prev_registry
            runtime.pool = prev_pool


class TestArguments:
    async def test_rejects_missing_command(self, stub_registry: _StubRegistry) -> None:
        with pytest.raises(BashArgumentError):
            await bash_handler("sess_01TEST", {})

    async def test_rejects_empty_command(self, stub_registry: _StubRegistry) -> None:
        with pytest.raises(BashArgumentError):
            await bash_handler("sess_01TEST", {"command": "   "})

    async def test_rejects_non_string_command(self, stub_registry: _StubRegistry) -> None:
        with pytest.raises(BashArgumentError):
            await bash_handler("sess_01TEST", {"command": 123})

    async def test_rejects_zero_timeout(self, stub_registry: _StubRegistry) -> None:
        with pytest.raises(BashArgumentError):
            await bash_handler(
                "sess_01TEST",
                {"command": "true", "timeout_seconds": 0},
            )

    async def test_rejects_negative_timeout(self, stub_registry: _StubRegistry) -> None:
        with pytest.raises(BashArgumentError):
            await bash_handler(
                "sess_01TEST",
                {"command": "true", "timeout_seconds": -1},
            )


class TestWhyKilled:
    """A killed command says who killed it and what would help."""

    async def _stderr(
        self, stub: _StubRegistry, arguments: dict[str, Any], *, exit_code: int, timed_out: bool
    ) -> str:
        stub.exec.return_value = CommandResult(
            exit_code=exit_code, stdout="", stderr="partial", timed_out=timed_out, truncated=False
        )
        result = await bash_handler("sess_01TEST", {"command": "make", **arguments})
        assert result["stderr"].startswith("partial")
        return str(result["stderr"])

    async def test_asked_for_more_than_the_session_allows(
        self, stub_registry: _StubRegistry
    ) -> None:
        stderr = await self._stderr(
            stub_registry, {"timeout_seconds": 900}, exit_code=137, timed_out=True
        )
        assert "Stopped at 120 s, the longest this session allows (900 s was asked for)" in stderr
        assert "in the background" in stderr

    async def test_ran_into_the_limit_without_asking(self, stub_registry: _StubRegistry) -> None:
        stderr = await self._stderr(stub_registry, {}, exit_code=137, timed_out=True)
        assert "Stopped at 120 s, the longest this session allows. " in stderr

    async def test_own_shorter_deadline_needs_no_explaining(
        self, stub_registry: _StubRegistry
    ) -> None:
        stderr = await self._stderr(
            stub_registry, {"timeout_seconds": 60}, exit_code=137, timed_out=True
        )
        assert stderr == "partial"

    async def test_killed_before_the_deadline(
        self, stub_registry: _StubRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = get_settings().model_copy(update={"sandbox_memory_bytes": 2 * 1024**3})
        monkeypatch.setattr("aios.tools.bash.get_settings", lambda: settings)
        stderr = await self._stderr(stub_registry, {}, exit_code=137, timed_out=False)
        assert "[killed]" in stderr
        assert "memory limit (2 GiB)" in stderr
        assert "[timeout]" not in stderr

    async def test_ordinary_failure_is_left_alone(self, stub_registry: _StubRegistry) -> None:
        assert await self._stderr(stub_registry, {}, exit_code=1, timed_out=False) == "partial"


class TestResultShape:
    async def test_returns_structured_dict(
        self, stub_registry: _StubRegistry, stub_handle: SandboxHandle
    ) -> None:
        result = await bash_handler("sess_01TEST", {"command": "echo hello world"})
        assert result == {
            "exit_code": 0,
            "stdout": "hello world\n",
            "stderr": "",
            "timed_out": False,
            "truncated": False,
        }

    async def test_provisions_container_lazily(self, stub_registry: _StubRegistry) -> None:
        await bash_handler("sess_01TEST", {"command": "true"})
        assert stub_registry.get_or_provision_calls == ["sess_01TEST"]

    async def test_passes_command_to_container(
        self, stub_registry: _StubRegistry, stub_handle: SandboxHandle
    ) -> None:
        await bash_handler("sess_01TEST", {"command": "echo hi"})
        stub_registry.exec.assert_awaited_once()
        assert stub_registry.exec.await_args is not None
        kwargs: dict[str, Any] = dict(stub_registry.exec.await_args.kwargs)
        args: tuple[Any, ...] = stub_registry.exec.await_args.args
        # call signature is (handle, command, kwargs)
        assert args[1] == "echo hi"
        assert kwargs["timeout_seconds"] > 0
        assert kwargs["max_output_bytes"] > 0


class TestTimeoutCapping:
    async def test_caps_at_default_maximum(
        self,
        stub_registry: _StubRegistry,
        stub_handle: SandboxHandle,
    ) -> None:
        from aios.config import get_settings

        max_allowed = get_settings().bash_default_timeout_seconds
        await bash_handler(
            "sess_01TEST",
            {"command": "true", "timeout_seconds": max_allowed * 10},
        )
        assert stub_registry.exec.await_args is not None
        kwargs: dict[str, Any] = dict(stub_registry.exec.await_args.kwargs)
        assert kwargs["timeout_seconds"] == max_allowed

    async def test_respects_smaller_timeout(
        self,
        stub_registry: _StubRegistry,
        stub_handle: SandboxHandle,
    ) -> None:
        await bash_handler(
            "sess_01TEST",
            {"command": "true", "timeout_seconds": 5},
        )
        assert stub_registry.exec.await_args is not None
        kwargs: dict[str, Any] = dict(stub_registry.exec.await_args.kwargs)
        assert kwargs["timeout_seconds"] == 5


class TestPerEnvTimeoutCeiling:
    """The handler clamps to the per-environment ceiling resolved by
    ``resolve_bash_timeout_ceiling`` (issue #725), not the global default.

    The fixture pins the resolver to the global default; these tests
    override it to a higher (or lower) per-env value to prove the handler
    honors whatever ceiling the resolver returns.
    """

    async def test_honors_higher_per_env_ceiling(self, stub_registry: _StubRegistry) -> None:
        """A request between the global default and a higher per-env
        ceiling is passed through (not clamped to the global default)."""
        with patch(
            "aios.tools.bash.resolve_bash_timeout_ceiling",
            new_callable=AsyncMock,
            return_value=600,
        ):
            await bash_handler(
                "sess_01TEST",
                {"command": "true", "timeout_seconds": 300},
            )
        assert stub_registry.exec.await_args is not None
        kwargs: dict[str, Any] = dict(stub_registry.exec.await_args.kwargs)
        # 300 < 600 ceiling → request honored verbatim.
        assert kwargs["timeout_seconds"] == 300

    async def test_caps_at_higher_per_env_ceiling(self, stub_registry: _StubRegistry) -> None:
        """A request above the per-env ceiling is clamped to that ceiling."""
        with patch(
            "aios.tools.bash.resolve_bash_timeout_ceiling",
            new_callable=AsyncMock,
            return_value=600,
        ):
            await bash_handler(
                "sess_01TEST",
                {"command": "true", "timeout_seconds": 5000},
            )
        assert stub_registry.exec.await_args is not None
        kwargs: dict[str, Any] = dict(stub_registry.exec.await_args.kwargs)
        assert kwargs["timeout_seconds"] == 600

    async def test_default_to_per_env_ceiling_when_unspecified(
        self, stub_registry: _StubRegistry
    ) -> None:
        """With no ``timeout_seconds`` in the call, the handler defaults to
        the resolved per-env ceiling (here above the global default)."""
        with patch(
            "aios.tools.bash.resolve_bash_timeout_ceiling",
            new_callable=AsyncMock,
            return_value=600,
        ):
            await bash_handler("sess_01TEST", {"command": "true"})
        assert stub_registry.exec.await_args is not None
        kwargs: dict[str, Any] = dict(stub_registry.exec.await_args.kwargs)
        assert kwargs["timeout_seconds"] == 600


class TestMemoryReconcileFastPath:
    """#1748 step 5: a session with no writable memory mounts skips the
    snapshot's to_thread dispatch entirely, but reconcile is still invoked
    (with an empty before + snapshot_ns=0) so its own fast path can run and
    any warnings channel stays wired."""

    async def test_no_writable_mounts_skips_snapshot_to_thread(
        self, stub_registry: _StubRegistry
    ) -> None:
        with (
            patch(
                "aios.tools.bash_memory_reconcile.snapshot_memory_mounts",
            ) as mock_snapshot,
            patch(
                "aios.tools.bash_memory_reconcile.reconcile_memory_mounts",
                new_callable=AsyncMock,
                return_value=[],
            ) as mock_reconcile,
        ):
            await bash_handler("sess_01TEST", {"command": "true"})

        mock_snapshot.assert_not_called()
        mock_reconcile.assert_awaited_once()
        assert mock_reconcile.await_args is not None
        args = mock_reconcile.await_args.args
        assert args[1] == {}
        assert args[2] == 0

    async def test_writable_mount_dispatches_snapshot_via_to_thread(
        self, stub_registry: _StubRegistry
    ) -> None:
        from aios.harness import runtime
        from aios.models.memory_stores import MemoryStoreResourceEcho

        echo = MemoryStoreResourceEcho(
            memory_store_id="memstore_01FAKE00000000000000000001",
            access="read_write",
            instructions="",
            name="notes",
            description="",
            mount_path="/mnt/memory/notes",
        )
        runtime.set_session_memory_mounts("sess_01TEST", [echo])
        try:
            with (
                patch(
                    "aios.tools.bash_memory_reconcile.snapshot_memory_mounts",
                    return_value=({}, 12345),
                ) as mock_snapshot,
                patch(
                    "aios.tools.bash_memory_reconcile.reconcile_memory_mounts",
                    new_callable=AsyncMock,
                    return_value=[],
                ) as mock_reconcile,
            ):
                await bash_handler("sess_01TEST", {"command": "true"})

            mock_snapshot.assert_called_once_with("sess_01TEST")
            mock_reconcile.assert_awaited_once()
            assert mock_reconcile.await_args is not None
            args = mock_reconcile.await_args.args
            assert args[1] == {}
            assert args[2] == 12345
        finally:
            runtime.clear_session_memory_mounts("sess_01TEST")


class _ExecBoom(Exception):
    pass


class _ReconcileBoom(Exception):
    pass


class TestSuppressedReconcileFailureIsLogged:
    """WP-25 E4: the swallowed reconcile failure is logged, never double-reported."""

    async def test_exec_raised_logs_reconcile_failure_with_session_id(
        self, stub_registry: _StubRegistry
    ) -> None:
        exec_err = _ExecBoom("container died")
        stub_registry.exec.side_effect = exec_err
        with (
            patch(
                "aios.tools.bash_memory_reconcile.reconcile_memory_mounts",
                new_callable=AsyncMock,
                side_effect=_ReconcileBoom("reconcile failed"),
            ),
            capture_logs() as logs,
            pytest.raises(_ExecBoom) as excinfo,
        ):
            await bash_handler("sess_01TEST", {"command": "true"})
        assert excinfo.value is exec_err
        records = [r for r in logs if r.get("event") == "memory_reconcile.failed"]
        assert len(records) == 1
        assert records[0]["session_id"] == "sess_01TEST"

    async def test_exec_succeeded_propagates_without_logging(
        self, stub_registry: _StubRegistry
    ) -> None:
        reconcile_err = _ReconcileBoom("reconcile failed")
        with (
            patch(
                "aios.tools.bash_memory_reconcile.reconcile_memory_mounts",
                new_callable=AsyncMock,
                side_effect=reconcile_err,
            ),
            capture_logs() as logs,
            pytest.raises(_ReconcileBoom) as excinfo,
        ):
            await bash_handler("sess_01TEST", {"command": "true"})
        assert excinfo.value is reconcile_err
        assert not [r for r in logs if r.get("event") == "memory_reconcile.failed"]


class TestExecRaisedReconcileSuppression:
    """When exec raises, reconcile exceptions are suppressed so the original propagates."""

    async def test_exec_exception_propagates_not_reconcile_exception(
        self, stub_registry: _StubRegistry
    ) -> None:
        """sandbox.exec raises; reconcile also raises; original exec exception propagates."""
        exec_error = RuntimeError("container died")
        reconcile_error = RuntimeError("reconcile failed too")

        stub_registry.exec.side_effect = exec_error

        with (
            patch(
                "aios.tools.bash_memory_reconcile.reconcile_memory_mounts",
                new_callable=AsyncMock,
                side_effect=reconcile_error,
            ) as mock_reconcile,
            pytest.raises(RuntimeError, match="container died"),
        ):
            await bash_handler("sess_01TEST", {"command": "true"})

        # reconcile was still attempted despite exec raising
        mock_reconcile.assert_awaited_once()

    async def test_cancelled_exec_shadowed_by_reconcile_exception(
        self, stub_registry: _StubRegistry
    ) -> None:
        """exec is cancelled and reconcile then raises: the in-flight
        ``CancelledError`` must propagate, not the reconcile exception.

        ``asyncio.CancelledError`` is a ``BaseException`` (not ``Exception``)
        since 3.8, so the outer guard must set ``exec_raised`` on cancel too —
        otherwise the reconcile error shadows the cancellation and
        ``_tool_lifecycle``'s clean ``error="cancelled"`` arm is bypassed.
        """
        exec_error = asyncio.CancelledError()
        reconcile_error = RuntimeError("reconcile failed too")
        stub_registry.exec.side_effect = exec_error

        with patch(
            "aios.tools.bash_memory_reconcile.reconcile_memory_mounts",
            new_callable=AsyncMock,
            side_effect=reconcile_error,
        ) as mock_reconcile:
            try:
                await bash_handler("sess_01TEST", {"command": "true"})
            except BaseException as exc:
                assert isinstance(exc, asyncio.CancelledError), (
                    f"expected CancelledError, got {type(exc).__name__}: {exc!r}"
                )
            else:
                pytest.fail("expected an exception to propagate")

        mock_reconcile.assert_awaited_once()


class TestReconcileNonLethal:
    """#1721: the memory reconcile is bookkeeping — it never kills the command."""

    async def test_scan_timeout_leaves_user_command_result_intact(
        self, stub_registry: _StubRegistry, canned_result: CommandResult
    ) -> None:
        import threading

        from aios.harness import runtime
        from aios.models.memory_stores import MemoryStoreResourceEcho
        from aios.tools import bash_memory_reconcile as mod

        echo = MemoryStoreResourceEcho(
            memory_store_id="memstore_01FAKE00000000000000000001",
            access="read_write",
            instructions="",
            name="notes",
            description="",
            mount_path="/mnt/memory/notes",
        )
        runtime.set_session_memory_mounts("sess_01TEST", [echo])
        release = threading.Event()

        def hung_scan(*_args: Any, **_kwargs: Any) -> Any:
            release.wait(5)
            raise AssertionError("abandoned")

        try:
            with (
                patch(
                    "aios.tools.bash_memory_reconcile.snapshot_memory_mounts", return_value=({}, 1)
                ),
                patch.object(mod, "_scan_after", hung_scan),
                patch.object(mod, "MEMORY_RECONCILE_SCAN_TIMEOUT_SECONDS", 0.05),
            ):
                out = await bash_handler(
                    "sess_01TEST", {"command": "long-job", "timeout_seconds": 7}
                )
        finally:
            release.set()
            runtime.clear_session_memory_mounts("sess_01TEST")

        # Exactly one exec, with the USER's timeout — the reconcile never
        # re-execs, signals, or shortens the command.
        stub_registry.exec.assert_awaited_once()
        assert stub_registry.exec.await_args is not None
        assert stub_registry.exec.await_args.kwargs["timeout_seconds"] == 7
        assert out["exit_code"] == canned_result.exit_code
        assert out["stdout"] == canned_result.stdout
        assert out["timed_out"] is False
        assert "memory scan timed out" in out["stderr"]
