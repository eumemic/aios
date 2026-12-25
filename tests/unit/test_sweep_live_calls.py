"""Ghost repair must not declare a running tool call lost.

Repair compares three things that change while it looks: the calls in the log,
the tasks this worker is running, and the results in the log. A call moves
through them in one order (recorded, launched, running, result committed, task
gone), so repair has to read them in the matching order. Read in any other, a
healthy call can be missing from all of them, and repair tells the model the
tool was interrupted and refuses its real result.

Each test moves a call along at one point of the scan. The scan's queries are
faked so that point is exact; ``tests/e2e/test_sweep.py`` runs repair beside
real turns.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from collections import Counter
from collections.abc import AsyncIterator, Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from aios.harness.inflight_tool_registry import InflightToolRegistry
from aios.harness.sweep import (
    AGENT_SURFACE_SQL,
    AWAITING_DISPATCH_SQL,
    GHOST_ASST_SQL,
    GHOST_LIFECYCLE_SQL,
    GHOST_RESULT_ROWS_SQL,
    GHOST_SPAN_START_SQL,
    find_and_repair_ghosts,
)
from tests.unit.conftest import fake_pool_yielding_conn

_SID = "sess_a"
_TCID = "tc_a"
_SEQ = 10

Hook = Callable[[], None]


class _Scan:
    """The log and the registry as repair sees them, with a hook after each query."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.registry = InflightToolRegistry()
        self.calls = [_TCID]
        self.results: list[str] = []
        self.approved: list[str] = []
        self.started: list[str] = []
        self.awaiting_dispatch: list[str] = []
        # What happens right after a query, by query or by (query, how manieth time).
        self.after: dict[str | tuple[str, int], Hook] = {}
        self._asked: Counter[str] = Counter()
        self.tasks: list[asyncio.Task[None]] = []
        self.append = AsyncMock(return_value=None)
        monkeypatch.setattr("aios.harness.sweep.sessions_service.append_tool_result", self.append)
        monkeypatch.setattr(
            "aios.harness.sweep.sessions_service.load_session_account_id",
            AsyncMock(return_value="acc_test"),
        )

    def launch(self) -> None:
        self.tasks.append(asyncio.create_task(asyncio.Event().wait()))  # type: ignore[arg-type]
        self.registry.add(_SID, _TCID, self.tasks[-1])

    def finish(self) -> None:
        """What a tool task does last: commit its result, then leave the registry."""
        self.results.append(_TCID)
        self.registry.remove(_SID, _TCID)

    def step(self, start_seq: int | None) -> None:
        self.tasks.append(asyncio.create_task(asyncio.Event().wait()))  # type: ignore[arg-type]
        self.registry.register_step(_SID, self.tasks[-1], start_seq=start_seq)

    async def _fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        def ids(tcids: list[str]) -> list[dict[str, Any]]:
            return [{"session_id": _SID, "tool_call_id": t} for t in tcids]

        rows = {
            GHOST_ASST_SQL.format(scope_clause=""): [
                {
                    "session_id": _SID,
                    "seq": _SEQ,
                    "created_at": dt.datetime.now(dt.UTC),
                    "tool_calls": [
                        {"id": t, "function": {"name": "bash", "arguments": "{}"}}
                        for t in self.calls
                    ],
                }
            ],
            GHOST_RESULT_ROWS_SQL: ids(self.results),
            GHOST_LIFECYCLE_SQL: ids(self.approved),
            AGENT_SURFACE_SQL: [
                {
                    "session_id": _SID,
                    "tools": [
                        {
                            "type": "bash",
                            "permission": "always_ask" if self.approved else "always_allow",
                        }
                    ],
                    "http_servers": [],
                    "ssh_servers": [],
                }
            ],
            GHOST_SPAN_START_SQL: ids(self.started),
            AWAITING_DISPATCH_SQL: ids(self.awaiting_dispatch),
        }[sql]
        self._asked[sql] += 1
        nth = self._asked[sql]
        if hook := self.after.get((sql, nth)) or (self.after.get(sql) if nth == 1 else None):
            hook()
        return rows

    async def repair(self) -> list[tuple[str, str]]:
        conn = MagicMock()
        conn.fetch = self._fetch
        conn.execute = AsyncMock(return_value=None)
        return await find_and_repair_ghosts(fake_pool_yielding_conn(conn), self.registry)

    def error_text(self) -> str:
        self.append.assert_awaited_once()
        assert self.append.await_args is not None
        return str(self.append.await_args.kwargs["content"])


@pytest.fixture
async def scan(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Scan]:
    s = _Scan(monkeypatch)
    yield s
    for task in s.tasks:
        task.cancel()
    await asyncio.gather(*s.tasks, return_exceptions=True)


async def test_a_call_nobody_is_running_is_repaired(scan: _Scan) -> None:
    """The case the rest must not break."""
    assert await scan.repair() == [(_SID, _TCID)]
    assert "did not run" in scan.error_text()


async def test_call_launched_while_the_calls_were_being_read(scan: _Scan) -> None:
    scan.after[GHOST_ASST_SQL.format(scope_clause="")] = scan.launch
    assert await scan.repair() == []
    scan.append.assert_not_awaited()


async def test_call_that_finishes_after_the_results_were_read(scan: _Scan) -> None:
    scan.launch()
    scan.after[GHOST_RESULT_ROWS_SQL] = scan.finish
    assert await scan.repair() == []
    scan.append.assert_not_awaited()


async def test_call_that_finishes_before_the_registry_was_read(scan: _Scan) -> None:
    scan.launch()
    scan.after[GHOST_ASST_SQL.format(scope_clause="")] = scan.finish
    assert await scan.repair() == []
    scan.append.assert_not_awaited()


@pytest.mark.parametrize("start_seq", [_SEQ - 1, None])
async def test_call_its_own_step_has_yet_to_launch(scan: _Scan, start_seq: int | None) -> None:
    """Recorded, not launched, and the step that does both is still going."""
    scan.step(start_seq)
    assert await scan.repair() == []
    scan.append.assert_not_awaited()


async def test_older_lost_call_is_repaired_while_a_later_step_runs(scan: _Scan) -> None:
    """A step can run for minutes. It vouches only for the calls it recorded."""
    scan.step(_SEQ + 1)
    assert await scan.repair() == [(_SID, _TCID)]


async def test_lost_call_is_repaired_once_its_step_is_over(scan: _Scan) -> None:
    scan.step(_SEQ - 1)
    scan.registry.unregister_step(_SID)
    assert await scan.repair() == [(_SID, _TCID)]


async def test_approved_call_waiting_for_its_step_is_left_alone(scan: _Scan) -> None:
    scan.approved = [_TCID]
    scan.awaiting_dispatch = [_TCID]
    assert await scan.repair() == []
    scan.append.assert_not_awaited()


async def test_approved_call_that_started_is_not_launched_twice(scan: _Scan) -> None:
    """It ran, or may have. Left for dispatch it would run again."""
    scan.approved = [_TCID]
    scan.awaiting_dispatch = [_TCID]
    scan.started = [_TCID]
    assert await scan.repair() == [(_SID, _TCID)]
    assert "may have completed" in scan.error_text()


async def test_each_approved_call_is_judged_on_its_own(scan: _Scan) -> None:
    """Two approved together. One started and was lost; the other still waits."""
    scan.calls = [_TCID, "tc_b"]
    scan.approved = scan.awaiting_dispatch = [_TCID, "tc_b"]
    scan.started = [_TCID]
    assert await scan.repair() == [(_SID, _TCID)]


async def test_approval_too_old_to_dispatch_is_repaired(scan: _Scan) -> None:
    """Nothing will launch it any more, so leaving it would leave it open for good."""
    scan.approved = [_TCID]
    assert await scan.repair() == [(_SID, _TCID)]
    assert "did not run" in scan.error_text()


async def test_approval_that_expires_after_a_step_picked_it_up(scan: _Scan) -> None:
    """The step read the approval while it was still good and is about to launch."""
    scan.approved = [_TCID]
    scan.after[AWAITING_DISPATCH_SQL] = lambda: scan.step(_SEQ + 1)
    assert await scan.repair() == []
    scan.append.assert_not_awaited()


@pytest.mark.parametrize("approval", ["fresh", "expired since"])
@pytest.mark.parametrize("gets_to", ["running", "finished"])
@pytest.mark.parametrize(
    "point",
    [
        GHOST_ASST_SQL.format(scope_clause=""),
        GHOST_RESULT_ROWS_SQL,
        GHOST_LIFECYCLE_SQL,
        AGENT_SURFACE_SQL,
        GHOST_SPAN_START_SQL,
        AWAITING_DISPATCH_SQL,
    ],
    ids=["calls", "results", "approvals", "surface", "starts", "awaiting"],
)
async def test_approved_call_launched_after_each_read(
    scan: _Scan, point: str, gets_to: str, approval: str
) -> None:
    """Its message is old, so no running step vouches for it, and it can start,
    and even finish, while repair is anywhere in its scan."""
    scan.approved = [_TCID]
    scan.awaiting_dispatch = [_TCID] if approval == "fresh" else []

    def launch() -> None:
        scan.launch()
        scan.started.append(_TCID)
        if gets_to == "finished":
            scan.finish()

    scan.after[point] = launch
    assert await scan.repair() == []
    scan.append.assert_not_awaited()


async def test_approved_call_that_finishes_during_the_last_look(scan: _Scan) -> None:
    """The second look has the same order as the first, for the same reason."""
    scan.approved = [_TCID]
    scan.after[(GHOST_RESULT_ROWS_SQL, 1)] = scan.launch
    scan.after[(GHOST_RESULT_ROWS_SQL, 2)] = scan.finish
    assert await scan.repair() == []
    scan.append.assert_not_awaited()
