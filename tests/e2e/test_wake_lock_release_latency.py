"""A wake that waited for its session's lock starts when the lock is released, not
at the worker's next poll up to 5 s later (issue #237)."""

from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest import mock

import asyncpg
import pytest
from procrastinate import PsycopgConnector

import aios.harness.tasks  # noqa: F401  — register @app.task handlers on the shared app
from aios.harness.worker import WORKER_DELETE_JOBS
from aios.jobs.app import _sync_dsn, defer_wake
from aios.jobs.app import app as procrastinate_app
from aios.models.agents import ToolSpec
from aios.services import agents as agents_service
from aios.services import environments as environments_service
from aios.services import sessions as sessions_service
from tests.conftest import needs_docker

pytestmark = pytest.mark.docker

_ACCOUNT = "acc_test_stub"


async def _new_session(pool: asyncpg.Pool[Any]) -> str:
    agent = await agents_service.create_agent(
        pool,
        name="lock-release-test-agent",
        model="fake/test",
        system="t",
        tools=[ToolSpec(type="bash")],
        description=None,
        metadata={},
        window_min=50_000,
        window_max=150_000,
        account_id=_ACCOUNT,
    )
    env = await environments_service.create_environment(
        pool, name="lock-release-test-env", account_id=_ACCOUNT
    )
    session = await sessions_service.create_session(
        pool,
        agent_id=agent.id,
        environment_id=env.id,
        title="lock-release-test",
        metadata={},
        account_id=_ACCOUNT,
    )
    return session.id


@needs_docker
@pytest.mark.parametrize("first_step_fails", [False, True])
async def test_next_step_starts_when_the_lock_is_released(
    real_wake_setup: asyncpg.Pool[Any], aios_env: dict[str, str], first_step_fails: bool
) -> None:
    """With the worker's own ``delete_jobs`` setting: it deletes a job that succeeded
    and keeps one that failed, and either has to announce that the lock is free.
    This test used to leave the setting out, and so passed for the six months in
    which only a kept job did.
    """
    pool = real_wake_setup
    session_id = await _new_session(pool)
    started: list[float] = []
    first_started, second_started = asyncio.Event(), asyncio.Event()
    released = 0.0

    async def fake_step(session_id: str, **kwargs: Any) -> None:
        nonlocal released
        started.append(time.monotonic())
        if len(started) > 1:
            second_started.set()
            return
        first_started.set()
        # Long enough for the worker to look for the second wake and be refused.
        await asyncio.sleep(1.0)
        released = time.monotonic()
        if first_step_fails:
            raise RuntimeError("the step failed")

    connector = PsycopgConnector(conninfo=_sync_dsn(aios_env["AIOS_DB_URL"]))
    await connector.open_async()
    try:
        with (
            procrastinate_app.replace_connector(connector),
            mock.patch("aios.harness.loop.run_session_step", fake_step),
        ):
            worker = procrastinate_app._worker(
                queues=["sessions"],
                concurrency=4,
                wait=True,
                install_signal_handlers=False,
                delete_jobs=WORKER_DELETE_JOBS,
            )
            worker_task = asyncio.create_task(worker.run())  # type: ignore[no-untyped-call]
            await defer_wake(pool, session_id, cause="message", account_id=_ACCOUNT)
            await asyncio.wait_for(first_started.wait(), timeout=10)
            await defer_wake(pool, session_id, cause="message", account_id=_ACCOUNT)
            await asyncio.wait_for(second_started.wait(), timeout=15)
            worker.stop()  # type: ignore[no-untyped-call]
            await asyncio.wait_for(worker_task, timeout=5)
    finally:
        await connector.close_async()

    waited = started[1] - released
    assert waited < 1.0, f"the next step waited {waited:.1f} s for a lock that was free"
