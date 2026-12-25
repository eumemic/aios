"""What waits on a LISTEN connection must notice when that connection dies.

A restart of Postgres closes the connections behind every open stream. The streams
used to stay open and keep sending pings, so connectors went on waiting on them:
they received messages but sent none until they were restarted.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from typing import Any

import asyncpg
import pytest

from aios.api.sse import (
    management_calls_stream,
    runtime_connector_calls_stream,
    sse_event_stream,
    wf_run_event_stream,
)
from aios.db import listen
from aios.db.listen import ListenSubscription
from aios.db.pool import create_pool, listener_application_name

pytestmark = pytest.mark.integration

_ACCOUNT = "acc_listener_lost"


@pytest.fixture
async def pool(migrated_db_url: str) -> AsyncIterator[asyncpg.Pool[Any]]:
    pool = await create_pool(migrated_db_url, min_size=1, max_size=3)
    try:
        yield pool
    finally:
        await pool.close()


async def _kill_listeners(pool: asyncpg.Pool[Any]) -> None:
    """End this process's listener connections as a Postgres restart does."""
    killed = await pool.fetchval(
        "SELECT count(pg_terminate_backend(pid)) FROM pg_stat_activity "
        " WHERE application_name = $1 AND datname = current_database()",
        listener_application_name(),
    )
    assert killed == 1


@pytest.mark.parametrize(
    ("open_listener", "channel"),
    [
        (lambda url: listen.open_listen_for_events(url, "sess_x"), "events_sess_x"),
        (lambda url: listen.open_listen_for_run_events(url, "wfr_x"), "wf_run_events_wfr_x"),
        (
            lambda url: listen.open_listen_for_connector_calls_by_type(url, "signal"),
            "connector_calls_signal",
        ),
        (
            lambda url: listen.open_listen_for_management_calls(url, "signal"),
            "connector_management_calls_signal",
        ),
        (
            lambda url: listen.open_listen_for_connection_discovery(url, "signal"),
            "connections_signal",
        ),
    ],
)
async def test_queue_ends_after_what_was_announced(
    migrated_db_url: str,
    pool: asyncpg.Pool[Any],
    open_listener: Callable[[str], Awaitable[ListenSubscription]],
    channel: str,
) -> None:
    subscription = await open_listener(migrated_db_url)
    try:
        await pool.execute("SELECT pg_notify($1, 'before')", channel)
        await asyncio.sleep(0.2)
        assert subscription.queue.qsize() == 1
        await _kill_listeners(pool)
        await asyncio.sleep(0.2)
        assert await subscription.queue.get() == "before"
        async with asyncio.timeout(5):
            with pytest.raises(asyncio.QueueShutDown):
                await subscription.queue.get()
    finally:
        subscription.terminate()


@pytest.mark.parametrize(
    "listener", [listen.listen_for_connector_result, listen.listen_for_browser_result]
)
async def test_waiting_for_one_result_ends_too(
    migrated_db_url: str,
    pool: asyncpg.Pool[Any],
    listener: Callable[[str, str], AbstractAsyncContextManager[asyncio.Queue[str]]],
) -> None:
    async with listener(migrated_db_url, "call_x") as queue:
        await _kill_listeners(pool)
        async with asyncio.timeout(5):
            with pytest.raises(asyncio.QueueShutDown):
                await queue.get()


@pytest.mark.parametrize("stream", ["calls", "management", "session", "run"])
async def test_a_stream_breaks_off_instead_of_waiting_forever(
    migrated_db_url: str, pool: asyncpg.Pool[Any], stream: str
) -> None:
    """Broken off, the client reconnects, and is sent what it missed."""
    if stream == "calls":
        subscription = await listen.open_listen_for_connector_calls_by_type(
            migrated_db_url, "signal"
        )
        events = runtime_connector_calls_stream(subscription, pool, "signal", account_id=_ACCOUNT)
    elif stream == "management":
        subscription = await listen.open_listen_for_management_calls(migrated_db_url, "signal")
        events = management_calls_stream(subscription, pool, "signal", account_id=_ACCOUNT)
    elif stream == "session":
        subscription = await listen.open_listen_for_events(migrated_db_url, "sess_x")
        events = sse_event_stream(subscription, pool, "sess_x")
    else:
        subscription = await listen.open_listen_for_run_events(migrated_db_url, "wfr_x")
        events = wf_run_event_stream(subscription, pool, "wfr_x")

    async def next_event() -> object:
        return await anext(events)

    waiting = asyncio.create_task(next_event())
    await asyncio.sleep(0.2)
    assert not waiting.done()
    await _kill_listeners(pool)
    with pytest.raises(asyncio.QueueShutDown):
        await asyncio.wait_for(waiting, timeout=5)
