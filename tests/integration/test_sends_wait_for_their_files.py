"""One turn makes a file and sends it: the connector must not send before it is made.

A connector starts a call as soon as it sees it. Beside the command that makes the
file it found none, or would have sent the one from before without any error.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest

from aios.db import queries
from aios.db.listen import open_listen_for_connector_calls_by_type
from aios.db.pool import create_pool
from aios.db.queries.events import FILE_CHANGING_TOOLS
from aios.tools.registry import registry
from tests.integration.conftest import seed_agent_env_session

pytestmark = pytest.mark.integration

_ACCOUNT = "acc_send_files"
_CONNECTOR = "signal"


def test_the_file_changing_tools_are_the_registrys() -> None:
    import aios.tools  # noqa: F401

    assert {
        name
        for name in registry.names()
        if registry.tool_lane(name) == "sandbox" and not registry.tool_parallel_safe(name)
    } == FILE_CHANGING_TOOLS


class _Session:
    def __init__(self, pool: asyncpg.Pool[Any], session_id: str, connection_id: str) -> None:
        self._pool, self.id, self._connection_id = pool, session_id, connection_id

    async def _append(self, data: dict[str, Any]) -> None:
        async with self._pool.acquire() as conn:
            await queries.append_event(
                conn, account_id=_ACCOUNT, session_id=self.id, kind="message", data=data
            )

    async def turn(self, *calls: tuple[str, str, dict[str, Any]]) -> None:
        await self._append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                    for call_id, name, arguments in calls
                ],
            }
        )

    async def result(self, call_id: str, name: str) -> None:
        await self._append(
            {"role": "tool", "tool_call_id": call_id, "name": name, "content": "done"}
        )

    async def ready(self) -> list[str]:
        """The calls a connector is handed, checked for both ways it gets them."""
        async with self._pool.acquire() as conn:
            told = await queries.list_pending_calls_for_session_and_connection(
                conn, account_id=_ACCOUNT, session_id=self.id, connection_id=self._connection_id
            )
            found = await queries.list_pending_calls_for_connector(
                conn, _CONNECTOR, account_id=_ACCOUNT
            )
        ids = [call["tool_call_id"] for call in told]
        assert ids == [call["tool_call_id"] for call in found]
        return ids


@pytest.fixture
async def session(migrated_db_url: str, _reset_db_state: None) -> AsyncIterator[_Session]:
    pool = await create_pool(migrated_db_url, min_size=1, max_size=4)
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name) "
                "VALUES ($1, NULL, TRUE, 'send-files')",
                _ACCOUNT,
            )
        _agent, _env, seeded = await seed_agent_env_session(
            pool, account_id=_ACCOUNT, prefix="send-files", tools=[]
        )
        async with pool.acquire() as conn:
            connection = await queries.insert_connection(
                conn,
                account_id=_ACCOUNT,
                connector=_CONNECTOR,
                external_account_id="+15550043",
                metadata={},
            )
            await queries.insert_binding(
                conn,
                account_id=_ACCOUNT,
                connection_id=connection.id,
                mode="single_session",
                session_id=seeded.id,
            )
            await queries.update_connector_tools_schema(
                conn,
                _CONNECTOR,
                account_id=_ACCOUNT,
                tools_schema=[
                    {
                        "type": "custom",
                        "name": "signal_send",
                        "description": "Send a message.",
                        "input_schema": {"type": "object", "properties": {}},
                    }
                ],
            )
        yield _Session(pool, seeded.id, connection.id)
    finally:
        await pool.close()


def _send(call_id: str, text: str, *files: str) -> tuple[str, str, dict[str, Any]]:
    return call_id, "signal_send", {"text": text, "attachments": list(files)}


async def test_a_send_waits_for_the_file_it_carries(session: _Session) -> None:
    await session.turn(
        _send("before", "Here is the old one", "/workspace/letter.pdf"),
        ("make", "bash", {"command": "make letter.pdf"}),
        _send("on_it", "On it!"),
        ("fix", "edit", {"path": "/workspace/notes.md"}),
        _send("new", "And the new one", "/workspace/letter.pdf"),
        _send("photo", "What you sent me", "/mnt/attachments/signal/photo.jpg"),
    )
    assert await session.ready() == ["before", "on_it", "photo"]
    await session.result("make", "bash")
    assert await session.ready() == ["before", "on_it", "photo"]
    await session.result("fix", "edit")
    assert await session.ready() == ["before", "on_it", "new", "photo"]


async def test_a_command_of_an_earlier_turn_holds_up_no_send(session: _Session) -> None:
    await session.turn(("long", "bash", {"command": "sleep 3000"}))
    await session.turn(_send("report", "The report", "/workspace/report.pdf"))
    assert await session.ready() == ["report"]


async def test_the_connector_is_told_when_the_file_is_made(
    session: _Session, migrated_db_url: str
) -> None:
    await session.turn(
        ("make", "bash", {"command": "make letter.pdf"}),
        _send("send", "Here", "/workspace/letter.pdf"),
    )
    subscription = await open_listen_for_connector_calls_by_type(migrated_db_url, _CONNECTOR)
    try:
        await session.result("make", "bash")
        async with asyncio.timeout(5):
            assert (await subscription.queue.get()).startswith(f"{session.id}|")
    finally:
        subscription.terminate()
    assert await session.ready() == ["send"]
