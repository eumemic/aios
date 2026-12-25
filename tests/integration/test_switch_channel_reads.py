"""``switch_channel`` against real Postgres: the right recap from a small read.

The tool used to load every message of the session to quote the last few of one
channel: 22 s on a session with 238,000 of them, during which the worker did
nothing else. It now reads one channel back from its newest message. What it
shows must not have changed, so the main test compares it with
``tests.helpers.switch_channel.recap_from_log``, which has the whole log, on
logs made up at random. How much it reads is checked in
``tests/e2e/test_turn_path_bounded_reads.py``.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import AsyncIterator, Callable
from typing import Any

import asyncpg
import pytest

from aios.db import queries
from aios.db.pool import create_pool
from aios.harness import runtime
from aios.harness.channels import SWITCH_CHANNEL_METADATA_KEY
from aios.services import sessions as sessions_service
from aios.tools import switch_channel as sc
from tests.helpers.switch_channel import last_seen_in_log, recap_from_log
from tests.integration.conftest import seed_agent_env_session
from tests.support import read_message_events

pytestmark = pytest.mark.integration

_ACCOUNT = "acc_switch_reads"
_CHANNELS = ("signal/me/ann", "signal/me/bob", "telegram/me/group")
_ANN, _BOB, _GROUP = _CHANNELS


@pytest.fixture
async def env(
    migrated_db_url: str, _reset_db_state: None, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[asyncpg.Pool[Any], Callable[..., Any]]]:
    """A pool, and a function that writes a log and returns its session's id."""
    pool = await create_pool(migrated_db_url, min_size=1, max_size=4)
    monkeypatch.setattr(runtime, "pool", pool)
    try:
        await pool.execute(
            "INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name) "
            "VALUES ($1, NULL, TRUE, 'switch-reads')",
            _ACCOUNT,
        )
        made = 0

        async def write(log: list[dict[str, Any]], *, focal: str | None = None) -> str:
            nonlocal made
            made += 1
            _agent, _env, session = await seed_agent_env_session(
                pool, account_id=_ACCOUNT, prefix=f"switch-{made}"
            )
            await _write_log(pool, session.id, log, focal=focal)
            return session.id

        yield pool, write
    finally:
        await pool.close()


async def _write_log(
    pool: asyncpg.Pool[Any], session_id: str, log: list[dict[str, Any]], *, focal: str | None
) -> None:
    async with pool.acquire() as conn, conn.transaction():
        await conn.executemany(
            "INSERT INTO events (id, session_id, account_id, seq, kind, role, tool_name, data, "
            "                    orig_channel, focal_channel_at_arrival, channel) "
            "VALUES ($1, $2, $3, $4, 'message', $5, $6, $7::jsonb, $8, $9, $10)",
            [
                (
                    f"evt_{session_id[-8:]}_{seq}",
                    session_id,
                    _ACCOUNT,
                    seq,
                    row["data"]["role"],
                    row["data"].get("name")
                    or next(
                        (c["function"]["name"] for c in row["data"].get("tool_calls", [])), None
                    ),
                    row["data"],
                    row.get("orig"),
                    row.get("focal"),
                    row.get("channel"),
                )
                for seq, row in enumerate(log, 1)
            ],
        )
        await conn.execute(
            "UPDATE sessions SET last_event_seq = $2, focal_channel = $3, channels = $4 "
            " WHERE id = $1",
            session_id,
            len(log),
            focal,
            sorted({row["channel"] for row in log if row.get("channel")}),
        )


# ─── making up a log ─────────────────────────────────────────────────────────


def _peer(channel: str, text: str, *, focal: str | None) -> dict[str, Any]:
    return {
        "data": {"role": "user", "content": text, "metadata": {"sender_name": "Peer"}},
        "orig": channel,
        "focal": focal,
        "channel": channel,
    }


def _call(call_id: str, name: str, arguments: dict[str, Any], *, focal: str | None) -> Any:
    call = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return {
        "data": {"role": "assistant", "content": "", "tool_calls": [call]},
        "focal": focal,
        "channel": focal,
    }


def _result(call_id: str, name: str, text: str, *, focal: str | None, **extra: Any) -> Any:
    data = {"role": "tool", "tool_call_id": call_id, "name": name, "content": text, **extra}
    return {"data": data, "channel": focal}


def _switched(target: str | None, *, success: bool = True) -> dict[str, Any]:
    return {"metadata": {SWITCH_CHANNEL_METADATA_KEY: {"target": target, "success": success}}}


def _made_up_log(rng: random.Random) -> tuple[list[dict[str, Any]], str | None]:
    """People write on three channels while the agent works, and changes focus."""
    log: list[dict[str, Any]] = []
    focal: str | None = None
    talkative = rng.choice((5, 60, 900))
    for n in range(rng.choice((3, 40, 250, 600))):
        what = rng.random()
        if what < 0.45:
            text = rng.choice(("", "ok", "word " * rng.randrange(1, talkative)))
            log.append(_peer(rng.choice(_CHANNELS), f"{n}: {text}" if text else "", focal=focal))
        elif what < 0.55:
            log.append(
                {
                    "data": {"role": "assistant", "content": f"thinking {n}"},
                    "focal": focal,
                    "channel": focal,
                }
            )
        elif what < 0.90:
            log.append(_call(f"c{n}", "bash", {"command": f"run {n}"}, focal=focal))
            log.append(_result(f"c{n}", "bash", f"output of {n}", focal=focal))
        else:
            target = rng.choice((*_CHANNELS, None))
            worked = rng.random() < 0.8
            log.append(_call(f"c{n}", "switch_channel", {"channel_id": target}, focal=focal))
            log.append(
                _result(
                    f"c{n}",
                    "switch_channel",
                    f"recap of {n}",
                    focal=focal,
                    **_switched(target, success=worked),
                )
            )
            focal = target if worked else focal
    return log, focal


# ─── the recap ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("page", [1, 7, sc._RECAP_PAGE])
async def test_same_recap_as_from_the_whole_log(
    env: tuple[asyncpg.Pool[Any], Callable[..., Any]], monkeypatch: pytest.MonkeyPatch, page: int
) -> None:
    pool, write = env
    monkeypatch.setattr(sc, "_RECAP_PAGE", page)
    rng = random.Random(1)
    compared = cut_short = 0
    for _ in range(25):
        log, focal = _made_up_log(rng)
        session_id = await write(log, focal=focal)
        before = await read_message_events(pool, session_id, account_id=_ACCOUNT)
        for target in {row["channel"] for row in log if row.get("channel")} - {focal}:
            expected = recap_from_log(
                before, target, model="openrouter/test", session_id=session_id
            )
            result = await sc.switch_channel_handler(session_id, {"channel_id": target})
            assert result.content == expected
            assert result.metadata == _switched(target)["metadata"]
            async with pool.acquire() as conn:
                assert (
                    await queries.get_session_focal_channel(conn, session_id, account_id=_ACCOUNT)
                    == target
                )
                assert await queries.last_seen_on_channel(
                    conn, session_id, target, account_id=_ACCOUNT
                ) == last_seen_in_log(before, target)
                await queries.set_session_focal_channel(
                    conn, session_id, focal, account_id=_ACCOUNT
                )
            compared += 1
            cut_short += str(expected).count("\n") < sum(
                row.get("channel") == target for row in log
            )
    assert compared >= 25
    assert cut_short >= 5, "too few logs are longer than their recap"


async def test_everything_unread_is_quoted_however_far_back(
    env: tuple[asyncpg.Pool[Any], Callable[..., Any]],
) -> None:
    """Far more than a page, and more than the recap needs."""
    _pool, write = env
    unread = [_peer(_BOB, f"unread {n:04d}", focal=_ANN) for n in range(3 * sc._RECAP_PAGE)]
    session_id = await write([_peer(_BOB, "seen", focal=_BOB), *unread], focal=_ANN)
    result = await sc.switch_channel_handler(session_id, {"channel_id": _BOB})
    assert all(f"unread {n:04d}" in str(result.content) for n in range(len(unread)))


async def test_an_unread_message_that_shows_nothing_does_not_hold_the_recap_open(
    env: tuple[asyncpg.Pool[Any], Callable[..., Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """It used to: the walk went on to the channel's first message looking for it."""
    _pool, write = env
    real = sc._render_recap_event
    monkeypatch.setattr(
        sc,
        "_render_recap_event",
        lambda e, **kw: None if e.data["content"] == "nothing to show" else real(e, **kw),
    )
    old = [_peer(_BOB, f"old {n:04d} " + "word " * 50, focal=_BOB) for n in range(500)]
    session_id = await write([*old, _peer(_BOB, "nothing to show", focal=_ANN)], focal=_ANN)
    result = await sc.switch_channel_handler(session_id, {"channel_id": _BOB})
    assert "old 0499" in str(result.content)
    assert "old 0000" not in str(result.content)


async def test_a_message_that_arrives_while_the_recap_is_read(
    env: tuple[asyncpg.Pool[Any], Callable[..., Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """It arrives out of focus, so only a marker is shown for it. The switch then
    counts it as read, so the recap is the one place its text can appear."""
    pool, write = env
    session_id = await write([_peer(_BOB, "before", focal=_ANN)], focal=_ANN)
    loop = asyncio.get_running_loop()
    render = sc._render_recap_events
    arrived: list[str] = []

    async def arrive() -> None:
        await sessions_service.append_user_message(
            pool, session_id, "meanwhile", metadata={"channel": _BOB}, account_id=_ACCOUNT
        )

    def render_slowly(*args: Any, **kwargs: Any) -> Any:
        if not arrived:
            arrived.append("meanwhile")
            asyncio.run_coroutine_threadsafe(arrive(), loop).result(timeout=10)
        return render(*args, **kwargs)

    monkeypatch.setattr(sc, "_render_recap_events", render_slowly)
    result = await sc.switch_channel_handler(session_id, {"channel_id": _BOB})
    assert arrived
    assert "before" in str(result.content)
    assert "meanwhile" in str(result.content)


# ─── the reads ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("log", "seen"),
    [
        pytest.param([], 0, id="nothing yet"),
        pytest.param([_peer(_BOB, "x", focal=_BOB)], 0, id="another channel"),
        pytest.param([_peer(_ANN, "x", focal=_ANN)] * 2, 2, id="shown in focus"),
        pytest.param([_peer(_BOB, "x", focal=_ANN)], 0, id="elsewhere, while in focus"),
        pytest.param([_peer(_ANN, "x", focal=_BOB)], 0, id="only a marker"),
        pytest.param([_call("c", "bash", {}, focal=_ANN)], 0, id="its own work"),
        pytest.param(
            [_result("c", "switch_channel", "", focal=_BOB, **_switched(_ANN))], 1, id="switched"
        ),
        pytest.param(
            [_result("c", "switch_channel", "", focal=_BOB, **_switched(_ANN, success=False))],
            0,
            id="failed to switch",
        ),
        pytest.param(
            [_result("c", "switch_channel", "", focal=_ANN, **_switched(_BOB))],
            0,
            id="switched away",
        ),
        pytest.param(
            [_result("c", "switch_channel", "", focal=_ANN, **_switched(None))], 0, id="cleared"
        ),
        pytest.param(
            [
                _peer(_ANN, "x", focal=_ANN),
                _result("c", "switch_channel", "", focal=_BOB, **_switched(_ANN)),
                _peer(_BOB, "x", focal=_BOB),
            ],
            2,
            id="the newer of the two",
        ),
    ],
)
async def test_last_seen_on_channel(
    env: tuple[asyncpg.Pool[Any], Callable[..., Any]], log: list[dict[str, Any]], seen: int
) -> None:
    pool, write = env
    session_id = await write(log)
    async with pool.acquire() as conn:
        assert (
            await queries.last_seen_on_channel(conn, session_id, _ANN, account_id=_ACCOUNT) == seen
        )
        assert (
            await queries.last_seen_on_channel(conn, session_id, _ANN, account_id="acc_other") == 0
        )
    assert last_seen_in_log(
        await read_message_events(pool, session_id, account_id=_ACCOUNT), _ANN
    ) == (seen)


async def test_channels_from_the_log(
    env: tuple[asyncpg.Pool[Any], Callable[..., Any]],
) -> None:
    pool, write = env
    session_id = await write(
        [
            _peer(_GROUP, "x", focal=None),
            _peer(_ANN, "x", focal=None),
            _peer(_ANN, "y", focal=_GROUP),
            {"data": {"role": "assistant", "content": "nowhere"}},
            _call("c", "bash", {}, focal=_BOB),
        ]
    )
    empty = await write([])
    async with pool.acquire() as conn:

        async def channels(session_id: str, account_id: str = _ACCOUNT) -> list[str]:
            return await queries.recompute_session_channels(conn, session_id, account_id=account_id)

        assert await channels(session_id) == sorted(_CHANNELS)
        assert await channels(empty) == []
        assert await channels(session_id, "acc_other") == []
