"""Unit tests for the MCP tool-call fast-fail path (services don't hang on a
403/5xx; the server's message is surfaced instead of a generic timeout)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from aios.mcp.client import _call_tool_fast, _McpHttpError
from aios.mcp.pool import HttpErrorSink, _make_error_hook


class _FakeSession:
    def __init__(self, *, hang: bool) -> None:
        self._hang = hang
        self.result = object()

    async def call_tool(self, name: str, args: dict[str, Any], *, meta: Any = None) -> Any:
        if self._hang:
            await asyncio.Event().wait()  # never resolves
        return self.result


async def test_returns_result_on_success() -> None:
    sess = _FakeSession(hang=False)
    out = await _call_tool_fast(sess, "t", {}, None, HttpErrorSink(), 5.0)  # type: ignore[arg-type]
    assert out is sess.result


async def test_fast_fails_with_http_error_before_timeout() -> None:
    sess = _FakeSession(hang=True)
    sink = HttpErrorSink()

    async def fire() -> None:
        await asyncio.sleep(0.05)
        sink.record(403, "Calendar MCP API ... is disabled. Enable it by visiting ...")

    fired = asyncio.create_task(fire())
    started = time.monotonic()
    # A long timeout — the call must abort on the sink signal, not wait it out.
    with pytest.raises(_McpHttpError) as exc:
        await _call_tool_fast(sess, "t", {}, None, sink, 30.0)  # type: ignore[arg-type]
    assert time.monotonic() - started < 2.0
    assert exc.value.status == 403
    assert "is disabled" in exc.value.body
    await fired


async def test_times_out_without_a_signal() -> None:
    sess = _FakeSession(hang=True)
    with pytest.raises(TimeoutError):
        await _call_tool_fast(sess, "t", {}, None, HttpErrorSink(), 0.2)  # type: ignore[arg-type]


async def test_error_hook_records_what_answers_a_call() -> None:
    sink = HttpErrorSink()
    hook = _make_error_hook(sink)
    call = httpx.Request("POST", "https://m.example/")
    stream = httpx.Request("GET", "https://m.example/")
    resumed = httpx.Request("GET", "https://m.example/", headers={"Last-Event-ID": "7"})

    await hook(httpx.Response(200, text="ok", request=call))
    await hook(httpx.Response(405, request=stream))
    assert not sink.event.is_set()

    await hook(httpx.Response(403, text='{"error":"nope"}', request=call))
    assert sink.event.is_set()
    assert sink.status == 403
    assert "nope" in sink.body

    sink.reset()
    await hook(httpx.Response(404, request=resumed))  # a call's own stream, picked up again
    assert sink.status == 404


async def test_a_server_without_a_stream_does_not_fail_the_call_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real SDK against a server that refuses the optional GET stream while the first
    call is running."""
    from aios.harness import runtime
    from aios.mcp import pool as mcp_pool
    from aios.mcp.client import call_mcp_tool

    calling, refused = asyncio.Event(), asyncio.Event()

    async def server(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            await calling.wait()
            refused.set()
        if request.method != "POST":
            return httpx.Response(405)
        message = json.loads(request.content)
        if "id" not in message:
            return httpx.Response(202)
        if message["method"] == "tools/call":
            calling.set()
            await refused.wait()
            await asyncio.sleep(0.05)  # the refusal reaches the client first
        result = {
            "initialize": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "s", "version": "1"},
            },
            "tools/list": {"tools": [{"name": "do_thing", "inputSchema": {"type": "object"}}]},
            "tools/call": {"content": [{"type": "text", "text": "done"}], "isError": False},
        }[message["method"]]
        body = {"jsonrpc": "2.0", "id": message["id"], "result": result}
        return httpx.Response(200, json=body, headers={"mcp-session-id": "x"})

    monkeypatch.setattr(mcp_pool, "PinnedTransport", lambda **_kw: httpx.MockTransport(server))
    pool = mcp_pool.McpSessionPool()
    monkeypatch.setattr(runtime, "mcp_session_pool", pool)
    try:
        result = await call_mcp_tool("https://m.example/", "v", {}, "do_thing", {})
    finally:
        await pool.close_all()
    assert refused.is_set()
    assert result == {"content": "done"}


# ── a session the server no longer accepts is replaced ───────────────────────


class _Server:
    """An MCP server that knows its sessions and which tokens are good."""

    def __init__(self) -> None:
        self.sessions: set[str] = set()
        self.tokens = {"Bearer one"}
        self.opened = 0
        self.ran = 0
        self.resumed = 0
        self.refuse_calls_with: int | None = None
        self.drop_replies = False

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if "last-event-id" in request.headers:
            self.resumed += 1
            return httpx.Response(404, text="invalid session")
        if request.method != "POST":
            return httpx.Response(405)
        if request.headers.get("authorization") not in self.tokens:
            return httpx.Response(401, text="bad token")
        message = json.loads(request.content)
        headers = {}
        if message["method"] == "initialize":
            self.opened += 1
            headers["mcp-session-id"] = f"s{self.opened}"
            self.sessions.add(headers["mcp-session-id"])
            result: dict[str, Any] = {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "s", "version": "1"},
            }
        elif request.headers.get("mcp-session-id") not in self.sessions:
            return httpx.Response(404, text="invalid session")
        elif "id" not in message:
            return httpx.Response(202)
        elif message["method"] == "tools/list":
            result = {"tools": [{"name": "do_thing", "inputSchema": {"type": "object"}}]}
        elif self.refuse_calls_with is not None:
            return httpx.Response(self.refuse_calls_with, text="refused")
        else:
            self.ran += 1
            await asyncio.sleep(0.01)  # so that two calls at once need two sessions
            if self.drop_replies:
                stream = {"content-type": "text/event-stream"}
                return httpx.Response(200, text="id: 1\nretry: 1\ndata: \n\n", headers=stream)
            result = {"content": [{"type": "text", "text": "done"}], "isError": False}
        body = {"jsonrpc": "2.0", "id": message["id"], "result": result}
        return httpx.Response(200, json=body, headers=headers)


@pytest.fixture
async def mcp_server(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Server]:
    """A server with two sessions idle in the worker's pool, after two calls at once."""
    from aios.harness import runtime
    from aios.mcp import pool as mcp_pool

    server = _Server()
    monkeypatch.setattr(mcp_pool, "PinnedTransport", lambda **_kw: httpx.MockTransport(server))
    pool = mcp_pool.McpSessionPool()
    monkeypatch.setattr(runtime, "mcp_session_pool", pool)
    assert list(await asyncio.gather(_call(), _call())) == [{"content": "done"}] * 2
    assert (server.opened, server.ran) == (2, 2)
    yield server
    await pool.close_all()


async def _call(token: str = "one") -> dict[str, Any]:
    from aios.mcp.client import call_mcp_tool

    headers = {"Authorization": f"Bearer {token}"}
    return await call_mcp_tool("https://m.example/", "v", headers, "do_thing", {})


async def test_a_session_the_server_forgot_is_replaced(mcp_server: _Server) -> None:
    """A server restart forgets every session. Each pooled one would answer 404 for as
    long as calls kept it from idling out, so all of them have to go."""
    mcp_server.sessions.clear()

    assert await _call() == {"content": "done"}
    assert (mcp_server.opened, mcp_server.ran) == (3, 3)  # one new session, one run

    assert await _call() == {"content": "done"}
    assert mcp_server.opened == 3


async def test_a_session_whose_token_expired_is_replaced(mcp_server: _Server) -> None:
    mcp_server.tokens = {"Bearer two"}

    assert await _call("two") == {"content": "done"}
    assert (mcp_server.opened, mcp_server.ran) == (3, 3)


async def test_a_call_that_may_have_run_is_never_repeated(mcp_server: _Server) -> None:
    """The tool runs, its reply stream breaks off, and by the time the SDK picks it up
    again the server has forgotten the session."""
    mcp_server.drop_replies = True

    result = await _call()

    assert result["error"] == "MCP server returned HTTP 404: invalid session"
    assert mcp_server.resumed == 1
    assert mcp_server.ran == 3  # the two calls before, and this one once


@pytest.mark.parametrize("status", [401, 404])
async def test_a_new_session_that_is_refused_too_ends_the_call(
    mcp_server: _Server, status: int
) -> None:
    mcp_server.refuse_calls_with = status

    result = await _call()

    assert result["error"] == f"MCP server returned HTTP {status}: refused"
    assert mcp_server.opened == 3


async def test_an_error_about_the_call_is_not_repeated_and_costs_only_that_call(
    mcp_server: _Server,
) -> None:
    """The SDK ends its transport on an error reply, so the session goes with it. The
    next call must not be handed the remains."""
    mcp_server.refuse_calls_with = 403
    assert (await _call())["error"] == "MCP server returned HTTP 403: refused"
    assert mcp_server.opened == 2
    mcp_server.refuse_calls_with = None

    assert [await _call(), await _call()] == [{"content": "done"}] * 2


# ── #1698 (c): a group-shaped failure at call-time → typed error dict, no raise


class _GroupSession:
    """A ClientSession whose ``call_tool`` raises a bare ``BaseExceptionGroup``
    (the incident's ``[HTTPError, CancelledError]`` shape — not an
    ``Exception``, so it slips past ``except Exception``)."""

    async def call_tool(self, name: str, args: Any, *, meta: Any = None) -> Any:
        raise BaseExceptionGroup(
            "unhandled errors in a TaskGroup",
            [httpx.HTTPError("401"), asyncio.CancelledError()],
        )


async def test_call_time_group_becomes_transport_error_dict(monkeypatch: Any) -> None:
    """A ``BaseExceptionGroup`` surfacing at call-time collapses into the typed
    ``{"code": "transport_error"}`` envelope — never an unhandled raise."""
    from aios.harness import runtime
    from aios.mcp import client as mcp_client
    from aios.mcp.client import call_mcp_tool
    from aios.mcp.pool import McpSessionPool

    pool = McpSessionPool()

    async def _fake_acquire(*_a: Any, **_k: Any) -> Any:
        entry = MagicMock()
        entry.session = _GroupSession()
        entry.error_sink = MagicMock()
        return entry

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(pool, "acquire", _fake_acquire)
    monkeypatch.setattr(pool, "discard", _noop)
    monkeypatch.setattr(pool, "release", _noop)
    monkeypatch.setattr(pool, "is_unhealthy", lambda *_a, **_k: False)
    monkeypatch.setattr(mcp_client, "_TOOL_CALL_TIMEOUT_S", 5.0)
    monkeypatch.setattr(runtime, "mcp_session_pool", pool)

    result = await call_mcp_tool("https://m.example/", "v", {}, "do_thing", {})
    assert result["code"] == "transport_error"
    assert "error" in result


async def test_call_time_fast_returns_when_breaker_open(monkeypatch: Any) -> None:
    """AC #4: with the breaker open, ``call_mcp_tool`` fast-returns the degraded
    error dict WITHOUT attempting a connect (``acquire`` not called)."""
    from aios.harness import runtime
    from aios.mcp.client import call_mcp_tool
    from aios.mcp.pool import McpSessionPool

    pool = McpSessionPool()
    acquired = False

    async def _acquire(*_a: Any, **_k: Any) -> Any:
        nonlocal acquired
        acquired = True
        raise AssertionError("acquire must not run while the breaker is open")

    monkeypatch.setattr(pool, "acquire", _acquire)
    monkeypatch.setattr(pool, "is_unhealthy", lambda *_a, **_k: True)
    monkeypatch.setattr(runtime, "mcp_session_pool", pool)

    result = await call_mcp_tool("https://m.example/", "v", {}, "do_thing", {})
    assert result["code"] == "transport_error"
    assert acquired is False
