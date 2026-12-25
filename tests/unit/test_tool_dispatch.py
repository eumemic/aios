"""Unit tests for the model-path tool dispatch: the ``validate_arguments`` helper and
the ``_classify_tool_error`` eviction policy.

``validate_arguments`` converts JSON Schema failures into a model-readable error string
that lists every problem at once. ``_classify_tool_error`` decides whether a handler
exception is an expected model-visible refusal (clean ``is_error`` result, no eviction)
or a genuine failure (also evicts the sandbox).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock

import pytest

from aios.db import queries
from aios.errors import (
    AiosError,
    ConflictError,
    CryptoDecryptError,
    ForbiddenError,
    NotFoundError,
    OAuthReauthRequiredError,
    RateLimitedError,
    ValidationError,
)
from aios.harness import runtime, tool_dispatch
from aios.harness.tool_dispatch import (
    _classify_tool_error,
    _tool_lifecycle,
    _unoffered_tool_message,
    reject_unoffered_tool_calls,
)
from aios.models.sessions import Err
from aios.services import sessions as sessions_service
from aios.tools.bash import BashArgumentError
from aios.tools.invoke import ToolBail, validate_arguments

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "channel_id": {"type": ["string", "null"]},
    },
    "required": ["channel_id"],
    "additionalProperties": False,
}


class TestValidateArguments:
    def test_valid_arguments_return_none(self) -> None:
        assert validate_arguments({"channel_id": "signal/a/b"}, _SCHEMA) is None
        assert validate_arguments({"channel_id": None}, _SCHEMA) is None

    def test_missing_required_key_is_reported(self) -> None:
        err = validate_arguments({}, _SCHEMA)
        assert err is not None
        assert "'channel_id' is a required property" in err

    def test_unexpected_property_is_reported(self) -> None:
        """The common weak-model failure mode: wrong param name.  The
        extra-property error must surface so the model can correct it.
        """
        err = validate_arguments({"target": "signal/a/b"}, _SCHEMA)
        assert err is not None
        assert "'target' was unexpected" in err

    def test_wrong_type_is_reported(self) -> None:
        """#1769 spec v2: no instance echo — the diagnosis is expected-vs-got
        JSON type names, not a repr of the sent value."""
        err = validate_arguments({"channel_id": 42}, _SCHEMA)
        assert err is not None
        assert "expected string or null, got integer" in err

    def test_multi_error_accumulation(self) -> None:
        """Missing required + extra property → BOTH surface in a single
        error.  Model sees every issue at once; one retry fixes all.
        """
        err = validate_arguments({"target": "x"}, _SCHEMA)
        assert err is not None
        assert "'channel_id' is a required property" in err
        assert "'target' was unexpected" in err

    def test_arguments_not_echoed(self) -> None:
        """#1769: the shared no-echo formatter never dumps the full sent
        arguments — only per-error expected/got lines plus the schema."""
        err = validate_arguments({"target": "oops"}, _SCHEMA)
        assert err is not None
        assert '"target": "oops"' not in err
        assert "'channel_id' is a required property" in err
        assert "'target' was unexpected" in err

    def test_error_ends_with_hint_to_consult_schema(self) -> None:
        """Closing guidance points the model back at the tool's
        declared ``parameters`` — its authoritative reference."""
        err = validate_arguments({"target": "x"}, _SCHEMA)
        assert err is not None
        assert "parameters" in err.lower()

    def test_permissive_schema_allows_anything(self) -> None:
        """A schema with no constraints (no required, no additionalProps
        false) accepts arbitrary payloads — validation is opt-in per
        tool."""
        loose: dict[str, Any] = {"type": "object"}
        assert validate_arguments({"anything": "goes"}, loose) is None
        assert validate_arguments({}, loose) is None


class _InternalAiosError(AiosError):
    error_type = "internal_thing"
    status_code = 500


class TestClassifyToolError:
    @pytest.mark.parametrize(
        ("err", "evict", "message", "detail"),
        [
            # Expected, model-visible refusals — never evict the sandbox. The headline
            # fix: a 400 *ArgumentError (BashArgumentError) is a clean refusal now,
            # where it used to evict the container along with every other AiosError.
            (ToolBail("bad args"), False, "bad args", {}),
            # #1680: a ToolBail's structured detail rides the third tuple slot so the
            # single writer can merge it into the {"error": msg} content (edit/write's
            # {path, matches} context).
            (
                ToolBail("no match", detail={"path": "/p", "matches": 3}),
                False,
                "no match",
                {"path": "/p", "matches": 3},
            ),
            (
                BashArgumentError("command must be non-empty"),
                False,
                "command must be non-empty",
                {},
            ),
            (ForbiddenError("denied", detail={"x": 1}), False, 'denied ({"x": 1})', {}),
            (NotFoundError("no such workflow"), False, "no such workflow", {}),
            (ConflictError("stale version"), False, "stale version", {}),
            (RateLimitedError("slow down"), False, "slow down", {}),
            (ValidationError("bad field"), False, "bad field", {}),
            # #192: OAuthReauthRequiredError is a 502 (server-class) AiosError like its
            # OAuthRefreshError parent — deliberately NOT reclassified as client-class.
            # It stays non-evicting here only because the MCP dispatch path passes no
            # on_exception (see TestToolLifecycleEviction below) — the classifier itself
            # still calls this a "genuine failure" (evict=True), consistent with the
            # http_request built-in path, where a dead credential DOES evict.
            (
                OAuthReauthRequiredError("refresh token is no longer valid"),
                True,
                "refresh token is no longer valid",
                {},
            ),
            # Genuine failures — also evict the sandbox.
            (_InternalAiosError("internal boom"), True, "internal boom", {}),
            # A 5xx WITH detail still gets the json-suffixed message (the detail-format
            # branch is independent of the evict decision). An AiosError folds its own
            # detail into the message, so the third slot stays empty.
            (_InternalAiosError("boom", detail={"k": 2}), True, 'boom ({"k": 2})', {}),
            (CryptoDecryptError("decrypt failed"), True, "decrypt failed", {}),
            (ValueError("oops"), True, "ValueError: oops", {}),
            (RuntimeError("kaboom"), True, "RuntimeError: kaboom", {}),
        ],
    )
    def test_classification(
        self, err: BaseException, evict: bool, message: str, detail: dict[str, Any]
    ) -> None:
        assert _classify_tool_error(err) == (evict, message, detail)


class TestToolLifecycleEviction:
    """End-to-end: the classifier wired into ``_tool_lifecycle`` — a refusal appends a
    clean is_error result without evicting; a genuine failure also evicts."""

    @staticmethod
    async def _drive(monkeypatch: Any, err: BaseException) -> tuple[list[str], Any]:
        """Run a handler that raises ``err`` through the lifecycle; the DB writes are
        stubbed. Returns ``(evict_calls, append_result_mock)``."""
        monkeypatch.setattr(
            sessions_service,
            "append_event",
            AsyncMock(return_value=MagicMock(id="span_1")),
        )
        append_result = AsyncMock()
        monkeypatch.setattr(tool_dispatch, "_append_tool_result", append_result)
        monkeypatch.setattr(tool_dispatch, "_trigger_sweep", AsyncMock())

        evicted: list[str] = []
        call: dict[str, Any] = {"id": "tc_1", "function": {"name": "demo", "arguments": "{}"}}
        async with _tool_lifecycle(
            MagicMock(),
            "ses_1",
            call,
            account_id="acc_1",
            log_prefix="tool",
            on_exception=evicted.append,
        ):
            raise err
        return evicted, append_result  # type: ignore[unreachable]

    async def test_client_error_refusal_does_not_evict(self, monkeypatch: Any) -> None:
        evicted, append_result = await self._drive(
            monkeypatch, ForbiddenError("denied", detail={"x": 1})
        )
        assert evicted == []  # a 4xx refusal must NOT evict the sandbox
        assert append_result.await_count == 1  # but still appends a model-visible result
        assert append_result.await_args.kwargs["error"] == 'denied ({"x": 1})'

    async def test_toolbail_does_not_evict(self, monkeypatch: Any) -> None:
        evicted, append_result = await self._drive(monkeypatch, ToolBail("bad json"))
        assert evicted == []
        assert append_result.await_args.kwargs["error"] == "bad json"

    async def test_toolbail_detail_flows_to_the_single_writer(self, monkeypatch: Any) -> None:
        # #1680: a migrated handler's structured context (edit/write's {path, matches})
        # rides ToolBail.detail through the lifecycle into _append_tool_result, which
        # merges it into the {"error": msg} event content.
        evicted, append_result = await self._drive(
            monkeypatch, ToolBail("no match", detail={"path": "/p", "matches": 3})
        )
        assert evicted == []
        assert append_result.await_args.kwargs["error"] == "no match"
        assert append_result.await_args.kwargs["detail"] == {"path": "/p", "matches": 3}

    async def test_server_error_evicts(self, monkeypatch: Any) -> None:
        evicted, append_result = await self._drive(monkeypatch, CryptoDecryptError("boom"))
        assert evicted == ["ses_1"]  # a 5xx is a genuine failure → evict
        assert append_result.await_count == 1

    async def test_unexpected_exception_evicts(self, monkeypatch: Any) -> None:
        evicted, append_result = await self._drive(monkeypatch, ValueError("oops"))
        assert evicted == ["ses_1"]
        assert append_result.await_args.kwargs["error"] == "ValueError: oops"


class TestUnofferedToolMessage:
    """The #1773 defect-2 rejection wording: short + imperative, names the
    currently-offered tools."""

    def test_names_the_call_and_the_offered_set(self) -> None:
        msg = _unoffered_tool_message("return", ["bash", "read"])
        assert "return" in msg
        assert "not offered" in msg
        assert "bash" in msg and "read" in msg
        assert "do not call it" in msg

    def test_empty_offered_set_is_worded_clearly(self) -> None:
        msg = _unoffered_tool_message("return", [])
        assert "return" in msg
        assert "none offered right now" in msg


class TestAgentToolExposureEnforcement:
    def test_non_exposed_registered_builtin_is_refused(self) -> None:
        """The model-path authority check must deny registry membership without exposure."""
        with pytest.raises(ToolBail, match="not exposed on this agent_tool surface"):
            tool_dispatch.enforce_agent_tool_exposure("trigger_list", frozenset())

    def test_exposed_builtin_is_admitted(self) -> None:
        tool_dispatch.enforce_agent_tool_exposure("trigger_list", frozenset({"trigger_list"}))


class TestRejectUnofferedToolCalls:
    """``reject_unoffered_tool_calls`` — the #1773 defect-2 harness invariant: a call
    naming a tool absent from the step's frozen offered set is rejected through the
    exact same lifecycle bracket a real dispatch uses (span pair, dedup-guarded
    ``is_error=True`` result, tail sweep) — it just never reaches a handler.
    """

    async def _drive(
        self,
        monkeypatch: Any,
        tool_calls: list[dict[str, Any]],
        offered_names: list[str],
        *,
        closed: tuple[Any, Any] | None = None,
        get_closed_request: AsyncMock | None = None,
    ) -> Any:
        monkeypatch.setattr(
            sessions_service,
            "append_event",
            AsyncMock(return_value=MagicMock(id="span_1")),
        )
        append_result = AsyncMock()
        monkeypatch.setattr(tool_dispatch, "_append_tool_result", append_result)
        monkeypatch.setattr(tool_dispatch, "_trigger_sweep", AsyncMock())
        from aios.harness.inflight_tool_registry import InflightToolRegistry

        monkeypatch.setattr(runtime, "require_inflight_tool_registry", InflightToolRegistry)

        # A de-offered `return`/`error` classifies by DURABLE request state (#1789),
        # exactly like the return/error handler: it resolves the request_id via
        # ``get_closed_request`` over a pooled connection. Mock both so the rejection
        # path can distinguish a genuinely-closed request (``closed`` is a tuple) from a
        # session that never owned one (``closed=None`` → the generic rejection).
        conn = MagicMock()
        acquire = MagicMock()
        acquire.__aenter__ = AsyncMock(return_value=conn)
        acquire.__aexit__ = AsyncMock(return_value=False)
        pool = MagicMock()
        pool.acquire = MagicMock(return_value=acquire)
        monkeypatch.setattr(runtime, "require_pool", lambda: pool)
        gcr = (
            get_closed_request if get_closed_request is not None else AsyncMock(return_value=closed)
        )
        monkeypatch.setattr(queries, "get_closed_request", gcr)

        reject_unoffered_tool_calls(
            MagicMock(),
            "ses_1",
            tool_calls,
            offered_names=offered_names,
            account_id="acc_1",
        )
        # The tasks are launched fire-and-forget; give the loop a beat to run them.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return append_result

    async def test_closed_control_call_gets_terminal_stop_message(self, monkeypatch: Any) -> None:
        # A de-offered `return` answering a GENUINELY-CLOSED request (durable state
        # resolves a real closed request) → defect-1's eval-validated terminal stop.
        call = {
            "id": "tc_1",
            "function": {"name": "return", "arguments": '{"request_id": "req_1", "value": 1}'},
        }
        closed = (Err(error={"kind": "timeout"}), datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC))
        append_result = await self._drive(monkeypatch, [call], ["bash", "read"], closed=closed)
        assert append_result.await_count == 1
        args = append_result.await_args.args
        kwargs = append_result.await_args.kwargs
        assert args[1] == "ses_1"  # session_id
        assert args[3] == "return"  # tool name
        error = kwargs["error"]
        assert "already answered" in error
        assert "end your turn" in error
        assert "deadline timeout" in error  # the eval-validated handler wording, verbatim
        assert "tool not offered" not in error

    async def test_hallucinated_control_name_without_closed_request_gets_generic(
        self, monkeypatch: Any
    ) -> None:
        """#1789 regression: the state-classification the seat gate demanded.

        A session that never owned a request can also hallucinate the literal name
        ``return``/``error`` — those names are unoffered for it too. With no closed
        request resolving (``get_closed_request`` → ``None``), it must get the GENERIC
        unoffered rejection, NOT the factual falsehood ``this request was already
        answered``. The pre-fix name-only branch failed exactly here.
        """
        call = {
            "id": "tc_1",
            "function": {"name": "return", "arguments": '{"request_id": "req_ghost", "value": 1}'},
        }
        append_result = await self._drive(monkeypatch, [call], ["bash", "read"], closed=None)
        error = append_result.await_args.kwargs["error"]
        assert "tool not offered" in error
        assert "return" in error
        assert "bash" in error and "read" in error
        assert "already answered" not in error
        assert "end your turn" not in error

    async def test_de_offered_error_name_with_no_request_id_gets_generic(
        self, monkeypatch: Any
    ) -> None:
        # Pure name hallucination with no request_id at all — resolved to the generic
        # rejection (never the closed-request lie), and without even a state lookup.
        call = {"id": "tc_1", "function": {"name": "error", "arguments": "{}"}}
        gcr = AsyncMock(return_value=None)
        append_result = await self._drive(monkeypatch, [call], ["bash"], get_closed_request=gcr)
        error = append_result.await_args.kwargs["error"]
        assert "tool not offered" in error
        assert "error" in error
        assert "already answered" not in error
        # No request_id → short-circuits before the DB read: get_closed_request is
        # never called (the whole point — no state lookup for a nameless hallucination).
        gcr.assert_not_called()

    async def test_hallucinated_name_keeps_generic_unoffered_message(
        self, monkeypatch: Any
    ) -> None:
        call = {"id": "tc_1", "function": {"name": "hallucinated", "arguments": "{}"}}
        append_result = await self._drive(monkeypatch, [call], ["bash", "read"])
        error = append_result.await_args.kwargs["error"]
        assert "tool not offered" in error
        assert "hallucinated" in error
        assert "bash" in error and "read" in error
        assert "end your turn" not in error

    async def test_never_reaches_a_handler(self, monkeypatch: Any) -> None:
        """The tool's own handler must not run — only the rejection path does."""
        call = {"id": "tc_1", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
        invoke_builtin = AsyncMock(return_value=MagicMock())
        monkeypatch.setattr(tool_dispatch, "invoke_builtin", invoke_builtin)
        await self._drive(monkeypatch, [call], ["read"])
        invoke_builtin.assert_not_called()

    async def test_empty_surface_denies_registered_metadata_builtin(self, monkeypatch: Any) -> None:
        """Regression for #1683: registry membership is not dispatch authority.

        A model-emitted call to a known metadata reader must not reach
        ``invoke_builtin`` when the frozen session surface offered no tools.
        """
        call = {"id": "tc_1", "function": {"name": "trigger_list", "arguments": "{}"}}
        invoke_builtin = AsyncMock(return_value=MagicMock())
        monkeypatch.setattr(tool_dispatch, "invoke_builtin", invoke_builtin)

        append_result = await self._drive(monkeypatch, [call], [])

        invoke_builtin.assert_not_called()
        error = append_result.await_args.kwargs["error"]
        assert "trigger_list" in error
        assert "none offered right now" in error

    async def test_per_call_granularity(self, monkeypatch: Any) -> None:
        """Only the unoffered calls in the batch are rejected — each independently."""
        calls = [
            {"id": "tc_1", "function": {"name": "return", "arguments": "{}"}},
            {"id": "tc_2", "function": {"name": "error", "arguments": "{}"}},
        ]
        append_result = await self._drive(monkeypatch, calls, [])
        assert append_result.await_count == 2
        names = {c.args[3] for c in append_result.await_args_list}
        assert names == {"return", "error"}


class TestCancelDuringStartSpan:
    """A (single) cancel landing on the ``tool_execute_start`` append — which happens inside
    ``__aenter__``, before the main try/finally (the pg-notify interrupt listener and a
    graceful drain both deliver one) — must still resolve the call in-task:
    a clean ``cancelled`` result + a tail sweep, with the body never running. Without the
    targeted handler the task would escape with no result and no sweep, stranding the call
    until the ≤30s ghost sweep and then misclassifying it as 'may have completed'. (A *second*
    cancel interrupting the cleanup awaits falls back to that ghost sweep — same exposure as
    the in-body cancel handler — so it is the documented backstop, not pinned here.)"""

    async def test_cancel_during_start_span_appends_cancelled_and_sweeps(
        self, monkeypatch: Any
    ) -> None:
        span_committed = asyncio.Event()
        release = asyncio.Event()

        async def fake_append_event(
            _pool: Any, _session_id: str, _kind: str, data: dict[str, Any], **_kw: Any
        ) -> Any:
            # Model the start-span write: signal it committed server-side, then hold the
            # client await open (suspended, cancellable) so the cancel lands right here.
            if data.get("event") == "tool_execute_start":
                span_committed.set()
                await release.wait()
            return MagicMock(id="span_1")

        monkeypatch.setattr(sessions_service, "append_event", fake_append_event)
        append_result: Any = AsyncMock()
        trigger_sweep = AsyncMock()
        monkeypatch.setattr(tool_dispatch, "_append_tool_result", append_result)
        monkeypatch.setattr(tool_dispatch, "_trigger_sweep", trigger_sweep)

        body_ran = asyncio.Event()
        call: dict[str, Any] = {"id": "tc_1", "function": {"name": "demo", "arguments": "{}"}}

        async def driver() -> None:
            async with _tool_lifecycle(
                MagicMock(), "ses_1", call, account_id="acc_1", log_prefix="tool"
            ):
                body_ran.set()  # must NOT happen — the cancel struck during the start span

        task = asyncio.create_task(driver())
        await span_committed.wait()  # span "committed"; the lifecycle is suspended on it
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert not body_ran.is_set()  # the body provably never ran
        assert append_result.await_count == 1  # resolved in-task, not left to the sweep
        assert append_result.await_args.kwargs["error"] == "cancelled"
        assert trigger_sweep.await_count == 1  # tail sweep fired so the step wakes now

    async def test_cancel_during_start_span_drops_archived_sweep_tail_and_reraises_cancel(
        self, monkeypatch: Any
    ) -> None:
        # The archive-fence twin of the above, on the path the ``TestArchiveFenceRace`` cancel
        # test cannot reach: the cancel struck the ``tool_execute_start`` append (inside
        # ``__aenter__``), so this arm owns its OWN tail sweep — OUTSIDE the body try/finally
        # that fences the normal-path tails. Model "archival winning BEFORE the sweep tail":
        # the fenced cancelled-result append lands (session still live at that instant), THEN
        # Phase B archives, so the tail sweep's ``sweep_start`` append hits the archived fence
        # (``NotFoundError``). The fence MUST be a clean drop — the ``CancelledError`` still
        # propagates and is never replaced by the sweep's ``NotFoundError``.
        #
        # Fail-before / pass-after: with the pre-fix unfenced ``await _trigger_sweep(...)`` tail
        # the sweep's ``NotFoundError`` propagated in place of the cancel and this
        # ``pytest.raises(asyncio.CancelledError)`` failed (it saw ``NotFoundError``).
        span_committed = asyncio.Event()
        release = asyncio.Event()

        async def fake_append_event(
            _pool: Any, _session_id: str, _kind: str, data: dict[str, Any], **_kw: Any
        ) -> Any:
            if data.get("event") == "tool_execute_start":
                span_committed.set()
                await release.wait()  # hold the client await open so the cancel lands here
            return MagicMock(id="span_1")

        monkeypatch.setattr(sessions_service, "append_event", fake_append_event)
        # The fenced cancelled-result append succeeds (archival has not yet won at this point).
        append_result = AsyncMock()
        monkeypatch.setattr(tool_dispatch, "_append_tool_result", append_result)
        # ...then archival wins: the tail sweep races the flip and hits the archived fence.
        trigger_sweep = AsyncMock(side_effect=NotFoundError("archived fence"))
        monkeypatch.setattr(tool_dispatch, "_trigger_sweep", trigger_sweep)
        # The session is archived, so the fence resolves to a clean drop (not a live 404).
        monkeypatch.setattr(
            sessions_service, "load_live_session_account_id", AsyncMock(return_value=None)
        )

        body_ran = asyncio.Event()
        call: dict[str, Any] = {"id": "tc_1", "function": {"name": "demo", "arguments": "{}"}}

        async def driver() -> None:
            async with _tool_lifecycle(
                MagicMock(), "ses_1", call, account_id="acc_1", log_prefix="tool"
            ):
                body_ran.set()  # must NOT happen — the cancel struck during the start span

        task = asyncio.create_task(driver())
        await span_committed.wait()  # span "committed"; the lifecycle is suspended on it
        task.cancel()
        with pytest.raises(asyncio.CancelledError):  # the cancel propagates, NOT the fence
            await task

        assert not body_ran.is_set()  # the body provably never ran
        assert append_result.await_count == 1  # cancelled-result append attempted (fenced)
        assert trigger_sweep.await_count == 1  # tail sweep fired and hit the archived fence


class TestArchiveFenceRace:
    """Edge-owned-lifetime P1 (#1823 C2): once Phase B archives the session, ANY result
    append in the lifecycle's error/cancel/notfound handlers hits the archived fence and
    ``append_event`` raises ``NotFoundError``. That fence is a CLEAN DROP (the work is gone
    because the session is gone), NOT an error to escape.

    Before the consolidated fence, only a ``NotFoundError`` from the yielded tool *body*
    entered the liveness arm; a fence hit by the CANCEL append, the GENERIC-exception
    append, or the notfound-arm's own replacement append (a TOCTOU: live at the check,
    archived before the append) escaped instead. Every handler append now routes through
    ``_append_result_fenced``, so the class is closed — while a real live-session
    ``NotFoundError`` still propagates, and cancellation is never swallowed."""

    @staticmethod
    def _stub(monkeypatch: Any, *, append_raises: BaseException, live_account: Any) -> AsyncMock:
        """Stub the lifecycle's DB touchpoints. ``append_tool_result`` raises
        ``append_raises`` (the archived fence, or a live-session 404).
        ``load_live_session_account_id`` returns ``live_account`` — ``None`` models an
        archived session (clean drop), a truthy id a still-live one (real error), and a
        list is a per-call sequence (the notfound-arm TOCTOU: live at the check, archived
        before the replacement append). Returns the ``_append_tool_result`` mock."""
        monkeypatch.setattr(
            sessions_service, "append_event", AsyncMock(return_value=MagicMock(id="span_1"))
        )
        append_result = AsyncMock(side_effect=append_raises)
        monkeypatch.setattr(tool_dispatch, "_append_tool_result", append_result)
        monkeypatch.setattr(tool_dispatch, "_trigger_sweep", AsyncMock())
        live = (
            AsyncMock(side_effect=live_account)
            if isinstance(live_account, list)
            else AsyncMock(return_value=live_account)
        )
        monkeypatch.setattr(sessions_service, "load_live_session_account_id", live)
        return append_result

    _CALL: ClassVar[dict[str, Any]] = {
        "id": "tc_1",
        "function": {"name": "demo", "arguments": "{}"},
    }

    async def test_generic_exception_after_archive_is_clean_drop(self, monkeypatch: Any) -> None:
        # A handler-failure (generic Exception arm) append racing the flip: the archived
        # fence must produce a clean drop, NOT an escaping NotFoundError.
        append_result = self._stub(
            monkeypatch, append_raises=NotFoundError("archived fence"), live_account=None
        )
        async with _tool_lifecycle(
            MagicMock(), "ses_1", self._CALL, account_id="acc_1", log_prefix="tool"
        ):
            raise ValueError("handler boom")
        # mypy can't see the lifecycle SUPPRESSES the handled exception (the fence drop) —
        # the assert is reached at runtime.
        assert append_result.await_count == 1  # type: ignore[unreachable]  # append attempted, then dropped

    async def test_cancel_after_archive_drops_append_but_reraises_cancel(
        self, monkeypatch: Any
    ) -> None:
        # A cancel landing after archival: the append's archived-fence NotFoundError is
        # dropped, but the CancelledError itself is NEVER swallowed — it re-raises.
        append_result = self._stub(
            monkeypatch, append_raises=NotFoundError("archived fence"), live_account=None
        )
        with pytest.raises(asyncio.CancelledError):
            async with _tool_lifecycle(
                MagicMock(), "ses_1", self._CALL, account_id="acc_1", log_prefix="tool"
            ):
                raise asyncio.CancelledError()
        assert append_result.await_count == 1  # cancelled-result append attempted, then dropped

    async def test_notfound_arm_toctou_flip_is_clean_drop(self, monkeypatch: Any) -> None:
        # The explicit NotFoundError arm sees the session LIVE, then archival wins before
        # its replacement error append — that append's fence must drop cleanly, not escape.
        self._stub(
            monkeypatch,
            append_raises=NotFoundError("archived fence"),
            live_account=["acc_1", None],  # live at the arm's check, archived at the re-check
        )
        async with _tool_lifecycle(
            MagicMock(), "ses_1", self._CALL, account_id="acc_1", log_prefix="tool"
        ):
            raise NotFoundError("no such workflow")
        # reaching here == no escaping NotFoundError

    async def test_live_session_notfound_still_propagates(self, monkeypatch: Any) -> None:
        # The other half of the invariant: a NotFoundError from a STILL-LIVE session is a
        # real error — the fence must NOT swallow it (guards against an over-broad fix).
        self._stub(monkeypatch, append_raises=NotFoundError("real 404"), live_account="acc_1")
        with pytest.raises(NotFoundError):
            async with _tool_lifecycle(
                MagicMock(), "ses_1", self._CALL, account_id="acc_1", log_prefix="tool"
            ):
                raise ValueError("handler boom")


class TestParentChannelThreading:
    """The hot builtin dispatch path threads the parent assistant's focal
    stamp (``parent_focal_at_arrival``) into the tool-result append, so
    ``append_event`` never re-derives the channel under the row lock (#862).
    The error/cancel path omits it (default ``...`` sentinel → pre-tx lookup).
    """

    @staticmethod
    def _stub_lifecycle_deps(monkeypatch: Any) -> None:
        monkeypatch.setattr(
            sessions_service,
            "append_event",
            AsyncMock(return_value=MagicMock(id="span_1")),
        )
        monkeypatch.setattr(tool_dispatch, "_trigger_sweep", AsyncMock())
        # The dispatch preamble (#1903) parses/looks-up/validates before the
        # handler; these tests use synthetic tool names, so stub it to a
        # no-op admit. Individual tests re-override to exercise refusal.
        monkeypatch.setattr(tool_dispatch, "prepare_builtin", lambda *_a: {})

    async def test_quota_refusal_never_invokes_tool_and_is_model_visible(
        self, monkeypatch: Any
    ) -> None:
        from aios.services.outbound_tool_quota import QuotaAdmission

        self._stub_lifecycle_deps(monkeypatch)
        invoke = AsyncMock()
        append_error = AsyncMock()
        monkeypatch.setattr(tool_dispatch, "invoke_builtin", invoke)
        monkeypatch.setattr(tool_dispatch, "_append_tool_result", append_error)
        monkeypatch.setattr(tool_dispatch, "prepare_builtin", lambda *_a: {})
        monkeypatch.setattr(
            "aios.services.outbound_tool_quota.reserve_outbound_tool_quota",
            AsyncMock(
                return_value=QuotaAdmission(
                    refusal="quota_exceeded: telegram_send 100/100 per hour"
                )
            ),
        )

        call: dict[str, Any] = {
            "id": "tc_1",
            "function": {"name": "telegram_send", "arguments": "{}"},
        }
        await tool_dispatch._execute_tool_async(
            MagicMock(),
            "ses_1",
            call,
            account_id="acc_1",
            exposed_names=frozenset({call["function"]["name"]}),
        )

        invoke.assert_not_awaited()
        assert append_error.await_args is not None
        assert append_error.await_args.kwargs["error"] == (
            "quota_exceeded: telegram_send 100/100 per hour"
        )

    async def test_prepare_refusal_precedes_quota_admission(self, monkeypatch: Any) -> None:
        """A call that would refuse anyway (bad args / unknown tool / schema
        mismatch) is bailed BEFORE quota admission — it must consume no
        outbound dispatch capacity (#1903)."""
        from aios.tools.invoke import ToolBail

        self._stub_lifecycle_deps(monkeypatch)
        invoke = AsyncMock()
        append_error = AsyncMock()
        reserve = AsyncMock()
        monkeypatch.setattr(tool_dispatch, "invoke_builtin", invoke)
        monkeypatch.setattr(tool_dispatch, "_append_tool_result", append_error)

        def _bail(*_a: Any) -> None:
            raise ToolBail("arguments were not valid JSON")

        monkeypatch.setattr(tool_dispatch, "prepare_builtin", _bail)
        monkeypatch.setattr(
            "aios.services.outbound_tool_quota.reserve_outbound_tool_quota", reserve
        )

        call: dict[str, Any] = {
            "id": "tc_1",
            "function": {"name": "telegram_send", "arguments": "not json"},
        }
        await tool_dispatch._execute_tool_async(
            MagicMock(),
            "ses_1",
            call,
            account_id="acc_1",
            exposed_names=frozenset({call["function"]["name"]}),
        )

        reserve.assert_not_awaited()
        invoke.assert_not_awaited()
        append_call = append_error.await_args
        assert append_call is not None
        assert append_call.kwargs["error"] == "arguments were not valid JSON"

    async def test_admission_store_failure_fails_closed_as_tool_error(
        self, monkeypatch: Any
    ) -> None:
        """A DB failure inside quota admission lands in the lifecycle's
        generic-exception arm: the call resolves with a typed model-visible
        error result, never an unresolved call, and the tool never runs."""
        self._stub_lifecycle_deps(monkeypatch)
        invoke = AsyncMock()
        append_error = AsyncMock()
        monkeypatch.setattr(tool_dispatch, "invoke_builtin", invoke)
        monkeypatch.setattr(tool_dispatch, "_append_tool_result", append_error)
        monkeypatch.setattr(tool_dispatch, "prepare_builtin", lambda *_a: {})
        monkeypatch.setattr(tool_dispatch, "_evict_session_container", lambda _s: None)
        monkeypatch.setattr(
            "aios.services.outbound_tool_quota.reserve_outbound_tool_quota",
            AsyncMock(side_effect=RuntimeError("admission store down")),
        )

        call: dict[str, Any] = {
            "id": "tc_1",
            "function": {"name": "telegram_send", "arguments": "{}"},
        }
        await tool_dispatch._execute_tool_async(
            MagicMock(),
            "ses_1",
            call,
            account_id="acc_1",
            exposed_names=frozenset({call["function"]["name"]}),
        )

        invoke.assert_not_awaited()
        append_call = append_error.await_args
        assert append_call is not None
        assert "admission store down" in append_call.kwargs["error"]

    async def test_admitted_dispatch_marks_reservation_completed(self, monkeypatch: Any) -> None:
        from aios.services.outbound_tool_quota import QuotaAdmission
        from aios.tools.registry import ToolResult

        self._stub_lifecycle_deps(monkeypatch)
        monkeypatch.setattr(
            tool_dispatch, "invoke_builtin", AsyncMock(return_value=ToolResult(content="ok"))
        )
        monkeypatch.setattr(tool_dispatch, "prepare_builtin", lambda *_a: {})
        monkeypatch.setattr(tool_dispatch, "_append_tool_result_event", AsyncMock())
        mark = AsyncMock()
        monkeypatch.setattr(
            "aios.services.outbound_tool_quota.reserve_outbound_tool_quota",
            AsyncMock(return_value=QuotaAdmission(reservation_id="res_1")),
        )
        monkeypatch.setattr(
            "aios.services.outbound_tool_quota.mark_outbound_dispatch_completed", mark
        )

        call: dict[str, Any] = {
            "id": "tc_1",
            "function": {"name": "telegram_send", "arguments": "{}"},
        }
        await tool_dispatch._execute_tool_async(
            MagicMock(),
            "ses_1",
            call,
            account_id="acc_1",
            exposed_names=frozenset({call["function"]["name"]}),
        )

        mark.assert_awaited_once()
        mark_call = mark.await_args
        assert mark_call is not None
        assert mark_call.args[1] == "res_1"

    async def test_execute_tool_async_threads_parent_channel(self, monkeypatch: Any) -> None:
        from aios.tools.registry import ToolResult

        self._stub_lifecycle_deps(monkeypatch)
        monkeypatch.setattr(
            tool_dispatch,
            "invoke_builtin",
            AsyncMock(return_value=ToolResult(content="ok")),
        )
        append_event_ev: Any = AsyncMock()
        monkeypatch.setattr(tool_dispatch, "_append_tool_result_event", append_event_ev)

        call: dict[str, Any] = {"id": "tc_1", "function": {"name": "demo", "arguments": "{}"}}
        await tool_dispatch._execute_tool_async(
            MagicMock(),
            "ses_1",
            call,
            account_id="acc_1",
            exposed_names=frozenset({call["function"]["name"]}),
            parent_focal_at_arrival="tg:42",
        )
        assert append_event_ev.await_count == 1
        assert append_event_ev.await_args.kwargs["tool_parent_channel"] == "tg:42"

    async def test_execute_tool_async_threads_none_stamp(self, monkeypatch: Any) -> None:
        from aios.tools.registry import ToolResult

        self._stub_lifecycle_deps(monkeypatch)
        monkeypatch.setattr(
            tool_dispatch,
            "invoke_builtin",
            AsyncMock(return_value=ToolResult(content="ok")),
        )
        append_event_ev: Any = AsyncMock()
        monkeypatch.setattr(tool_dispatch, "_append_tool_result_event", append_event_ev)

        call: dict[str, Any] = {"id": "tc_1", "function": {"name": "demo", "arguments": "{}"}}
        # A non-connector parent stamps focal None — the hot path must still
        # PASS it (None), not fall through to the lookup default.
        await tool_dispatch._execute_tool_async(
            MagicMock(),
            "ses_1",
            call,
            account_id="acc_1",
            exposed_names=frozenset({call["function"]["name"]}),
            parent_focal_at_arrival=None,
        )
        assert append_event_ev.await_args.kwargs["tool_parent_channel"] is None

    async def test_error_path_omits_parent_channel(self, monkeypatch: Any) -> None:
        """A handler raising routes through ``_append_tool_result`` (the
        error/cancel append), which does NOT pass ``tool_parent_channel`` —
        so ``_append_tool_result_event`` keeps the default ``...`` and
        ``append_event`` falls back to the pre-tx parent lookup."""
        self._stub_lifecycle_deps(monkeypatch)
        monkeypatch.setattr(
            tool_dispatch,
            "invoke_builtin",
            AsyncMock(side_effect=ValueError("boom")),
        )
        append_event_ev: Any = AsyncMock()
        monkeypatch.setattr(tool_dispatch, "_append_tool_result_event", append_event_ev)
        monkeypatch.setattr(tool_dispatch, "_evict_session_container", lambda _s: None)

        call: dict[str, Any] = {"id": "tc_1", "function": {"name": "demo", "arguments": "{}"}}
        await tool_dispatch._execute_tool_async(
            MagicMock(),
            "ses_1",
            call,
            account_id="acc_1",
            exposed_names=frozenset({call["function"]["name"]}),
            parent_focal_at_arrival="tg:42",
        )
        assert append_event_ev.await_count == 1
        assert "tool_parent_channel" not in append_event_ev.await_args.kwargs

    async def test_append_tool_result_event_forwards_precomputed_channel(
        self, monkeypatch: Any
    ) -> None:
        """Hot path (#991): ``_append_tool_result_event`` resolves the precompute
        OUTSIDE the lock and forwards it as ``precomputed=`` to
        ``queries.append_event``.  A supplied ``tool_parent_channel`` flows
        through as ``resolved_tool_channel`` with NO DB lookup."""
        from aios.db import queries

        captured: dict[str, Any] = {}

        async def _fake_append_event(conn: Any, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return MagicMock()

        monkeypatch.setattr(queries, "append_event", _fake_append_event)
        monkeypatch.setattr(
            queries,
            "find_tool_result_event",
            AsyncMock(return_value=None),
        )

        conn = MagicMock()
        conn.execute = AsyncMock()
        tx = MagicMock()
        tx.__aenter__ = AsyncMock(return_value=None)
        tx.__aexit__ = AsyncMock(return_value=None)
        conn.transaction = MagicMock(return_value=tx)
        acquire = MagicMock()
        acquire.__aenter__ = AsyncMock(return_value=conn)
        acquire.__aexit__ = AsyncMock(return_value=None)
        pool = MagicMock()
        pool.acquire = MagicMock(return_value=acquire)

        await tool_dispatch._append_tool_result_event(
            pool,
            "ses_1",
            "tc_1",
            {"role": "tool", "tool_call_id": "tc_1", "content": "ok"},
            account_id="acc_1",
            tool_parent_channel="tg:42",
        )
        # The hot path passes ``precomputed=`` (not ``tool_parent_channel=``);
        # its resolved channel echoes the supplied stamp with no DB round-trip.
        assert "tool_parent_channel" not in captured
        precomputed = captured["precomputed"]
        assert precomputed.resolved_tool_channel == "tg:42"
        # Ordinary tool results price identically under every baseline.  All
        # arms must be explicit and non-zero: a missing older-baseline value
        # must never silently masquerade as a zero-token append.
        assert precomputed.token_delta_v1 == precomputed.token_delta
        assert precomputed.token_delta_v2 == precomputed.token_delta
        assert precomputed.token_delta_v1 > 0


def _mock_pool_conn() -> tuple[Any, Any]:
    """Build a mock asyncpg pool whose ``acquire()`` yields a conn with a
    nesting-safe ``transaction()`` (the inner ``append_event`` SAVEPOINT and
    the outer ``_append_tool_result_event`` transaction both no-op here)."""
    conn = MagicMock()
    conn.execute = AsyncMock()
    tx = MagicMock()
    tx.__aenter__ = AsyncMock(return_value=None)
    tx.__aexit__ = AsyncMock(return_value=None)
    conn.transaction = MagicMock(return_value=tx)
    acquire = MagicMock()
    acquire.__aenter__ = AsyncMock(return_value=conn)
    acquire.__aexit__ = AsyncMock(return_value=None)
    pool = MagicMock()
    pool.acquire = MagicMock(return_value=acquire)
    return pool, conn


class TestToolResultUniqueFloor:
    """The partial UNIQUE index ``events_tool_result_idx`` (#1082) is the
    structural floor under the manual dedup: a racing committed appender that
    slips past the read-check makes ``append_event`` raise
    ``UniqueViolationError``; ``_append_tool_result_event`` must re-read, treat
    it as a dedup-skip, and apply the ``open_tool_call_count`` compensation —
    NOT propagate the raw DB error."""

    async def test_unique_violation_treated_as_dedup_skip(self, monkeypatch: Any) -> None:
        import asyncpg

        from aios.db import queries

        winner = MagicMock()
        winner.data = {"is_error": False}
        # The read-check sees nothing (the racing row committed AFTER it),
        # then the re-read after the violation finds the winning row.
        find = AsyncMock(side_effect=[None, winner])
        monkeypatch.setattr(queries, "find_tool_result_event", find)
        monkeypatch.setattr(
            queries,
            "append_event",
            AsyncMock(side_effect=asyncpg.UniqueViolationError("dup")),
        )
        # The cold path (default ``...``) precomputes off a brief pool.acquire()
        # BEFORE the lock — stub it so the mock conn needs no real query support.
        monkeypatch.setattr(
            queries,
            "precompute_event_append",
            AsyncMock(return_value=queries._PrecomputedAppend(0, None, 0, 0)),
        )
        decrement = AsyncMock()
        monkeypatch.setattr(queries, "decrement_open_tool_call_count", decrement)

        pool, _conn = _mock_pool_conn()

        # Must NOT raise — the late append no-ops.
        await tool_dispatch._append_tool_result_event(
            pool,
            "ses_1",
            "tc_1",
            {"role": "tool", "tool_call_id": "tc_1", "content": "ok"},
            account_id="acc_1",
        )
        assert find.await_count == 2  # read-check + post-violation re-read
        assert decrement.await_count == 1  # id-blind +1 compensation applied once

    async def test_read_check_hit_skips_append(self, monkeypatch: Any) -> None:
        """Fast path: when the read-check already finds the winning row, the
        append is never attempted and the compensation runs once."""
        from aios.db import queries

        winner = MagicMock()
        winner.data = {"is_error": False}
        monkeypatch.setattr(queries, "find_tool_result_event", AsyncMock(return_value=winner))
        append = AsyncMock()
        monkeypatch.setattr(queries, "append_event", append)
        monkeypatch.setattr(
            queries,
            "precompute_event_append",
            AsyncMock(return_value=queries._PrecomputedAppend(0, None, 0, 0)),
        )
        decrement = AsyncMock()
        monkeypatch.setattr(queries, "decrement_open_tool_call_count", decrement)

        pool, _conn = _mock_pool_conn()
        await tool_dispatch._append_tool_result_event(
            pool,
            "ses_1",
            "tc_1",
            {"role": "tool", "tool_call_id": "tc_1", "content": "ok"},
            account_id="acc_1",
        )
        assert append.await_count == 0
        assert decrement.await_count == 1


class TestAppendToolResultUniqueFloor:
    """``services.sessions.append_tool_result`` (#1082): a ``UniqueViolation``
    from the racing-committed-row case re-reads + re-classifies — collapsing
    into idempotent-retry (return existing) or deny-after-success
    (``ConflictError``) exactly as the read-check path does."""

    @staticmethod
    def _patch_common(monkeypatch: Any) -> None:
        from aios.db import queries

        monkeypatch.setattr(queries, "lock_active_session_for_update", AsyncMock(return_value=None))
        monkeypatch.setattr(
            queries, "lookup_tool_name_by_call_id", AsyncMock(return_value=("demo", None))
        )
        # No spill capping in unit tests: return the content unchanged with
        # no attachment record (the within-cap shape).
        from aios.sandbox.tool_result_spill import CappedToolResult

        monkeypatch.setattr(
            "aios.sandbox.tool_result_spill.cap_tool_result_content",
            AsyncMock(side_effect=lambda *a, **k: CappedToolResult(content=a[2], attachment=None)),
        )

    @staticmethod
    def _mock_conn() -> Any:
        conn = MagicMock()
        tx = MagicMock()
        tx.__aenter__ = AsyncMock(return_value=None)
        tx.__aexit__ = AsyncMock(return_value=None)
        conn.transaction = MagicMock(return_value=tx)
        return conn

    async def test_unique_violation_matching_intent_returns_existing(
        self, monkeypatch: Any
    ) -> None:
        import asyncpg

        from aios.db import queries
        from aios.models.events import Event

        self._patch_common(monkeypatch)
        existing = MagicMock(spec=Event)
        existing.data = {"is_error": False}
        monkeypatch.setattr(
            queries, "find_tool_result_event", AsyncMock(side_effect=[None, existing])
        )
        monkeypatch.setattr(
            queries, "append_event", AsyncMock(side_effect=asyncpg.UniqueViolationError("dup"))
        )
        decrement = AsyncMock()
        monkeypatch.setattr(queries, "decrement_open_tool_call_count", decrement)

        result = await sessions_service.append_tool_result(
            self._mock_conn(),
            account_id="acc_1",
            session_id="ses_1",
            tool_call_id="tc_1",
            content="ok",
            is_error=False,
        )
        assert result is existing
        assert decrement.await_count == 1

    async def test_unique_violation_intent_mismatch_raises_conflict(self, monkeypatch: Any) -> None:
        import asyncpg

        from aios.db import queries
        from aios.models.events import Event

        self._patch_common(monkeypatch)
        existing = MagicMock(spec=Event)
        existing.data = {"is_error": False}  # prior SUCCESS already committed
        monkeypatch.setattr(
            queries, "find_tool_result_event", AsyncMock(side_effect=[None, existing])
        )
        monkeypatch.setattr(
            queries, "append_event", AsyncMock(side_effect=asyncpg.UniqueViolationError("dup"))
        )
        monkeypatch.setattr(queries, "decrement_open_tool_call_count", AsyncMock())

        # Late DENY (is_error=True) against a committed SUCCESS — too-late.
        with pytest.raises(ConflictError):
            await sessions_service.append_tool_result(
                self._mock_conn(),
                account_id="acc_1",
                session_id="ses_1",
                tool_call_id="tc_1",
                content="denied",
                is_error=True,
            )


class TestToolOrdering:
    """#149: ordering of calls that must not run side by side.

    ``_launch_tasks`` chains calls sharing a serialize key (a ``parallel_safe=False``
    built-in, or any same-name MCP tool) so each runs only after its predecessor
    finished — while every call keeps its own task + ``tool_call_id`` registration
    (truthful in-flight status, per-call cancellation). The chain lives on the
    per-worker ``InflightToolRegistry`` so it spans separate launcher invocations.

    Calls of one turn that work on the same thing (the sandbox's files, the browser)
    also keep the order the model wrote them in, whichever tools they are.
    """

    @pytest.fixture
    def reg(self, monkeypatch: Any) -> Any:
        from aios.harness.inflight_tool_registry import InflightToolRegistry

        registry_ = InflightToolRegistry()
        monkeypatch.setattr(runtime, "require_inflight_tool_registry", lambda: registry_)
        monkeypatch.setattr(
            sessions_service, "append_event", AsyncMock(return_value=MagicMock(id="span_1"))
        )
        monkeypatch.setattr(tool_dispatch, "_append_tool_result", AsyncMock())
        monkeypatch.setattr(tool_dispatch, "_trigger_sweep", AsyncMock())
        return registry_

    @staticmethod
    def _call(call_id: str, name: str) -> dict[str, Any]:
        return {"id": call_id, "function": {"name": name, "arguments": "{}"}}

    class _Recorder:
        """An instrumented coro_factory: records start/finish per call, each call
        blocking on its own release gate, all run through the real lifecycle."""

        def __init__(self) -> None:
            self.log: list[tuple[str, str]] = []
            self.gates: dict[str, asyncio.Event] = {}
            self.started: dict[str, asyncio.Event] = {}

        def gate(self, call_id: str) -> asyncio.Event:
            return self.gates.setdefault(call_id, asyncio.Event())

        def started_ev(self, call_id: str) -> asyncio.Event:
            return self.started.setdefault(call_id, asyncio.Event())

        async def __call__(self, call: dict[str, Any]) -> None:
            async with _tool_lifecycle(
                MagicMock(), "ses_1", call, account_id="acc_1", log_prefix="tool"
            ) as tc:
                self.log.append((tc.call_id, "start"))
                self.started_ev(tc.call_id).set()
                await self.gate(tc.call_id).wait()
                self.log.append((tc.call_id, "finish"))

    @staticmethod
    async def _settle() -> None:
        for _ in range(20):
            await asyncio.sleep(0)

    @staticmethod
    def _tasks(reg: Any) -> list[asyncio.Task[None]]:
        return [t for tasks in reg._tasks.values() for t in tasks.values()]

    async def test_unsafe_builtin_calls_run_in_emit_order(self, reg: Any) -> None:
        rec = self._Recorder()
        calls = [self._call(f"tc_{i}", "bash") for i in range(3)]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="tool")
        tasks = self._tasks(reg)
        await self._settle()
        assert rec.log == [("tc_0", "start")]  # tc_1/tc_2 wait on their predecessor
        # Release in REVERSE: ordering must come from the chain, not the gates.
        rec.gate("tc_2").set()
        rec.gate("tc_1").set()
        await self._settle()
        assert rec.log == [("tc_0", "start")]
        rec.gate("tc_0").set()
        await asyncio.gather(*tasks)
        assert rec.log == [
            ("tc_0", "start"),
            ("tc_0", "finish"),
            ("tc_1", "start"),
            ("tc_1", "finish"),
            ("tc_2", "start"),
            ("tc_2", "finish"),
        ]

    async def _started_after(self, rec: _Recorder, *finish: str) -> set[str]:
        """The calls that have started once those in ``finish`` are done."""
        for call_id in finish:
            rec.gate(call_id).set()
        await self._settle()
        return {call_id for call_id, event in rec.log if event == "start"}

    async def test_files_are_made_before_they_are_read(self, reg: Any) -> None:
        """Without an order the read finds no file, or the one from before."""
        rec = self._Recorder()
        calls = [
            self._call("make", "bash"),
            self._call("look_1", "read"),
            self._call("look_2", "grep"),
            self._call("change", "edit"),
            self._call("look_again", "read"),
            self._call("elsewhere", "web_fetch"),
        ]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="tool")
        tasks = self._tasks(reg)
        assert await self._started_after(rec) == {"make", "elsewhere"}
        looks = {"make", "elsewhere", "look_1", "look_2"}  # side by side
        assert await self._started_after(rec, "make") == looks
        assert await self._started_after(rec, "look_1") == looks  # look_2 is still at it
        assert await self._started_after(rec, "look_2") == {*looks, "change"}
        assert await self._started_after(rec, "change") == {*looks, "change", "look_again"}
        await self._started_after(rec, "look_again", "elsewhere")
        await asyncio.gather(*tasks)

    async def test_a_script_is_written_before_it_is_run(self, reg: Any) -> None:
        rec = self._Recorder()
        calls = [self._call("write", "write"), self._call("run", "bash")]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="tool")
        tasks = self._tasks(reg)
        assert await self._started_after(rec) == {"write"}
        assert await self._started_after(rec, "write") == {"write", "run"}
        await self._started_after(rec, "run")
        await asyncio.gather(*tasks)

    async def test_browser_actions_are_one_sequence(self, reg: Any) -> None:
        rec = self._Recorder()
        calls = [
            self._call("click", "browser_click"),
            self._call("type", "browser_type"),
            self._call("see", "browser_screenshot"),
            self._call("run", "bash"),
        ]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="tool")
        tasks = self._tasks(reg)
        assert await self._started_after(rec) == {"click", "run"}
        assert await self._started_after(rec, "click") == {"click", "run", "type"}
        assert await self._started_after(rec, "type") == {"click", "run", "type", "see"}
        await self._started_after(rec, "see", "run")
        await asyncio.gather(*tasks)

    async def test_a_cancelled_call_lets_nobody_overtake_the_one_before_it(self, reg: Any) -> None:
        rec = self._Recorder()
        calls = [
            self._call("make", "bash"),
            self._call("change", "edit"),
            self._call("look", "read"),
        ]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="tool")
        tasks = self._tasks(reg)
        await self._settle()
        tasks[1].cancel()
        assert await self._started_after(rec) == {"make"}
        assert await self._started_after(rec, "make") == {"make", "look"}
        await self._started_after(rec, "look")
        await asyncio.gather(*tasks, return_exceptions=True)

    async def test_a_command_of_an_earlier_turn_holds_up_no_read(self, reg: Any) -> None:
        """It may run for an hour, and the agent answers a message meanwhile."""
        rec = self._Recorder()
        tool_dispatch._launch_tasks("ses_1", [self._call("long", "bash")], rec, prefix="tool")
        await self._settle()
        calls = [self._call("look", "read"), self._call("note", "write")]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="tool")
        tasks = self._tasks(reg)
        assert await self._started_after(rec) == {"long", "look"}
        assert await self._started_after(rec, "look") == {"long", "look", "note"}
        await self._started_after(rec, "note", "long")
        await asyncio.gather(*tasks)

    async def test_mcp_same_name_serializes_different_names_parallelize(self, reg: Any) -> None:
        rec = self._Recorder()
        send = "mcp__signal__signal_send"
        calls = [
            self._call("s_0", send),
            self._call("s_1", send),
            self._call("t_0", "mcp__telegram__telegram_send"),
        ]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="mcp_tool")
        tasks = self._tasks(reg)
        await self._settle()
        assert {c for c, ev in rec.log if ev == "start"} == {"s_0", "t_0"}
        rec.gate("s_1").set()
        rec.gate("t_0").set()
        rec.gate("s_0").set()
        await asyncio.gather(*tasks)
        s_log = [e for e in rec.log if e[0].startswith("s")]
        assert s_log == [("s_0", "start"), ("s_0", "finish"), ("s_1", "start"), ("s_1", "finish")]

    async def test_non_model_launchers_are_never_serialized(self, reg: Any) -> None:
        rec = self._Recorder()
        calls = [self._call("x_0", "bash"), self._call("x_1", "bash")]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="tool_reject")
        tasks = self._tasks(reg)
        await self._settle()
        assert {c for c, _ in rec.log} == {"x_0", "x_1"}
        for g in ("x_0", "x_1"):
            rec.gate(g).set()
        await asyncio.gather(*tasks)

    async def test_ordering_spans_separate_launcher_invocations(self, reg: Any) -> None:
        """An immediate ``bash`` and a later (e.g. confirmation-gated) ``bash`` from
        one assistant message launch through different ``_launch_tasks`` calls —
        they must still chain."""
        rec = self._Recorder()
        tool_dispatch._launch_tasks("ses_1", [self._call("a", "write")], rec, prefix="tool")
        await self._settle()
        tool_dispatch._launch_tasks("ses_1", [self._call("b", "write")], rec, prefix="tool")
        tasks = self._tasks(reg)
        await self._settle()
        assert rec.log == [("a", "start")]
        rec.gate("b").set()
        rec.gate("a").set()
        await asyncio.gather(*tasks)
        assert rec.log == [("a", "start"), ("a", "finish"), ("b", "start"), ("b", "finish")]
        assert reg._serial_tails == {}  # chain state drained once the chain finishes

    async def test_other_sessions_do_not_chain(self, reg: Any) -> None:
        rec = self._Recorder()
        tool_dispatch._launch_tasks("ses_1", [self._call("a", "bash")], rec, prefix="tool")
        tool_dispatch._launch_tasks("ses_2", [self._call("b", "bash")], rec, prefix="tool")
        tasks = self._tasks(reg)
        await self._settle()
        assert {c for c, _ in rec.log} == {"a", "b"}
        rec.gate("a").set()
        rec.gate("b").set()
        await asyncio.gather(*tasks)

    async def test_each_call_appends_exactly_one_result_path_and_sweeps(self, reg: Any) -> None:
        calls = [self._call(f"tc_{i}", "bash") for i in range(3)]
        tool_dispatch._launch_tasks(
            "ses_1",
            calls,
            lambda call: _raising_lifecycle(call),
            prefix="tool",
        )
        await asyncio.gather(*self._tasks(reg), return_exceptions=True)
        append_result: Any = tool_dispatch._append_tool_result
        sweep: Any = tool_dispatch._trigger_sweep
        assert [c.args[2] for c in append_result.await_args_list] == ["tc_0", "tc_1", "tc_2"]
        assert sweep.await_count == 3

    async def test_completed_member_is_not_reported_in_flight(self, reg: Any) -> None:
        rec = self._Recorder()
        calls = [self._call("a", "bash"), self._call("b", "bash")]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="tool")
        tasks = self._tasks(reg)
        rec.gate("a").set()
        await rec.started_ev("b").wait()
        assert reg.in_flight_tool_call_ids("ses_1") == {"b"}
        rec.gate("b").set()
        await asyncio.gather(*tasks)

    async def test_cancelling_completed_member_does_not_abort_sibling(self, reg: Any) -> None:
        rec = self._Recorder()
        calls = [self._call("a", "bash"), self._call("b", "bash")]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="tool")
        task_a, task_b = self._tasks(reg)
        rec.gate("a").set()
        await rec.started_ev("b").wait()
        task_a.cancel()  # a no-op on a finished task
        await self._settle()
        assert not task_b.done()
        rec.gate("b").set()
        await task_b
        assert ("b", "finish") in rec.log

    async def test_cancelled_running_member_releases_successor(self, reg: Any) -> None:
        rec = self._Recorder()
        calls = [self._call("a", "bash"), self._call("b", "bash")]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="tool")
        task_a, task_b = self._tasks(reg)
        await rec.started_ev("a").wait()
        task_a.cancel()
        rec.gate("b").set()
        await asyncio.wait_for(task_b, timeout=1)  # not stranded behind the cancelled a
        assert task_a.cancelled()
        assert rec.log == [("a", "start"), ("b", "start"), ("b", "finish")]

    async def test_cancel_session_fires_no_waiting_member(self, reg: Any) -> None:
        rec = self._Recorder()
        calls = [self._call(f"tc_{i}", "mcp__signal__signal_send") for i in range(3)]
        tool_dispatch._launch_tasks("ses_1", calls, rec, prefix="mcp_tool")
        tasks = self._tasks(reg)
        await rec.started_ev("tc_0").wait()
        assert reg.cancel_session("ses_1") == 3
        for g in ("tc_0", "tc_1", "tc_2"):
            rec.gate(g).set()
        await asyncio.gather(*tasks, return_exceptions=True)
        assert rec.log == [("tc_0", "start")]  # no post-halt send went out
        append_result: Any = tool_dispatch._append_tool_result
        # Every member still resolves in-task as cancelled (never-started ones too).
        assert sorted(c.args[2] for c in append_result.await_args_list) == ["tc_0", "tc_1", "tc_2"]
        assert all(c.kwargs["error"] == "cancelled" for c in append_result.await_args_list)
        # The never-started members wrote no tool_execute_start span.
        span_calls: Any = sessions_service.append_event
        started = [
            c.args[3]["tool_call_id"]
            for c in span_calls.await_args_list
            if c.args[3].get("event") == "tool_execute_start"
        ]
        assert started == ["tc_0"]


async def _raising_lifecycle(call: dict[str, Any]) -> None:
    async with _tool_lifecycle(MagicMock(), "ses_1", call, account_id="acc_1", log_prefix="tool"):
        raise ToolBail("nope")
