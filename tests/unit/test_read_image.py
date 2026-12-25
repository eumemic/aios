"""Unit coverage for the read tool's image branch.

Stubs the sandbox handle and ``get_session_model`` so the tests never
touch Docker or the DB.  Same pattern as :mod:`test_read_handler`.
"""

from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from aios.config import get_settings
from aios.harness import runtime, vision
from aios.harness.model_binding import effective_capability_model
from aios.sandbox.backends.base import CommandResult, SandboxHandle
from aios.sandbox.volumes import session_attachments_dir, workspace_dir_for
from aios.tools.read import read_handler
from aios.tools.registry import ToolResult
from tests.helpers.images import (
    large_png_bytes,
    large_transparent_png_bytes,
    valid_gif_bytes,
    valid_jpeg_bytes,
    valid_png_bytes,
    valid_tiff_bytes,
    valid_webp_bytes,
)


def _decode_data_uri_image(url: str) -> tuple[str, Any]:
    """Return ``(declared_mime, PIL.Image)`` for a ``data:...;base64,`` URI."""
    import base64 as _b64
    import io as _io

    from PIL import Image as _Image

    head, _, b64 = url.partition(",")
    mime = head.removeprefix("data:").split(";", 1)[0]
    return mime, _Image.open(_io.BytesIO(_b64.b64decode(b64)))


class _StubRegistry:
    """Minimal stand-in for SandboxRegistry used by handler tests."""

    def __init__(self, handle: SandboxHandle, result: CommandResult) -> None:
        self._handle = handle
        self.exec = AsyncMock(return_value=result)

    async def get_or_provision(self, session_id: str, **_kwargs: Any) -> SandboxHandle:
        return self._handle


@pytest.fixture
def temp_workspace_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    settings = get_settings()
    monkeypatch.setattr(settings, "workspace_root", tmp_path)
    return tmp_path


@pytest.fixture
def stub_handle(temp_workspace_root: Path, **kwargs: Any) -> SandboxHandle:
    # Default to the legacy workspace_dir_for("sess_01TEST") shape so that
    # the existing _stage_workspace_image helper (which writes under
    # workspace_dir_for(session_id)) lines up with the handle's
    # workspace_path. Tests covering the post-#409 layout build their own
    # handle. Depends on temp_workspace_root so that the settings.workspace_root
    # monkeypatch is already in place when workspace_dir_for() is called.
    handle = SandboxHandle(
        owner_id="sess_01TEST",
        sandbox_id="container_abc",
        workspace_path=workspace_dir_for("sess_01TEST"),
    )
    return handle


@pytest.fixture
def canned_result() -> CommandResult:
    return CommandResult(
        exit_code=0,
        stdout="",
        stderr="",
        timed_out=False,
        truncated=False,
    )


@pytest.fixture
def stub_runtime(stub_handle: SandboxHandle, canned_result: CommandResult, **kwargs: Any) -> Any:
    prev_registry = runtime.sandbox_registry
    prev_pool = runtime.pool
    stub = _StubRegistry(stub_handle, canned_result)
    runtime.sandbox_registry = stub  # type: ignore[assignment]
    runtime.pool = MagicMock()
    try:
        yield stub
    finally:
        runtime.sandbox_registry = prev_registry
        runtime.pool = prev_pool


@pytest.fixture(autouse=True)
def _vision_overrides(monkeypatch: pytest.MonkeyPatch) -> Any:
    saved = dict(vision._VISION_OVERRIDES)
    vision._VISION_OVERRIDES.clear()
    vision._VISION_OVERRIDES["model/vision"] = True
    vision._VISION_OVERRIDES["model/text"] = False
    yield
    vision._VISION_OVERRIDES.clear()
    vision._VISION_OVERRIDES.update(saved)


@pytest.fixture
def stub_get_session_model(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> Any:
    """Replace the DB lookup with a callable returning whatever the test sets."""

    class _Model:
        value: str = "model/vision"

    state = _Model()

    async def fake(_pool: Any, _session_id: str, **kwargs: Any) -> str:
        return state.value

    monkeypatch.setattr("aios.tools.read.sessions_service.get_session_model", fake)
    return state


def _stage_workspace_image(session_id: str, name: str, payload: bytes) -> Path:
    ws = workspace_dir_for(session_id)
    ws.mkdir(parents=True, exist_ok=True)
    file_path = ws / name
    file_path.write_bytes(payload)
    return file_path


def _stage_attachment(session_id: str, connector: str, name: str, payload: bytes) -> Path:
    target = session_attachments_dir(session_id) / connector
    target.mkdir(parents=True, exist_ok=True)
    file_path = target / name
    file_path.write_bytes(payload)
    return file_path


class TestImageBranch:
    async def test_workspace_image_inlines_for_vision_mind(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        stub_get_session_model.value = "model/vision"
        payload = valid_png_bytes()
        _stage_workspace_image("sess_01TEST", "screenshot.png", payload)

        result = await read_handler("sess_01TEST", {"path": "/workspace/screenshot.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        assert result.content[0]["type"] == "text"
        assert "Image: screenshot.png" in result.content[0]["text"]
        assert result.content[1] == {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{base64.b64encode(payload).decode()}"},
        }
        assert result.is_error is False

    async def test_oversize_image_downscaled_to_dimension_cap_on_inline(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """A read() on a 4000x4000 opaque PNG must inline an image_url whose
        decoded dimensions are <=2000px on EACH side (re-decode the emitted
        data URI). Opaque images switch PNG -> JPEG (issue #1616 Part A)."""
        from aios.harness.vision import INLINE_MAX_DIMENSION

        stub_get_session_model.value = "model/vision"
        _stage_workspace_image("sess_01TEST", "huge.png", large_png_bytes(4000))

        result = await read_handler("sess_01TEST", {"path": "/workspace/huge.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        url = result.content[1]["image_url"]["url"]
        mime, img = _decode_data_uri_image(url)
        assert img.width <= INLINE_MAX_DIMENSION
        assert img.height <= INLINE_MAX_DIMENSION
        # Opaque PNG -> JPEG; the text marker and data URI use the returned mime.
        assert mime == "image/jpeg"
        assert "image/jpeg" in result.content[0]["text"]
        assert result.is_error is False

    async def test_oversize_transparent_image_keeps_png_path(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """A transparent >2000px PNG downscales but stays PNG (or palette PNG),
        never flattening transparency to JPEG."""
        from aios.harness.vision import INLINE_MAX_DIMENSION

        stub_get_session_model.value = "model/vision"
        _stage_workspace_image("sess_01TEST", "huge_alpha.png", large_transparent_png_bytes(4000))

        result = await read_handler("sess_01TEST", {"path": "/workspace/huge_alpha.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        url = result.content[1]["image_url"]["url"]
        mime, img = _decode_data_uri_image(url)
        assert img.width <= INLINE_MAX_DIMENSION
        assert img.height <= INLINE_MAX_DIMENSION
        assert mime == "image/png"
        assert result.is_error is False

    async def test_small_image_inlined_unchanged_no_reencode(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """An image already <=2000px/side and <=cap inlines the ORIGINAL bytes
        unchanged — maybe_downsample returns None, no re-encode/quality loss."""
        stub_get_session_model.value = "model/vision"
        payload = valid_png_bytes()
        _stage_workspace_image("sess_01TEST", "small.png", payload)

        result = await read_handler("sess_01TEST", {"path": "/workspace/small.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        assert result.content[1]["image_url"]["url"] == (
            f"data:image/png;base64,{base64.b64encode(payload).decode()}"
        )

    async def test_uses_maybe_downsample_on_inline_path(self) -> None:
        """Regression guard for the two-inline-paths-drift recurrence (#1564):
        read.py must import and call maybe_downsample so the read() inline path
        cannot silently diverge from the bounded attachment path again."""
        import inspect

        from aios.tools import read as read_module

        assert hasattr(read_module, "maybe_downsample")
        src = inspect.getsource(read_module._read_image)
        assert "maybe_downsample(" in src

    async def test_undecodable_oversize_returns_marker_not_inline(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When maybe_downsample raises ImageDownsampleError (above ceiling or
        undecodable past the format gate), read() degrades to a text marker —
        never a raised exception, never a full-res inline (the wedge)."""
        from aios.harness.image_resize import ImageDownsampleError

        stub_get_session_model.value = "model/vision"
        _stage_workspace_image("sess_01TEST", "weird.png", valid_png_bytes())

        async def boom(_data: bytes, _mime: str, **_kw: Any) -> Any:
            raise ImageDownsampleError("simulated undecodable/over-ceiling")

        monkeypatch.setattr("aios.tools.read.maybe_downsample", boom)

        result = await read_handler("sess_01TEST", {"path": "/workspace/weird.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, str)
        assert "image_url" not in result.content
        assert "could not be prepared for inline viewing" in result.content
        assert result.is_error is False

    async def test_undecodable_or_unsupported_image_returns_marker_not_inline(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """A file routed to the image branch whose bytes don't fully decode as
        a provider-accepted format must NOT be inlined: the provider
        full-decodes the data URI and 400s, and the tool_result is replayed
        verbatim on every wake — bricking the turn. Two reachable vectors:
        (a) a TIFF saved as .png (the .png extension skips the magic re-sniff,
        and correct_image_mime_b64 can't re-sniff TIFF), and (b) a corrupt body
        behind a valid PNG signature. Both must degrade to an explanatory text
        result, the same as the attachment render path's decode+format gate."""
        stub_get_session_model.value = "model/vision"
        corrupt_png = b"\x89PNG\r\n\x1a\n" + b"not-a-real-png" * 8  # valid magic, garbage body
        for name, payload in (("scan.png", valid_tiff_bytes()), ("broken.png", corrupt_png)):
            _stage_workspace_image("sess_01TEST", name, payload)
            result = await read_handler("sess_01TEST", {"path": f"/workspace/{name}"})
            assert isinstance(result, ToolResult)
            assert isinstance(result.content, str), (
                f"{name}: unsupported/undecodable image must not inline; got {result.content!r}"
            )
            assert "image_url" not in result.content
            assert result.is_error is False

    async def test_attachment_image_inlines_for_vision_mind(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        stub_get_session_model.value = "model/vision"
        _stage_attachment("sess_01TEST", "echo", "evt-1-photo.jpg", valid_jpeg_bytes())

        result = await read_handler(
            "sess_01TEST", {"path": "/mnt/attachments/echo/evt-1-photo.jpg"}
        )

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        assert result.content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    async def test_grok_4_6_inlines_when_litellm_catalog_is_stale(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        stub_get_session_model.value = "xai/grok-4.6"
        monkeypatch.setattr(
            "litellm.get_model_info",
            lambda _model: (_ for _ in ()).throw(Exception("unknown model")),
        )
        _stage_workspace_image("sess_01TEST", "grok.png", valid_png_bytes())

        result = await read_handler("sess_01TEST", {"path": "/workspace/grok.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        assert result.content[1]["type"] == "image_url"

    async def test_catalog_miss_inlines_actual_image_for_unknown_model(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        stub_get_session_model.value = "future/model"
        monkeypatch.setattr(
            "litellm.get_model_info",
            lambda _model: (_ for _ in ()).throw(Exception("unknown model")),
        )
        payload = valid_png_bytes()
        _stage_workspace_image("sess_01TEST", "future.png", payload)

        result = await read_handler("sess_01TEST", {"path": "/workspace/future.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        assert result.content[1] == {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{base64.b64encode(payload).decode()}"},
        }

    async def test_blocked_for_non_vision_mind_is_not_an_error(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        stub_get_session_model.value = "model/text"
        _stage_workspace_image("sess_01TEST", "screenshot.png", b"PNG")

        result = await read_handler("sess_01TEST", {"path": "/workspace/screenshot.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, str)
        assert "Mind vision support: no" in result.content
        assert result.is_error is False

    async def test_workflow_binding_with_text_only_inner_model_degrades_to_text(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A ``workflow:<id>`` binding resolved to a text-only ``output_model``
        degrades the image to a text marker — NOT an inlined ``image_url`` part
        the inner model would 400 on every replay wake.

        Pre-fix ``_read_image`` keyed the vision gate on the raw ``workflow:``
        string from ``get_session_model``; ``supports_vision`` →
        ``litellm.get_model_info`` raises → ``None`` → the ``is False`` gate
        fell through and inlined the image, wedging every workflow-bound session
        whose inner model was text-only. The handler must resolve the binding
        to its declared ``output_model`` first (symmetric with the loop's
        ``_resolve_capability_model``).
        """
        stub_get_session_model.value = "workflow:wf_text_only"

        resolved: dict[str, Any] = {}

        async def fake_resolve(_pool: Any, model: str, *, account_id: str) -> str:
            resolved["called_with"] = model
            return effective_capability_model(model, output_model="model/text")

        monkeypatch.setattr("aios.harness.loop._resolve_capability_model", fake_resolve)
        _stage_workspace_image("sess_01TEST", "screenshot.png", valid_png_bytes())

        result = await read_handler("sess_01TEST", {"path": "/workspace/screenshot.png"})

        assert resolved["called_with"] == "workflow:wf_text_only"
        assert isinstance(result, ToolResult)
        assert isinstance(result.content, str), (
            f"text-only workflow binding must degrade to a marker; got {result.content!r}"
        )
        assert "Mind vision support: no" in result.content
        assert result.is_error is False

    async def test_workflow_binding_with_vision_inner_model_inlines(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A ``workflow:<id>`` binding resolved to a vision-capable
        ``output_model`` inlines the image — the resolution must not
        over-degrade a vision-capable bound model."""
        stub_get_session_model.value = "workflow:wf_vision"

        async def fake_resolve(_pool: Any, model: str, *, account_id: str) -> str:
            return effective_capability_model(model, output_model="model/vision")

        monkeypatch.setattr("aios.harness.loop._resolve_capability_model", fake_resolve)
        payload = valid_png_bytes()
        _stage_workspace_image("sess_01TEST", "shot.png", payload)

        result = await read_handler("sess_01TEST", {"path": "/workspace/shot.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        assert result.content[1] == {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{base64.b64encode(payload).decode()}"},
        }

    async def test_workflow_binding_with_unresolved_output_model_inlines_optimistically(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A ``workflow:<id>`` binding whose lookup yields no ``output_model``
        falls back to the raw ``workflow:`` string → ``None`` → optimistic
        inline (unknown is not False). No worse than the pre-#1637 posture."""
        stub_get_session_model.value = "workflow:wf_unresolved"

        async def fake_resolve(_pool: Any, model: str, *, account_id: str) -> str:
            return effective_capability_model(model, output_model=None)

        monkeypatch.setattr("aios.harness.loop._resolve_capability_model", fake_resolve)
        monkeypatch.setattr(
            "litellm.get_model_info",
            lambda _model: (_ for _ in ()).throw(Exception("unknown model")),
        )
        payload = valid_png_bytes()
        _stage_workspace_image("sess_01TEST", "shot.png", payload)

        result = await read_handler("sess_01TEST", {"path": "/workspace/shot.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list), (
            f"unresolved workflow binding should optimistically inline; got {result.content!r}"
        )
        assert result.content[1]["type"] == "image_url"

    async def test_oversize_image_blocked_with_explanatory_text(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        from aios.harness.vision import INLINE_SIZE_CAP_BYTES

        stub_get_session_model.value = "model/vision"
        _stage_workspace_image("sess_01TEST", "huge.png", b"\0" * (INLINE_SIZE_CAP_BYTES + 1))

        result = await read_handler("sess_01TEST", {"path": "/workspace/huge.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, str)
        # Cap rendered with 2-decimal precision + explicit byte count so
        # the model can't confuse a 3.8MB-rounded image with the 3.75 MiB
        # cap (which ``human_size`` would also render as "3.8MB").
        assert f"({INLINE_SIZE_CAP_BYTES} bytes)" in result.content
        assert "Inline cap: 3.75 MiB" in result.content
        assert result.is_error is False

    async def test_image_read_uses_handle_workspace_path(
        self,
        temp_workspace_root: Path,
        stub_get_session_model: Any,
        canned_result: CommandResult,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Post-#409 regression (issue #630): ``_read_image`` must resolve
        ``/workspace/...`` against ``handle.workspace_path`` (the actual
        bind-mount source), NOT the pre-#409 ``workspace_root/session_id``
        layout that ``workspace_dir_for`` returns."""
        stub_get_session_model.value = "model/vision"

        # Construct a handle whose workspace_path is the post-#409 nested
        # ``<workspace_root>/<account>/<session>`` shape — distinct from
        # the pre-#409 path ``workspace_dir_for`` would compute.
        nested = (temp_workspace_root / "acct-X" / "sess_01TEST").resolve()
        nested.mkdir(parents=True)
        payload = valid_png_bytes()
        (nested / "img.png").write_bytes(payload)

        handle = SandboxHandle(
            owner_id="sess_01TEST",
            sandbox_id="container_abc",
            workspace_path=nested,
        )

        prev_registry = runtime.sandbox_registry
        prev_pool = runtime.pool
        stub = _StubRegistry(handle, canned_result)
        runtime.sandbox_registry = stub  # type: ignore[assignment]
        runtime.pool = MagicMock()
        try:
            result = await read_handler("sess_01TEST", {"path": "/workspace/img.png"})
        finally:
            runtime.sandbox_registry = prev_registry
            runtime.pool = prev_pool

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list), (
            f"expected inlined image parts; got: {result.content!r}"
        )
        url = result.content[1]["image_url"]["url"]
        assert base64.b64encode(payload).decode() in url

    async def test_missing_image_returns_error(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        stub_get_session_model.value = "model/vision"
        workspace_dir_for("sess_01TEST").mkdir(parents=True, exist_ok=True)

        result = await read_handler("sess_01TEST", {"path": "/workspace/nope.png"})

        assert isinstance(result, ToolResult)
        assert isinstance(result.content, str)
        assert "file not found" in result.content
        assert result.is_error is True

    async def test_non_bind_mount_falls_back_to_docker_exec(
        self,
        temp_workspace_root: Path,
        stub_handle: SandboxHandle,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """Reading ``/etc/foo.png`` (not a bind mount) hits docker-exec
        with one combined stat+base64 call."""
        stub_get_session_model.value = "model/vision"
        b64_payload = base64.b64encode(b"otherbytes").decode()
        stub_runtime.exec = AsyncMock(
            return_value=CommandResult(
                exit_code=0,
                stdout=f"10\n{b64_payload}",
                stderr="",
                timed_out=False,
                truncated=False,
            )
        )

        result = await read_handler("sess_01TEST", {"path": "/etc/foo.png"})

        assert isinstance(result, ToolResult)
        run_command = stub_runtime.exec
        assert isinstance(run_command, AsyncMock)
        assert run_command.call_count == 1
        cmd_arg = run_command.call_args.args[1]
        assert "stat -L -c %s" in cmd_arg
        assert f"head -c {vision.INLINE_SIZE_CAP_BYTES} -- /etc/foo.png | base64 -w0" in cmd_arg

    async def test_non_bind_mount_fetches_any_image_that_can_be_inlined(
        self,
        temp_workspace_root: Path,
        stub_handle: SandboxHandle,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """What a model may be shown of a command's output (100 KB) is no measure for an
        image: it turned away nearly every real one."""
        stub_get_session_model.value = "model/vision"

        await read_handler("sess_01TEST", {"path": "/tmp/scan.png"})

        largest = base64.b64encode(b"x" * vision.INLINE_SIZE_CAP_BYTES)
        assert stub_runtime.exec.call_args.kwargs["max_output_bytes"] >= len(largest) + len(
            f"{vision.INLINE_SIZE_CAP_BYTES}\n"
        )

    async def test_non_bind_mount_describes_an_image_that_is_too_large(
        self,
        temp_workspace_root: Path,
        stub_handle: SandboxHandle,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """The sandbox sends the size alone, and the answer is the same as for a file
        under ``/workspace``."""
        stub_get_session_model.value = "model/vision"
        stub_runtime.exec = AsyncMock(
            return_value=CommandResult(
                exit_code=0, stdout="99999999\n", stderr="", timed_out=False, truncated=False
            )
        )

        result = await read_handler("sess_01TEST", {"path": "/etc/big.png"})

        assert isinstance(result, ToolResult)
        assert result.is_error is False
        assert isinstance(result.content, str)
        assert "exists (95.4MB, image/png) but cannot be inlined" in result.content

    async def test_relative_path_is_read_from_the_workspace(
        self,
        temp_workspace_root: Path,
        stub_handle: SandboxHandle,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        stub_get_session_model.value = "model/vision"
        _stage_workspace_image("sess_01TEST", "page.png", valid_png_bytes())

        result = await read_handler("sess_01TEST", {"path": "page.png"})

        assert isinstance(result, ToolResult) and isinstance(result.content, list)
        assert result.content[1]["type"] == "image_url"
        stub_runtime.exec.assert_not_called()

    @pytest.mark.parametrize("name", ["pipe.png", "pipe"])
    async def test_a_named_pipe_does_not_hold_up_the_worker(
        self,
        temp_workspace_root: Path,
        stub_handle: SandboxHandle,
        stub_runtime: Any,
        stub_get_session_model: Any,
        name: str,
    ) -> None:
        """Opening one waits until somebody writes into it."""
        stub_get_session_model.value = "model/vision"
        os.mkfifo(_stage_workspace_image("sess_01TEST", "x", b"").with_name(name))

        async with asyncio.timeout(5):
            result = await read_handler("sess_01TEST", {"path": f"/workspace/{name}"})

        if name == "pipe.png":
            assert isinstance(result, ToolResult) and result.is_error
            assert result.content == "read failed: not a regular file"

    async def test_non_bind_mount_failure_surfaces_real_stderr(
        self,
        temp_workspace_root: Path,
        stub_handle: SandboxHandle,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """A non-zero exec exit surfaces the real stderr to the model rather
        than the fabricated 'not readable inside sandbox' string."""
        stub_get_session_model.value = "model/vision"
        stub_runtime.exec = AsyncMock(
            return_value=CommandResult(
                exit_code=1,
                stdout="",
                stderr="stat: cannot stat 'x': Permission denied",
                timed_out=False,
                truncated=False,
            )
        )

        result = await read_handler("sess_01TEST", {"path": "/etc/secret.png"})

        assert isinstance(result, ToolResult)
        assert result.is_error is True
        assert isinstance(result.content, str)
        assert "Permission denied" in result.content
        assert "file not readable inside sandbox" not in result.content


class TestImagePathTraversalAttack:
    """End-to-end regression for the path-traversal vulnerability.

    Each case plants a sentinel "host secret" file outside the
    workspace bind-mount root, then asks ``read`` to fetch it via a
    traversal-style sandbox path. The fixed behavior: the host-side
    fast path declines (containment check), the read falls through to
    docker-exec which is correctly contained by the container's
    namespace, and the host-secret bytes never reach the tool result.
    """

    async def test_dotdot_traversal_does_not_return_host_bytes(
        self,
        temp_workspace_root: Path,
        stub_handle: SandboxHandle,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        stub_get_session_model.value = "model/vision"
        host_secret = b"HOST-SECRET-BYTES-DO-NOT-LEAK"
        (temp_workspace_root / "host_secret.png").write_bytes(host_secret)
        workspace_dir_for("sess_01TEST").mkdir(parents=True, exist_ok=True)

        sandbox_payload = b"sandbox-side-content"
        b64 = base64.b64encode(sandbox_payload).decode()
        stub_runtime.exec = AsyncMock(
            return_value=CommandResult(
                exit_code=0,
                stdout=f"{len(sandbox_payload)}\n{b64}",
                stderr="",
                timed_out=False,
                truncated=False,
            )
        )

        result = await read_handler("sess_01TEST", {"path": "/workspace/../host_secret.png"})

        b64_secret = base64.b64encode(host_secret).decode()
        if isinstance(result, ToolResult) and isinstance(result.content, list):
            url = result.content[1]["image_url"]["url"]
            assert b64_secret not in url
        elif isinstance(result, dict):
            assert b64_secret not in str(result)
        assert stub_runtime.exec.call_count == 1

    async def test_attachments_traversal_does_not_return_host_bytes(
        self,
        temp_workspace_root: Path,
        stub_handle: SandboxHandle,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        stub_get_session_model.value = "model/vision"
        host_secret = b"ATTACHMENTS-LEAK-PROBE"
        (temp_workspace_root / "leak.png").write_bytes(host_secret)
        session_attachments_dir("sess_01TEST").mkdir(parents=True, exist_ok=True)

        stub_runtime.exec = AsyncMock(
            return_value=CommandResult(
                exit_code=0,
                stdout=f"{4}\n{base64.b64encode(b'safe').decode()}",
                stderr="",
                timed_out=False,
                truncated=False,
            )
        )

        result = await read_handler("sess_01TEST", {"path": "/mnt/attachments/../../leak.png"})

        b64_secret = base64.b64encode(host_secret).decode()
        if isinstance(result, ToolResult) and isinstance(result.content, list):
            url = result.content[1]["image_url"]["url"]
            assert b64_secret not in url
        elif isinstance(result, dict):
            assert b64_secret not in str(result)

    async def test_symlink_escape_does_not_return_host_bytes(
        self,
        temp_workspace_root: Path,
        stub_handle: SandboxHandle,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """The model creates a symlink inside ``/workspace`` whose target
        lives outside the bind-mount root (e.g. via ``ln -s`` from inside
        the sandbox), then ``read``s through it. Containment must follow
        the symlink and reject."""
        stub_get_session_model.value = "model/vision"
        host_secret = b"SYMLINK-ESCAPE-PROBE-BYTES"
        outside = temp_workspace_root / "outside.png"
        outside.write_bytes(host_secret)
        ws = workspace_dir_for("sess_01TEST")
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "sneaky.jpg").symlink_to(outside)

        stub_runtime.exec = AsyncMock(
            return_value=CommandResult(
                exit_code=0,
                stdout=f"{3}\n{base64.b64encode(b'sbx').decode()}",
                stderr="",
                timed_out=False,
                truncated=False,
            )
        )

        result = await read_handler("sess_01TEST", {"path": "/workspace/sneaky.jpg"})

        b64_secret = base64.b64encode(host_secret).decode()
        if isinstance(result, ToolResult) and isinstance(result.content, list):
            url = result.content[1]["image_url"]["url"]
            assert b64_secret not in url
        elif isinstance(result, dict):
            assert b64_secret not in str(result)
        assert stub_runtime.exec.call_count == 1


class TestExtensionlessImageDetection:
    """Issue #715 + the follow-up redesign: a file is routed to the image
    path when its extension names a known image type OR — for any other
    extension (none, or a non-image one like ``.dat``) — when a magic-byte
    sniff of its leading bytes matches.  Connector-staged chat attachments
    arrive at ``/mnt/attachments/<connector>/<filename>`` with arbitrary or
    no extension, so an image among them still inlines as an ``image_url``
    instead of being dumped down the text path as raw mojibake.

    For bind-mounted paths (``/workspace``, ``/mnt/attachments``) the 16-byte
    probe is read locally from the host bind-mount source — the same fast path
    ``_read_image`` uses for the full read — so detection is free (``exec``
    count 0).  Only paths outside any mount fall back to a docker-exec probe.
    """

    @pytest.mark.parametrize(
        ("name", "payload", "mime"),
        [
            # Real decodable images of each format: the magic-byte probe routes
            # by signature AND the render gate now full-decodes, so the payloads
            # must be genuine (not the minimal magic-prefix fragments that
            # passed the old sniff-only path).
            ("unnamed", valid_png_bytes(), "image/png"),
            ("signal-abc-unnamed", valid_jpeg_bytes(), "image/jpeg"),
            ("img", valid_gif_bytes(), "image/gif"),
            ("photo", valid_webp_bytes(), "image/webp"),
        ],
    )
    async def test_extensionless_image_inlines_via_magic_byte_sniff(
        self,
        name: str,
        payload: bytes,
        mime: str,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """An extension-less PNG/JPEG/GIF/WebP is detected by a local magic-byte
        probe (no docker-exec) and inlined as an ``image_url``."""
        stub_get_session_model.value = "model/vision"
        _stage_workspace_image("sess_01TEST", name, payload)
        result = await read_handler("sess_01TEST", {"path": f"/workspace/{name}"})
        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        assert result.content[1] == {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{base64.b64encode(payload).decode()}"},
        }
        assert result.is_error is False
        assert stub_runtime.exec.call_count == 0  # bind-mounted: probe + full read are both local

    async def test_wrong_extension_image_inlines_via_magic_byte_sniff(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """Finding 1: a NON-image extension whose bytes are a real image is detected by the sniff and inlined."""
        stub_get_session_model.value = "model/vision"
        payload = valid_jpeg_bytes()  # a real JPEG mislabeled with a .dat extension
        _stage_workspace_image("sess_01TEST", "scan.dat", payload)
        result = await read_handler("sess_01TEST", {"path": "/workspace/scan.dat"})
        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        assert result.content[1]["image_url"]["url"] == (
            f"data:image/jpeg;base64,{base64.b64encode(payload).decode()}"
        )
        assert stub_runtime.exec.call_count == 0

    async def test_text_with_extension_does_not_sniff_as_image(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """A non-image-extension TEXT file reads as text: the local probe sniffs to None and the read falls through to the one-exec text path."""
        stub_get_session_model.value = "model/vision"
        _stage_workspace_image("sess_01TEST", "notes.dat", b"plain text, no magic header")
        stub_runtime.exec = AsyncMock(
            return_value=CommandResult(
                exit_code=0, stdout="     1\thello\n", stderr="", timed_out=False, truncated=False
            )
        )
        result = await read_handler("sess_01TEST", {"path": "/workspace/notes.dat"})
        assert result == {"path": "/workspace/notes.dat", "content": "     1\thello\n"}
        assert stub_runtime.exec.call_count == 1  # only the cat-n; the probe was a local read

    async def test_extensionless_text_falls_through_to_text_path(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """An extension-less non-image file must not false-positive into the image path."""
        stub_get_session_model.value = "model/vision"
        _stage_workspace_image(
            "sess_01TEST", "random_name", b"just some text, definitely not an image"
        )
        stub_runtime.exec = AsyncMock(
            return_value=CommandResult(
                exit_code=0, stdout="     1\thello\n", stderr="", timed_out=False, truncated=False
            )
        )
        result = await read_handler("sess_01TEST", {"path": "/workspace/random_name"})
        assert result == {"path": "/workspace/random_name", "content": "     1\thello\n"}
        assert stub_runtime.exec.call_count == 1

    async def test_extension_path_skips_probe(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """An image extension resolves the mime from the extension alone — no probe read."""
        stub_get_session_model.value = "model/vision"
        _stage_workspace_image("sess_01TEST", "screenshot.png", valid_png_bytes())
        result = await read_handler("sess_01TEST", {"path": "/workspace/screenshot.png"})
        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        assert result.content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert stub_runtime.exec.call_count == 0

    async def test_non_bind_mount_extensionless_image_sniffs_via_exec(
        self,
        temp_workspace_root: Path,
        stub_runtime: Any,
        stub_get_session_model: Any,
    ) -> None:
        """Outside any bind mount the probe falls back to one docker-exec (with set -o pipefail), then the full read is a second exec."""
        stub_get_session_model.value = "model/vision"
        full = valid_png_bytes()
        png_head = full[:16]  # the head -c 16 probe sniffs the PNG signature
        stub_runtime.exec = AsyncMock(
            side_effect=[
                CommandResult(
                    exit_code=0,
                    stdout=base64.b64encode(png_head).decode(),
                    stderr="",
                    timed_out=False,
                    truncated=False,
                ),
                CommandResult(
                    exit_code=0,
                    stdout=f"{len(full)}\n{base64.b64encode(full).decode()}",
                    stderr="",
                    timed_out=False,
                    truncated=False,
                ),
            ]
        )
        result = await read_handler("sess_01TEST", {"path": "/etc/unnamed"})
        assert isinstance(result, ToolResult)
        assert isinstance(result.content, list)
        assert result.content[1]["image_url"]["url"] == (
            f"data:image/png;base64,{base64.b64encode(full).decode()}"
        )
        assert stub_runtime.exec.call_count == 2
        probe_cmd = stub_runtime.exec.call_args_list[0].args[1]
        assert "head -c 16" in probe_cmd
        assert "set -o pipefail" in probe_cmd
