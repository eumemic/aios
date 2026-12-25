"""Unit tests for the edit tool handler.

The stand-in for the sandbox runs the handler's commands with the local ``bash``, in a
temporary directory: these tests see what becomes of a real file.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aios.harness import runtime
from aios.models.memory_stores import MemoryStoreResourceEcho
from aios.sandbox.backends.base import CommandResult, SandboxHandle
from aios.services import memory_stores as memory_service
from aios.tools.edit import EditArgumentError, edit_handler
from aios.tools.invoke import ToolBail

_SESSION = "sess_01TEST"


class _LocalSandbox:
    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self.timeouts: list[int] = []

    async def get_or_provision(self, session_id: str, **_kwargs: Any) -> SandboxHandle:
        return SandboxHandle(
            owner_id=session_id, sandbox_id="container_abc", workspace_path=self._directory
        )

    async def exec(
        self, handle: SandboxHandle, command: str, *, timeout_seconds: int, max_output_bytes: int
    ) -> CommandResult:
        self.timeouts.append(timeout_seconds)
        process = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            command,
            cwd=self._directory,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        assert process.returncode is not None
        return CommandResult(
            exit_code=process.returncode,
            stdout=stdout.decode()[:max_output_bytes],
            stderr=stderr.decode(),
            timed_out=False,
            truncated=len(stdout) > max_output_bytes,
        )


@pytest.fixture
def sandbox(tmp_path: Path) -> Iterator[_LocalSandbox]:
    before = runtime.sandbox_registry, runtime.pool
    stub = _LocalSandbox(tmp_path)
    runtime.sandbox_registry = stub  # type: ignore[assignment]
    runtime.pool = MagicMock()
    try:
        yield stub
    finally:
        runtime.sandbox_registry, runtime.pool = before


async def _edit(path: Path | str, old: str, new: str, **options: Any) -> dict[str, Any]:
    return await edit_handler(
        _SESSION, {"path": str(path), "old_string": old, "new_string": new, **options}
    )


class TestArguments:
    @pytest.mark.parametrize(
        "arguments",
        [
            {"old_string": "a", "new_string": "b"},
            {"path": "/workspace/a.txt", "old_string": "", "new_string": "b"},
            {"path": "/workspace/a.txt", "old_string": "a"},
        ],
    )
    async def test_rejects_missing_or_empty(
        self, sandbox: _LocalSandbox, arguments: dict[str, Any]
    ) -> None:
        with pytest.raises(EditArgumentError):
            await edit_handler(_SESSION, arguments)

    async def test_identical_strings(self, sandbox: _LocalSandbox, tmp_path: Path) -> None:
        with pytest.raises(ToolBail, match="identical"):
            await _edit(tmp_path / "a.txt", "a", "a")
        assert not sandbox.timeouts  # nothing was run


class TestFile:
    async def test_replaces_a_unique_match(self, sandbox: _LocalSandbox, tmp_path: Path) -> None:
        file = tmp_path / "it's a file.txt"
        file.write_text("one\ntwo\nthree\n")
        file.chmod(0o640)
        assert await _edit(file, "two\n", "2\n'2'\n") == {
            "path": str(file),
            "diff": f"--- a{file}\n+++ b{file}\n@@ -1,3 +1,4 @@\n one\n-two\n+2\n+'2'\n three\n",
            "replaced": 1,
        }
        assert file.read_text() == "one\n2\n'2'\nthree\n"
        assert file.stat().st_mode & 0o777 == 0o640

    async def test_relative_path(self, sandbox: _LocalSandbox, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("hello")
        # Python would import this one if it looked in the working directory.
        (tmp_path / "json.py").write_text("raise SystemExit('the wrong json')")
        await _edit("a.txt", "hello", "goodbye")
        assert (tmp_path / "a.txt").read_text() == "goodbye"

    async def test_text_must_be_there(self, sandbox: _LocalSandbox, tmp_path: Path) -> None:
        file = tmp_path / "a.txt"
        file.write_text("actual content\n")
        with pytest.raises(ToolBail, match=r"not found in .*Use the read tool"):
            await _edit(file, "missing", "replacement")
        assert file.read_text() == "actual content\n"

    async def test_several_matches(self, sandbox: _LocalSandbox, tmp_path: Path) -> None:
        file = tmp_path / "a.txt"
        file.write_text("foo\nbar\nfoo\nfoo\n")
        with pytest.raises(ToolBail) as excinfo:
            await _edit(file, "foo", "baz")
        assert excinfo.value.detail == {"path": str(file), "matches": 3}
        assert file.read_text() == "foo\nbar\nfoo\nfoo\n"

        assert (await _edit(file, "foo", "baz", replace_all=True))["replaced"] == 3
        assert file.read_text() == "baz\nbar\nbaz\nbaz\n"

    async def test_other_bytes_stay_as_they_are(
        self, sandbox: _LocalSandbox, tmp_path: Path
    ) -> None:
        """The file used to pass through the worker as text: every byte in it that isn't
        valid UTF-8 was replaced, and the diff didn't show it."""
        file = tmp_path / "latin1.csv"
        file.write_bytes("Müller;1\r\nJosé;2\r\n".encode("latin-1"))
        diff = (await _edit(file, ";2", ";3"))["diff"]
        assert file.read_bytes() == "Müller;1\r\nJosé;3\r\n".encode("latin-1")
        assert "-Jos\ufffd;2" in diff

    async def test_large_file(self, sandbox: _LocalSandbox, tmp_path: Path) -> None:
        file = tmp_path / "large.txt"
        lines = [f"line {n}\n" for n in range(100_000)]
        file.write_text("".join(lines))
        diff = (await _edit(file, "line 70000\n", "changed\n"))["diff"]
        assert "-line 70000\n+changed\n" in diff
        assert len(diff) < 500
        lines[70_000] = "changed\n"
        assert file.read_text() == "".join(lines)

    async def test_diff_too_long_to_show(self, sandbox: _LocalSandbox, tmp_path: Path) -> None:
        file = tmp_path / "large.txt"
        file.write_text("old\n" * 50_000)
        result = await _edit(file, "old", "new", replace_all=True)
        assert (result["replaced"], result["truncated"]) == (50_000, True)
        assert file.read_text() == "new\n" * 50_000

    async def test_file_that_cannot_be_opened(self, sandbox: _LocalSandbox, tmp_path: Path) -> None:
        for path, reason in ((tmp_path / "none", "No such file"), (tmp_path, "Is a directory")):
            with pytest.raises(ToolBail, match=reason):
                await _edit(path, "hi", "bye")

    async def test_uses_the_environments_time_limit(
        self, sandbox: _LocalSandbox, tmp_path: Path
    ) -> None:
        """The per-environment bash-timeout ceiling (#725), not the global default."""
        (tmp_path / "a.txt").write_text("beta")
        with patch("aios.tools.edit.resolve_bash_timeout_ceiling", AsyncMock(return_value=600)):
            await _edit(tmp_path / "a.txt", "beta", "BETA")
        assert sandbox.timeouts == [600]


class TestMemory:
    _STORE = "memstore_01STORE0000000000000000001"

    @pytest.fixture
    def update(self, sandbox: _LocalSandbox) -> Iterator[AsyncMock]:
        runtime.set_session_memory_mounts(
            _SESSION,
            [
                MemoryStoreResourceEcho(
                    memory_store_id=self._STORE,
                    access="read_write",
                    instructions="",
                    name="notes",
                    description="",
                    mount_path="/mnt/memory/notes",
                )
            ],
        )
        memory = SimpleNamespace(id="mem_1", content="one\ntwo\n", content_sha256="sha")
        with (
            patch.object(memory_service, "get_memory_by_path", AsyncMock(return_value=memory)),
            patch.object(memory_service, "update_memory", AsyncMock()) as update,
        ):
            yield update
        runtime.clear_session_memory_mounts(_SESSION)
        runtime.clear_session_read_shas(_SESSION)

    async def test_edits_the_durable_copy(self, sandbox: _LocalSandbox, update: AsyncMock) -> None:
        path = "/mnt/memory/notes/x.md"
        result = await _edit(path, "two", "2")
        assert result["diff"] == f"--- a{path}\n+++ b{path}\n@@ -1,2 +1,2 @@\n one\n-two\n+2\n"
        assert update.await_args is not None
        assert update.await_args.kwargs["new_content"] == "one\n2\n"
        assert update.await_args.kwargs["precondition_sha256"] == "sha"
        # So that a write that follows isn't told that someone else changed the file.
        sha = runtime.get_read_sha(_SESSION, self._STORE, "/x.md")
        assert sha == hashlib.sha256(b"one\n2\n").hexdigest()
        # ``update_memory`` renews the file that sandboxes see. Writing it again from
        # inside failed for memories near their size limit, after the edit was saved.
        assert not sandbox.timeouts

    async def test_text_must_be_there(self, sandbox: _LocalSandbox, update: AsyncMock) -> None:
        with pytest.raises(ToolBail, match="not found in"):
            await _edit("/mnt/memory/notes/x.md", "missing", "2")
        update.assert_not_awaited()
