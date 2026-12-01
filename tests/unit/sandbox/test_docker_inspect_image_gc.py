"""``DockerBackend.inspect_image_gc`` parsing (aios#2615)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from aios.sandbox.backends import docker as docker_backend
from aios.sandbox.backends.base import SandboxBackendError
from aios.sandbox.backends.docker import DockerBackend


def _patch(monkeypatch: pytest.MonkeyPatch, rc: int, out: str, err: str = "") -> None:
    async def fake_run(argv: list[str], **_kw: Any) -> tuple[int, bytes, bytes]:
        assert argv[:3] == ["docker", "image", "inspect"]
        return rc, out.encode(), err.encode()

    monkeypatch.setattr(docker_backend, "run_docker_cli", fake_run)


@pytest.mark.asyncio
async def test_parses_untagged_image(monkeypatch: pytest.MonkeyPatch) -> None:
    config = '{"Labels":{"aios.managed":"true","aios.instance_id":"h"}}'
    _patch(monkeypatch, 0, f"sha256:abc\t[]\t2026-11-20T10:00:00.123456789Z\t{config}\n")
    facts = await DockerBackend().inspect_image_gc("sha256:abc")
    assert facts is not None
    assert facts.image_id == "sha256:abc"
    assert facts.repo_tags == ()
    assert facts.labels == {"aios.managed": "true", "aios.instance_id": "h"}
    assert facts.created == datetime(2026, 11, 20, 10, 0, 0, 123456, tzinfo=UTC)


@pytest.mark.asyncio
async def test_parses_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, 0, 'sha256:abc\t["a:b"]\t2026-11-20T10:00:00Z\t{}\n')
    facts = await DockerBackend().inspect_image_gc("sha256:abc")
    assert facts is not None and facts.repo_tags == ("a:b",)


@pytest.mark.asyncio
async def test_absent_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, 1, "", "Error: No such image: sha256:abc")
    assert await DockerBackend().inspect_image_gc("sha256:abc") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rc", "out"),
    [(1, ""), (0, "sha256:abc\t[]\tnot-a-date\t{}\n"), (0, "garbage\n")],
)
async def test_indeterminate_raises(monkeypatch: pytest.MonkeyPatch, rc: int, out: str) -> None:
    _patch(monkeypatch, rc, out, "daemon hiccup")
    with pytest.raises(SandboxBackendError):
        await DockerBackend().inspect_image_gc("sha256:abc")
