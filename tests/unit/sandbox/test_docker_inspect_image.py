"""``DockerBackend.inspect_image`` — the fresh under-lock read (aios#2594)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aios.sandbox.backends import docker as docker_backend
from aios.sandbox.backends.base import SandboxBackendError
from aios.sandbox.backends.docker import DockerBackend, parse_docker_created


def _fake(rc: int, out: str, err: str = "") -> object:
    async def fake_run(argv: list[str], **kwargs: object) -> tuple[int, bytes, bytes]:
        assert argv[:3] == ["docker", "image", "inspect"]
        return rc, out.encode(), err.encode()

    return fake_run


@pytest.mark.asyncio
async def test_inspect_image_parses_untagged_residue(monkeypatch: pytest.MonkeyPatch) -> None:
    out = (
        "sha256:abc\t2026-11-27T14:11:04.123456789Z\tnull\t"
        '{"Labels":{"aios.managed":"true","aios.instance_id":"default"}}\n'
    )
    monkeypatch.setattr(docker_backend, "run_docker_cli", _fake(0, out))

    got = await DockerBackend().inspect_image("sha256:abc")

    assert got is not None
    assert got.image_id == "sha256:abc"
    assert got.repo_tags == ()
    assert got.labels == {"aios.managed": "true", "aios.instance_id": "default"}
    assert got.created == datetime(2026, 11, 27, 14, 11, 4, 123456, tzinfo=UTC)


@pytest.mark.asyncio
async def test_inspect_image_reports_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    out = 'sha256:abc\t2026-11-27T14:11:04Z\t["aios-sbx-default-s:latest"]\t{}\n'
    monkeypatch.setattr(docker_backend, "run_docker_cli", _fake(0, out))

    got = await DockerBackend().inspect_image("sha256:abc")

    assert got is not None
    assert got.repo_tags == ("aios-sbx-default-s:latest",)
    assert got.labels == {}


@pytest.mark.asyncio
async def test_inspect_image_absent_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        docker_backend, "run_docker_cli", _fake(1, "", "Error: No such image: sha256:abc")
    )
    assert await DockerBackend().inspect_image("sha256:abc") is None


@pytest.mark.asyncio
async def test_inspect_image_other_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_backend, "run_docker_cli", _fake(1, "", "daemon down"))
    with pytest.raises(SandboxBackendError):
        await DockerBackend().inspect_image("sha256:abc")


def test_parse_docker_created_variants() -> None:
    assert parse_docker_created("2026-11-27T14:11:04+00:00") == datetime(
        2026, 11, 27, 14, 11, 4, tzinfo=UTC
    )
    assert parse_docker_created("garbage") is None
    assert parse_docker_created("") is None
    assert parse_docker_created("2026-11-27T14:11:04") is None  # naive → fail closed
