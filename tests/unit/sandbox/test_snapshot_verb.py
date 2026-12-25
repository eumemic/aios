"""Unit coverage for ``DockerBackend.snapshot`` (durable session sandboxes, §5.2).

Drives the snapshot verb against a fake ``docker`` CLI dispatcher so the
lineage gate, the skip-empty floor (with the production containerd
``SizeRw == 4096`` no-write value), the flatten triggers (budget + depth),
and the env-keys scrub are all exercised without a real daemon.
"""

from __future__ import annotations

import json
from collections import namedtuple
from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

from aios.config import get_settings
from aios.models.environments import UnrestrictedNetworking
from aios.sandbox import snapshot_telemetry
from aios.sandbox.backends import docker as docker_backend
from aios.sandbox.backends.base import (
    INSTANCE_LABEL_KEY,
    MANAGED_LABEL_KEY,
    MANAGED_LABEL_VALUE,
    SESSION_LABEL_KEY,
    Mount,
    SandboxBackendError,
    SandboxGoneError,
    SandboxSnapshotTimeoutError,
    SandboxSpec,
)
from aios.sandbox.backends.docker import (
    _FLATTEN_DEPTH_CEILING,
    _SNAPSHOT_TIMEOUT_FLOOR_S,
    DockerBackend,
    _parse_history_sizes,
    tenant_changes,
    writable_layer_delta,
)

_Usage = namedtuple("_Usage", ["total", "used", "free"])


def _set_free_disk(monkeypatch: pytest.MonkeyPatch, free_bytes: int) -> None:
    """Pin ``shutil.disk_usage(...).free`` the flatten disk-gate reads, so the
    gate is deterministic instead of depending on the host/runner's real disk."""
    monkeypatch.setattr(
        "aios.sandbox.backends.docker.shutil.disk_usage",
        lambda _path: _Usage(total=free_bytes * 2, used=free_bytes, free=free_bytes),
    )


class _FakeDocker:
    """A canned ``docker`` CLI + pipeline keyed on the subcommand.

    Models one container-under-snapshot (``parent_image`` / ``size_rw`` /
    ``container_labels``) and an image table (ref → id/size/depth/labels).
    ``commit`` and the flatten ``import`` both materialize the tag.

    An image entry may carry ``chain`` — the Σ of its layer sizes, i.e. what
    the chain costs ON DISK — which ``docker history`` reports and ``.Size``
    (``size``) cannot see. Absent ⇒ the chain costs exactly its view.
    """

    def __init__(self) -> None:
        self.parent_image = "img_S1"
        self.size_rw = 1_000_000
        self.ephemeral_bytes = 0
        # What ``commit`` materializes: the committed image's own view, and —
        # when a test models a real base-relative chain — the accumulated layer
        # bytes ``docker history`` reports for it. ``None`` ⇒ the fake's own
        # defaults (view = size_rw + 100 KB; chain = exactly the view).
        self.commit_view: int | None = None
        self.commit_chain: int | None = None
        # Image ids whose ``docker history`` probe fails (daemon hiccup, an
        # image-specific history error) — ``.Size`` is still readable.
        self.history_fails: set[str] = set()
        # Image id -> the literal ``docker history`` stdout to return (rc 0):
        # models a daemon that answers but in a shape the parser must reject.
        self.history_output: dict[str, bytes] = {}
        # Image ref -> stderr for a failing ``docker image inspect`` that is
        # NOT "No such image" (a transient daemon error).
        self.inspect_errors: dict[str, bytes] = {}
        self.stream_filters: list[Any] = []
        self.container_labels: dict[str, str] = {}
        self.images: dict[str, dict[str, Any]] = {}
        self.calls: list[list[str]] = []
        self.cli_timeouts: list[tuple[list[str], float]] = []
        self.pipelines: list[tuple[list[str], list[str]]] = []
        # (stall_timeout_s, max_timeout_s) each flatten ran with — lets a test
        # assert the pipeline uses the config-driven progress deadlines, not a
        # size-scaled timeout.
        self.pipeline_timeouts: list[tuple[float, float]] = []
        self.diff_output = ""
        # Image id -> the bytes its files occupy. Absent: the walk fails.
        self.live_bytes: dict[str, int] = {}
        # Where the container's mounts land, as ``docker inspect`` lists them.
        self.mount_points: list[str] = []

    def _lookup(self, ref: str) -> dict[str, Any] | None:
        """Resolve an image by tag OR by content id, as ``docker`` does — the
        chain-cost probe inspects by tag to get the id, then runs
        ``docker history`` on that id, so a fake keyed only by tag would 404
        the very history call the real daemon answers."""
        img = self.images.get(ref)
        if img is not None:
            return img
        for entry in self.images.values():
            if entry.get("id") == ref:
                return entry
        return None

    async def cli(
        self, argv: list[str], *, timeout_s: float = 30.0, snapshot_timeout: bool = False
    ) -> tuple[int, bytes, bytes]:
        self.calls.append(argv)
        self.cli_timeouts.append((argv, timeout_s))
        sub = argv[1]
        if sub == "stop":
            return 0, b"cid\n", b""
        if sub == "diff":
            return 0, self.diff_output.encode(), b""
        if sub == "inspect" and "--size" in argv:
            # The budgeted writable-layer size-walk: `{{.SizeRw}}` only.
            return 0, f"{self.size_rw}".encode(), b""
        if sub == "inspect" and "{{json .Mounts}}" in argv:
            return 0, json.dumps([{"Destination": m} for m in self.mount_points]).encode(), b""
        if sub == "inspect":
            # The cheap metadata probe: `{{.Image}}\t{{json .Config.Labels}}`.
            out = f"{self.parent_image}\t{json.dumps(self.container_labels)}"
            return 0, out.encode(), b""
        if sub == "image" and len(argv) > 2 and argv[2] == "inspect":
            ref = argv[-1]
            if ref in self.inspect_errors:
                return 1, b"", self.inspect_errors[ref]
            img = self._lookup(ref)
            if img is None:
                return 1, b"", f"Error: No such image: {ref}".encode()
            # Real code inspects ``{{json .Config}}`` (the whole config), then
            # extracts ``.Labels`` — so emit a Config object, not bare labels.
            config = json.dumps({"Labels": img.get("labels", {})})
            out = f"{img['id']}\t{img['size']}\t{img['depth']}\t{config}"
            return 0, out.encode(), b""
        if sub == "run":
            mount = argv[argv.index("--mount") + 1]
            image = mount.removeprefix("type=image,src=").removesuffix(",dst=/image")
            if image not in self.live_bytes:
                return 125, b"", b"docker: Error response from daemon: invalid mount config"
            return 0, f"{self.live_bytes[image]}\t/image\n".encode(), b""
        if sub == "exec" and "du" in argv[-1]:
            # The pre-flatten ephemeral-bytes probe (#2280): a shell pass that
            # emits one ``<bytes>\t<path>`` line per prefix living on the
            # container's own rootfs. Prefixes that are bind mounts emit
            # nothing, because the export does not contain them.
            if not self.ephemeral_bytes:
                return 0, b"", b""
            return 0, f"{self.ephemeral_bytes}\t/tmp\n".encode(), b""
        if sub == "history":
            # ``docker history --no-trunc --format '{{.Size}}'`` — one
            # human-readable per-layer size per line, oldest last. The real CLI
            # renders the FORMATTED field ("1.13GB"), never raw bytes.
            ref = argv[-1]
            img = self._lookup(ref)
            if img is None:
                return 1, b"", f"Error: No such image: {ref}".encode()
            if img["id"] in self.history_fails:
                return 1, b"", b"Error: history unavailable"
            if img["id"] in self.history_output:
                return 0, self.history_output[img["id"]], b""
            chain = img.get("chain", img["size"])
            # Split the chain over the image's layers: the top layer carries
            # the view, the interior carries the dead history, and the rest
            # are empty — one history entry per layer, as the daemon reports.
            view = img["size"]
            lines = [f"{view}B", f"{max(0, chain - view)}B"]
            lines += ["0B"] * max(0, int(img.get("depth", 1)) - len(lines))
            return 0, ("\n".join(lines) + "\n").encode(), b""
        if sub == "commit":
            tag = argv[-1]
            entry: dict[str, Any] = {
                "id": "committed",
                "size": (
                    self.commit_view if self.commit_view is not None else self.size_rw + 100_000
                ),
                "depth": 2,
                "labels": dict(self.container_labels),
            }
            # A commit adds one thin layer over the parent chain; a test that
            # models a real base-relative chain sets ``commit_chain`` so
            # ``docker history`` on the committed image reports the parent's
            # accumulated layer bytes plus that thin layer, not just its view.
            if self.commit_chain is not None:
                entry["chain"] = self.commit_chain
            self.images[tag] = entry
            return 0, b"sha256:committed\n", b""
        raise AssertionError(f"unexpected docker cli: {argv}")

    async def pipeline(
        self,
        producer: list[str],
        consumer: list[str],
        *,
        stall_timeout_s: float,
        max_timeout_s: float,
        stream_filter: Any = None,
    ) -> tuple[int, bytes, bytes]:
        self.pipelines.append((producer, consumer))
        self.pipeline_timeouts.append((stall_timeout_s, max_timeout_s))
        self.stream_filters.append(stream_filter)
        tag = consumer[-1]
        self.images[tag] = {
            "id": "flattened",
            "size": 466_000_000,
            "depth": 1,
            "labels": {"aios.flattened": "true"},
        }
        return 0, b"sha256:flattened\n", b""


@pytest.fixture
def fake_docker(monkeypatch: pytest.MonkeyPatch) -> _FakeDocker:
    fd = _FakeDocker()
    monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", fd.cli)
    monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_pipeline", fd.pipeline)
    # Default to abundant free disk so flatten-path tests are deterministic;
    # the disk-gate tests override this explicitly.
    _set_free_disk(monkeypatch, 1024**4)  # 1 TiB
    return fd


def _committed(fd: _FakeDocker) -> bool:
    return any(c[1] == "commit" for c in fd.calls)


# ── skip-empty floor (the containerd-store amendment) ────────────────────────


class TestSkipEmptyFloor:
    @pytest.mark.asyncio
    async def test_containerd_no_write_sizerw_4096_is_skipped(
        self, fake_docker: _FakeDocker
    ) -> None:
        """The production containerd image store reports ``SizeRw == 4096`` for
        a no-write container, NOT 0. With the default 8 KiB floor this must
        short-circuit to ``skipped_empty`` — otherwise read/chat-only sessions
        grow a chain every idle (§5.7)."""
        fake_docker.size_rw = 4096  # containerd no-write value
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "skipped_empty"
        assert out.image_id is None
        assert not _committed(fake_docker), "a no-write layer must not grow a chain"

    @pytest.mark.asyncio
    async def test_exactly_at_floor_is_skipped(self, fake_docker: _FakeDocker) -> None:
        fake_docker.size_rw = 8192
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "skipped_empty"
        assert not _committed(fake_docker)

    @pytest.mark.asyncio
    async def test_above_floor_commits(self, fake_docker: _FakeDocker) -> None:
        fake_docker.size_rw = 8193
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "committed"
        assert _committed(fake_docker)

    @pytest.mark.asyncio
    async def test_skip_empty_preserves_existing_tag(self, fake_docker: _FakeDocker) -> None:
        """A no-write release on a session that already has a snapshot keeps the
        prior tag canonical (image_id set), so the pointer heals to it."""
        fake_docker.size_rw = 4096
        fake_docker.images["tag:latest"] = {
            "id": "img_S1",  # == parent → lineage gate passes before the skip
            "size": 500_000,
            "depth": 2,
            "labels": {},
        }
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "skipped_empty"
        assert out.image_id == "img_S1"
        assert not _committed(fake_docker)

    @pytest.mark.asyncio
    async def test_high_baseline_no_write_is_skipped(self, fake_docker: _FakeDocker) -> None:
        """containerd-snapshotter / runsc copy-up can put empty SizeRw well
        above 8 KiB. Subtracting the create-time baseline keeps the skip."""
        fake_docker.size_rw = 70_000
        backend = DockerBackend()
        backend._snapshot_baselines["cid"] = 70_000
        out = await backend.snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "skipped_empty"
        assert not _committed(fake_docker), "a no-write layer must not grow a chain"

    @pytest.mark.asyncio
    async def test_high_baseline_tenant_write_at_floor_is_skipped(
        self, fake_docker: _FakeDocker
    ) -> None:
        fake_docker.size_rw = 70_000 + 8192
        backend = DockerBackend()
        backend._snapshot_baselines["cid"] = 70_000
        out = await backend.snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "skipped_empty"
        assert not _committed(fake_docker)

    @pytest.mark.asyncio
    async def test_high_baseline_tenant_write_above_floor_commits(
        self, fake_docker: _FakeDocker
    ) -> None:
        fake_docker.size_rw = 70_000 + 8193
        backend = DockerBackend()
        backend._snapshot_baselines["cid"] = 70_000
        out = await backend.snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "committed"
        assert _committed(fake_docker)

    @pytest.mark.asyncio
    async def test_unstamped_high_sizerw_commits_fail_closed(
        self, fake_docker: _FakeDocker
    ) -> None:
        """The master RED signature: SizeRw above the 8 KiB absolute floor and
        no create-time baseline. Fail closed — commit rather than skip."""
        fake_docker.size_rw = 65536
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "committed"
        assert _committed(fake_docker)

    def test_writable_layer_delta_clamps_negative(self) -> None:
        assert writable_layer_delta(4096, 0) == 4096
        assert writable_layer_delta(70_000, 70_000) == 0
        assert writable_layer_delta(70_000, 80_000) == 0

    @pytest.mark.parametrize(
        ("diff", "tenant"),
        [
            pytest.param("C /root\nA /root/.cache\nC /mnt\nA /mnt/memory\n", set(), id="mounts"),
            pytest.param("C /run\nA /run/aios\nA /run/aios/tool-broker.sock\n", set(), id="link"),
            pytest.param("C /usr\nC /usr/sbin\nA /usr/sbin/docker-init\n", set(), id="init"),
            pytest.param("C /etc\nC /etc/hosts\nA /.dockerenv\n", set(), id="engine-files"),
            pytest.param("C /root\nA /root/blob\n", {"/root", "/root/blob"}, id="new-file"),
            pytest.param("C /usr\nD /usr/x\n", {"/usr", "/usr/x"}, id="deleted-file"),
            # A resumed image already has its mount points, so the engine makes none and
            # a directory above one changes only if the tenant changed it.
            pytest.param("C /root\n", {"/root"}, id="permissions-of-a-parent"),
            pytest.param("D /etc/hosts\n", {"/etc/hosts"}, id="deleted-engine-file"),
            pytest.param("\nbogus\n", set(), id="noise"),
        ],
    )
    def test_tenant_changes(self, diff: str, tenant: set[str]) -> None:
        mount_points = [
            "/workspace",
            "/root/.cache",
            "/mnt/memory/notes",
            "/var/run/aios/tool-broker.sock",
        ]
        assert tenant_changes(diff, mount_points) == tenant

    def test_a_chain_at_the_depth_ceiling_still_fits_in_a_mount_call(self) -> None:
        """Two lower directories per layer, with room for nine-digit snapshot ids and
        for the upper and work directories. Beyond one page the kernel refuses, and
        the session can never start its sandbox again."""
        assert 2 * _FLATTEN_DEPTH_CEILING * len("123456789/fs:") + 400 < 4096

    @pytest.mark.parametrize(
        "diff",
        [
            pytest.param("C /etc/hosts\nC /root\nA /root/blob\n", id="new-file"),
            pytest.param("C /usr\nC /usr/bin\nD /usr/bin/node\n", id="deleted-file"),
            pytest.param("A /mnt/uploads2\n", id="beside-a-mount-point"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_changed_path_commits_though_no_bytes_were_added(
        self, fake_docker: _FakeDocker, diff: str
    ) -> None:
        """The size can hide a change: runsc's create-time SizeRw overshoots, and a
        deletion adds nothing under any runtime."""
        fake_docker.size_rw = 70_000
        fake_docker.mount_points = ["/root/.cache", "/mnt/uploads"]
        fake_docker.diff_output = diff
        backend = DockerBackend()
        backend._snapshot_baselines["cid"] = 70_000
        out = await backend.snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "committed"
        assert _committed(fake_docker)

    @pytest.mark.asyncio
    async def test_paths_the_engine_made_are_not_a_change(self, fake_docker: _FakeDocker) -> None:
        """What a container shows before anything ran in it: its mount points, the init
        binary, and the directories above them."""
        fake_docker.size_rw = 70_000
        fake_docker.mount_points = ["/workspace", "/root/.cache", "/mnt/memory/notes"]
        fake_docker.diff_output = (
            "A /workspace\nC /root\nA /root/.cache\nC /mnt\nA /mnt/memory\n"
            "A /mnt/memory/notes\nC /usr\nC /usr/sbin\nA /usr/sbin/docker-init\n"
            "C /etc\nC /etc/hosts\nA /.dockerenv\n"
        )
        backend = DockerBackend()
        backend._snapshot_baselines["cid"] = 70_000
        out = await backend.snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "skipped_empty"
        assert not _committed(fake_docker)

    @pytest.mark.parametrize("unreadable", ["diff", "{{json .Mounts}}"])
    @pytest.mark.asyncio
    async def test_unreadable_changes_commit_fail_closed(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch, unreadable: str
    ) -> None:
        fake_docker.size_rw = 70_000
        backend = DockerBackend()
        backend._snapshot_baselines["cid"] = 70_000
        real_cli = fake_docker.cli

        async def failing(
            argv: list[str], *, timeout_s: float = 30.0, snapshot_timeout: bool = False
        ) -> tuple[int, bytes, bytes]:
            if unreadable in argv:
                return 1, b"", b"failed"
            return await real_cli(argv, timeout_s=timeout_s, snapshot_timeout=snapshot_timeout)

        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", failing)
        out = await backend.snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "committed"
        assert _committed(fake_docker)

    @pytest.mark.asyncio
    async def test_a_layer_that_plainly_changed_is_not_compared(
        self, fake_docker: _FakeDocker
    ) -> None:
        """The comparison reads the whole filesystem, so it runs only when it decides."""
        await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert not [call for call in fake_docker.calls if call[1] == "diff"]


def _create_spec() -> SandboxSpec:
    return SandboxSpec(
        session_id="sess_baseline",
        instance_id="inst_baseline",
        workspace=Mount(host_path=Path("/tmp/ws"), sandbox_path="/workspace"),
        extra_mounts=(),
        environment={},
        labels={
            MANAGED_LABEL_KEY: MANAGED_LABEL_VALUE,
            INSTANCE_LABEL_KEY: "inst_baseline",
            SESSION_LABEL_KEY: "sess_baseline",
        },
        network_policy=UnrestrictedNetworking(),
        host_gateway_alias=None,
        image="aios-sandbox:test",
    )


class TestSnapshotBaselineStamp:
    @pytest.mark.asyncio
    async def test_create_stamps_sizerw_onto_handle_and_backend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def fake_run(
            argv: list[str], *, timeout_s: float = 30.0, snapshot_timeout: bool = False
        ) -> tuple[int, bytes, bytes]:
            del timeout_s, snapshot_timeout
            if argv[1:3] == ["image", "inspect"]:
                return 0, b"sha256:base\t1\t1\t{}\n", b""
            if argv[1] == "run":
                return 0, b"cid123deadbeef\n", b""
            if argv[1] == "inspect" and "--size" in argv:
                return 0, b"4096\n", b""
            # Notably no ``docker diff``: it reads the whole filesystem.
            raise AssertionError(f"unexpected docker cli: {argv}")

        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", fake_run)
        backend = DockerBackend()
        handle = await backend.create(_create_spec())
        assert handle.snapshot_baseline_bytes == 4096
        assert backend._snapshot_baselines[handle.sandbox_id] == 4096

    @pytest.mark.asyncio
    async def test_create_survives_unparseable_sizerw(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def fake_run(
            argv: list[str], *, timeout_s: float = 30.0, snapshot_timeout: bool = False
        ) -> tuple[int, bytes, bytes]:
            del timeout_s, snapshot_timeout
            if argv[1:3] == ["image", "inspect"]:
                return 0, b"sha256:base\t1\t1\t{}\n", b""
            if argv[1] == "run":
                return 0, b"cid123deadbeef\n", b""
            if argv[1] == "inspect":
                return 0, b"not-a-number\n", b""
            raise AssertionError(f"unexpected docker cli: {argv}")

        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", fake_run)
        handle = await DockerBackend().create(_create_spec())
        assert handle.snapshot_baseline_bytes is None


# ── lineage gate truth table ─────────────────────────────────────────────────


class TestLineageGate:
    @pytest.mark.asyncio
    async def test_tag_absent_commits_first_snapshot(self, fake_docker: _FakeDocker) -> None:
        # No tag in the image table → first snapshot → commit.
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "committed"

    @pytest.mark.asyncio
    async def test_tag_id_equals_corpse_parent_commits(self, fake_docker: _FakeDocker) -> None:
        """The corpse is a direct child of the current tag → committing advances
        the chain (the normal second-and-later idle cycle)."""
        fake_docker.parent_image = "img_S1"
        fake_docker.images["tag:latest"] = {
            "id": "img_S1",
            "size": 500_000,
            "depth": 2,
            "labels": {},
        }
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "committed"
        assert _committed(fake_docker)

    @pytest.mark.asyncio
    async def test_tag_moved_past_corpse_is_skipped_stale(self, fake_docker: _FakeDocker) -> None:
        """The tag is a child of the corpse's parent (crash-between-commit-and-rm,
        content-equal residue) → discard the corpse without a commit."""
        fake_docker.parent_image = "img_S1"
        fake_docker.images["tag:latest"] = {
            "id": "img_S2",  # tag has moved past the corpse's parent
            "size": 700_000,
            "depth": 3,
            "labels": {},
        }
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "skipped_stale"
        assert out.image_id == "img_S2"
        assert not _committed(fake_docker), "skipped_stale must never commit live-discarding work"


# ── flatten triggers ─────────────────────────────────────────────────────────


class TestSnapshotTimeoutBudget:
    @pytest.mark.asyncio
    async def test_commit_budget_is_calibrated_from_size_walk_throughput(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_docker.size_rw = 3_370_000_000
        ticks = iter((100.0, 164.02, 200.0, 500.0))
        monkeypatch.setattr("aios.sandbox.backends.docker.monotonic", lambda: next(ticks))

        await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        commit_timeout = next(
            timeout for argv, timeout in fake_docker.cli_timeouts if argv[1] == "commit"
        )

        # The old fixed 50 MB/s coefficient allowed only 67.4s. Calibrating
        # from the observed 64.02s stat walk, with room for read+compression,
        # must allow this real corpse several minutes.
        assert commit_timeout == pytest.approx(640.2)

    @pytest.mark.asyncio
    async def test_incident_scale_corpse_salvages_within_its_computed_budget(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The reviewer's verification bar for Defect A: a corpse whose commit
        legitimately needs minutes must SALVAGE, not time out.

        Replays the 2026-07-23 outage corpse (3.37 GB writable layer, 64.02 s
        stat walk) and drives commit against a clock that consumes 300 s of
        wall time — far past the old fixed-coefficient budget of 67.44 s, which
        is what produced the 22 h fail-closed outage. The commit must be
        allowed to finish under the measured-throughput budget.
        """
        fake_docker.size_rw = 3_370_000_000
        walk_seconds = 64.02
        legacy_budget = fake_docker.size_rw * 20e-9  # the unachievable 67.44 s
        commit_seconds = 300.0  # what this corpse really costs on prod hardware

        ticks = iter((100.0, 100.0 + walk_seconds, 200.0, 200.0 + commit_seconds))
        monkeypatch.setattr("aios.sandbox.backends.docker.monotonic", lambda: next(ticks))

        real_cli = fake_docker.cli

        async def _cli(
            argv: list[str], *, timeout_s: float = 30.0, snapshot_timeout: bool = False
        ) -> tuple[int, bytes, bytes]:
            if argv[1] == "commit" and commit_seconds > timeout_s:
                raise SandboxBackendError(
                    f"docker cli timed out after {timeout_s}s: {' '.join(argv)}"
                )
            return await real_cli(argv, timeout_s=timeout_s, snapshot_timeout=snapshot_timeout)

        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", _cli)

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "committed"
        commit_timeout = next(
            timeout for argv, timeout in fake_docker.cli_timeouts if argv[1] == "commit"
        )
        assert commit_timeout > commit_seconds
        assert commit_timeout > legacy_budget  # the old constant could never have passed

    @pytest.mark.asyncio
    async def test_inspect_size_walk_gets_generous_timeout(self, fake_docker: _FakeDocker) -> None:
        """The ``docker inspect --size`` writable-layer walk must NOT run on the
        blanket 30s CLI bound. ``--size`` stat-walks the corpse's RW layer, so a
        large corpse would time out here before commit is even reached — the one
        size-scaling call #1838 left unbudgeted — wedging salvage (the breaker's
        half-open re-probe then re-hits the same 30s wall forever).
        """
        fake_docker.size_rw = 12_000_000_000  # large, slow-to-walk corpse
        await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        size_walk_timeout = next(
            t for argv, t in fake_docker.cli_timeouts if argv[1] == "inspect" and "--size" in argv
        )
        assert size_walk_timeout == get_settings().sandbox_inspect_size_timeout_seconds

    @pytest.mark.asyncio
    async def test_inspect_metadata_stays_on_blanket_timeout(
        self, fake_docker: _FakeDocker
    ) -> None:
        """The cheap metadata inspect (parent image + labels, no ``--size``) is a
        management call and stays on the blanket bound — only the data-walking
        ``--size`` probe is budgeted. This is the split that makes the module
        comment's 'metadata on the blanket bound, data-walk budgeted' literally true.
        """
        await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        meta_timeout = next(
            t
            for argv, t in fake_docker.cli_timeouts
            if argv[1] == "inspect" and "--size" not in argv
        )
        assert meta_timeout == 30.0


class TestFlattenTriggers:
    @pytest.mark.asyncio
    async def test_over_budget_flattens_not_commits(self, fake_docker: _FakeDocker) -> None:
        """Projected unique bytes over the per-session budget → flatten
        (the primary trigger on the containerd store, §1/§5.6)."""
        fake_docker.size_rw = 5_000_000_000  # 5 GB written
        out = await DockerBackend().snapshot(
            "cid",
            "tag:latest",
            empty_floor_bytes=8192,
            flatten_if_unique_bytes_over=4 * 1024 * 1024 * 1024,
        )
        assert out.kind == "flattened"
        assert fake_docker.pipelines, "flatten must run export|import"
        assert not _committed(fake_docker)

    @pytest.mark.asyncio
    async def test_depth_ceiling_flattens(self, fake_docker: _FakeDocker) -> None:
        """The depth backstop fires at the ceiling even under budget."""
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": 500_000,
            "depth": _FLATTEN_DEPTH_CEILING - 1,  # +1 hits the ceiling
            "labels": {},
        }
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "flattened"
        assert fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_under_budget_commits(self, fake_docker: _FakeDocker) -> None:
        fake_docker.size_rw = 1_000_000
        out = await DockerBackend().snapshot(
            "cid",
            "tag:latest",
            empty_floor_bytes=8192,
            flatten_if_unique_bytes_over=4 * 1024 * 1024 * 1024,
        )
        assert out.kind == "committed"
        assert not fake_docker.pipelines


# ── chain cost vs. the .Size view (#2349) ────────────────────────────────────


GB = 1000**3
GIB = 1024**3


class TestChainCostTriggers:
    """The server-b defect: the trigger measured the image VIEW (``.Size``),
    which charges a superseded byte once however many copies overlay still
    holds in the interior layers. Three live chains held ~65 GB for ~23 GB of
    content, under a 12 GiB budget and far under the 200-layer ceiling, so
    nothing ever flattened — both controls correct by their own metric, both
    structurally unable to fire.
    """

    @staticmethod
    def _parent(fake_docker: _FakeDocker, *, view: int, chain: int, depth: int = 16) -> None:
        """The corpse's parent: ``view`` bytes of content, ``chain`` on disk."""
        fake_docker.parent_image = "img_S1"
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": view,
            "chain": chain,
            "depth": depth,
            "labels": {},
        }

    @pytest.mark.asyncio
    async def test_seat_chain_over_budget_flattens_though_the_view_is_under_it(
        self, fake_docker: _FakeDocker
    ) -> None:
        """The seat session, to scale: view 6.6 GB, chain 20.1 GB, budget 12 GiB.

        The view is under budget (6.6 < 12), so the pre-#2349 trigger committed
        another layer — every idle exit, forever. The chain is over it, and a
        flatten is the only thing that reclaims the 13.5 GB of dead history.
        """
        self._parent(fake_docker, view=6_600 * 1000**2, chain=20_100 * 1000**2)
        fake_docker.size_rw = 1_500 * 1000**2  # du -x / inside the container

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=12 * GIB
        )

        assert out.kind == "flattened"
        assert fake_docker.pipelines, "flatten must run export|import"
        assert not _committed(fake_docker)

    @pytest.mark.asyncio
    async def test_chain_close_to_the_view_still_commits(self, fake_docker: _FakeDocker) -> None:
        """NEGATIVE CONTROL: view 6 GB, chain 7 GB, budget 12 GiB → commit.

        A chain that is mostly live content has nothing for a flatten to
        reclaim, and a flatten is far more expensive than a commit. Neither
        trigger may fire: the chain is under budget and under the ratio.
        """
        self._parent(fake_docker, view=6 * GB, chain=7 * GB)
        fake_docker.size_rw = 1_000_000

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=12 * GIB
        )

        assert out.kind == "committed"
        assert not fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_dead_history_ratio_flattens_with_no_budget_at_all(
        self, fake_docker: _FakeDocker
    ) -> None:
        """``chain > K * view`` fires even when no budget is configured.

        The depth ceiling is the only other budget-less backstop and it sits at
        200 layers; the observed chains were 16/53/96 deep, so a budget-less
        session could grow dead history indefinitely without ever reaching it.
        """
        self._parent(fake_docker, view=1 * GB, chain=3 * GB)
        fake_docker.size_rw = 1_000_000

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "flattened"
        assert fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_ratio_is_a_strict_threshold(self, fake_docker: _FakeDocker) -> None:
        """Exactly K times is NOT dead-history enough — half the chain is live."""
        self._parent(fake_docker, view=1 * GB, chain=2 * GB)
        fake_docker.size_rw = 1_000_000

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "committed"
        assert not fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_chain_is_measured_by_docker_history_not_inspect_size(
        self, fake_docker: _FakeDocker
    ) -> None:
        """The falsifier for the whole remedy: the decision must consult layer
        sizes. If it only ever ran ``image inspect``, it would be reading the
        view again under a new name."""
        self._parent(fake_docker, view=6 * GB, chain=20 * GB)
        fake_docker.size_rw = 1_000_000

        await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=12 * GIB
        )

        history = [c for c in fake_docker.calls if c[1] == "history"]
        assert history, "chain cost must come from docker history, not .Size"
        assert "--no-trunc" in history[0] and "{{.Size}}" in history[0]

    @pytest.mark.asyncio
    async def test_chain_cost_is_cached_per_image_id(self, fake_docker: _FakeDocker) -> None:
        """Image ids are content-addressed, so a measured chain can never go
        stale — probing per snapshot would pay a daemon round trip for an
        answer that cannot have changed."""
        self._parent(fake_docker, view=6 * GB, chain=20 * GB)
        fake_docker.size_rw = 1_000_000
        backend = DockerBackend()

        assert (await backend.image_disk_cost("img_S1")).chain == 20 * GB
        probes = len([c for c in fake_docker.calls if c[1] == "history"])
        assert (await backend.image_disk_cost("img_S1")).chain == 20 * GB
        assert len([c for c in fake_docker.calls if c[1] == "history"]) == probes

    @pytest.mark.asyncio
    async def test_unreadable_history_reports_the_view_and_no_chain(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A history probe that cannot answer must not report a chain CHEAPER
        than the view we can already prove, and must not fail the snapshot —
        refusing to snapshot is how a session gets stranded."""
        self._parent(fake_docker, view=6 * GB, chain=20 * GB)
        real_cli = fake_docker.cli

        async def cli(
            argv: list[str], *, timeout_s: float = 30.0, snapshot_timeout: bool = False
        ) -> tuple[int, bytes, bytes]:
            if argv[1] == "history":
                return 1, b"", b"Error: daemon hiccup"
            return await real_cli(argv, timeout_s=timeout_s, snapshot_timeout=snapshot_timeout)

        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", cli)

        cost = await DockerBackend().image_disk_cost("img_S1")
        # The view survives, but it is NOT passed off as the chain: a caller
        # that subtracted a base chain from it would be mixing units.
        assert cost.view == 6 * GB
        assert cost.chain is None


class TestBaseRelativeChainTriggers:
    """Regression coverage for company#383 F1/F2: the chain-cost accounting must
    be BASE-RELATIVE. The dead-history flatten trigger must fire only on dead
    history in the layers THIS SESSION added on top of its base — a flatten
    cannot reclaim (and would only duplicate) dead history inside the shared
    base image. And the snapshot commit path must record the SAME chain-cost
    denomination the GC pointer-heal path and the pool budget enforce against,
    so the over-limit signal fires for exactly the chains this feature exists
    to catch.

    Every scenario below models a real session: the corpse's parent carries an
    ``aios.base_image`` label pointing at a shared base image that itself owns a
    long internal chain. The pre-existing ``TestChainCostTriggers`` cases all
    use base-LESS parents, so they cannot see either defect.
    """

    BASE_REF = "base:latest"

    @classmethod
    def _base(cls, fake_docker: _FakeDocker, *, view: int, chain: int, depth: int = 8) -> None:
        """A shared base image: ``view`` bytes of content, ``chain`` on disk."""
        fake_docker.images[cls.BASE_REF] = {
            "id": "base_img",
            "size": view,
            "chain": chain,
            "depth": depth,
            "labels": {},
        }

    @classmethod
    def _parent_on_base(
        cls, fake_docker: _FakeDocker, *, view: int, chain: int, depth: int = 16
    ) -> None:
        """The corpse's parent, built on the shared base. The container carries
        the ``aios.base_image`` label so ``snapshot`` resolves the base."""
        fake_docker.parent_image = "img_S1"
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": view,
            "chain": chain,
            "depth": depth,
            "labels": {"aios.base_image": cls.BASE_REF},
        }
        fake_docker.container_labels = {"aios.base_image": cls.BASE_REF}

    @pytest.mark.asyncio
    async def test_first_snapshot_does_not_flatten_on_base_internal_dead_history(
        self, fake_docker: _FakeDocker
    ) -> None:
        """F1 (BLOCKING): a session's FIRST snapshot — parent IS the base — must
        COMMIT when its own added layers are small and mostly-live, even if the
        base image's own chain is many times its own view.

        Probe P1 scale: base view 1 GB / chain 3 GB (the ordinary
        ``apt-get install … && rm -rf /var/lib/apt/lists`` shape), size_rw 5 MB,
        budget 12 GiB. A base-relative trigger sees ~5 MB of live added content
        and commits; the buggy whole-chain-vs-whole-view ratio sees the base's
        3:1 dead history and flattens every session on that base, every idle,
        forever — a flatten that reclaims nothing and duplicates the base."""
        self._base(fake_docker, view=1 * GB, chain=3 * GB)
        # First snapshot: the corpse's parent IS the base image.
        fake_docker.parent_image = "base_img"
        fake_docker.images["base_img"] = fake_docker.images[self.BASE_REF]
        fake_docker.container_labels = {"aios.base_image": self.BASE_REF}
        fake_docker.size_rw = 5 * 1000**2  # 5 MB of live added content

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=12 * GIB
        )

        assert out.kind == "committed", "must commit — the added layers are tiny and live"
        assert not fake_docker.pipelines, "a flatten here reclaims nothing and duplicates the base"

    @pytest.mark.asyncio
    async def test_base_relative_dead_history_still_flattens_when_added_layers_are_dead(
        self, fake_docker: _FakeDocker
    ) -> None:
        """OVER-CORRECTION GUARD for F1: base-relative must not degrade into
        'never flatten on dead history'. A session whose OWN added layers carry
        the dead history (added chain 8 GB over an added view 1 GB, on a cheap
        1 GB/1 GB base ⇒ 7 GB of session-added dead history, > 2x the 1 GB of
        session-added live view) must still flatten, with no budget at all."""
        self._base(fake_docker, view=1 * GB, chain=1 * GB)
        # parent view = base_view + added_live; parent chain = base_chain + added_chain
        self._parent_on_base(fake_docker, view=2 * GB, chain=9 * GB)
        fake_docker.size_rw = 1_000_000

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "flattened", "session-added dead history must still trigger a flatten"
        assert fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_fully_dead_added_chain_flattens_with_no_budget(
        self, fake_docker: _FakeDocker
    ) -> None:
        """A write-then-delete session has no net view growth but a costly chain.

        Clamping the added view at zero must not exempt this maximally dead
        history from the budget-less ratio trigger.
        """
        self._base(fake_docker, view=1 * GB, chain=1 * GB)
        self._parent_on_base(fake_docker, view=1 * GB, chain=11 * GB)
        fake_docker.size_rw = 1_000_000

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "flattened"
        assert fake_docker.pipelines, "flatten must run export|import"
        assert not _committed(fake_docker)

    @pytest.mark.asyncio
    async def test_committed_unique_bytes_is_chain_denominated_like_the_gc_heal(
        self, fake_docker: _FakeDocker
    ) -> None:
        """F2 (BLOCKING): the commit path must record the on-disk CHAIN cost
        (base-relative), the same quantity the GC pointer-heal and the pool
        budget enforce against — not the ``.Size`` view.

        Probe P2b scale: parent view 6 GB / chain 11 GB over a 1 GB/1 GB base,
        high budget ⇒ commit path. The session's added chain cost is
        11 - 1 = 10 GB; the view delta is only 6 - 1 = 5 GB. Recorded as the
        view, the same image is 0-to-5 GB to the commit writer while the GC
        writer sees 10 GB — the over-limit notice (registry.py:1779) then never
        fires for the very chains this feature exists to catch."""
        self._base(fake_docker, view=1 * GB, chain=1 * GB)
        self._parent_on_base(fake_docker, view=6 * GB, chain=11 * GB)
        fake_docker.size_rw = 1_000_000
        # The committed image inherits the parent's chain (a commit adds one
        # thin layer over the parent chain) and the base label.
        fake_docker.commit_view = 6 * GB
        fake_docker.commit_chain = 11 * GB

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=64 * GIB
        )

        assert out.kind == "committed"
        # Base-relative chain cost: (parent_chain + one thin layer) - base_chain
        # must be ~10 GB, NOT the 5 GB view delta.
        assert out.unique_bytes >= 9 * GB, (
            f"snapshot_bytes must be chain-denominated (≈10 GB), got {out.unique_bytes} "
            "— the .Size view (≈5 GB) leaves the over-limit notice unreachable"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("budget", [None, 4 * GIB], ids=["no_budget", "default_budget"])
    async def test_small_reclaim_does_not_flatten_and_duplicate_the_base(
        self, fake_docker: _FakeDocker, budget: int | None
    ) -> None:
        """BLOCKING (company#383 F1 headline clause): the dead-history ratio is
        scale-free, so a few MB of session-added dead history over a 2 GB base
        trips the ``added_chain > K * added_view`` ratio and flattens — but a
        flatten writes a STANDALONE ~2 GB copy of the base to reclaim ~45 MB,
        net disk +~1.955 GB per session. The trigger must fire only when the
        flatten it causes actually reduces total on-disk bytes, i.e. when the
        session-added dead history it can reclaim outweighs the base it would
        un-share and duplicate.

        Shared base view 2 GB / chain 2 GB; parent view 2 GB + 5 MB, chain
        2 GB + 50 MB ⇒ added view 5 MB, added chain 50 MB, reclaimable 45 MB —
        proportionally dead (50 > 2*5) but a tiny absolute reclaim against a
        2 GB base. Must COMMIT under both ``None`` and the default 4 GiB budget
        (``over_budget`` cannot mask it: projected unique ≈ 50 MB ≪ 4 GiB)."""
        self._base(fake_docker, view=2 * GB, chain=2 * GB)
        self._parent_on_base(fake_docker, view=2 * GB + 5 * 1000**2, chain=2 * GB + 50 * 1000**2)
        fake_docker.size_rw = 1_000_000  # 1 MB

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=budget
        )

        assert out.kind == "committed", (
            "a flatten here writes a standalone ~2 GB base copy to reclaim ~45 MB — "
            "net disk goes UP"
        )
        assert not fake_docker.pipelines, "no export|import pipeline may run"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("budget", [None, 4 * GIB], ids=["no_budget", "default_budget"])
    async def test_four_kib_of_dead_history_never_buys_a_base_copy(
        self, fake_docker: _FakeDocker, budget: int | None
    ) -> None:
        """Degenerate case: 4 KB of session-added chain, zero added view. The
        ratio sees 100% dead history and (pre-fix) flattens — paying ~2 GB to
        reclaim 4 KB. The absolute-reclaim floor must veto it."""
        self._base(fake_docker, view=2 * GB, chain=2 * GB)
        self._parent_on_base(fake_docker, view=2 * GB, chain=2 * GB + 4096)
        fake_docker.size_rw = 1_000_000  # 1 MB

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=budget
        )

        assert out.kind == "committed", "4 KB of dead history must never buy a multi-GB copy"
        assert not fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_reclaim_between_base_view_and_base_chain_flattens(
        self, fake_docker: _FakeDocker
    ) -> None:
        """P1: ``_flatten`` is ``export | import`` of the container's CURRENT
        view — it copies the base's VIEW, never its history, and the shared
        base's chain stays resident either way. So flatten - commit =
        base_view - reclaimable, and the break-even is the base VIEW.

        Base 1 GB view / 10 GB chain; session added 5 GB of chain over 1 GB
        of view ⇒ 4 GB reclaimable: base_view (1) < 4 <= base_chain (10).
        Flattening writes ~2 GB and frees 5 GB; a base_chain gate refused it,
        and with no budget nothing else would ever reclaim it short of the
        depth ceiling."""
        self._base(fake_docker, view=1 * GB, chain=10 * GB)
        self._parent_on_base(fake_docker, view=2 * GB, chain=15 * GB)
        fake_docker.size_rw = 1_000_000

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "flattened", "4 GB reclaim for a 1 GB view copy must flatten"
        assert fake_docker.pipelines


class TestAlreadyFlattenedParent:
    """A flattened image's dead history is what was committed on top of it.

    Its ``.Size`` is no guide. On the containerd store that is the compressed
    size, so an image straight out of a flatten, with nothing dead in it at all,
    read as "more than half dead" whenever its content compressed past 2x. Every
    worker restart then rewrote every such sandbox in full. The largest one
    (11.5 GB, 5.4 GB compressed) was without a sandbox for 20 minutes each time.
    """

    @staticmethod
    def _parent(
        fake_docker: _FakeDocker, *, layers: list[str], compressed: int, budget_base: bool = True
    ) -> None:
        """``layers`` is the ``docker history`` body, newest first; the last one
        is the flattened filesystem."""
        fake_docker.parent_image = "img_S1"
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": compressed,
            "depth": len(layers),
            "labels": {"aios.flattened": "true"},
        }
        fake_docker.history_output["img_S1"] = ("\n".join(layers) + "\n").encode()
        if budget_base:
            fake_docker.container_labels = {"aios.base_image": "base:latest"}
            fake_docker.images["base:latest"] = {
                "id": "base",
                "size": 141 * 1000**2,
                "chain": 547 * 1000**2,
                "depth": 10,
                "labels": {},
            }

    async def _snapshot(self, *, budget: int | None = 12 * GIB) -> str:
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=budget
        )
        return out.kind

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_base", [True, False])
    async def test_compressible_image_is_not_rewritten(
        self, fake_docker: _FakeDocker, with_base: bool
    ) -> None:
        """The production numbers: 11.5 GB flat, 5.4 GB compressed, 82 MB new."""
        self._parent(
            fake_docker, layers=["11.5GB"], compressed=5_405 * 1000**2, budget_base=with_base
        )
        fake_docker.size_rw = 82 * 1000**2
        assert await self._snapshot() == "committed"
        assert not fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_stays_a_commit_as_small_layers_pile_up(self, fake_docker: _FakeDocker) -> None:
        self._parent(fake_docker, layers=["82MB"] * 9 + ["11.5GB"], compressed=5_800 * 1000**2)
        fake_docker.size_rw = 82 * 1000**2
        assert await self._snapshot(budget=None) == "committed"

    @pytest.mark.asyncio
    async def test_flattens_once_commits_outweigh_the_flattened_layer(
        self, fake_docker: _FakeDocker
    ) -> None:
        """2.5 GB on disk over a 1 GB filesystem: real dead history, reclaimed
        even though the image compresses so well that ``.Size`` is tiny."""
        self._parent(fake_docker, layers=["700MB", "800MB", "1GB"], compressed=900 * 1000**2)
        assert await self._snapshot(budget=None) == "flattened"

    @pytest.mark.asyncio
    async def test_exactly_twice_is_not_enough(self, fake_docker: _FakeDocker) -> None:
        self._parent(fake_docker, layers=["1GB", "1GB"], compressed=300 * 1000**2)
        assert await self._snapshot(budget=None) == "committed"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("layers", "live", "kind"),
        [
            # Everything in it is in use. A rewrite would take minutes and free nothing,
            # and the next save would find it over budget again.
            (["82MB", "13.2GB"], 13_282 * 1000**2, "committed"),
            # 5 GB of the flattened layer was deleted, which adds next to nothing on top.
            (["1MB", "13.2GB"], 8_200 * 1000**2, "flattened"),
            # Replaced rather than deleted.
            (["4GB", "11.5GB"], 11_500 * 1000**2, "flattened"),
            # Exactly a fifth dead, then a little more.
            (["3GB", "12GB"], 12_000 * 1000**2, "committed"),
            (["3GB", "12GB"], 11_999 * 1000**2, "flattened"),
        ],
    )
    async def test_over_budget_is_rewritten_only_to_free_something(
        self, fake_docker: _FakeDocker, layers: list[str], live: int, kind: str
    ) -> None:
        self._parent(fake_docker, layers=layers, compressed=6_000 * 1000**2)
        fake_docker.live_bytes["img_S1"] = live
        assert await self._snapshot() == kind

    @pytest.mark.asyncio
    async def test_budget_charges_what_accounting_charges(self, fake_docker: _FakeDocker) -> None:
        """13.2 GB is over a 12 GiB budget, and the session is told so. Less the
        547 MB base it no longer shares, it would read as under."""
        self._parent(fake_docker, layers=["13.2GB"], compressed=6_000 * 1000**2)
        fake_docker.live_bytes["img_S1"] = 8_000 * 1000**2
        assert await self._snapshot() == "flattened"

    @pytest.mark.asyncio
    async def test_unmeasured_contents_never_buy_a_rewrite(self, fake_docker: _FakeDocker) -> None:
        self._parent(fake_docker, layers=["3GB", "11.5GB"], compressed=6_000 * 1000**2)
        with capture_logs() as logs:
            assert await self._snapshot() == "committed"
        assert "sandbox.live_bytes_unavailable" in [entry["event"] for entry in logs]

    @pytest.mark.asyncio
    async def test_the_walk_executes_nothing_from_the_tenants_image(
        self, fake_docker: _FakeDocker
    ) -> None:
        """The image to run is the first argument that is not an option."""
        self._parent(fake_docker, layers=["13.2GB"], compressed=6_000 * 1000**2)
        await self._snapshot()
        (walk,) = [call for call in fake_docker.calls if call[1] == "run"]
        after_mount = walk[walk.index("--mount") + 2 :]
        assert next(arg for arg in after_mount if arg[0] != "-") == get_settings().docker_image
        assert "--network=none" in walk and "--pull=never" in walk

    @pytest.mark.asyncio
    @pytest.mark.parametrize("budget", [None, 12 * GIB])
    async def test_an_image_within_its_budget_is_not_walked(
        self, fake_docker: _FakeDocker, budget: int | None
    ) -> None:
        self._parent(fake_docker, layers=["82MB", "11.5GB"], compressed=5_405 * 1000**2)
        assert await self._snapshot(budget=budget) == "committed"
        assert not [call for call in fake_docker.calls if call[1] == "run"]

    @pytest.mark.asyncio
    async def test_a_rewrite_is_timed_for_the_uncompressed_export(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """11.5 GB that compresses to 5.4 GB got 216 s, half of what it needed. The
        rewrite was cut off, and so was the retry at 432 s."""
        monkeypatch.setattr("aios.sandbox.backends.docker._FLATTEN_DEPTH_CEILING", 2)
        self._parent(fake_docker, layers=["11.5GB"], compressed=5_405 * 1000**2)
        fake_docker.size_rw = 82 * 1000**2
        assert await self._snapshot() == "flattened"
        # 11.582 GB at the default 20 ns/B, times the 2x margin.
        assert fake_docker.pipeline_timeouts[0][1] == pytest.approx(463.28)

    @pytest.mark.asyncio
    async def test_unreadable_history_never_buys_a_rewrite(self, fake_docker: _FakeDocker) -> None:
        self._parent(fake_docker, layers=["11.5GB"], compressed=5_405 * 1000**2)
        fake_docker.history_fails.add("img_S1")
        assert await self._snapshot(budget=None) == "committed"

    @pytest.mark.asyncio
    async def test_first_layer_survives_the_cache(self, fake_docker: _FakeDocker) -> None:
        self._parent(fake_docker, layers=["82MB", "11.5GB"], compressed=5_405 * 1000**2)
        backend = DockerBackend()
        first = await backend.image_disk_cost("img_S1")
        assert first == await backend.image_disk_cost("img_S1")
        assert (first.chain, first.first_layer) == (11_582_000_000, 11_500_000_000)
        assert sum(1 for c in fake_docker.calls if c[1] == "history") == 1


class TestChainUnitMismatch:
    """A failed ``docker history`` probe leaves that image measured as its VIEW
    (``.Size``), not its chain. Subtracting a successfully measured base CHAIN
    from a child VIEW (or a base VIEW from a child chain) mixes units: the
    accounting can clamp to 0 — silencing the pool budget and the
    ``snapshot_bytes`` notice — and the trigger can see phantom dead history
    and flatten a session into a private copy of its base. The base is only
    subtracted when BOTH sides were measured as chains."""

    BASE_REF = "base:latest"

    @classmethod
    def _apt_shaped_base(cls, fake_docker: _FakeDocker) -> None:
        """A shared base whose own chain is 3x its view (the ordinary
        ``apt-get install … && rm -rf /var/lib/apt/lists`` shape)."""
        fake_docker.images[cls.BASE_REF] = {
            "id": "base_img",
            "size": 2 * GB,
            "chain": 6 * GB,
            "depth": 8,
            "labels": {},
        }

    @classmethod
    def _parent_on_base(cls, fake_docker: _FakeDocker, *, view: int, chain: int) -> None:
        fake_docker.parent_image = "img_S1"
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": view,
            "chain": chain,
            "depth": 16,
            "labels": {"aios.base_image": cls.BASE_REF},
        }
        fake_docker.container_labels = {"aios.base_image": cls.BASE_REF}

    @pytest.mark.asyncio
    async def test_child_probe_fails_base_chain_ok_is_never_accounted_zero(
        self, fake_docker: _FakeDocker
    ) -> None:
        """Child history fails ⇒ child reads its 3 GB VIEW; the base's CHAIN
        (6 GB) measured fine. ``3 GB view - 6 GB chain`` clamps to 0 though the
        session added 3 GB of layers: the over-limit notice and pool reclaim
        go silent. The figure must be at least the like-for-like
        view-minus-view lower bound, and never 0."""
        self._apt_shaped_base(fake_docker)
        self._parent_on_base(fake_docker, view=3 * GB, chain=9 * GB)
        fake_docker.size_rw = 1_000_000
        fake_docker.commit_view = 3 * GB
        fake_docker.commit_chain = 9 * GB
        fake_docker.history_fails = {"committed"}

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "committed"
        assert out.unique_bytes > 0, "an unmeasurable chain must never be accounted as 0 bytes"
        assert out.unique_bytes >= 3 * GB - 2 * GB, "below even the view-minus-view lower bound"

    @pytest.mark.asyncio
    async def test_base_probe_fails_does_not_buy_a_base_copy(
        self, fake_docker: _FakeDocker
    ) -> None:
        """Base history fails ⇒ base reads its 2 GB VIEW against the parent's
        measured 6.5 GB CHAIN. Mixed, the session appears to have added 4.5 GB
        of chain over 0.1 GB of view — phantom dead history that clears the
        ``reclaimable > base_chain`` gate against the 2 GB base VIEW, so the
        snapshot flattens into a standalone copy of a 6 GB-on-disk base to
        reclaim 0.4 GB. A trigger that cannot measure both sides in one unit
        must not take the disk-costly flatten on the strength of a guess."""
        self._apt_shaped_base(fake_docker)
        fake_docker.history_fails = {"base_img"}
        self._parent_on_base(fake_docker, view=2 * GB + 100 * 1000**2, chain=6 * GB + 500 * 1000**2)
        fake_docker.size_rw = 1_000_000

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "committed", "mixed units invented dead history and flattened"
        assert not fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_base_probe_fails_accounting_does_not_subtract_a_view_from_a_chain(
        self, fake_docker: _FakeDocker
    ) -> None:
        """Design pin for the base-fails accounting case: with only the child
        measured as a chain there is no like-for-like base figure to subtract,
        so the child is charged its full chain (over-count: the safe side for
        disk), never ``child chain - base view``."""
        self._apt_shaped_base(fake_docker)
        fake_docker.history_fails = {"base_img"}
        self._parent_on_base(fake_docker, view=3 * GB, chain=9 * GB)
        fake_docker.size_rw = 1_000_000
        fake_docker.commit_view = 3 * GB
        fake_docker.commit_chain = 9 * GB

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "committed"
        assert out.unique_bytes == 9 * GB

    @pytest.mark.asyncio
    async def test_both_probes_fail_write_then_delete_is_never_accounted_zero(
        self, fake_docker: _FakeDocker
    ) -> None:
        """Both probes fail ⇒ both read as views. A write-then-delete session's
        view equals the base's view, so view-minus-view is 0 though the session
        holds real layers. Unmeasurable must not read as free."""
        self._apt_shaped_base(fake_docker)
        fake_docker.history_fails = {"base_img", "img_S1", "committed"}
        self._parent_on_base(fake_docker, view=2 * GB, chain=9 * GB)
        fake_docker.size_rw = 1_000_000
        fake_docker.commit_view = 2 * GB
        fake_docker.commit_chain = 9 * GB

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.unique_bytes > 0, "an unmeasurable chain must never be accounted as 0 bytes"


class TestHistorySizeParsing:
    """``docker history --format '{{.Size}}'`` renders the FORMATTED field
    ("1.13GB"), not raw bytes — summing it as digits would read every layer as
    zero and make the chain figure identically equal to the view."""

    @pytest.mark.parametrize(
        ("rendered", "expected"),
        [
            ("0B", 0),
            ("1.13GB", 1_130_000_000),
            ("12.4kB", 12_400),
            ("5MB", 5_000_000),
            ("2TB", 2_000_000_000_000),
        ],
    )
    def test_human_readable_sizes_parse(self, rendered: str, expected: int) -> None:
        assert _parse_history_sizes(rendered) == [expected]

    @pytest.mark.parametrize(
        ("rendered", "expected"),
        [
            ("1KiB", 1024),
            ("1.5MiB", int(1.5 * 1024**2)),
            ("2GiB", 2 * 1024**3),
            ("1TiB", 1024**4),
            # ``HumanSizeWithPrecision(x, 3)`` uses ``%.3g`` — exponent form
            # appears for 1000 <= x < 1000 of the next unit after rounding.
            ("1e+03kB", 1_000_000),
        ],
    )
    def test_iec_and_exponent_sizes_parse(self, rendered: str, expected: int) -> None:
        assert _parse_history_sizes(rendered) == [expected]

    def test_one_entry_per_layer_newest_first(self) -> None:
        assert _parse_history_sizes("1GB\n0B\n\n500MB\n", expected_layers=3) == [
            1_000_000_000,
            0,
            500_000_000,
        ]

    @pytest.mark.parametrize(
        "body",
        [
            "N/A\nN/A\n",  # every line unparseable
            "MiB\n",  # a bare unit, no number
            "",  # rc 0, empty body
            "\n\n",  # rc 0, blank lines only
            "1GB\nN/A\n500MB\n",  # mixed: one line is an unknown number of bytes
            "1GB\n<missing>\n",  # mixed
            "1GB\n12QB\n",  # unknown unit
            "-5MB\n",  # negative
            "nanGB\n",  # non-finite
        ],
    )
    def test_unparseable_history_is_not_a_measurement(self, body: str) -> None:
        """FAIL CLOSED: any line that does not parse is an unknown number of
        bytes, so the sum is not a measurement — never a partial floor."""
        assert _parse_history_sizes(body) is None

    def test_fewer_lines_than_layers_is_not_a_measurement(self) -> None:
        """History lists at least one entry per filesystem layer; a shorter
        body is truncated and its sum an under-count."""
        assert _parse_history_sizes("1GB\n2GB\n", expected_layers=3) is None
        assert _parse_history_sizes("1GB\n2GB\n0B\n", expected_layers=3) is not None


class TestUnparseableHistoryIsNotCached:
    """F2 (seat review at c6394d49): ``docker history`` can exit 0 with a body
    the parser rejects. Pre-fix the unparsed lines summed to 0, the clamp
    ``max(0, view)`` turned that into the VIEW, and the view was CACHED as the
    image's chain — content-addressed, so forever. Base-relative accounting
    then subtracted a real base chain from it and clamped the session to 0."""

    @staticmethod
    def _image(fake_docker: _FakeDocker) -> None:
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": 6 * GB,
            "chain": 20 * GB,
            "depth": 3,
            "labels": {},
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body",
        [b"N/A\nN/A\nN/A\n", b"", b"6GB\nN/A\n14GB\n"],
        ids=["all_na", "empty_body", "mixed"],
    )
    async def test_unparseable_body_reports_no_chain_and_is_not_cached(
        self, fake_docker: _FakeDocker, body: bytes
    ) -> None:
        self._image(fake_docker)
        fake_docker.history_output["img_S1"] = body
        backend = DockerBackend()

        cost = await backend.image_disk_cost("img_S1")
        assert cost.view == 6 * GB
        assert cost.chain is None, "an unparsed history must not pass the view off as a chain"

        # Not cached: once the daemon answers properly the chain is measured.
        del fake_docker.history_output["img_S1"]
        assert (await backend.image_disk_cost("img_S1")).chain == 20 * GB

    @pytest.mark.asyncio
    async def test_unparseable_child_history_is_never_accounted_zero(
        self, fake_docker: _FakeDocker
    ) -> None:
        """The reviewer's reproduction: child history rc 0 but 'N/A' lines,
        base (2 GB view / 6 GB chain) measured. Pre-fix: child "chain" = its
        3 GB view, 3 GB - 6 GB clamps to unique_bytes 0."""
        fake_docker.images["base:latest"] = {
            "id": "base_img",
            "size": 2 * GB,
            "chain": 6 * GB,
            "depth": 2,
            "labels": {},
        }
        fake_docker.parent_image = "img_S1"
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": 3 * GB,
            "chain": 9 * GB,
            "depth": 3,
            "labels": {"aios.base_image": "base:latest"},
        }
        fake_docker.container_labels = {"aios.base_image": "base:latest"}
        fake_docker.size_rw = 1_000_000
        fake_docker.commit_view = 3 * GB
        fake_docker.commit_chain = 9 * GB
        fake_docker.history_output["committed"] = b"N/A\nN/A\n"

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "committed"
        assert out.unique_bytes > 0, "an unparsed chain must never be accounted as 0 bytes"


class TestUninspectableBase:
    """F1 (seat review at c6394d49): ``_image_disk_cost_or_none`` returns
    ``None`` for ANY failure to inspect the base — a transient daemon error as
    much as "No such image". Read as "no base", the base terms become 0, the
    base's OWN internal dead history (apt-shaped 2 GB view / 6 GB chain) is
    attributed to the session, and the dead-history trigger flattens on a
    guess: a private copy of the base's view for nothing."""

    BASE_REF = "base:latest"

    @classmethod
    def _setup(cls, fake_docker: _FakeDocker, *, parent_view: int, parent_chain: int) -> None:
        fake_docker.images[cls.BASE_REF] = {
            "id": "base_img",
            "size": 2 * GB,
            "chain": 6 * GB,
            "depth": 8,
            "labels": {},
        }
        fake_docker.parent_image = "img_S1"
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": parent_view,
            "chain": parent_chain,
            "depth": 16,
            "labels": {"aios.base_image": cls.BASE_REF},
        }
        fake_docker.container_labels = {"aios.base_image": cls.BASE_REF}
        fake_docker.size_rw = 1_000_000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("budget", [None, 4 * GIB], ids=["no_budget", "default_budget"])
    async def test_transient_base_inspect_error_does_not_flatten(
        self, fake_docker: _FakeDocker, budget: int | None
    ) -> None:
        # The session added 10 MB of view and 20 MB of chain: nothing to reclaim.
        self._setup(
            fake_docker, parent_view=2 * GB + 10 * 1000**2, parent_chain=6 * GB + 20 * 1000**2
        )
        fake_docker.inspect_errors[self.BASE_REF] = (
            b"Error response from daemon: context deadline exceeded"
        )

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=budget
        )

        assert out.kind == "committed", "an uninspectable base must not buy a flatten on a guess"
        assert not fake_docker.pipelines
        assert out.unique_bytes > 0, "and the session must not be accounted free meanwhile"

    @pytest.mark.asyncio
    async def test_absent_base_does_not_flatten_without_a_budget(
        self, fake_docker: _FakeDocker
    ) -> None:
        """Dead history stays off on an absent base; with no budget configured
        nothing else fires (a budgeted absent base is #2538 N1, below)."""
        self._setup(
            fake_docker, parent_view=2 * GB + 10 * 1000**2, parent_chain=6 * GB + 20 * 1000**2
        )
        del fake_docker.images[self.BASE_REF]  # inspect -> "No such image"

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "committed"
        assert not fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_uninspectable_large_base_view_is_not_charged_to_the_budget(
        self, fake_docker: _FakeDocker
    ) -> None:
        """over_budget on an unknown base sees only what is provable without
        it — the writable layer. Charging the parent's whole view (base terms
        0) would push every session on a >budget base over the budget and
        flatten it on a guess, the same failure through the other trigger."""
        self._setup(fake_docker, parent_view=5 * GB + 10 * 1000**2, parent_chain=9 * GB)
        fake_docker.images[self.BASE_REF]["size"] = 5 * GB
        fake_docker.images[self.BASE_REF]["chain"] = 9 * GB - 20 * 1000**2
        fake_docker.inspect_errors[self.BASE_REF] = b"Error response from daemon: i/o timeout"

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=4 * GIB
        )

        assert out.kind == "committed"
        assert not fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_control_readable_base_still_flattens_real_dead_history(
        self, fake_docker: _FakeDocker
    ) -> None:
        """Same apt-shaped base, readable. The session added 8 GB of chain over
        0.1 GB of view: 7.9 GB reclaimable exceeds the 2 GB base view it copies
        (and the 6 GB base chain, so this control is green under either gate
        and isolates F1 from P1)."""
        self._setup(fake_docker, parent_view=2 * GB + 100 * 1000**2, parent_chain=14 * GB)

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "flattened"
        assert fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_depth_ceiling_still_flattens_with_an_uninspectable_base(
        self, fake_docker: _FakeDocker
    ) -> None:
        """The depth ceiling is measured on the parent alone, so it stays the
        backstop that bounds a chain while its base cannot be inspected."""
        self._setup(
            fake_docker, parent_view=2 * GB + 10 * 1000**2, parent_chain=6 * GB + 20 * 1000**2
        )
        fake_docker.images["img_S1"]["depth"] = _FLATTEN_DEPTH_CEILING - 1
        fake_docker.inspect_errors[self.BASE_REF] = b"Error response from daemon: i/o timeout"

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "flattened"


class TestUnknownBaseByteBound:
    """#2538 N1: with an uninspectable base the budget saw only ``rw``, so the
    depth ceiling was the only bound — on layer COUNT, not bytes. Reproduction:
    absent base, a 500 GB parent chain below the depth ceiling and a 4 GiB budget
    committed."""

    BASE_REF = "base:latest"

    @classmethod
    def _setup(cls, fake_docker: _FakeDocker, *, parent_view: int, parent_chain: int) -> None:
        fake_docker.images[cls.BASE_REF] = {
            "id": "base_img",
            "size": 2 * GB,
            "chain": 6 * GB,
            "depth": 8,
            "labels": {},
        }
        fake_docker.parent_image = "img_S1"
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": parent_view,
            "chain": parent_chain,
            "depth": _FLATTEN_DEPTH_CEILING // 2,
            "labels": {"aios.base_image": cls.BASE_REF},
        }
        fake_docker.container_labels = {"aios.base_image": cls.BASE_REF}
        fake_docker.size_rw = 1_000_000

    @pytest.mark.asyncio
    async def test_verified_absent_base_charges_the_full_parent_to_the_budget(
        self, fake_docker: _FakeDocker
    ) -> None:
        """The reviewer's reproduction: a VERIFIED "No such image" base is not
        coming back, so the budget is charged ``parent.best`` and flattens."""
        self._setup(fake_docker, parent_view=20 * GB, parent_chain=500 * GB)
        del fake_docker.images[self.BASE_REF]

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=4 * GIB
        )

        assert out.kind == "flattened"

    @pytest.mark.asyncio
    async def test_verified_absent_base_over_counts_a_modest_parent(
        self, fake_docker: _FakeDocker
    ) -> None:
        """Over-count on verified absence: a 6 GB chain over a 4 GiB budget
        flattens, as it did on master before #2388 (missing base == 0)."""
        self._setup(fake_docker, parent_view=2 * GB, parent_chain=6 * GB)
        del fake_docker.images[self.BASE_REF]

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=4 * GIB
        )

        assert out.kind == "flattened"

    @pytest.mark.asyncio
    async def test_transient_base_error_flattens_past_the_byte_backstop(
        self, fake_docker: _FakeDocker
    ) -> None:
        """An INDETERMINATE base keeps the rw-only projection, but a parent
        chain beyond N x the budget flattens — no shared base explains that."""
        self._setup(fake_docker, parent_view=20 * GB, parent_chain=500 * GB)
        fake_docker.inspect_errors[self.BASE_REF] = b"Error response from daemon: i/o timeout"

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=4 * GIB
        )

        assert out.kind == "flattened"

    @pytest.mark.asyncio
    async def test_transient_base_error_below_the_backstop_commits(
        self, fake_docker: _FakeDocker
    ) -> None:
        """Under the backstop a transient base error still commits: a guess
        must not buy a flatten (the F1 guard in TestUninspectableBase)."""
        multiple = docker_backend._UNKNOWN_BASE_BUDGET_MULTIPLE
        self._setup(fake_docker, parent_view=2 * GB, parent_chain=multiple * 4 * GIB - GB)
        fake_docker.inspect_errors[self.BASE_REF] = b"Error response from daemon: i/o timeout"

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=4 * GIB
        )

        assert out.kind == "committed"
        assert not fake_docker.pipelines

    @pytest.mark.asyncio
    async def test_no_budget_never_flattens_on_bytes(self, fake_docker: _FakeDocker) -> None:
        self._setup(fake_docker, parent_view=20 * GB, parent_chain=500 * GB)
        fake_docker.inspect_errors[self.BASE_REF] = b"Error response from daemon: i/o timeout"

        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "committed"


class TestVanishedParent:
    """#2538 N2: the parent inspected fine but its cost probe then failed (the
    image vanished, or the daemon errored). It must be known by the VIEW it
    presented — not dropped to 0, which would zero the session-added chain and
    silence the budget."""

    @pytest.mark.asyncio
    async def test_parent_cost_vanishing_falls_back_to_its_view(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_docker.images["base:latest"] = {
            "id": "base_img",
            "size": 2 * GB,
            "chain": 2 * GB,
            "depth": 4,
            "labels": {},
        }
        fake_docker.parent_image = "img_S1"
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": 10 * GB,
            "chain": 10 * GB,
            "depth": 16,
            "labels": {"aios.base_image": "base:latest"},
        }
        fake_docker.container_labels = {"aios.base_image": "base:latest"}
        backend = DockerBackend()
        real_cost = backend.image_disk_cost

        async def _cost(image: str) -> Any:
            if image == "img_S1":
                raise SandboxBackendError("image not found: img_S1")
            return await real_cost(image)

        monkeypatch.setattr(backend, "image_disk_cost", _cost)

        out = await backend.snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=4 * GIB
        )

        # View-only: 10 GB parent view - 2 GB base view = 8 GB added > 4 GiB.
        assert out.kind == "flattened"


class TestChainAccountingDegradationTelemetry:
    """#2538 N3: degraded probes are counted, and a consecutive streak alarms."""

    @pytest.fixture(autouse=True)
    def _reset(self) -> Any:
        snapshot_telemetry.reset()
        yield
        snapshot_telemetry.reset()

    @staticmethod
    def _image(fake_docker: _FakeDocker) -> None:
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": 6 * GB,
            "chain": 20 * GB,
            "depth": 3,
            "labels": {},
        }

    @pytest.mark.asyncio
    async def test_unparseable_history_is_counted_and_alarms_on_a_streak(
        self, fake_docker: _FakeDocker
    ) -> None:
        self._image(fake_docker)
        fake_docker.history_output["img_S1"] = b"N/A\nN/A\nN/A\n"
        backend = DockerBackend()

        with capture_logs() as logs:
            for _ in range(snapshot_telemetry.ALERT_STREAK + 2):
                await backend.image_disk_cost("img_S1")

        assert snapshot_telemetry.degraded_total("history_unparseable") == (
            snapshot_telemetry.ALERT_STREAK + 2
        )
        alarms = [e for e in logs if e["event"] == "sandbox.chain_accounting_degraded_alarm"]
        assert len(alarms) == 1, "one alarm per streak, not a flood"
        assert alarms[0]["alarm_event"] is True
        assert alarms[0]["reason"] == "history_unparseable"
        assert alarms[0]["log_level"] == "error"

    @pytest.mark.asyncio
    async def test_a_successful_measurement_resets_the_streak(
        self, fake_docker: _FakeDocker
    ) -> None:
        self._image(fake_docker)
        fake_docker.history_output["img_S1"] = b"N/A\n"
        backend = DockerBackend()
        for _ in range(snapshot_telemetry.ALERT_STREAK - 1):
            await backend.image_disk_cost("img_S1")
        del fake_docker.history_output["img_S1"]
        await backend.image_disk_cost("img_S1")

        assert snapshot_telemetry.degraded_streak("history_unparseable") == 0
        assert snapshot_telemetry.degraded_total("history_unparseable") == (
            snapshot_telemetry.ALERT_STREAK - 1
        )

    @pytest.mark.asyncio
    async def test_history_unavailable_is_counted(self, fake_docker: _FakeDocker) -> None:
        self._image(fake_docker)
        fake_docker.history_fails.add("img_S1")

        await DockerBackend().image_disk_cost("img_S1")

        assert snapshot_telemetry.degraded_total("history_unavailable") == 1

    @pytest.mark.asyncio
    async def test_base_unmeasurable_is_counted_and_alarms(self, fake_docker: _FakeDocker) -> None:
        fake_docker.parent_image = "img_S1"
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": GB,
            "depth": 4,
            "labels": {"aios.base_image": "base:latest"},
        }
        fake_docker.container_labels = {"aios.base_image": "base:latest"}
        fake_docker.inspect_errors["base:latest"] = b"Error response from daemon: i/o timeout"

        with capture_logs() as logs:
            for i in range(snapshot_telemetry.ALERT_STREAK):
                await DockerBackend().snapshot(
                    "cid", f"tag:{i}", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
                )

        assert snapshot_telemetry.degraded_total("base_unmeasurable") == (
            snapshot_telemetry.ALERT_STREAK
        )
        assert any(
            e["event"] == "sandbox.chain_accounting_degraded_alarm"
            and e["reason"] == "base_unmeasurable"
            for e in logs
        )

    @staticmethod
    def _alarms(logs: Sequence[MutableMapping[str, Any]]) -> list[MutableMapping[str, Any]]:
        return [e for e in logs if e["event"] == "sandbox.chain_accounting_degraded_alarm"]

    @staticmethod
    def _base_and_parent(fake_docker: _FakeDocker) -> None:
        fake_docker.images["base:latest"] = {
            "id": "base_img",
            "size": 2 * GB,
            "chain": 6 * GB,
            "depth": 3,
            "labels": {},
        }
        fake_docker.parent_image = "img_S1"
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": 3 * GB,
            "chain": 9 * GB,
            "depth": 5,
            "labels": {"aios.base_image": "base:latest"},
        }
        fake_docker.container_labels = {"aios.base_image": "base:latest"}

    @pytest.mark.asyncio
    async def test_one_images_persistent_failure_alarms_despite_sibling_successes(
        self, fake_docker: _FakeDocker
    ) -> None:
        """#2545 F1 probe A: the base's history never parses while the parent's
        does. A sibling image's success must not reset the base's streak."""
        self._base_and_parent(fake_docker)
        fake_docker.history_output["base_img"] = b"N/A\nN/A\nN/A\n"
        backend = DockerBackend()
        with capture_logs() as logs:
            for i in range(20):
                await backend.snapshot(
                    "cid", f"tag:{i}", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
                )
        assert snapshot_telemetry.degraded_total("history_unparseable") >= 20
        assert self._alarms(logs), "base unparseable on 20/20 snapshots yet no alarm"

    @pytest.mark.asyncio
    async def test_fleetwide_failure_alarms_with_a_warm_chain_cache(
        self, fake_docker: _FakeDocker
    ) -> None:
        """#2545 F1 probe B: base chain cached before a renderer change; every new
        image is unparseable. Cache hits are not measurements."""
        self._base_and_parent(fake_docker)
        backend = DockerBackend()
        await backend.image_disk_cost("base:latest")  # warm cache pre-upgrade
        fake_docker.history_output["img_S1"] = b"N/A\n" * 5
        fake_docker.history_output["committed"] = b"N/A\n" * 5
        with capture_logs() as logs:
            for i in range(20):
                await backend.snapshot(
                    "cid", f"tag:{i}", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
                )
        assert snapshot_telemetry.degraded_total("history_unparseable") >= 20
        assert self._alarms(logs), "every new image unparseable for 20 snapshots yet no alarm"

    def test_cache_hit_does_not_reset_a_streak(self) -> None:
        """Only a fresh success of the SAME subject resets its streak."""
        for _ in range(snapshot_telemetry.ALERT_STREAK - 1):
            snapshot_telemetry.record_degraded("history_unparseable", subject="a")
        snapshot_telemetry.record_measured("b", "history_unparseable")
        assert snapshot_telemetry.degraded_streak("history_unparseable", "a") == (
            snapshot_telemetry.ALERT_STREAK - 1
        )
        snapshot_telemetry.record_measured("a", "history_unparseable")
        assert snapshot_telemetry.degraded_streak("history_unparseable", "a") == 0

    def test_window_alarms_when_each_image_fails_only_once(self) -> None:
        """Every NEW image degrades once (no per-image streak), interleaved with
        successes of other images: the degraded-share window must alarm, once."""
        with capture_logs() as logs:
            for i in range(snapshot_telemetry.WINDOW * 3):
                snapshot_telemetry.record_degraded("history_unparseable", subject=f"new{i}")
                snapshot_telemetry.record_measured("parent", "history_unparseable")
        alarms = self._alarms(logs)
        assert len(alarms) == 1
        assert alarms[0]["trigger"] == "window"

    def test_occasional_failure_among_successes_does_not_alarm(self) -> None:
        with capture_logs() as logs:
            for i in range(snapshot_telemetry.WINDOW * 5):
                if i % 5 == 0:
                    snapshot_telemetry.record_degraded("history_unparseable", subject=f"x{i}")
                else:
                    snapshot_telemetry.record_measured(f"y{i}", "history_unparseable")
        assert not self._alarms(logs)

    def test_a_broken_metrics_sink_never_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Boom:
            def labels(self, **_kw: Any) -> Any:
                raise RuntimeError("sink exploded")

        monkeypatch.setattr(snapshot_telemetry, "_DEGRADED", _Boom())
        snapshot_telemetry.record_degraded("history_unparseable")
        assert snapshot_telemetry.degraded_total("history_unparseable") == 1


# ── env-keys scrub scope (the verified container-bricker guard) ──────────────


class TestEnvKeysScrub:
    @pytest.mark.asyncio
    async def test_commit_scrubs_exactly_the_env_keys_label(self, fake_docker: _FakeDocker) -> None:
        """Commit emits ``--change 'ENV K='`` for exactly the names in
        ``aios.env_keys`` (read from the container labels), never the whole
        ``.Config.Env`` — scrubbing the base PATH/HOME bricks resume."""
        fake_docker.container_labels = {"aios.env_keys": "OPENAI_API_KEY,TOOL_BROKER_SECRET"}
        await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        commit = next(c for c in fake_docker.calls if c[1] == "commit")
        assert "ENV OPENAI_API_KEY=" in commit
        assert "ENV TOOL_BROKER_SECRET=" in commit
        # Only the labelled keys are scrubbed — no blanket PATH/HOME wipe.
        assert "ENV PATH=" not in commit
        assert "ENV HOME=" not in commit

    @pytest.mark.asyncio
    async def test_no_env_keys_label_means_plain_commit(self, fake_docker: _FakeDocker) -> None:
        await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        commit = next(c for c in fake_docker.calls if c[1] == "commit")
        assert "--change" not in commit


# ── flatten config restore ───────────────────────────────────────────────────


class TestFlattenConfigRestore:
    @pytest.mark.asyncio
    async def test_flatten_restores_workdir_home_cmd_not_path(
        self, fake_docker: _FakeDocker
    ) -> None:
        """Import strips all config; flatten restores WORKDIR/HOME/CMD and
        re-stamps labels, but deliberately NOT PATH. The restored CMD invokes
        ``tail`` by absolute path (``/usr/bin/tail``), so it no longer depends
        on PATH resolution at all. §5.2."""
        fake_docker.container_labels = {
            "aios.base_image": "ghcr.io/eumemic/aios-sandbox:latest",
            "aios.session_id": "sess_x",
        }
        fake_docker.size_rw = 5_000_000_000
        await DockerBackend().snapshot(
            "cid",
            "tag:latest",
            empty_floor_bytes=8192,
            flatten_if_unique_bytes_over=1,  # force flatten
        )
        _producer, consumer = fake_docker.pipelines[0]
        joined = " ".join(consumer)
        assert "WORKDIR /workspace" in joined
        assert "ENV HOME=/root" in joined
        assert 'CMD ["/usr/bin/tail","-f","/dev/null"]' in joined
        assert "aios.flattened=true" in joined
        assert "aios.base_image=ghcr.io/eumemic/aios-sandbox:latest" in joined
        # PATH is NOT restored.
        assert "ENV PATH=" not in joined


# ── flatten disk-admission gate + the >5 GB salvage regime ───────────────────


class TestFlattenDiskGate:
    """The flatten path first checks free disk against the estimated transient
    ``docker export`` tar cost plus a floor, and DEFERS (raises, corpse
    retained) rather than fail mid-write into a half-baked image. The deferral
    is what the salvage breaker counts. With sufficient disk the flatten runs
    on the progress-aware pipeline — the fix for the size regime the old
    size-scaled timeout could never satisfy."""

    @pytest.mark.asyncio
    async def test_flatten_deferred_when_disk_below_required(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_docker.size_rw = 6_000_000_000  # 6 GB writable layer → over budget
        _set_free_disk(monkeypatch, 1_000_000_000)  # only 1 GB free
        with pytest.raises(SandboxBackendError, match="flatten deferred"):
            await DockerBackend().snapshot(
                "cid",
                "tag:latest",
                empty_floor_bytes=8192,
                flatten_if_unique_bytes_over=4 * 1024 * 1024 * 1024,
            )
        assert not fake_docker.pipelines, "a deferred flatten must never start the pipeline"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("size_rw", "budget"),
        [
            # 25 s of walk at the 10x safety factor beats the export's 240 s.
            (6_000_000_000, 250.0),
            # The export's 20 ns/B at the 2x margin beats the walk.
            (200_000_000_000, 8000.0),
        ],
    )
    async def test_large_corpse_flatten_gets_the_larger_of_walk_and_export_budgets(
        self,
        fake_docker: _FakeDocker,
        monkeypatch: pytest.MonkeyPatch,
        size_rw: int,
        budget: float,
    ) -> None:
        """Flatten receives at least the commit's measured-hardware budget, and
        at least the fixed-rate budget for the bytes its export moves (#2579).
        There is no parent image here, so the export is the writable layer."""
        fake_docker.size_rw = size_rw
        ticks = iter((100.0, 125.0, 200.0, 300.0))
        monkeypatch.setattr("aios.sandbox.backends.docker.monotonic", lambda: next(ticks))
        _set_free_disk(monkeypatch, 2 * 1024**5)  # 2 PiB — over required for any size here
        out = await DockerBackend().snapshot(
            "cid",
            "tag:latest",
            empty_floor_bytes=8192,
            flatten_if_unique_bytes_over=4 * 1024 * 1024 * 1024,
        )
        assert out.kind == "flattened"
        assert fake_docker.pipelines, "a large corpse must flatten via the pipeline"
        settings = get_settings()

        assert fake_docker.pipeline_timeouts == [
            (min(settings.sandbox_pipeline_stall_seconds, budget), budget)
        ]

    @pytest.mark.asyncio
    async def test_thin_layer_over_large_parent_budgets_the_whole_export(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#2579 (Ultron, 2026-11-05): a 168 MB writable layer over a 9.5 GB
        parent flattened at the depth ceiling. The walk covers only the writable
        layer, so the budget fell to the 60 s floor for a 9.7 GB export, and
        the salvage needed four escalating attempts. The budget must cover the
        bytes the export moves: the parent's view plus the writable layer."""
        parent_size = 9_500_000_000
        fake_docker.size_rw = 168_000_000
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": parent_size,
            "depth": _FLATTEN_DEPTH_CEILING - 1,  # +1 hits the ceiling
            "labels": {},
        }
        ticks = iter((100.0, 100.5, 200.0, 300.0))  # a half-second walk
        monkeypatch.setattr("aios.sandbox.backends.docker.monotonic", lambda: next(ticks))
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "flattened"
        (_stall, budget) = fake_docker.pipeline_timeouts[0]
        # 9.668 GB at the default 20 ns/B, times the 2x margin.
        assert budget == pytest.approx(386.72)
        assert budget > _SNAPSHOT_TIMEOUT_FLOOR_S

    @pytest.mark.asyncio
    async def test_export_budget_counts_the_ephemeral_bytes_the_filter_drops(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The tar filter drops ephemeral scratch after ``docker export`` has
        read it, so the disk estimate subtracts those bytes but the time budget
        must not."""
        parent_size = 9_500_000_000
        fake_docker.size_rw = 168_000_000
        fake_docker.ephemeral_bytes = 4_000_000_000
        fake_docker.images["img_S1"] = {
            "id": "img_S1",
            "size": parent_size,
            "depth": _FLATTEN_DEPTH_CEILING - 1,
            "labels": {},
        }
        ticks = iter((100.0, 100.5, 200.0, 300.0))
        monkeypatch.setattr("aios.sandbox.backends.docker.monotonic", lambda: next(ticks))
        out = await DockerBackend().snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "flattened"
        (_stall, budget) = fake_docker.pipeline_timeouts[0]
        # The same 9.668 GB as above: the 4 GB of ephemeral bytes still count.
        assert budget == pytest.approx(386.72)


# ── timeout retry-state lifecycle (#2009 review) ─────────────────────────────


class TestContainerAlreadyGone:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("stderr", "gone"),
        [
            ("error: no such object: cid", True),
            ("Error response from daemon: No such container: cid", True),
            ("Cannot connect to the Docker daemon", False),
        ],
    )
    async def test_only_a_confirmed_absence_is_reported_as_gone(
        self,
        fake_docker: _FakeDocker,
        monkeypatch: pytest.MonkeyPatch,
        stderr: str,
        gone: bool,
    ) -> None:
        async def cli(argv: list[str], **kwargs: Any) -> tuple[int, bytes, bytes]:
            if argv[1] == "inspect":
                return 1, b"", stderr.encode()
            return await fake_docker.cli(argv, **kwargs)

        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", cli)
        with pytest.raises(SandboxBackendError) as failure:
            await DockerBackend().snapshot(
                "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
            )
        assert isinstance(failure.value, SandboxGoneError) is gone


class TestTimeoutRetryStateCleared:
    """Every SUCCESSFUL snapshot outcome must clear the corpse's timeout-retry
    entry — not just the commit/flatten paths.

    The normal timeout recovery is ``docker commit`` completing server-side
    while the client's deadline fires: the retry then observes the advanced
    tag and returns ``skipped_stale`` (or ``skipped_empty``) from an early
    return, and the corpse is removed immediately after. If those paths didn't
    clear the entry, nothing ever could — the container is gone — so
    ``_snapshot_timeout_attempts`` would grow one stranded entry per
    successfully-salvaged timeout corpse for the lifetime of the worker.
    """

    @pytest.mark.asyncio
    async def test_timeout_then_skipped_stale_clears_retry_state(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = DockerBackend()
        fake_docker.size_rw = 12_000_000_000
        fake_docker.parent_image = "img_S1"

        real_cli = fake_docker.cli

        async def timing_out_commit(
            argv: list[str], *, timeout_s: float = 30.0, snapshot_timeout: bool = False
        ) -> tuple[int, bytes, bytes]:
            if argv[1] == "commit":
                raise SandboxSnapshotTimeoutError(f"docker cli timed out after {timeout_s}s")
            return await real_cli(argv, timeout_s=timeout_s, snapshot_timeout=snapshot_timeout)

        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", timing_out_commit)

        with pytest.raises(SandboxSnapshotTimeoutError):
            await backend.snapshot(
                "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
            )
        assert backend._snapshot_timeout_attempts["cid"] == 1, "a timeout must escalate the budget"

        # The commit actually landed daemon-side: the tag has moved past the
        # corpse's parent, so the retry takes the lineage-gate early return.
        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", real_cli)
        fake_docker.images["tag:latest"] = {
            "id": "img_S2",
            "size": 700_000,
            "depth": 3,
            "labels": {},
        }

        out = await backend.snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "skipped_stale"
        assert "cid" not in backend._snapshot_timeout_attempts, (
            "skipped_stale is a successful salvage — it must not strand retry state"
        )
        assert backend._snapshot_timeout_attempts == {}

    @pytest.mark.asyncio
    async def test_timeout_then_skipped_empty_clears_retry_state(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = DockerBackend()
        fake_docker.size_rw = 12_000_000_000

        real_cli = fake_docker.cli

        async def timing_out_commit(
            argv: list[str], *, timeout_s: float = 30.0, snapshot_timeout: bool = False
        ) -> tuple[int, bytes, bytes]:
            if argv[1] == "commit":
                raise SandboxSnapshotTimeoutError(f"docker cli timed out after {timeout_s}s")
            return await real_cli(argv, timeout_s=timeout_s, snapshot_timeout=snapshot_timeout)

        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", timing_out_commit)

        with pytest.raises(SandboxSnapshotTimeoutError):
            await backend.snapshot(
                "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
            )
        assert backend._snapshot_timeout_attempts["cid"] == 1

        # Retry against a corpse whose writable layer is at/below the floor →
        # the identity short-circuit early return.
        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", real_cli)
        fake_docker.size_rw = 4096

        out = await backend.snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )

        assert out.kind == "skipped_empty"
        assert not _committed(fake_docker)
        assert "cid" not in backend._snapshot_timeout_attempts, (
            "skipped_empty is a successful salvage — it must not strand retry state"
        )

    @pytest.mark.asyncio
    async def test_repeated_timeouts_escalate_then_success_clears(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Consecutive timeouts accumulate (escalating the budget); the first
        successful outcome settles the entry back to empty."""
        backend = DockerBackend()
        fake_docker.size_rw = 12_000_000_000
        real_cli = fake_docker.cli
        commit_timeouts: list[float] = []

        async def timing_out_commit(
            argv: list[str], *, timeout_s: float = 30.0, snapshot_timeout: bool = False
        ) -> tuple[int, bytes, bytes]:
            if argv[1] == "commit":
                commit_timeouts.append(timeout_s)
                raise SandboxSnapshotTimeoutError(f"docker cli timed out after {timeout_s}s")
            return await real_cli(argv, timeout_s=timeout_s, snapshot_timeout=snapshot_timeout)

        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", timing_out_commit)
        for expected_attempts in (1, 2, 3):
            with pytest.raises(SandboxSnapshotTimeoutError):
                await backend.snapshot(
                    "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
                )
            assert backend._snapshot_timeout_attempts["cid"] == expected_attempts

        assert commit_timeouts == sorted(commit_timeouts), "each retry must get a larger budget"
        assert commit_timeouts[1] > commit_timeouts[0]

        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", real_cli)
        out = await backend.snapshot(
            "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
        )
        assert out.kind == "committed"
        assert backend._snapshot_timeout_attempts == {}

    @pytest.mark.asyncio
    async def test_non_timeout_failure_leaves_retry_state_untouched(
        self, fake_docker: _FakeDocker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only typed snapshot timeouts escalate. A generic backend error is a
        retained-corpse failure that must neither escalate nor clear."""
        backend = DockerBackend()
        fake_docker.size_rw = 12_000_000_000
        real_cli = fake_docker.cli

        async def failing_commit(
            argv: list[str], *, timeout_s: float = 30.0, snapshot_timeout: bool = False
        ) -> tuple[int, bytes, bytes]:
            if argv[1] == "commit":
                return 1, b"", b"no space left on device"
            return await real_cli(argv, timeout_s=timeout_s, snapshot_timeout=snapshot_timeout)

        monkeypatch.setattr("aios.sandbox.backends.docker.run_docker_cli", failing_commit)
        with pytest.raises(SandboxBackendError):
            await backend.snapshot(
                "cid", "tag:latest", empty_floor_bytes=8192, flatten_if_unique_bytes_over=None
            )
        assert "cid" not in backend._snapshot_timeout_attempts
