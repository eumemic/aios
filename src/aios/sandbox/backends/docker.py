"""Docker implementation of :class:`SandboxBackend`.

Shells out to the ``docker`` CLI via :func:`asyncio.create_subprocess_exec`
(the Python analog of JavaScript's ``execFile`` — passes argv directly to
the OS, does NOT invoke a host shell, no injection risk on the host
side). aiodocker is available as a dependency but its ergonomics for
simple one-shots are worse than the CLI; the CLI also gives us clean
stdout/stderr separation and timeout semantics out of the box.

Security note: the command string the agent supplies is passed as a
single argv element to ``bash -c`` inside the sandbox. The ``docker``
argv we build on the host contains ONLY trusted values
(container_id we created, the literal strings we synthesize, the
agent-supplied command as a single argv element). No host shell is
invoked on the outside; injection on the host side is impossible
because ``create_subprocess_exec`` does not interpret shell
metacharacters. Injection on the inside is by design — the agent IS
expected to run arbitrary shell inside the sandbox.
"""

from __future__ import annotations

import asyncio
import functools
import json
import math
import platform
import shutil
import tempfile
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path, PurePosixPath
from time import monotonic

from aios.config import get_settings
from aios.logging import get_logger
from aios.sandbox import snapshot_telemetry
from aios.sandbox._subprocess import (
    run_docker_cli,
    run_docker_pipeline,
    run_subprocess_with_timeout,
)
from aios.sandbox._tar_filter import EPHEMERAL_PREFIXES, TarPrefixFilter
from aios.sandbox.backends.base import (
    BASE_IMAGE_ID_LABEL_KEY,
    BASE_IMAGE_LABEL_KEY,
    ENV_KEYS_LABEL_KEY,
    FLATTENED_LABEL_KEY,
    FLATTENED_LABEL_VALUE,
    INSTANCE_LABEL_KEY,
    MANAGED_LABEL_KEY,
    MANAGED_LABEL_VALUE,
    SESSION_LABEL_KEY,
    CommandResult,
    ImageDiskCost,
    ImageGcFacts,
    ManagedImage,
    ManagedSandboxRef,
    SandboxBackendError,
    SandboxHandle,
    SandboxSnapshotTimeoutError,
    SandboxSpec,
    SnapshotOutcome,
    base_relative_disk_bytes,
    split_label_list,
)
from aios.sandbox.network import (
    SANDBOX_NETWORK_NAME,
    WORKER_NETWORK_ALIAS,
    resolve_network_alias_ipv4,
)

log = get_logger("aios.sandbox.backends.docker")

# In-container timeout (#844). The agent command is wrapped in GNU
# coreutils ``timeout -k <kill-after> -s KILL <deadline>`` INSIDE the
# container so the SIGKILL actually reaches the daemon-spawned workload —
# host-side ``proc.kill()`` only ever hit the ``docker`` CLI, leaving the
# in-container process running (moby#9098).
_CONTAINER_TIMEOUT_KILL_AFTER_S = 5
_HOST_BACKSTOP_MARGIN_S = 5
# GNU ``timeout -s KILL`` exits 137 (128+9) when it force-kills the workload
# on timeout — verified in the sandbox image and locally. Our call never yields
# the 124 (TERM-path) code from a timeout, and a command that exits 124 on its
# own is not a timeout. Nor is every 137: a command killed by anything else, most
# often by the kernel at the sandbox's memory limit, exits with the same code.
_CONTAINER_TIMEOUT_EXIT_CODE = 137

# Metadata enumeration must remain recoverable even when the managed population
# is large enough that one inspect would exceed the CLI deadline.
_MANAGED_INSPECT_BATCH_SIZE = 100

# Chain-depth backstop for the snapshot verb. The kernel takes a mount's options in
# one 4096-byte page, and an image too deep to fit can never be started again: its
# session loses its sandbox for good. On a production daemon that happened at 182
# layers. There each committed layer adds two lower directories, about 22 bytes with
# seven-digit snapshot ids, and the ids only grow. (The overlay2 graphdriver fails
# ``docker commit`` earlier, at about 125.) Flattening is driven first by the
# per-session unique-bytes budget (§5.6); this holds when that never triggers.
_FLATTEN_DEPTH_CEILING = 100

# Dead-history trigger (#2349). Overlay keeps every superseded byte alive in the
# interior layers, so a commit-per-idle-exit chain costs Σ(layer sizes) on disk
# and only a flatten reclaims the difference. When the chain costs more than
# this multiple of its live content, more than half of what it occupies is dead
# and flattening pays for itself — independent of whether the per-session budget
# is set at all.
#
# "Live content" is the flattened layer once an image has been flattened. Before
# that there is no figure in the chain's unit, so ``.Size`` stands in. That is
# the COMPRESSED size on the containerd store, so the first flatten also fires
# for content that merely compresses past this ratio. That costs one flatten per
# session. Applying it to an image that is ALREADY flat cost one on every
# restart: 11.5 GB rewritten to drop nothing, 20 minutes without a sandbox.
_CHAIN_DEAD_HISTORY_RATIO = 2.0

# The same ratio for a flattened image that is over its budget, where less is worth
# reclaiming. It cannot be 1.0: a rewrite takes minutes for a large image, and one
# whose live content is at or over the budget would pay for it at every save.
_OVER_BUDGET_DEAD_HISTORY_RATIO = 1.25

# Byte backstop for an INDETERMINATE base (#2538 N1). While the shared base
# cannot be inspected the budget sees only the writable layer, so flatten once
# the parent's whole chain exceeds this multiple of the per-session budget: no
# shared base plausibly accounts for that much (server-b bases are a few GB of
# chain against a 4 GiB default budget), and the depth ceiling alone bounds
# only the layer count — a 500 GB chain at depth 50 would otherwise commit.
_UNKNOWN_BASE_BUDGET_MULTIPLE = 4

# Chain costs are keyed by image id, which is content-addressed and therefore
# immutable — a cached answer can never go stale, only irrelevant once the
# image is removed. Bound the map so a long-lived worker cannot accumulate one
# entry per image it has ever seen.
_CHAIN_BYTES_CACHE_MAX = 512


def writable_layer_delta(size_rw: int, baseline_bytes: int) -> int:
    """Tenant-authored writable-layer bytes: ``SizeRw`` minus create-time baseline.

    Negative deltas (SizeRw shrank — rare) clamp to 0 so they still short-circuit
    as empty rather than commit a "negative write". SizeRw-only identity is not
    enough: under runsc create-time SizeRw can overshoot the stopped corpse
    (gVisor self-overlay filestore, ``type=image`` operator mount), so a 64 KiB
    tenant write still looks empty, and a deletion adds no bytes under any
    runtime. The paths in ``docker diff`` are the veto.
    """
    return max(0, size_rw - baseline_bytes)


# Files the engine puts in every container.
_ENGINE_FILES = (
    "/.dockerenv",
    "/dev/console",
    "/etc/hostname",
    "/etc/hosts",
    "/etc/resolv.conf",
    "/sbin/docker-init",
)
# Debian's directory links. A path named through one is made, and shown by ``docker
# diff``, where the link points.
_LINKED_DIRS = {"/sbin": "/usr/sbin", "/var/run": "/run"}


def tenant_changes(diff_output: str, mount_points: Iterable[str]) -> set[str]:
    """The paths in ``docker diff`` output that the engine did not make itself.

    Starting a container makes the engine's own files and any mount point the image
    lacks, which also touches the directories above them. Those are the only changes
    it accounts for: a directory that changed with nothing made beneath it was
    changed by the tenant.
    """
    # ``<status> <path>``, with status A, C or D. Anything else is a banner or blank.
    changed = {
        line[2:]: line[0]
        for line in diff_output.splitlines()
        if len(line) >= 3 and line[0] in "ACD" and line[1] == " "
    }
    targets = set()
    for target in (*_ENGINE_FILES, *mount_points):
        for link, directory in _LINKED_DIRS.items():
            if target.startswith(f"{link}/"):
                target = directory + target.removeprefix(link)
        targets.add(PurePosixPath(target))
    above = {parent for target in targets for parent in target.parents}
    made = {
        path
        for path, status in changed.items()
        if (PurePosixPath(path) in targets and status != "D")
        or (PurePosixPath(path) in above and status == "A")
    }
    touched = {str(parent) for path in made for parent in PurePosixPath(path).parents}
    return changed.keys() - made - touched


# A runsc sandbox's netfilter lives in its Sentry, not in the Linux network
# namespace Docker can join a second container to.  Mount the operator image
# read-only so the runsc exec path below can use known-good networking tools
# without trusting the durable, tenant-writable root filesystem.
_RUNSC_OPERATOR_ROOT = "/run/aios-operator-root"

# Every path below is the REAL file in the operator image, deliberately NOT the
# conventional name. The egress exec runs in the TENANT's mount namespace, so a
# path is only trustworthy if resolving it never leaves ``_RUNSC_OPERATOR_ROOT``:
#
#   * ``/bin``, ``/lib``, ``/lib64``, ``/sbin`` are usr-merge symlinks whose
#     targets happen to be RELATIVE today -- a base-image bump that made any of
#     them absolute would silently redirect into the tenant root.
#   * ``/usr/bin/awk``, ``/usr/sbin/iptables`` and ``/usr/sbin/ip6tables`` are
#     update-alternatives symlinks pointing at ``/etc/alternatives/<name>``,
#     which IS absolute -- following one lands on a tenant-writable file. So awk
#     resolves to its real provider (mawk), and the unsuffixed iptables names
#     map to the legacy binaries: gVisor's netstack implements only the legacy
#     netfilter ABI, so the nft alternative could never work under runsc anyway.
_RUNSC_OPERATOR_LOADER = "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
_RUNSC_OPERATOR_LIBRARY_PATH = "/usr/lib/x86_64-linux-gnu"
_RUNSC_OPERATOR_SHELL = "/usr/bin/bash"
_RUNSC_OPERATOR_CHROOT = "/usr/bin/busybox"

# The two paths above are x86_64 ELF locations, and the operator image is
# published multi-arch (``build-sandbox.yml`` builds linux/amd64 AND
# linux/arm64) -- an arm64 pull carries its loader under a different multiarch
# triple entirely. Rather than guess a triple per machine, runsc is refused
# wherever the baked paths cannot be right. This is an ALLOW-list on purpose:
# a machine nobody considered (ppc64le, riscv64, 32-bit x86) fails closed here
# instead of reaching ``docker`` and dying inside the chroot with an opaque
# ``exec format error``.
#
# ``platform.machine()`` is the arch of the *worker process*, which is a proxy
# for the daemon's -- a remote ``DOCKER_HOST`` can differ. Both ways out of a
# mismatch are safe: it either refuses a runsc sandbox that would have worked,
# or lets one through to the preamble's presence check below, which fails
# closed with ``operator tool root incomplete`` (exit 90). Neither silently
# blackholes egress, which is the failure mode that matters.
_RUNSC_SUPPORTED_MACHINES = frozenset({"x86_64", "amd64"})


def _require_runsc_supported_machine(what: str) -> None:
    """Fail closed when the operator image's ELF paths cannot fit this machine."""
    machine = platform.machine()
    if machine.lower() not in _RUNSC_SUPPORTED_MACHINES:
        raise SandboxBackendError(
            f"gVisor runsc {what} is unsupported on {machine or 'unknown machine'}: "
            f"the operator image is entered through {_RUNSC_OPERATOR_LOADER}, which "
            "exists only in its x86_64 build"
        )


@functools.cache
def _runsc_seccomp_profile(source: str) -> str:
    """Derive a runsc-safe copy of *source* that lets python/node threads start.

    gVisor's OCI seccomp translator (``runsc/specutils/seccomp``) pins every
    ``SCMP_ACT_ERRNO`` to EPERM — ``errnoAction`` is a package-level constant
    and ``ErrnoRet`` is never read. The vendored clone3 rule is ENOSYS (38)
    precisely so glibc/libuv fall back to the arg-filtered clone; under runsc
    it arrives as EPERM, which is NOT a fallback trigger, so pthread_create
    fails and Node aborts in ``uv_thread_create`` (exit 134). ENOSYS cannot be
    expressed through OCI seccomp under runsc at all, so the only way to give
    the thread path back is ALLOW.

    ACCEPTED RISK, stated plainly because the alternative is a security claim
    that is not true: the ALLOW is unfiltered and has to be — clone3 takes its
    flags in a ``struct clone_args`` in user memory, which seccomp cannot read
    (that is exactly why the vendored profile answers ENOSYS instead of
    arg-filtering it like clone). gVisor implements clone3 natively
    (``linux64.go``: ``PartiallySupported("clone3", Clone3, ...)``, converging
    on the same ``Task.Clone`` as clone, which accepts ``CLONE_NEWUSER`` with
    no capability check), so under runsc ``clone3(CLONE_NEWUSER)`` DOES create
    a user namespace. ``test_unshare_user_namespace_denied`` covers only the
    ``unshare`` path and stays green either way — it is not evidence for the
    stronger claim.

    What still holds under runsc: the authored #807 deny block is
    unconditional and first-match, so mount/umount/setns/unshare/keyctl/bpf
    stay EPERM inside any namespace a tenant creates this way; and a fresh
    netns has no routable interface (moving one in needs CAP_NET_ADMIN in the
    PARENT userns, which the tenant does not have), so the egress lockdown is
    not reachable from here. runc is untouched: it honours ``ErrnoRet``, keeps
    the ENOSYS fallback, and never sees this derived profile.
    """
    data: object = json.loads(Path(source).read_text())
    if not isinstance(data, dict):
        raise SandboxBackendError(f"seccomp profile {source} is not a JSON object")
    syscalls = data.get("syscalls")
    if not isinstance(syscalls, list):
        raise SandboxBackendError(f"seccomp profile {source} has no syscalls list")
    syscalls.insert(
        0,
        {
            "names": ["clone3"],
            "action": "SCMP_ACT_ALLOW",
            "comment": (
                "runsc OCI seccomp always returns EPERM for ERRNO (ignores "
                "errnoRet 38); allow clone3 so glibc/libuv can create threads. "
                "CLONE_NEWUSER remains denied on unshare and arg-filtered clone."
            ),
        },
    )
    with tempfile.NamedTemporaryFile(
        prefix="aios-seccomp-runsc-", suffix=".json", mode="w", delete=False
    ) as handle:
        json.dump(data, handle)
        return handle.name


def _seccomp_opt(spec: SandboxSpec) -> str:
    """``--security-opt seccomp=`` value. runsc gets the clone3-ALLOW derivative."""
    profile = spec.seccomp_profile
    if spec.runtime == "runsc" and profile != "unconfined":
        return _runsc_seccomp_profile(profile)
    return profile


def _runsc_operator_image(spec: SandboxSpec) -> str:
    """The image to mount read-only at :data:`_RUNSC_OPERATOR_ROOT`, or raise.

    The operator root is the FIRST thing the egress exec enters -- ``busybox
    chroot`` out of the tenant root, then that image's ``ld.so``, shell and
    netfilter tools -- all while holding ``NET_ADMIN`` the sandbox itself was
    denied. So it must be the operator-trusted image and nothing else.

    It is derived from ``spec.image`` rather than read straight off the
    settings, so the mounted root is by construction the same image the tenant
    container was built from -- an operator root that silently disagreed with
    the sandbox (different base, different multiarch variant, tools in different
    places) is a class of drift this rules out. ``EnvironmentConfig.image`` is a
    free-form tenant field, though (#724), so a *derived* root has to be gated:
    a mismatch is refused here rather than mounted, because mounting
    ``spec.image`` unchecked would hand a tenant-chosen ``/usr/bin/busybox`` the
    first exec of a ``NET_ADMIN`` sidecar.

    ``spec.snapshot_image`` deliberately plays no part: the tenant container
    runs from the snapshot when there is one (see :meth:`create`), but a
    snapshot is the tenant's own mutated rootfs committed back to an image --
    the exact filesystem the chroot exists to escape.
    """
    operator_image = get_settings().docker_image
    if spec.image != operator_image:
        raise SandboxBackendError(
            f"gVisor runsc sandboxes must run the operator image: spec.image "
            f"{spec.image!r} is not the configured docker_image {operator_image!r}. "
            "The runsc egress path chroots into this image to apply the network "
            "lockdown, so it cannot be tenant-supplied."
        )
    return spec.image


# Shell command name -> operator-image path, for every external command the
# egress scripts in ``aios.sandbox.setup`` invoke. Anything NOT listed here
# resolves through ``PATH``, which the exec pins to the operator root -- so a
# forgotten entry degrades to "operator binary under the tenant's loader",
# never to "tenant binary". ``test_runsc_operator_shadow.py`` fails when a
# script grows a command this map does not cover.
_RUNSC_OPERATOR_COMMANDS: dict[str, str] = {
    "iptables-legacy": "/usr/sbin/iptables-legacy",
    "ip6tables-legacy": "/usr/sbin/ip6tables-legacy",
    "iptables": "/usr/sbin/iptables-legacy",
    "ip6tables": "/usr/sbin/ip6tables-legacy",
    "grep": "/usr/bin/grep",
    "awk": "/usr/bin/mawk",
    "sort": "/usr/bin/sort",
    "head": "/usr/bin/head",
}

# Same idea for operator binaries that are STATICALLY linked: they carry no
# ``PT_INTERP``, so there is no interpreter for a poisoned tenant loader to be
# resolved as, and running one THROUGH ``ld.so`` would fail outright. busybox is
# the one -- it is already the chroot entry binary for exactly that reason -- and
# ``resolve_ipv4`` (:mod:`aios.sandbox.setup`) falls back to ``busybox
# nslookup`` to query Docker's embedded DNS by address, because nothing on this
# path can supply the ``/etc/resolv.conf`` glibc's ``getent`` would have to read
# (aios#2410). The hosts-file scan that follows the baked operator table on the
# provision arm needs no binary beyond the already-shadowed ``awk``/``sort``.
_RUNSC_OPERATOR_STATIC_COMMANDS: dict[str, str] = {
    "busybox": _RUNSC_OPERATOR_CHROOT,
}

# Environment the ``docker exec`` overrides. The container's own environment is
# tenant-authored (``EnvironmentConfig.env`` is a free-form ``dict[str, str]``
# injected with ``docker run --env``) and ``docker exec`` inherits it, so the
# loader-injection vars must be cleared: ``--library-path`` overrides where
# ld.so SEARCHES but does not stop it honouring ``LD_PRELOAD`` / ``LD_AUDIT``,
# either of which would run tenant code inside the operator shell. ``PATH`` is
# pinned to the post-chroot operator directories (the exec chroots into
# :data:`_RUNSC_OPERATOR_ROOT` first, so these ARE the operator image's) rather
# than inherited, so an unshadowed command cannot resolve to a tenant binary,
# and ``POSIXLY_CORRECT`` is cleared because bash reads it at
# startup regardless of ``-p`` and posix mode rejects the hyphenated
# ``iptables-legacy`` function name (a tenant-triggerable provision failure).
# ``bash -p`` covers the rest of the bash-startup surface: ``BASH_ENV``,
# ``ENV``, ``SHELLOPTS``, ``BASHOPTS``, ``CDPATH``, ``GLOBIGNORE`` and
# ``BASH_FUNC_*`` function import are all ignored in privileged mode.
_RUNSC_OPERATOR_EXEC_ENV: tuple[tuple[str, str], ...] = (
    ("LD_PRELOAD", ""),
    ("LD_AUDIT", ""),
    ("LD_LIBRARY_PATH", ""),
    ("POSIXLY_CORRECT", ""),
    ("PATH", "/usr/sbin:/usr/bin"),
)


def _runsc_operator_preamble(operator_root: str = _RUNSC_OPERATOR_ROOT) -> str:
    """Shell prologue binding every external command to the operator image.

    Prepended to the caller's egress script on the runsc exec path. Each name
    becomes a shell function that invokes the operator image's ELF loader
    explicitly -- the kernel would otherwise resolve a binary's baked-in
    interpreter (``/lib64/ld-linux-x86-64.so.2``) against the TENANT root, so a
    persisted, poisoned loader would take control before the operator binary's
    own ``main``. Functions, not aliases, so they apply in a non-interactive
    shell and survive into ``$(...)`` subshells and pipelines.

    The presence check runs first: a missing operator root (an image-mount-less
    daemon, or a container created before this path existed) then fails closed
    with a named error instead of an opaque ld.so message. ``IFS`` is pinned
    because bash honours an inherited ``IFS`` and every script splits resolver
    output on it.
    """
    paths = sorted(
        set(_RUNSC_OPERATOR_COMMANDS.values()) | set(_RUNSC_OPERATOR_STATIC_COMMANDS.values())
    )
    lines = [
        f"OP={operator_root}",
        "IFS=$' \\t\\n'",
        f'LD="$OP{_RUNSC_OPERATOR_LOADER}"',
        f'LIB="$OP{_RUNSC_OPERATOR_LIBRARY_PATH}"',
        'for _p in "$LD" ' + " ".join(f'"$OP{path}"' for path in paths) + "; do",
        '  [ -x "$_p" ] || { echo "aios: operator tool root incomplete: $_p" >&2; exit 90; }',
        "done",
        'operator_exec() { "$LD" --library-path "$LIB" "$OP$1" "${@:2}"; }',
        *(
            f'{name}() {{ operator_exec {path} "$@"; }}'
            for name, path in _RUNSC_OPERATOR_COMMANDS.items()
        ),
        *(
            f'{name}() {{ "$OP{path}" "$@"; }}'
            for name, path in _RUNSC_OPERATOR_STATIC_COMMANDS.items()
        ),
        "export -f operator_exec "
        + " ".join((*_RUNSC_OPERATOR_COMMANDS, *_RUNSC_OPERATOR_STATIC_COMMANDS)),
    ]
    return "\n".join(lines) + "\n"


# Snapshot operations legitimately scale with the corpse writable layer. Keep
# metadata calls on the blanket Docker CLI bound, but calibrate data work from
# the immediately preceding ``inspect --size`` stat-walk. Commit must walk the
# same paths and additionally read and compress their contents, so ten walk
# durations is a deliberately generous measured-hardware budget. The floor
# covers tiny layers and clocks with coarse resolution. A flatten exports the
# whole image, which the walk does not cover, so it also gets the fixed-rate
# budget for the bytes it moves.
_SNAPSHOT_TIMEOUT_FLOOR_S = 60.0
_SNAPSHOT_WALK_SAFETY_FACTOR = 10.0


def _snapshot_timeout_s(
    size_bytes: int | None,
    *,
    retry_attempt: int = 0,
    size_walk_seconds: float | None = None,
) -> float:
    settings = get_settings()
    if size_walk_seconds is not None:
        base = max(_SNAPSHOT_TIMEOUT_FLOOR_S, size_walk_seconds * _SNAPSHOT_WALK_SAFETY_FACTOR)
    else:
        seconds = (size_bytes or 0) * settings.sandbox_snapshot_timeout_ns_per_byte
        base = max(settings.sandbox_snapshot_timeout_floor_seconds, seconds)
        base *= settings.sandbox_snapshot_timeout_safety_margin
    retry_scale = min(
        settings.sandbox_snapshot_timeout_retry_cap,
        settings.sandbox_snapshot_timeout_retry_multiplier**retry_attempt,
    )
    return base * retry_scale


def _decode_and_truncate(raw: bytes, max_bytes: int) -> tuple[str, bool]:
    """Decode ``raw`` as UTF-8 (with replacement) and truncate to ``max_bytes``.

    Returns the decoded string and a flag indicating whether truncation
    happened. Truncation is byte-based (not char-based) to avoid surprises
    on very large outputs.
    """
    if len(raw) <= max_bytes:
        return raw.decode("utf-8", errors="replace"), False
    truncated = raw[:max_bytes].decode("utf-8", errors="replace")
    return truncated + "\n\n[output truncated]", True


class DockerBackend:
    """Sandbox backend backed by the host's Docker daemon."""

    name = "docker"

    def __init__(self) -> None:
        self._snapshot_timeout_attempts: dict[str, int] = {}
        self._snapshot_baselines: dict[str, int] = {}
        # image id → (Σ layer bytes, bottom layer's bytes). Keyed by the
        # content-addressed id, so an entry can never describe a different
        # image than the one measured.
        self._chain_bytes: dict[str, tuple[int, int]] = {}

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        """Run ``docker run`` per ``spec`` and return a handle to the started container."""
        if spec.runtime == "runsc":
            _require_runsc_supported_machine("sandboxes")
            # Fail closed on a tenant-supplied image BEFORE any daemon call
            # (including the base-image resolution below).
            operator_image = _runsc_operator_image(spec)
        argv: list[str] = [
            "docker",
            "run",
            "--detach",
            # NB: NO ``--rm`` (durable session sandboxes). An unplanned death
            # (crash, OOM, daemon restart) must leave a stopped corpse that
            # the next provision / GC tick salvages (commits) — container
            # death stops losing data. Planned teardown snapshots then
            # removes explicitly.
            # Workspace bind mount.
            "--volume",
            _format_volume(
                spec.workspace.host_path, spec.workspace.sandbox_path, spec.workspace.read_only
            ),
        ]

        # Extra mounts (attachments, memory stores, github working trees).
        for mount in spec.extra_mounts:
            argv.extend(
                ["--volume", _format_volume(mount.host_path, mount.sandbox_path, mount.read_only)]
            )

        # Resolve the base ref before launch and stamp the immutable
        # chain root on cold starts. Resumes retain the snapshot's inherited ID.
        #
        # The tag is resolved exactly ONCE and the container is launched from
        # that immutable ID (no second ``--pull always``): a second, independent
        # pull could land on a newer image if the tag moved in between, leaving
        # the container running B while labelled A — and the next resume would
        # misread that as ``base_image_updated`` and discard the snapshot. The
        # reference itself (``spec.image``) still rides in ``aios.base_image``
        # via ``spec.labels`` for environment_image_changed detection.
        labels = dict(spec.labels)
        resolved_base_id: str | None = None
        # Every cold-start base is resolved — not only registry refs — so local
        # tags and Docker Hub short forms also carry ``aios.base_image_id`` and
        # an advance behind an unchanged ref is caught on resume.
        if spec.snapshot_image is None:
            resolved_base_id = await self.image_id(spec.image)
            labels[BASE_IMAGE_ID_LABEL_KEY] = resolved_base_id

        # Labels (the registry/spec builder is responsible for setting the
        # managed/instance/session labels; backend just passes through).
        for key, value in labels.items():
            argv.extend(["--label", f"{key}={value}"])

        network_name = spec.network_name or SANDBOX_NETWORK_NAME
        argv.extend(["--network", network_name])

        if spec.runtime == "runsc":
            # A runsc sandbox cannot use Docker's embedded DNS at all: that
            # resolver lives on 127.0.0.11 in the netns, reached through
            # netfilter rules the Sentry never replays (google/gvisor#7469),
            # so ``aios-worker`` does not resolve inside gVisor and
            # ``--dns`` cannot fix it (on a user-defined network Docker keeps
            # 127.0.0.11 as the container's nameserver and treats ``--dns``
            # as that resolver's upstream). Bake the alias into /etc/hosts
            # instead, which libc reads first and runsc passes through.
            # ``host_gateway_alias`` is the worker-on-host shape, which is
            # already hosts-based and whose worker is not on this network.
            if spec.host_gateway_alias is None:
                worker_address = await resolve_network_alias_ipv4(
                    WORKER_NETWORK_ALIAS, network_name
                )
                if worker_address is None:
                    # No worker on this network to name. Not fatal here: a
                    # sandbox that needs the broker fails loudly when it
                    # reaches for it, and provisioning's own resolve of the
                    # proxy alias is already a hard error (#2042).
                    log.warning(
                        "sandbox.runsc_worker_alias_unresolved",
                        network=network_name,
                        alias=WORKER_NETWORK_ALIAS,
                    )
                else:
                    argv.extend(["--add-host", f"{WORKER_NETWORK_ALIAS}:{worker_address}"])
            argv.extend(
                [
                    "--mount",
                    f"type=image,src={operator_image},dst={_RUNSC_OPERATOR_ROOT}",
                ]
            )

        # NB: the sandbox is NOT granted ``--cap-add NET_ADMIN`` (durable
        # session sandboxes, §5.8). The Limited-policy iptables lockdown is
        # applied from an ephemeral operator-image sidecar that joins this
        # container's netns (see ``aios.sandbox.setup.apply_network_lockdown``),
        # so root-in-sandbox can no longer modify netfilter at all — closing
        # both the persisted-poisoned-iptables bypass and the pre-existing
        # ``iptables -F your own lockdown`` hole.

        # WS0 phase-1 hardening: two flags safe to land before the exec-user
        # seam is in place.
        #
        # --security-opt no-new-privileges: blocks privilege *gain* across
        # execve (setuid bits, file capabilities).  Root setup execs don't
        # escalate — apt's _apt drop uses seteuid downward via CAP_SETUID;
        # the Limited iptables lockdown already runs as root holding NET_ADMIN.
        # No setuid binaries ship in the sandbox image today.  Any future
        # setuid binary added to the image will silently not escalate under
        # NNP — acceptable and intended.
        #
        # --ipc private: drops SysV-shm / POSIX-mq sharing with the host and
        # sibling containers.  Nothing uses cross-container IPC; this is the
        # modern Docker default — an explicit assertion rather than a behaviour
        # change.
        #
        # --cap-drop=ALL, --read-only, and a seccomp profile are deferred:
        # cap-drop interacts with apt/dpkg; --read-only conflicts with
        # root-agent workspace writes.  Track those in separate follow-up
        # issues.
        argv.extend(["--security-opt", "no-new-privileges"])
        argv.extend(["--ipc", "private"])

        # Credential-DNS chokepoint transport (#2422). See
        # ``SandboxSpec.route_localnet``: the redirected DNS reply is un-SNATed
        # back to a ``127.0.0.1`` destination in nat PREROUTING and would be
        # dropped as a martian destination without this. Applies to the
        # container's OWN network namespace only (``--network <name>``), never
        # the host's; emitted only for sessions that install the chokepoint.
        if spec.route_localnet:
            # ``all`` ALONE is sufficient and is deliberately the only knob set
            # here. The kernel reads this flag through ``IN_DEV_ORCONF``, i.e.
            # ``conf.all.route_localnet || conf.<dev>.route_localnet``,
            # evaluated per packet at route time — not copied into the device
            # at creation — so a device that already existed when ``all`` was
            # written still sees the aggregate value. Do NOT add a per-device
            # ``net.ipv4.conf.eth0.route_localnet`` here: runc applies
            # per-interface sysctls at task creation, before the endpoint
            # exists on engines without moby#47686, where it fails the whole
            # ``docker run`` with "no such file or directory" (moby#47619,
            # docker/cli#4990). That would break provisioning for EVERY
            # credentialed sandbox in exchange for nothing.
            argv.extend(["--sysctl", "net.ipv4.conf.all.route_localnet=1"])

        if spec.host_gateway_alias is not None:
            argv.extend(["--add-host", f"{spec.host_gateway_alias}:host-gateway"])
        for name, address in sorted(spec.pinned_hosts.items()):
            argv.extend(["--add-host", f"{name}:{address}"])

        # Per-sandbox resource caps (#367 PR 9). All three are best-effort:
        # when unset (None) we leave Docker's host-default behavior in
        # place. The kernel OOM-kills the container when memory is
        # breached; CPU is throttled, not killed; pids-limit denies fork
        # past the cap with a clear errno.
        if spec.cpu_quota is not None:
            # ``f"{x:g}"`` flips to scientific notation around 1e-4
            # (e.g. ``"5e-05"``), which Docker rejects on ``--cpus``.
            # The settings floor is 0.01 so the printable range stays
            # plain-decimal, but format explicitly to avoid future drift.
            argv.extend(["--cpus", f"{spec.cpu_quota:.4f}".rstrip("0").rstrip(".")])
        if spec.memory_bytes is not None:
            argv.extend(["--memory", str(spec.memory_bytes)])
            # Pin swap to the same value so the sandbox can't lean on
            # swap to exceed the resident cap.
            argv.extend(["--memory-swap", str(spec.memory_bytes)])
        if spec.pids_limit is not None:
            argv.extend(["--pids-limit", str(spec.pids_limit)])
        # --init (issue #1421): run the bundled docker-init (tini) as PID 1.
        # The keepalive CMD (``tail -f /dev/null``) execs as tini's child;
        # tini reaps orphaned zombies automatically. Without this, orphaned
        # children re-parent to the non-reaping ``tail`` PID 1 and pile up as
        # permanent Z-state zombies that hold PID-cgroup slots until
        # ``--pids-limit`` is exhausted, wedging the box with fork() → EAGAIN
        # (no in-band recovery is possible once that happens). Composes with
        # --pids-limit; the slot frees as soon as the process dies.
        if spec.init:
            argv.append("--init")
        # NB: NO ``--storage-opt size=`` (durable session sandboxes, §5.7).
        # The writable-layer quota required overlay2-on-xfs+pquota and was
        # rejected at ``docker run`` on prod's ext4 daemon — it never
        # worked. Disk pressure is now bounded by the snapshot pool budget
        # (GC eviction) instead; the live writable layer between commits
        # stays unbounded on ext4, same as today's status quo.

        # Authored seccomp deny-list (#807). ALWAYS emitted — never conditional —
        # so a misconfiguration can't silently fall back to Docker's default profile.
        # The value is a host path the docker CLI reads, or the literal "unconfined"
        # (emergency rollback via AIOS_SANDBOX_SECCOMP_PROFILE only).
        argv.extend(["--security-opt", f"seccomp={_seccomp_opt(spec)}"])

        if spec.runtime:
            argv.extend(["--runtime", spec.runtime])

        # Keep stdin open so the container doesn't exit on empty stdin.
        argv.append("--interactive")

        # Environment.
        for key, value in spec.environment.items():
            argv.extend(["--env", f"{key}={value}"])

        # Resume source: run from the resolved snapshot tag when set
        # (durable session sandboxes), else the cold-start base image. The
        # registry's provision path does the verified resolution and sets
        # ``spec.snapshot_image`` to a locally-runnable tag; here we run it
        # blindly. A snapshot is local by construction, so it is never pulled.
        # A cold start runs the content ID resolved above — the exact image stamped as ``aios.base_image_id`` — so no
        # ``--pull`` here: a second pull could race a moving tag.
        if spec.snapshot_image is not None:
            run_image = spec.snapshot_image
        elif resolved_base_id is not None:
            run_image = resolved_base_id
        else:
            run_image = spec.image
        argv.append(run_image)

        rc, stdout_bytes, stderr_bytes = await run_docker_cli(argv)
        if rc != 0:
            raise SandboxBackendError(
                f"docker run failed (exit {rc}): "
                f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
            )

        container_id = stdout_bytes.decode("utf-8").strip()
        if not container_id:
            raise SandboxBackendError("docker run returned an empty container id")

        baseline = await self._stamp_snapshot_baseline(container_id)
        if baseline is not None:
            self._snapshot_baselines[container_id] = baseline

        return SandboxHandle(
            owner_id=spec.session_id,
            sandbox_id=container_id,
            workspace_path=spec.workspace.host_path,
            mount_snapshot=spec.mount_snapshot,
            spec_version=spec.spec_version,
            snapshot_image=spec.snapshot_image,
            disk_limit_bytes=spec.snapshot_budget_bytes,
            snapshot_baseline_bytes=baseline,
        )

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        timeout_seconds: int,
        max_output_bytes: int,
        cwd: str = "/workspace",
    ) -> CommandResult:
        """Run ``bash -c <command>`` inside the container via ``docker exec``."""
        # Wrap the agent command in an in-container ``timeout`` so the SIGKILL on
        # deadline lands on the workload itself, not just the host ``docker exec``
        # client (#844 / moby#9098). The primary signal is already SIGKILL (-s KILL),
        # which is unblockable; ``-k 5`` is a redundant kill-after backstop kept to
        # match the agreed call and only matters if the primary signal is ever
        # softened.
        argv = [
            "docker",
            "exec",
            "--workdir",
            cwd,
            handle.sandbox_id,
            "timeout",
            "-k",
            str(_CONTAINER_TIMEOUT_KILL_AFTER_S),
            "-s",
            "KILL",
            str(timeout_seconds),
            "bash",
            "-c",
            command,
        ]
        # Host-side ``wait_for`` is now only a backstop for the rare case the
        # in-container ``timeout`` never returns (binary missing, docker exec
        # wedged). It MUST exceed the container deadline + its kill-after so it
        # never pre-empts the honest in-container path.
        host_timeout_s = float(
            timeout_seconds + _CONTAINER_TIMEOUT_KILL_AFTER_S + _HOST_BACKSTOP_MARGIN_S
        )
        started = monotonic()
        rc, stdout_bytes, stderr_bytes, timed_out = await run_subprocess_with_timeout(
            argv, timeout_s=host_timeout_s, max_output_bytes=max_output_bytes
        )
        # When the in-container ``timeout`` fires it returns 137 well before the
        # host backstop, so the host-derived ``timed_out`` is False on a real
        # timeout. Map the timeout exit code so we stop telling the model the
        # command finished when it was actually killed (#844). A kill at the
        # deadline takes at least the deadline; an earlier one is something else.
        timed_out = timed_out or (
            rc == _CONTAINER_TIMEOUT_EXIT_CODE and monotonic() - started >= timeout_seconds
        )
        stdout_str, out_truncated = _decode_and_truncate(stdout_bytes, max_output_bytes)
        stderr_str, err_truncated = _decode_and_truncate(stderr_bytes, max_output_bytes)
        return CommandResult(
            exit_code=rc,
            stdout=stdout_str,
            stderr=stderr_str,
            timed_out=timed_out,
            truncated=out_truncated or err_truncated,
        )

    async def destroy(self, handle: SandboxHandle) -> None:
        """``docker rm --force`` the container. No-op if already gone."""
        self._snapshot_baselines.pop(handle.sandbox_id, None)
        argv = ["docker", "rm", "--force", handle.sandbox_id]
        try:
            rc, _, stderr_bytes = await run_docker_cli(argv)
        except SandboxBackendError as err:
            log.warning(
                "sandbox.destroy_launch_failed",
                owner_id=handle.owner_id,
                container_id=handle.sandbox_id[:12],
                error=str(err),
            )
            return
        if rc != 0:
            log.warning(
                "sandbox.destroy_nonzero",
                owner_id=handle.owner_id,
                container_id=handle.sandbox_id[:12],
                exit_code=rc,
                stderr=stderr_bytes.decode("utf-8", errors="replace").strip(),
            )
            return
        log.info(
            "sandbox.destroyed",
            owner_id=handle.owner_id,
            container_id=handle.sandbox_id[:12],
        )

    async def list_managed(
        self, *, instance_id: str, session_id: str | None = None
    ) -> list[ManagedSandboxRef]:
        """List managed containers (running AND stopped) for ``instance_id``.

        ``--all`` so stopped corpses are visible to the salvage/GC paths.
        ``session_id`` narrows to one session's containers (the salvage
        preamble). Each ref carries ``running`` from ``.State.Running``.
        """
        ps_argv = [
            "docker",
            "ps",
            "--all",
            "--quiet",
            "--filter",
            f"label={MANAGED_LABEL_KEY}={MANAGED_LABEL_VALUE}",
            "--filter",
            f"label={INSTANCE_LABEL_KEY}={instance_id}",
        ]
        if session_id is not None:
            ps_argv.extend(["--filter", f"label={SESSION_LABEL_KEY}={session_id}"])
        rc, stdout_bytes, stderr_bytes = await run_docker_cli(ps_argv)
        if rc != 0:
            raise SandboxBackendError(
                f"docker ps failed (exit {rc}): "
                f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
            )
        container_ids = [
            line.strip() for line in stdout_bytes.decode("utf-8").splitlines() if line.strip()
        ]
        if not container_ids:
            return []

        fmt = '{{.Id}}\t{{.State.Running}}\t{{index .Config.Labels "' + SESSION_LABEL_KEY + '"}}'
        out: list[ManagedSandboxRef] = []
        for offset in range(0, len(container_ids), _MANAGED_INSPECT_BATCH_SIZE):
            batch = container_ids[offset : offset + _MANAGED_INSPECT_BATCH_SIZE]
            try:
                rc, stdout_bytes, stderr_bytes = await run_docker_cli(
                    ["docker", "inspect", "--format", fmt, *batch]
                )
            except SandboxBackendError as err:
                log.warning(
                    "sandbox.container_inspect_batch_failed",
                    offset=offset,
                    size=len(batch),
                    error=str(err),
                )
                continue
            if rc != 0:
                log.warning(
                    "sandbox.container_inspect_batch_failed",
                    offset=offset,
                    size=len(batch),
                    exit_code=rc,
                    stderr=stderr_bytes.decode("utf-8", errors="replace").strip(),
                )
                continue
            for line in stdout_bytes.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split("\t", 2)
                cid = parts[0].strip()
                running = len(parts) > 1 and parts[1].strip() == "true"
                sid = parts[2].strip() if len(parts) > 2 else ""
                out.append(
                    ManagedSandboxRef(sandbox_id=cid, session_id=sid or None, running=running)
                )
        return out

    async def force_remove(self, sandbox_id: str) -> None:
        """``docker rm --force`` a container by id. Logs but does not raise."""
        self._snapshot_baselines.pop(sandbox_id, None)
        argv = ["docker", "rm", "--force", sandbox_id]
        try:
            rc, _, stderr_bytes = await run_docker_cli(argv)
        except SandboxBackendError as err:
            log.warning(
                "sandbox.force_remove_launch_failed",
                container_id=sandbox_id[:12],
                error=str(err),
            )
            return
        if rc != 0:
            log.warning(
                "sandbox.force_remove_nonzero",
                container_id=sandbox_id[:12],
                exit_code=rc,
                stderr=stderr_bytes.decode("utf-8", errors="replace").strip(),
            )

    async def is_alive(self, handle: SandboxHandle) -> bool:
        """``docker inspect`` the container; True iff State.Running is true.

        Probe failures (daemon hiccup, launch error, timeout) return
        False — better to take the cost of a re-provision than hand
        back a possibly-dead handle. Per #691, ``--rm`` containers that
        die between provision and the next call appear here as a
        nonzero ``rc`` (Docker's "No such container").
        """
        argv = [
            "docker",
            "inspect",
            "--format",
            "{{.State.Running}}",
            handle.sandbox_id,
        ]
        try:
            rc, stdout_bytes, _ = await run_docker_cli(argv)
        except Exception as err:
            # Total by contract (see Protocol docstring): ANY probe failure
            # — daemon hiccup, CLI launch error, 30s timeout — means we
            # couldn't confirm liveness, so report dead and let the caller
            # re-provision rather than hand back a possibly-dead handle.
            # ``CancelledError`` (BaseException, not Exception) is NOT caught,
            # so worker shutdown / job-timeout cancellation still propagates.
            log.warning(
                "sandbox.is_alive_probe_failed",
                owner_id=handle.owner_id,
                container_id=handle.sandbox_id[:12],
                error=str(err),
            )
            return False
        if rc != 0:
            # A container removed out of band (crash/OOM that left no corpse,
            # or an operator rm) reports nonzero + "No such container".
            log.info(
                "sandbox.is_alive_inspect_nonzero",
                owner_id=handle.owner_id,
                container_id=handle.sandbox_id[:12],
                exit_code=rc,
            )
            return False
        return stdout_bytes.decode("utf-8", errors="replace").strip() == "true"

    # ── operator prewarm bake (#1348) ───────────────────────────────────────

    async def prewarm_run(self, image: str) -> str:
        """``docker run --detach`` ``image`` as a transient prewarm container.

        A plain run: keep stdin open and exec the same keepalive CMD a session
        container uses so the container stays up for the setup execs, but stamp
        NO ``aios.*`` labels (so the committed image is invisible to the GC) and
        none of the session resource caps / mounts / network policy (the bake
        only needs a live shell to install the CA / packages into the rootfs).
        ``--pull always`` when ``image`` is a registry ref, mirroring create().
        """
        argv = ["docker", "run", "--detach", "--interactive"]
        if _is_registry_image(image):
            argv.extend(["--pull", "always"])
        argv.extend([image, "/usr/bin/tail", "-f", "/dev/null"])
        rc, stdout_bytes, stderr_bytes = await run_docker_cli(argv)
        if rc != 0:
            raise SandboxBackendError(
                f"docker run failed (exit {rc}) for prewarm of {image}: "
                f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
            )
        return stdout_bytes.decode("utf-8", errors="replace").strip()

    async def prewarm_commit(self, sandbox_id: str, tag: str, *, labels: dict[str, str]) -> None:
        """``docker commit`` ``sandbox_id`` to ``tag``, stamping exactly ``labels``.

        Stamps only the caller-supplied labels (``BASE_IMAGE_LABEL_KEY`` +
        ``PREWARM_LABEL_KEY``) via ``--change "LABEL k=v"`` — deliberately NOT
        the managed/instance/session labels, so the prewarm image never enters
        the image GC's reapable set.
        """
        argv = ["docker", "commit"]
        for key, value in labels.items():
            argv.extend(["--change", f"LABEL {key}={value}"])
        argv.extend([sandbox_id, tag])
        rc, _stdout, stderr_bytes = await run_docker_cli(argv)
        if rc != 0:
            raise SandboxBackendError(
                f"docker commit failed (exit {rc}) for prewarm {tag}: "
                f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
            )

    async def prewarm_remove(self, sandbox_id: str) -> None:
        """``docker rm -f`` the transient prewarm container (idempotent)."""
        rc, _stdout, stderr_bytes = await run_docker_cli(["docker", "rm", "--force", sandbox_id])
        if rc != 0:
            stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
            if _is_no_such_container(stderr):
                return
            log.warning("sandbox.prewarm_rm_nonzero", container_id=sandbox_id[:12], stderr=stderr)

    # ── durable-session-sandbox verbs (§5.2) ────────────────────────────────

    async def stop(self, sandbox_id: str) -> None:
        """``docker stop -t 5``. Idempotent on a stopped corpse / missing container."""
        argv = ["docker", "stop", "-t", "5", sandbox_id]
        rc, _stdout, stderr_bytes = await run_docker_cli(argv)
        if rc != 0:
            stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
            if _is_no_such_container(stderr):
                return
            log.warning("sandbox.stop_nonzero", container_id=sandbox_id[:12], stderr=stderr)

    async def snapshot(
        self,
        sandbox_id: str,
        tag: str,
        *,
        empty_floor_bytes: int,
        flatten_if_unique_bytes_over: int | None,
    ) -> SnapshotOutcome:
        """Commit (or flatten) ``sandbox_id``'s rootfs to ``tag`` (§5.2).

        Owns the per-corpse timeout-retry state for the WHOLE verb, so every
        terminal outcome settles it exactly once:

        * any successful outcome — including the early ``skipped_stale`` /
          ``skipped_empty`` returns — clears the entry. The common timeout
          recovery is ``docker commit`` finishing server-side while the client
          gave up: the retry then sees the advanced tag and returns
          ``skipped_stale``, and the corpse is removed right after. Clearing
          only on the commit/flatten path would strand that entry forever
          (the container is gone, so nothing can ever clear it), leaking a
          dict entry per successfully-salvaged timeout corpse for the life of
          the worker.
        * a typed snapshot timeout escalates the next attempt's budget.
        * any other failure leaves the entry untouched — the corpse is
          retained fail-closed and salvage converges on a later attempt.
        """
        try:
            outcome = await self._snapshot_uncounted(
                sandbox_id,
                tag,
                empty_floor_bytes=empty_floor_bytes,
                flatten_if_unique_bytes_over=flatten_if_unique_bytes_over,
            )
        except SandboxSnapshotTimeoutError:
            self._snapshot_timeout_attempts[sandbox_id] = (
                self._snapshot_timeout_attempts.get(sandbox_id, 0) + 1
            )
            raise
        self._snapshot_timeout_attempts.pop(sandbox_id, None)
        return outcome

    async def _snapshot_uncounted(
        self,
        sandbox_id: str,
        tag: str,
        *,
        empty_floor_bytes: int,
        flatten_if_unique_bytes_over: int | None,
    ) -> SnapshotOutcome:
        """``snapshot()`` minus the retry-state bookkeeping its caller owns."""
        # 1. Stop (idempotent — the corpse may already be stopped).
        await self.stop(sandbox_id)

        # 2. Inspect the corpse: parent image, writable-layer bytes, labels.
        # Time the data-scaling stat walk so the subsequent operation's budget
        # reflects this daemon, filesystem, and corpse rather than a fixed rate.
        inspect_started = monotonic()
        parent_image, size_rw, labels = await self._inspect_container_for_snapshot(sandbox_id)
        size_walk_seconds = monotonic() - inspect_started
        env_keys = _split_label_list(labels.get(ENV_KEYS_LABEL_KEY))
        base_ref = labels.get(BASE_IMAGE_LABEL_KEY)

        # 3. Inspect the existing tag (absent → first snapshot).
        tag_fields = await self._inspect_image_fields(tag)

        # 4. LINEAGE GATE: proceed iff the tag is absent, or the tag is exactly
        #    the image this corpse was created from. A tag that has moved past
        #    the corpse's parent is content-equal crash residue (commit-then-
        #    crash-before-rm under the salvage-before-provision invariant) — the
        #    corpse carries nothing newer than the tag, so discard it.
        if tag_fields is not None and tag_fields[0] != parent_image:
            return SnapshotOutcome(
                kind="skipped_stale",
                image_id=tag_fields[0],
                unique_bytes=await self._unique_bytes(tag, tag_fields, base_ref),
                depth=tag_fields[2],
            )

        # 5. Identity short-circuit: tenant-authored writable-layer bytes at
        #    or below the empty floor produce content identical to the existing
        #    tag. On the containerd image store a no-write container reports
        #    SizeRw == 4096 (NOT 0), and the containerd-snapshotter / runsc
        #    overlay copy-up more; the floor applies to SizeRw minus the
        #    create-time baseline, so the discard window stays one page of
        #    tenant writes regardless of store or runtime. Unstamped corpses
        #    (other process, pre-upgrade) use baseline 0 (fail closed: commit).
        #
        #    SizeRw-delta is necessary but not sufficient (see
        #    :func:`writable_layer_delta`), so a layer that looks empty is also
        #    checked for changes the engine did not make. That compares the whole
        #    filesystem with the image, which takes seconds on a large one, so it
        #    runs here and only when it can decide, not at every create.
        baseline = self._snapshot_baselines.get(sandbox_id, 0)
        size_is_empty = (
            size_rw is not None and writable_layer_delta(size_rw, baseline) <= empty_floor_bytes
        )
        if size_is_empty and await self._tenant_changed_paths(sandbox_id):
            size_is_empty = False
        if size_is_empty:
            if tag_fields is None:
                return SnapshotOutcome(kind="skipped_empty", image_id=None, unique_bytes=0, depth=0)
            return SnapshotOutcome(
                kind="skipped_empty",
                image_id=tag_fields[0],
                unique_bytes=await self._unique_bytes(tag, tag_fields, base_ref),
                depth=tag_fields[2],
            )

        # 6. Decide commit vs flatten. Depth is a soft performance backstop
        #    (no hard layer wall on the containerd store); the per-session
        #    budget and the dead-history ratio are the primary triggers.
        #
        #    Both budget triggers are measured on the CHAIN (Σ layer bytes),
        #    not the image's ``.Size`` view (#2349). The view charges a byte
        #    once no matter how many times it was superseded, so a
        #    commit-per-idle-exit chain can hold 20 GB of overlay layers while
        #    reporting 6.6 GB — under any budget an operator would set, forever,
        #    which is exactly why nothing on server-b ever flattened.
        parent_fields = await self._inspect_image_fields(parent_image)
        parent_flattened = (
            parent_fields is not None
            and parent_fields[3].get(FLATTENED_LABEL_KEY) == FLATTENED_LABEL_VALUE
        )
        # A flattened image is standalone: it shares no layer with the base it
        # was once built from, so the base has no part in this decision. The
        # budget then charges it in full, the figure accounting reports
        # (:func:`base_relative_disk_bytes`). Subtracting the base here left a
        # band where the session was told it was over its limit and nothing it
        # deleted could ever be reclaimed.
        shared_base_ref = None if parent_flattened else base_ref
        base_cost, base_absent = await self._base_disk_cost(shared_base_ref)
        base_size = base_cost.view if base_cost is not None else 0
        parent_size = parent_fields[1] if parent_fields else 0
        parent_depth = parent_fields[2] if parent_fields else 1
        parent_cost = await self._image_disk_cost_or_none(parent_image) if parent_fields else None
        if parent_fields and parent_cost is None:
            # Inspected a moment ago, unmeasurable now: known only by its view.
            parent_cost = ImageDiskCost(view=parent_size, chain=None)
        rw = size_rw if size_rw is not None else 0
        # The BASE must be known before anything base-relative means anything.
        # ``base_cost is None`` is ambiguous: with no ``base_ref`` it means
        # "no shared base" (base terms are genuinely 0), but with a
        # ``base_ref`` it means the base could not be inspected — a transient
        # daemon error and a verified "No such image" alike
        # (``_image_disk_cost_or_none`` swallows both). Reading that as a
        # 0-byte base attributes the base's OWN internal dead history (the
        # ordinary apt-shaped 2 GB view / 6 GB chain) to the session and buys
        # a flatten on a guess. So an uninspectable base makes every
        # base-relative figure UNKNOWN:
        #
        # - dead_history cannot fire (it is base-relative by construction);
        # - over_budget sees only what is provable without the base: the
        #   writable layer ``rw`` (the session-added chain's lower bound is 0);
        # - the depth ceiling is unchanged — layer count is measured on the
        #   parent alone, and it is the backstop that keeps a chain bounded
        #   for as long as the base stays uninspectable.
        #
        # Committing on an unknown base is the cheap, self-correcting choice:
        # a failed probe is never cached, so the next snapshot re-measures,
        # while accounting (``base_relative_disk_bytes`` with no base) charges
        # the image its FULL chain meanwhile — over-count, never free.
        #
        # Two byte backstops keep the BUDGET meaningful meanwhile (#2538 N1) —
        # the depth ceiling bounds layer COUNT, not disk:
        #
        # - a VERIFIED "No such image" base is not coming back, so nothing can
        #   be subtracted from the parent: the budget is charged the parent's
        #   full best-known cost (``parent.best``), the same figure accounting
        #   charges. Over-count, as on master before #2388.
        # - an INDETERMINATE base (transient daemon error) keeps the
        #   rw-only projection, but flattens once the parent's full cost
        #   exceeds ``_UNKNOWN_BASE_BUDGET_MULTIPLE`` x the budget — no
        #   plausible shared base explains that much, so a persistently
        #   failing probe cannot let a chain grow without a byte bound.
        base_known = not shared_base_ref or base_cost is not None
        if shared_base_ref and base_known:
            snapshot_telemetry.record_measured(shared_base_ref, "base_unmeasurable")
        if not base_known:
            log.warning(
                "sandbox.snapshot_base_unmeasurable",
                container_id=sandbox_id[:12],
                base_ref=base_ref,
                base_absent=base_absent,
            )
            snapshot_telemetry.record_degraded(
                "base_unmeasurable",
                subject=base_ref or "",
                container_id=sandbox_id[:12],
                base_ref=base_ref,
            )
        # UNITS: the chain figures below are only meaningful when EVERY image
        # in the subtraction was measured as a chain. A failed ``docker
        # history`` probe yields only a view (``chain is None``); subtracting a
        # base chain from a parent view (or a base view from a parent chain)
        # mixes units and can both clamp the added cost to 0 and invent
        # phantom dead history. When either chain is unmeasurable the trigger
        # compares like with like: view minus view (the pre-#2349 metric) for
        # BOTH sides. Then added_chain == added_view, so the dead-history ratio
        # cannot fire. That is deliberate: a flatten is the disk-EXPENSIVE
        # action (it writes a private copy of the base's view), so it is never
        # taken on a guess. The budget still sees the view delta, the depth
        # ceiling still bounds the chain, and only successful probes are
        # cached, so the next snapshot re-measures.
        chains_measured = (
            base_known
            and (parent_cost is None or parent_cost.chain is not None)
            and (base_cost is None or base_cost.chain is not None)
        )
        if chains_measured:
            base_chain = base_cost.best if base_cost is not None else 0
            parent_chain = parent_cost.best if parent_cost is not None else 0
        else:
            base_chain = base_size
            parent_chain = parent_size
        # Everything the trigger reasons about is BASE-RELATIVE: a flatten can
        # only reclaim dead history in the layers THIS SESSION added on top of
        # its shared base — never the base's own internal chain, which stays
        # resident (shared) whatever this session does (#2349, company#383 F1).
        added_chain = max(0, parent_chain - base_chain)
        added_view = max(0, parent_size - base_size)
        parent_full = parent_cost.best if parent_cost is not None else 0
        if base_known:
            projected_unique = added_chain + rw
        elif base_absent:
            projected_unique = parent_full + rw
        else:
            projected_unique = rw
        over_budget = flatten_if_unique_bytes_over is not None and (
            projected_unique > flatten_if_unique_bytes_over
            or (
                not base_known
                and parent_full > _UNKNOWN_BASE_BUDGET_MULTIPLE * flatten_if_unique_bytes_over
            )
        )
        # Dead history: once the SESSION-ADDED chain costs more than K times the
        # SESSION-ADDED view it presents, over half of what this session added
        # is superseded bytes only a flatten can reclaim. Measured base-relative
        # so a base whose OWN chain exceeds K times its own view (the ordinary
        # ``apt-get install … && rm -rf /var/lib/apt/lists`` shape) does not
        # force a reclaim-nothing flatten on every session's first snapshot —
        # then the corpse's parent IS the base and the base terms cancel. Fires
        # with no budget configured at all — the depth ceiling alone let
        # 96-layer chains run unbounded. The positivity guard sits on the CHAIN,
        # never on the view: a write-then-delete session clamps its added view to
        # zero while its added chain grows, and that is 100% dead history — the
        # strongest case to flatten, not an exemption from the trigger.
        #
        # The ratio alone is SCALE-FREE — it asks only whether the added chain is
        # PROPORTIONALLY dead, never whether the dead bytes are worth what the
        # flatten costs. What a flatten costs follows from what ``_flatten``
        # does: ``docker export | docker import`` of the container's CURRENT
        # filesystem view. It writes ONE standalone layer of roughly
        # ``parent_view + rw`` bytes — the base's VIEW (``base_size``) plus the
        # session-added view — and never copies the base's history: superseded
        # bytes inside the base's layers are not in the export. The shared base
        # keeps its full chain on disk for every other session either way, so
        # the base's chain is neither copied nor freed by this flatten. What the
        # flatten frees is the session-added chain (once the tag moves off it).
        # Against a commit (which keeps ``added_chain`` and adds ``rw``):
        #
        #     flatten - commit = (base_view + added_view) - added_chain
        #                      = base_view - reclaimable
        #
        # so the flatten reduces total on-disk bytes exactly when the
        # session-added dead history it reclaims exceeds the base VIEW it
        # duplicates. Gating on the base CHAIN instead would only err toward
        # missed reclaim: an apt-shaped base (small view, long chain) would
        # block a flatten that frees GBs. Firing on the ratio alone lets a few
        # MB (or 4 KB) of proportionally-dead history buy a multi-GB private
        # copy of the base's view: net disk goes UP by ~one base view per
        # session (the #2349 pathology with the sign flipped, company#383 F1).
        reclaimable = added_chain - added_view
        dead_history = (
            chains_measured
            and added_chain > 0
            and added_chain > _CHAIN_DEAD_HISTORY_RATIO * added_view
            and reclaimable > base_size
        )
        if parent_flattened:
            # Only what was committed on top since the flatten can be dead, and
            # flattening again duplicates nothing.
            chain = parent_cost.chain if parent_cost is not None else None
            live = parent_cost.first_layer if parent_cost is not None else None
            # An unmeasured (or 0-byte) figure is never grounds to rewrite the image.
            dead_history = bool(chain and live and chain > _CHAIN_DEAD_HISTORY_RATIO * live)
            if over_budget and not dead_history:
                # Layer sizes do not show what was deleted from the flattened layer, so
                # measure what is left. This sees the parent only: what this container
                # deleted is found at the next save.
                live = await self._live_bytes(parent_image)
                over_budget = bool(
                    chain and live and chain > _OVER_BUDGET_DEAD_HISTORY_RATIO * live
                )
        retry_attempt = self._snapshot_timeout_attempts.get(sandbox_id, 0)
        snapshot_timeout_s = _snapshot_timeout_s(
            size_rw, retry_attempt=retry_attempt, size_walk_seconds=size_walk_seconds
        )
        settings = get_settings()
        flattening = parent_depth + 1 >= _FLATTEN_DEPTH_CEILING or over_budget or dead_history
        if flattening:
            # A flatten writes a whole new standalone image before the old one
            # can be released, so it needs headroom for its own output. Subtract
            # what the tar filter will drop: sizing the request on the FAT image
            # would refuse the very flatten that makes it thin — a fail-closed
            # state whose only exit is the operation it just refused.
            ephemeral = await self._ephemeral_bytes(sandbox_id)
            estimate = max(0, parent_size + rw - ephemeral)
            required = int(estimate * 1.75) + settings.sandbox_flatten_disk_floor_bytes
            # The walk measured the writable layer, but the export moves the
            # whole view (#2579), so also budget the bytes it moves. That
            # includes the ephemeral bytes: the export reads them and the tar
            # filter drops them afterwards, so they are subtracted only from
            # the disk estimate. The export is uncompressed, so it is the chain that
            # bounds it: ``.Size`` can be half of that, and so can its time budget.
            snapshot_timeout_s = max(
                snapshot_timeout_s,
                _snapshot_timeout_s(parent_full + rw, retry_attempt=retry_attempt),
            )
        else:
            # A commit writes one new layer, roughly the writable layer's size.
            # Ungated before #2280: the branch that runs when a sandbox is
            # SMALLER could still consume the last free byte, and it was the
            # one path to the disk with no floor under it at all.
            estimate = rw
            required = int(estimate * 1.25) + settings.sandbox_flatten_disk_floor_bytes
        free = shutil.disk_usage(settings.sandbox_disk_stat_path).free
        if free < required:
            log.warning(
                "sandbox.snapshot_deferred_disk",
                container_id=sandbox_id[:12],
                mode="flatten" if flattening else "commit",
                free_disk=free,
                required_disk=required,
                tar_estimate=estimate,
                stat_path=settings.sandbox_disk_stat_path,
            )
            raise SandboxBackendError(
                f"{'flatten' if flattening else 'commit'} deferred: "
                f"{free} free bytes, {required} required"
            )
        if flattening:
            operation = self._flatten(sandbox_id, tag, labels, timeout_s=snapshot_timeout_s)
        else:
            operation = self._commit(
                sandbox_id, tag, env_keys, base_ref, timeout_s=snapshot_timeout_s
            )
        return await operation

    async def _commit(
        self,
        sandbox_id: str,
        tag: str,
        env_keys: list[str],
        base_ref: str | None,
        *,
        timeout_s: float,
    ) -> SnapshotOutcome:
        """``docker commit`` one layer, scrubbing exactly the run-injected env keys.

        Scrub scope is the ``aios.env_keys`` set ONLY (``ENV K=``). Scrubbing
        all of ``.Config.Env`` empties the base image's ``PATH``/``HOME`` and
        bricks every resumed container (Docker won't re-inject a default PATH
        for a present-but-empty key — verified). ``ENV K=`` empties rather than
        unsets; removed vars read as ``""`` until the next flatten strips
        config entirely.
        """
        argv = ["docker", "commit"]
        for key in env_keys:
            argv.extend(["--change", f"ENV {key}="])
        argv.extend([sandbox_id, tag])
        rc, _stdout, stderr_bytes = await run_docker_cli(
            argv, timeout_s=timeout_s, snapshot_timeout=True
        )
        if rc != 0:
            raise SandboxBackendError(
                f"docker commit failed (exit {rc}) for {tag}: "
                f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
            )
        new = await self._inspect_image_fields(tag)
        if new is None:
            raise SandboxBackendError(f"committed image {tag} not found after commit")
        return SnapshotOutcome(
            kind="committed",
            image_id=new[0],
            unique_bytes=await self._unique_bytes(tag, new, base_ref),
            depth=new[2],
        )

    async def _flatten(
        self,
        sandbox_id: str,
        tag: str,
        labels: dict[str, str],
        *,
        timeout_s: float,
    ) -> SnapshotOutcome:
        """``docker export | docker import`` — collapse the chain to one layer.

        Flatten applies overlay whiteouts (so "delete files to shrink" finally
        works) and strips ALL baked config (the definitive secret scrub). Import
        loses the base image's config, so restore ``WORKDIR``/``HOME``/``CMD``
        and re-stamp the managed labels. ``PATH`` is deliberately NOT restored.
        The restored ``CMD`` invokes ``tail`` by absolute path
        (``/usr/bin/tail``), so it no longer depends on PATH resolution — a
        PATH regression can't break container init (defense-in-depth after
        #925). The resumed container's env is re-injected fresh via
        ``docker run --env`` regardless, so config env doesn't affect runtime
        — only the artifact.
        """
        changes = [
            'CMD ["/usr/bin/tail","-f","/dev/null"]',
            "WORKDIR /workspace",
            "ENV HOME=/root",
            f"LABEL {MANAGED_LABEL_KEY}={MANAGED_LABEL_VALUE}",
            f"LABEL {FLATTENED_LABEL_KEY}={FLATTENED_LABEL_VALUE}",
        ]
        for key in (
            INSTANCE_LABEL_KEY,
            SESSION_LABEL_KEY,
            ENV_KEYS_LABEL_KEY,
            BASE_IMAGE_LABEL_KEY,
            BASE_IMAGE_ID_LABEL_KEY,
        ):
            value = labels.get(key)
            if value is not None:
                changes.append(f"LABEL {key}={value}")
        consumer = ["docker", "import"]
        for change in changes:
            consumer.extend(["--change", change])
        consumer.extend(["-", tag])
        settings = get_settings()
        # Drop ephemeral scratch that predates the ``/tmp`` bind mount (#2280).
        # New sandboxes never write it into the rootfs at all; this is what
        # lets an ALREADY-fat image shed the scratch baked into it, instead of
        # copying it forward on every flatten, forever.
        tar_filter = TarPrefixFilter()
        try:
            await run_docker_pipeline(
                ["docker", "export", sandbox_id],
                consumer,
                stall_timeout_s=min(settings.sandbox_pipeline_stall_seconds, timeout_s),
                max_timeout_s=timeout_s,
                stream_filter=tar_filter,
            )
        except SandboxBackendError as err:
            if "timed out" in str(err).lower():
                raise SandboxSnapshotTimeoutError(str(err)) from err
            raise
        if tar_filter.dropped_bytes:
            log.info(
                "sandbox.flatten_dropped_ephemeral",
                container_id=sandbox_id[:12],
                dropped_bytes=tar_filter.dropped_bytes,
                dropped_entries=tar_filter.dropped_entries,
            )
        new = await self._inspect_image_fields(tag)
        if new is None:
            raise SandboxBackendError(f"flattened image {tag} not found after import")
        # A flattened image is standalone — it shares no layers with the base,
        # so it is charged its FULL chain cost (``_unique_bytes`` returns the
        # whole chain for a flattened image; subtracting a base it doesn't share
        # would hide ~hundreds of MB from the accounting that must see the host
        # filling). Denominating this in the on-disk chain — like the commit
        # path and the GC pointer-heal — keeps sessions.snapshot_bytes one
        # quantity no matter which writer wrote it last (company#383 F2).
        return SnapshotOutcome(
            kind="flattened",
            image_id=new[0],
            unique_bytes=await self._unique_bytes(tag, new, labels.get(BASE_IMAGE_LABEL_KEY)),
            depth=new[2],
        )

    async def list_managed_images(self, *, instance_id: str) -> list[ManagedImage]:
        """Enumerate managed images (incl. untagged residue) via ``docker images -a``.

        The contract is COMPLETE-OR-RAISE, because the GC reconciles DB
        pointers **by absence** from this list: an id this method could not
        resolve must never be silently omitted, or "I could not read it" is
        read downstream as "it does not exist" (aios#2138).

        Every id from the ``docker images`` listing is therefore accounted for
        exactly once — either it comes back as a record, or its absence is
        *proved* by a verified-negative single inspect (``No such image``,
        i.e. the routine race with a concurrent removal). Anything
        indeterminate — a batch that raised, an unexplained short read, any
        other inspect error — raises :class:`SandboxBackendError`.

        Proved-absent ids are dropped rather than fataling the tick: failing
        closed on a genuine vanish would trade "destroys live state" for
        "never collects", since the GC removes images on every tick.
        """
        ls_argv = [
            "docker",
            "images",
            "--all",
            "--no-trunc",
            "--quiet",
            "--filter",
            f"label={MANAGED_LABEL_KEY}={MANAGED_LABEL_VALUE}",
            "--filter",
            f"label={INSTANCE_LABEL_KEY}={instance_id}",
        ]
        # The listing and the inspect batches below scale with the pool, so
        # they run under the dedicated enumeration bound, NOT the general CLI
        # timeout: a fixed 30 s bound on an O(images) call stopped the GC for
        # 10+ hours exactly when the pool was largest (aios#2343).
        enum_timeout_s = get_settings().sandbox_gc_enumeration_timeout_seconds
        rc, stdout_bytes, stderr_bytes = await run_docker_cli(ls_argv, timeout_s=enum_timeout_s)
        if rc != 0:
            raise SandboxBackendError(
                f"docker images failed (exit {rc}): "
                f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
            )
        # ``docker images -q`` repeats an id once per tag; dedupe preserving order.
        seen: set[str] = set()
        image_ids: list[str] = []
        for line in stdout_bytes.decode("utf-8").splitlines():
            iid = line.strip()
            if iid and iid not in seen:
                seen.add(iid)
                image_ids.append(iid)
        if not image_ids:
            # An EMPTY listing is the one result this method cannot take at
            # face value. The GC reconciles DB pointers BY ABSENCE against it,
            # and an empty view makes EVERY pointer on this host absent — one
            # statement nulls snapshot_ref/host/bytes for the whole host,
            # including live sessions. A transiently-empty read is
            # indistinguishable from a genuinely empty host at this layer, so
            # the per-id completeness machinery below never runs: an id that
            # was never listed is invisible to it.
            #
            # Require a SECOND, agreeing observation before reporting "nothing
            # here" as fact. If the re-read finds ids the first read missed,
            # the first read is PROVED incomplete and must not drive a negative
            # reconciliation. A genuinely empty host re-reads empty and still
            # returns [], so the GC does not stall.
            rc, stdout_bytes, stderr_bytes = await run_docker_cli(ls_argv, timeout_s=enum_timeout_s)
            if rc != 0:
                raise SandboxBackendError(
                    f"incomplete managed image enumeration: empty listing could not be "
                    f"confirmed (exit {rc}): "
                    f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
                )
            confirm = [line.strip() for line in stdout_bytes.decode("utf-8").splitlines()]
            if any(confirm):
                log.warning(
                    "sandbox.image_enumeration_incomplete",
                    reason="empty_listing_not_reproducible",
                    confirmed=len([iid for iid in confirm if iid]),
                )
                raise SandboxBackendError(
                    "incomplete managed image enumeration: empty listing was not reproducible"
                )
            return []

        # Parsed as JSON, NOT via ``--format``. Docker's inspect templates run
        # under ``missingkey=error``, so naming a key an image does not carry
        # aborts the template FOR THAT IMAGE and drops it from stdout. The
        # image then fails the completeness reconciliation below, which fails
        # the whole enumeration, which kills the GC tick — hourly, forever,
        # for as long as one such image exists.
        #
        # That is not hypothetical: an image built by ``docker import`` (every
        # flattened snapshot) has NO ``Parent`` key at all under the containerd
        # image store, and a single one of them was enough to stop all
        # reclamation on a production host while ~72 GB of superseded residue
        # accumulated. The previous code had already hit this class once, on
        # ``.Config.Labels`` for label-less images, and worked around it by
        # fetching the whole ``Config`` object; ``.Parent`` was the same bug
        # wearing a different key.
        #
        # Reading the JSON removes the class rather than the instance: an
        # absent key becomes ``None`` instead of an error, which is also the
        # honest answer (a flattened image genuinely has no parent).
        out: list[ManagedImage] = []
        resolved: set[str] = set()
        for offset in range(0, len(image_ids), _MANAGED_INSPECT_BATCH_SIZE):
            batch = image_ids[offset : offset + _MANAGED_INSPECT_BATCH_SIZE]
            try:
                rc, stdout_bytes, stderr_bytes = await run_docker_cli(
                    ["docker", "image", "inspect", *batch], timeout_s=enum_timeout_s
                )
            except SandboxBackendError as err:
                # Unreachable/timed-out daemon: nothing about this batch is
                # known, and a single-id re-probe would hit the same wall.
                log.warning(
                    "sandbox.image_enumeration_incomplete",
                    offset=offset,
                    size=len(batch),
                    error=str(err),
                )
                raise SandboxBackendError(
                    f"incomplete managed image enumeration: inspect batch at offset {offset} failed"
                ) from err
            if rc != 0:
                # NOT fatal by itself: ``docker image inspect`` exits nonzero
                # when ANY id in the batch is gone, which is the routine race
                # with a concurrent removal. Parse what did come back; the
                # per-id reconciliation below decides proved-absent vs unknown.
                log.warning(
                    "sandbox.image_inspect_batch_nonzero",
                    offset=offset,
                    size=len(batch),
                    exit_code=rc,
                    stderr=stderr_bytes.decode("utf-8", errors="replace").strip(),
                )
            # A batch containing a vanished id exits nonzero but still writes a
            # well-formed array of the images it DID find, so the payload is
            # parsed either way; the per-id reconciliation below settles the
            # difference. Unparseable output is indeterminate, not empty —
            # treating it as empty would report every id in the batch as
            # absent, and the GC reconciles DB pointers by absence.
            raw = stdout_bytes.decode("utf-8", errors="replace").strip()
            try:
                records = json.loads(raw) if raw else []
            except json.JSONDecodeError as err:
                log.warning(
                    "sandbox.image_enumeration_incomplete",
                    offset=offset,
                    size=len(batch),
                    reason="unparseable_inspect_payload",
                )
                raise SandboxBackendError(
                    f"incomplete managed image enumeration: inspect batch at offset {offset} "
                    "returned unparseable JSON"
                ) from err
            if not isinstance(records, list):
                raise SandboxBackendError(
                    f"incomplete managed image enumeration: inspect batch at offset {offset} "
                    f"returned {type(records).__name__}, expected a list"
                )
            for record in records:
                if not isinstance(record, dict):
                    continue
                image_id = str(record.get("Id") or "").strip()
                if not image_id:
                    continue
                # ``Parent`` is absent (not empty) on imported/flattened
                # images; ``Config`` can be null on some images.
                parent = str(record.get("Parent") or "").strip()
                raw_size = record.get("Size")
                size = raw_size if isinstance(raw_size, int) else 0
                raw_tags = record.get("RepoTags")
                repo_tags = (
                    tuple(str(tag) for tag in raw_tags if isinstance(tag, str))
                    if isinstance(raw_tags, list)
                    else ()
                )
                config = record.get("Config")
                raw_labels = config.get("Labels") if isinstance(config, dict) else None
                img_labels = (
                    {str(k): str(v) for k, v in raw_labels.items()}
                    if isinstance(raw_labels, dict)
                    else {}
                )
                resolved.add(image_id)
                out.append(
                    ManagedImage(
                        image_id=image_id,
                        repo_tags=repo_tags,
                        parent_id=parent or None,
                        size_bytes=size,
                        labels=img_labels,
                    )
                )

        # Completeness reconciliation. Any listed id the inspect output did not
        # account for is UNKNOWN, not absent — whatever dropped it (a nonzero
        # batch, a short/truncated read, an unparseable line). Only a
        # verified-negative single probe ("No such image") may downgrade
        # unknown to absent; an image that reads back fine, or a probe that
        # cannot answer, fails the whole enumeration closed.
        for iid in image_ids:
            if iid in resolved:
                continue
            try:
                fields = await self._inspect_image_fields(iid)
            except SandboxBackendError as err:
                log.warning(
                    "sandbox.image_enumeration_incomplete",
                    image_id=iid[:19],
                    error=str(err),
                )
                raise SandboxBackendError(
                    f"incomplete managed image enumeration: {iid[:19]} could not be resolved"
                ) from err
            if fields is not None:
                log.warning("sandbox.image_enumeration_incomplete", image_id=iid[:19])
                raise SandboxBackendError(
                    f"incomplete managed image enumeration: {iid[:19]} was omitted by the "
                    "batch inspect but still exists"
                )
            # Verified absent: it vanished between the listing and the inspect
            # (a concurrent removal). Genuinely gone, so genuinely omitted.
            log.info("sandbox.image_vanished_during_enumeration", image_id=iid[:19])
        return out

    async def save_image(self, image: str, path: Path) -> None:
        size = await self.image_size(image)
        rc, _out, err = await run_docker_cli(
            ["docker", "image", "save", "--output", str(path), image],
            timeout_s=_snapshot_timeout_s(size),
        )
        if rc != 0:
            raise SandboxBackendError(
                f"docker image save failed: {err.decode(errors='replace').strip()}"
            )

    async def load_image(self, path: Path) -> None:
        rc, _out, err = await run_docker_cli(
            ["docker", "image", "load", "--input", str(path)],
            timeout_s=_snapshot_timeout_s((await asyncio.to_thread(path.stat)).st_size),
        )
        if rc != 0:
            raise SandboxBackendError(
                f"docker image load failed: {err.decode(errors='replace').strip()}"
            )

    async def remove_image(self, ref: str) -> bool:
        """``docker rmi`` (no force). True on removed/already-gone, False on refusal."""
        rc, _stdout, stderr_bytes = await run_docker_cli(["docker", "rmi", ref])
        if rc == 0:
            return True
        stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
        if _is_no_such_image(stderr):
            return True  # idempotent: goal state (image gone) already reached
        log.info("sandbox.rmi_refused", ref=ref, stderr=stderr)
        return False

    async def inspect_image_gc(self, ref: str) -> ImageGcFacts | None:
        """Fresh single inspect for a GC re-check (aios#2615); verified-negative."""
        fmt = "{{.Id}}\t{{json .RepoTags}}\t{{.Created}}\t{{json .Config}}"
        rc, stdout_bytes, stderr_bytes = await run_docker_cli(
            ["docker", "image", "inspect", "--format", fmt, ref]
        )
        if rc != 0:
            stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
            if _is_no_such_image(stderr):
                return None
            raise SandboxBackendError(f"docker image inspect failed for {ref}: {stderr}")
        parts = stdout_bytes.decode("utf-8").rstrip("\n").split("\t", 3)
        if len(parts) != 4:
            raise SandboxBackendError(f"docker image inspect: unparseable output for {ref}")
        try:
            raw_tags = json.loads(parts[1])
            created = datetime.fromisoformat(parts[2].strip())
        except ValueError as err:
            raise SandboxBackendError(
                f"docker image inspect: unparseable output for {ref}"
            ) from err
        if raw_tags is not None and not isinstance(raw_tags, list):
            raise SandboxBackendError(f"docker image inspect: unparseable RepoTags for {ref}")
        if created.tzinfo is None:
            raise SandboxBackendError(f"docker image inspect: naive Created for {ref}")
        return ImageGcFacts(
            image_id=parts[0].strip(),
            repo_tags=tuple(str(t) for t in raw_tags or ()),
            labels=_labels_from_config_json(parts[3]),
            created=created,
        )

    async def image_size(self, image: str) -> int:
        fields = await self._inspect_image_fields(image)
        if fields is None:
            raise SandboxBackendError(f"image not found: {image}")
        return fields[1]

    async def image_id(self, image: str) -> str:
        """Resolve ``image`` to the content ID the daemon would run for it.

        Registry refs (``_is_registry_image``) are pulled fresh first. Every
        other ref — bare local tags (``aios-sandbox:latest``) and Docker Hub
        short forms (``ubuntu:latest``, ``myorg/image:stable``) — resolves to
        whatever the local daemon currently holds, which is exactly what
        ``docker run <ref>`` would launch; if it is absent locally we pull it,
        mirroring ``docker run``'s implicit ``--pull missing``. Resolution is
        thus independent of the conservative pull-always classifier, so a
        locally rebuilt or re-pulled tag is detectable as base drift (#390).
        """
        if _is_registry_image(image):
            await self._pull(image)
            fields = await self._inspect_image_fields(image)
        else:
            fields = await self._inspect_image_fields(image)
            if fields is None:
                await self._pull(image)
                fields = await self._inspect_image_fields(image)
        if fields is None:
            raise SandboxBackendError(f"image not found: {image}")
        return fields[0]

    async def _pull(self, image: str) -> None:
        rc, _stdout, stderr_bytes = await run_docker_cli(["docker", "pull", image])
        if rc != 0:
            stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise SandboxBackendError(f"docker pull failed for {image}: {stderr}")

    async def image_labels(self, image: str) -> dict[str, str] | None:
        fields = await self._inspect_image_fields(image)
        return None if fields is None else fields[3]

    async def run_netns_sidecar(
        self,
        target_sandbox_id: str,
        *,
        image: str,
        script: str,
        timeout_seconds: int,
        max_output_bytes: int,
        runtime: str | None = None,
    ) -> CommandResult:
        """Apply/verify network rules with operator-trusted binaries.

        Two shapes, selected by ``runtime`` (#1014 — passed by the caller,
        pinned to the target sandbox's spec; the backend never reads ambient
        runtime config):

        **Default / runc.** ``docker run --rm --network container:<id>`` shares
        the sandbox's netns; ``--cap-add NET_ADMIN`` lets the sidecar edit
        netfilter in that shared namespace; ``--rm`` removes it on exit (the
        rules persist in the netns, held by the sandbox). No restrictive seccomp
        is applied — this is an operator-trusted, short-lived container, and
        iptables needs the syscalls the default profile permits.

        **runsc.** That shape does not work: two runsc containers sharing a
        Linux netns get separate Sentries, so the sidecar programs its OWN
        netstack and the target's tables stay empty (#2310, gvisor#170). The
        rules have to be installed from inside the target Sentry, so this
        ``docker exec``s there instead. ``--privileged`` is the only way to give
        an exec ``NET_ADMIN`` (``docker exec`` has no ``--cap-add``); it grants
        the full capability set to this one ephemeral operator process, while
        the sandbox's own processes still hold no ``NET_ADMIN`` and cannot touch
        netfilter. Trust does NOT come from the container being trusted — it
        comes from a static chroot entering the read-only operator image before
        its dynamic loader starts, and every executable being loaded from that
        root, with the environment scrubbed
        (:data:`_RUNSC_OPERATOR_EXEC_ENV`) and the shell in privileged mode
        (``bash -p``) so tenant-authored container env cannot inject code into
        it. See :func:`_runsc_operator_preamble`.

        ``image`` is unused on the runsc path: the operator root is whatever
        :meth:`create` mounted, which :func:`_runsc_operator_image` has already
        pinned to the configured ``settings.docker_image`` — the same image
        every in-tree caller passes here.

        NOTE (runsc only): the chroot also decides which ``/etc/resolv.conf``
        the scripts would read — the operator image's, not the tenant's, which
        is the property we want, except that neither image has a usable one
        (BuildKit commits an empty entry for any ``COPY`` to that path, and the
        operator root is a read-only mount so nothing can write one at runtime).
        So nothing on this path reads it: the resolver emitted by
        ``setup.build_resolve_ipv4_fn`` passes the embedded resolver's address
        to ``busybox nslookup`` as an argument (aios#2410; DONE.md carries the
        evidence chain).

        The chroot decides the ``/etc/hosts`` those scripts read too, and THAT
        one is load-bearing: it is the operator image's, which never carried the
        sandbox's ``--add-host aios-worker:host-gateway`` line, and Docker does
        not publish ``--add-host`` entries to the embedded DNS either. So on a
        host-worker deployment this path could not resolve ``aios-worker`` by
        any in-netns means, and the credential-host DNAT built on ``$PROXY_IP``
        had nowhere to point. The fix is not in this method: the worker resolves
        that alias itself (:func:`aios.sandbox.network.resolve_host_gateway`)
        and bakes it into the script as an operator table consulted ahead of
        every in-netns lookup, so the answer no longer depends on which
        ``/etc/hosts`` the chroot exposes.
        """
        if runtime == "runsc":
            _require_runsc_supported_machine("egress")
            argv = ["docker", "exec", "--privileged"]
            for key, value in _RUNSC_OPERATOR_EXEC_ENV:
                argv.extend(["--env", f"{key}={value}"])
            argv.extend(
                [
                    target_sandbox_id,
                    # The first process is static, so tenant ld.so and
                    # /etc/ld.so.preload never run. Only after chrooting into
                    # the read-only operator image do we start its loader.
                    f"{_RUNSC_OPERATOR_ROOT}{_RUNSC_OPERATOR_CHROOT}",
                    "chroot",
                    _RUNSC_OPERATOR_ROOT,
                    _RUNSC_OPERATOR_LOADER,
                    "--library-path",
                    _RUNSC_OPERATOR_LIBRARY_PATH,
                    _RUNSC_OPERATOR_SHELL,
                    "-p",
                    "-c",
                    # We are already rooted inside the operator image here, so
                    # its absolute paths need no mount-point prefix.
                    _runsc_operator_preamble("") + script,
                ]
            )
        else:
            argv = [
                "docker",
                "run",
                "--rm",
                "--network",
                f"container:{target_sandbox_id}",
                "--cap-add",
                "NET_ADMIN",
            ]
            if runtime:
                argv.extend(["--runtime", runtime])
            argv.extend([image, "bash", "-c", script])
        rc, stdout_bytes, stderr_bytes, timed_out = await run_subprocess_with_timeout(
            argv, timeout_s=float(timeout_seconds)
        )
        if timed_out:
            raise SandboxBackendError(
                f"network-lockdown sidecar timed out after {timeout_seconds}s for "
                f"{target_sandbox_id[:12]}"
            )
        stdout_str, out_truncated = _decode_and_truncate(stdout_bytes, max_output_bytes)
        stderr_str, err_truncated = _decode_and_truncate(stderr_bytes, max_output_bytes)
        return CommandResult(
            exit_code=rc,
            stdout=stdout_str,
            stderr=stderr_str,
            timed_out=False,
            truncated=out_truncated or err_truncated,
        )

    # ── snapshot-verb helpers ───────────────────────────────────────────────

    async def _inspect_container_for_snapshot(
        self, sandbox_id: str
    ) -> tuple[str, int | None, dict[str, str]]:
        """Return ``(parent_image_id, size_rw, labels)`` for a container.

        Split into two calls, each on the bound its cost warrants. The parent
        image and labels (needed for the lineage gate) are cheap metadata on the
        blanket ``DOCKER_CLI_TIMEOUT_S``; the writable-layer size is a separate
        ``--size`` stat-walk that scales with the corpse, so it gets the generous
        ``sandbox_inspect_size_timeout_seconds`` bound (see
        :meth:`_inspect_container_size_rw`). Folding ``--size`` into a single
        blanket-bounded call was the one size-scaling step #1838 left on the 30s
        CLI timeout, so a large corpse timed out here before commit and wedged
        salvage (the breaker's half-open re-probe then re-hit the same wall).
        """
        meta_fmt = "{{.Image}}\t{{json .Config.Labels}}"
        rc, stdout_bytes, stderr_bytes = await run_docker_cli(
            ["docker", "inspect", "--format", meta_fmt, sandbox_id]
        )
        if rc != 0:
            raise SandboxBackendError(
                f"docker inspect (container) failed (exit {rc}) for {sandbox_id[:12]}: "
                f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
            )
        parts = stdout_bytes.decode("utf-8").rstrip("\n").split("\t", 1)
        parent_image = parts[0].strip()
        labels = _parse_json_labels(parts[1]) if len(parts) > 1 else {}
        size_rw = await self._inspect_container_size_rw(sandbox_id)
        return parent_image, size_rw, labels

    async def _ephemeral_bytes(self, sandbox_id: str) -> int:
        """Bytes the tar filter will drop from this container's export.

        ONLY counts prefixes that live on the container's own root
        filesystem. ``/tmp`` is a bind mount on any sandbox provisioned after
        #2280, and ``docker export`` omits bind-mount contents — so those
        bytes are not in the stream and the filter will not drop them.
        Counting them would make the gate subtract space the export never
        needed and let a flatten start with too little disk, which is the
        exact failure the gate exists to prevent. The device comparison is
        what distinguishes "inside the rootfs" from "mounted over".

        Used only to size the gate, so an unreadable answer degrades to ``0``
        — the gate then demands the pre-#2280 (larger) amount, which errs in
        the safe direction. It must never fail a snapshot: refusing to
        snapshot is how a session gets stranded.
        """
        # One shell pass so the device test and the walk see the same mount
        # table. ``du -sbx`` is bounded to the starting filesystem, which also
        # stops a nested mount under a counted prefix from inflating the sum.
        paths = " ".join(f"'/{prefix.rstrip('/')}'" for prefix in EPHEMERAL_PREFIXES)
        script = (
            "set -e; "
            "root_dev=$(stat -c %d /); "
            f"for p in {paths}; do "
            '  [ -d "$p" ] || continue; '
            '  [ "$(stat -c %d "$p")" = "$root_dev" ] || continue; '
            '  du -sbx "$p"; '
            "done"
        )
        try:
            rc, stdout_bytes, _ = await run_docker_cli(
                ["docker", "exec", sandbox_id, "sh", "-c", script],
                timeout_s=get_settings().sandbox_inspect_size_timeout_seconds,
            )
        except SandboxBackendError:
            log.warning("sandbox.ephemeral_size_unavailable", container_id=sandbox_id[:12])
            return 0
        if rc != 0:
            log.info("sandbox.ephemeral_size_partial", container_id=sandbox_id[:12])
        total = 0
        for line in stdout_bytes.decode("utf-8", errors="replace").splitlines():
            field, _, rest = line.partition("\t")
            if rest and field.strip().isdigit():
                total += int(field.strip())
        return total

    async def _inspect_container_size_rw(self, sandbox_id: str) -> int | None:
        """Return the container's writable-layer bytes (``.SizeRw``), or ``None``
        when the daemon reports an unparseable value — the snapshot path then
        declines the empty short-circuit (commit rather than risk losing data).

        The ``--size`` walk is budgeted by ``sandbox_inspect_size_timeout_seconds``
        rather than the blanket CLI bound; see :meth:`_inspect_container_for_snapshot`
        for why.
        """
        rc, stdout_bytes, stderr_bytes = await run_docker_cli(
            ["docker", "inspect", "--size", "--format", "{{.SizeRw}}", sandbox_id],
            timeout_s=get_settings().sandbox_inspect_size_timeout_seconds,
        )
        if rc != 0:
            raise SandboxBackendError(
                f"docker inspect --size failed (exit {rc}) for {sandbox_id[:12]}: "
                f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
            )
        raw_rw = stdout_bytes.decode("utf-8").strip()
        return int(raw_rw) if raw_rw.isdigit() else None

    async def _stamp_snapshot_baseline(self, sandbox_id: str) -> int | None:
        """Measure SizeRw before tenant exec. Identity is ``SizeRw - baseline``.

        Recorded on the backend (and the handle) so snapshot/salvage in this
        process subtracts the empty layer rather than guessing a runtime floor.
        Failure returns ``None`` (snapshot then uses baseline 0 — fail closed).
        """
        try:
            return await self._inspect_container_size_rw(sandbox_id)
        except SandboxBackendError as err:
            log.warning(
                "sandbox.snapshot_baseline_inspect_failed",
                container_id=sandbox_id[:12],
                error=str(err),
            )
            return None

    async def _tenant_changed_paths(self, sandbox_id: str) -> bool:
        """Whether the tenant changed anything in the writable layer.

        True when that cannot be read, so the layer is committed rather than lost.
        """
        changed = await self._probe(["docker", "diff", sandbox_id])
        mounts = await self._probe(
            ["docker", "inspect", "--format", "{{json .Mounts}}", sandbox_id]
        )
        if changed is None or mounts is None:
            return True
        mount_points = [mount["Destination"] for mount in json.loads(mounts) or []]
        return bool(tenant_changes(changed, mount_points))

    async def _probe(self, argv: list[str]) -> str | None:
        """A read-only docker call's stdout, or ``None`` (and a warning) if it failed."""
        try:
            rc, stdout_bytes, stderr_bytes = await run_docker_cli(argv)
        except SandboxBackendError as err:
            rc, stdout_bytes, stderr_bytes = -1, b"", str(err).encode()
        if rc != 0:
            log.warning(
                "sandbox.snapshot_diff_inspect_failed",
                container_id=argv[-1][:12],
                error=stderr_bytes.decode("utf-8", errors="replace").strip(),
            )
            return None
        return stdout_bytes.decode("utf-8", errors="replace")

    async def _inspect_image_fields(self, ref: str) -> tuple[str, int, int, dict[str, str]] | None:
        """Return ``(image_id, size_bytes, layer_depth, labels)`` or ``None`` if absent.

        Verified-negative: a confirmed "No such image" returns ``None``; any
        other nonzero exit raises (an indeterminate probe must not read as
        absence).

        Labels are extracted from the whole ``{{json .Config}}`` object rather
        than ``{{json .Config.Labels}}``: Docker's inspect applies
        ``missingkey=error`` to multi-action templates, so a direct
        ``.Config.Labels`` access errors on an image with NO labels (the base
        image) — ``map has no entry for key "Labels"`` — while the whole-Config
        form is safe for labeled and unlabeled images alike (verified).
        """
        fmt = "{{.Id}}\t{{.Size}}\t{{len .RootFS.Layers}}\t{{json .Config}}"
        rc, stdout_bytes, stderr_bytes = await run_docker_cli(
            ["docker", "image", "inspect", "--format", fmt, ref]
        )
        if rc != 0:
            stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
            if _is_no_such_image(stderr):
                return None
            raise SandboxBackendError(f"docker image inspect failed for {ref}: {stderr}")
        parts = stdout_bytes.decode("utf-8").rstrip("\n").split("\t", 3)
        image_id = parts[0].strip()
        size = int(parts[1]) if len(parts) > 1 and parts[1].strip().isdigit() else 0
        depth = int(parts[2]) if len(parts) > 2 and parts[2].strip().isdigit() else 1
        labels = _labels_from_config_json(parts[3]) if len(parts) > 3 else {}
        return image_id, size, depth, labels

    async def image_disk_cost(self, image: str) -> ImageDiskCost:
        """Return ``image``'s ``.Size`` and, when measurable, its on-disk CHAIN.

        ``docker history`` reports each layer's own size, so the sum is the
        storage the chain actually occupies and the only figure a disk control
        can be enforced against (#2349). ``.Size`` is not that, and is not the
        live filesystem size either: on the containerd store it equals the sum
        of the compressed layer blobs (see :class:`ImageDiskCost`).

        When history is unreadable ``chain`` is ``None`` — NOT the view under
        the chain's name. A view passed off as a chain and then subtracted
        against a successfully measured base chain mixes units and can clamp a
        multi-GB session to 0 bytes, silencing flatten, pool reclaim and the
        ``snapshot_bytes`` notice. Callers combine figures only through
        :func:`base_relative_disk_bytes`, which refuses mixed units. Raises only
        when the image itself cannot be inspected.
        """
        fields = await self._inspect_image_fields(image)
        if fields is None:
            raise SandboxBackendError(f"image not found: {image}")
        image_id, size, depth, _labels = fields
        cached = self._chain_bytes.get(image_id)
        if cached is not None:
            # A cache hit measures nothing new: it is not evidence that the
            # history probe works today, so it is NOT reported to telemetry
            # (#2545 F1 — cached base reads were resetting the alarm streak).
            return ImageDiskCost(view=size, chain=cached[0], first_layer=cached[1])
        rc, stdout_bytes, stderr_bytes = await run_docker_cli(
            ["docker", "history", "--no-trunc", "--format", "{{.Size}}", image_id]
        )
        if rc != 0:
            log.warning(
                "sandbox.image_history_unavailable",
                image_id=image_id[:19],
                stderr=stderr_bytes.decode("utf-8", errors="replace").strip(),
            )
            snapshot_telemetry.record_degraded(
                "history_unavailable", subject=image_id, image_id=image_id[:19]
            )
            return ImageDiskCost(view=size, chain=None)
        sizes = _parse_history_sizes(
            stdout_bytes.decode("utf-8", errors="replace"), expected_layers=depth
        )
        if sizes is None:
            # rc 0 but the body did not parse as one size per layer (``N/A``,
            # an unknown unit, an empty body, fewer entries than layers). That
            # is NOT a measurement: clamping 0 up to the view would cache the
            # VIEW as a "chain" forever (ids are content-addressed) and feed
            # mixed units to every base-relative subtraction. Report the view
            # only, and do not cache, so the next call re-probes.
            log.warning(
                "sandbox.image_history_unparseable",
                image_id=image_id[:19],
                stdout=stdout_bytes[:200].decode("utf-8", errors="replace"),
            )
            snapshot_telemetry.record_degraded(
                "history_unparseable", subject=image_id, image_id=image_id[:19]
            )
            return ImageDiskCost(view=size, chain=None)
        snapshot_telemetry.record_measured(image_id, "history_unavailable", "history_unparseable")
        # The chain can never cost LESS than the view it presents; a fully
        # parsed sum below it (rounding in the 3-significant-figure rendering)
        # is not trusted downward.
        chain = max(sum(sizes), size)
        first_layer = sizes[-1]  # history lists the newest layer first
        if len(self._chain_bytes) >= _CHAIN_BYTES_CACHE_MAX:
            self._chain_bytes.clear()
        self._chain_bytes[image_id] = (chain, first_layer)
        return ImageDiskCost(view=size, chain=chain, first_layer=first_layer)

    async def _base_disk_cost(self, base_ref: str | None) -> tuple[ImageDiskCost | None, bool]:
        """``(cost, verified_absent)`` for the shared base.

        Unlike :meth:`_image_disk_cost_or_none`, distinguishes a VERIFIED
        "No such image" (``(None, True)``) from an indeterminate probe
        (``(None, False)``) — the snapshot trigger treats them differently
        (#2538 N1). No ``base_ref`` is ``(None, False)``: there is no base.
        """
        if not base_ref:
            return None, False
        try:
            if await self._inspect_image_fields(base_ref) is None:
                return None, True
            return await self.image_disk_cost(base_ref), False
        except SandboxBackendError:
            # A transient error, or the base vanished between the two probes:
            # indeterminate either way — never read as verified absence.
            return None, False

    async def _live_bytes(self, image: str) -> int | None:
        """The bytes ``image``'s files occupy, or ``None`` if that cannot be measured.

        In the unit of ``docker history``, so the chain minus this is what a flatten
        would free. It walks the image, which takes seconds for a large one. The walk
        runs from the operator image: nothing in the tenant's own is executed.
        """
        settings = get_settings()
        timeout_s = settings.sandbox_inspect_size_timeout_seconds
        argv = ["docker", "run", "--rm", "--pull=never", "--network=none"]
        argv += ["--mount", f"type=image,src={image},dst=/image", "--entrypoint=/usr/bin/timeout"]
        # Timed inside the container too: killing the CLI would leave the walk running.
        argv += [settings.docker_image, "--signal=KILL", str(timeout_s)]
        argv += ["/usr/bin/du", "--summarize", "--block-size=1", "/image"]
        try:
            rc, stdout_bytes, stderr_bytes = await run_docker_cli(
                argv, timeout_s=timeout_s + _HOST_BACKSTOP_MARGIN_S
            )
        except SandboxBackendError as err:
            rc, stdout_bytes, stderr_bytes = -1, b"", str(err).encode()
        if rc != 0:
            log.warning(
                "sandbox.live_bytes_unavailable",
                image_id=image[:19],
                error=stderr_bytes.decode("utf-8", errors="replace").strip(),
            )
            return None
        return int(stdout_bytes.split()[0])

    async def _image_disk_cost_or_none(self, ref: str | None) -> ImageDiskCost | None:
        """Disk cost for accounting; ``None`` when the ref is unknown/absent."""
        if not ref:
            return None
        try:
            return await self.image_disk_cost(ref)
        except SandboxBackendError:
            return None

    async def _unique_bytes(
        self,
        image_ref: str,
        image_fields: tuple[str, int, int, dict[str, str]],
        base_ref: str | None,
    ) -> int:
        """Unique bytes for the accounting pointer: the on-disk CHAIN cost
        (base-relative), the SAME denomination the GC pointer-heal path
        (:meth:`_unique_bytes_for_image` in the registry) and the pool budget
        enforce against — NOT the ``.Size`` view (#2349, company#383 F2).

        A flattened image is standalone, so it is charged its full chain cost;
        any other image is charged its chain cost minus the shared base's chain
        cost, exactly the ``max(0, parent_chain - base_chain) + rw`` figure the
        flatten trigger projects. Recording the view here instead left the same
        image reading 0-to-view bytes to this writer and the full chain to the
        GC writer — the disk over-limit notice then never fired for precisely
        the superseded-history chains this feature exists to catch.

        The base is subtracted only when BOTH chains were measured; if either
        ``docker history`` probe failed the image is charged its full
        best-known cost (see :func:`base_relative_disk_bytes`) — an
        unmeasurable image is over-counted, never accounted as 0."""
        _image_id, size, _depth, labels = image_fields
        cost = await self._image_disk_cost_or_none(image_ref)
        if cost is None:
            # Inspected a moment ago; vanished since. Charge the view we saw.
            cost = ImageDiskCost(view=size, chain=None)
        flattened = labels.get(FLATTENED_LABEL_KEY) == FLATTENED_LABEL_VALUE
        base = None if flattened else await self._image_disk_cost_or_none(base_ref)
        return base_relative_disk_bytes(cost, base, flattened=flattened)


# Shared with the registry's resume-time placeholder neutralization so the
# label grammar has exactly one reader.
_split_label_list = split_label_list


def _parse_json_labels(raw: str) -> dict[str, str]:
    """Parse a ``{{json .Config.Labels}}`` field into a label map.

    Docker emits ``null`` for an image/container with no labels and
    ``<no value>`` when the field is entirely absent — both map to ``{}``.
    """
    raw = raw.strip()
    if not raw or raw in ("null", "<no value>"):
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): str(v) for k, v in parsed.items()}


def _parse_history_sizes(raw: str, *, expected_layers: int = 1) -> list[int] | None:
    """Per-layer bytes of a ``docker history --format '{{.Size}}'`` payload,
    newest layer first, or ``None``.

    Docker renders sizes human-readably (``1.13GB``, ``0B``, ``12.4kB``) —
    ``{{.Size}}`` is the formatted field, not the raw byte count, on both the
    overlay2 and containerd stores. Parse the unit rather than assuming digits.

    FAIL CLOSED: this is a measurement only if EVERY non-blank line parses
    and there is at least one line per filesystem layer (``expected_layers`` =
    ``len(.RootFS.Layers)``; history also lists 0-byte config-only steps, so
    it may have MORE lines, never fewer for a complete answer). A skipped line
    is an unknown number of bytes, so a partial sum is an UNDER-count that,
    clamped up to the view, would masquerade as a measured chain. Returns
    ``None`` instead, and the caller reports the chain as unmeasured.
    """
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines or len(lines) < max(1, expected_layers):
        return None
    sizes: list[int] = []
    for line in lines:
        parsed = _parse_docker_size(line)
        if parsed is None:
            return None
        sizes.append(int(parsed))
    return sizes


# Docker's history renderer is decimal SI (``units.HumanSizeWithPrecision``:
# B, kB, MB, GB, ...; 1 kB == 1000 B). The IEC binary units are accepted too
# (``units.BytesSize`` renders KiB/MiB/GiB elsewhere in the CLI) so a renderer
# change cannot silently read 1 GiB as 1 GB — anything else is rejected.
_SIZE_UNITS = {
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "pb": 1000**5,
    "eb": 1000**6,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
    "pib": 1024**5,
    "eib": 1024**6,
}


def _parse_docker_size(value: str) -> float | None:
    """Parse one human-readable Docker size (``0B``, ``1.13GB``, ``1e+03kB``)
    into bytes; ``None`` for anything unrecognised (``N/A``, a bare unit, an
    unknown unit, a negative or non-finite number)."""
    if not value:
        return None
    digits = value.rstrip()
    unit_start = len(digits)
    while unit_start > 0 and not (
        digits[unit_start - 1].isdigit() or digits[unit_start - 1] == "."
    ):
        unit_start -= 1
    number, unit = digits[:unit_start].strip(), digits[unit_start:].strip().lower()
    if not number:
        return None
    try:
        magnitude = float(number)
    except ValueError:
        return None
    if not math.isfinite(magnitude) or magnitude < 0:
        return None
    multiplier = _SIZE_UNITS.get(unit or "b")
    if multiplier is None:
        return None
    return magnitude * multiplier


def _labels_from_config_json(raw: str) -> dict[str, str]:
    """Extract ``.Config.Labels`` from a ``{{json .Config}}`` field.

    Used instead of ``{{json .Config.Labels}}`` for IMAGE inspects: Docker's
    inspect applies ``missingkey=error`` to multi-action templates, so a direct
    ``.Config.Labels`` access errors on a label-less image (the base) with
    ``map has no entry for key "Labels"``. The whole-Config form is safe for
    both labeled and unlabeled images; ``Labels`` may be absent or ``null``,
    both of which map to ``{}``.
    """
    raw = raw.strip()
    if not raw or raw in ("null", "<no value>"):
        return {}
    try:
        config = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(config, dict):
        return {}
    labels = config.get("Labels")
    if not isinstance(labels, dict):
        return {}
    return {str(k): str(v) for k, v in labels.items()}


def _is_no_such_container(stderr: str) -> bool:
    return "no such container" in stderr.lower()


def _is_no_such_image(stderr: str) -> bool:
    lowered = stderr.lower()
    return "no such image" in lowered or "no such object" in lowered


def _is_registry_image(image: str) -> bool:
    """Return True if *image* refers to a remote registry (not a bare local tag).

    Docker treats bare names (e.g. ``aios-sandbox:latest``) as
    ``docker.io/library/<name>``, so ``--pull always`` would trigger a Hub
    lookup that fails for locally-built images.  We only add the flag when the
    image clearly references a remote registry.

    Rules:
    - Single component (no ``/``) → bare name, local.
    - First component contains ``.`` or ``:`` → registry hostname (e.g.
      ``ghcr.io``, ``localhost:5000``).
    - First component is ``localhost`` → local registry, but still a daemon
      push/pull target → treat as registry.
    - Otherwise (e.g. ``myorg/myimage``) → Docker Hub short form, no explicit
      hostname → local-enough that ``--pull always`` is unsafe.

    Note: only the *first* path component is inspected, so a tag suffix on
    the final component (e.g. ``localhost:5000/foo:bar``) does not confuse
    the check.
    """
    parts = image.split("/")
    if len(parts) == 1:
        return False  # bare name like "ubuntu" or "aios-sandbox[:tag]"
    first = parts[0]
    return first == "localhost" or "." in first or ":" in first


def _format_volume(host_path: object, sandbox_path: str, read_only: bool) -> str:
    """Format a single ``--volume`` argument value."""
    suffix = ":ro" if read_only else ""
    return f"{host_path}:{sandbox_path}{suffix}"
