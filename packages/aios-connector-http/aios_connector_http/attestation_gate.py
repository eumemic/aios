"""Outbound-attachment gate, SDK half (#2617).

An operator can pin an agent to an ``outbound_attachment_policy``: every file a
connector send carries must match a ``sha256`` that a recent completed run of a
pinned gate workflow attested. Run records are platform-held, so the agent
cannot forge an attestation; a hand-built file (or a hand-built file copied
into any directory) has no attested hash and is refused.

The dispatcher (:meth:`HttpConnector.dispatch_call`) runs :func:`apply_gate`
after ``_resolve_sandbox_paths`` and before the tool body, only when the call
carries at least one ``SandboxPath`` argument:

1. ``POST /v1/connectors/runtime/attestations/verify`` with ``shas: []`` to learn
   the policy. ``{"policy": null}`` → the call proceeds unchanged. Only an
   explicit, well-formed ``policy: null`` body means "no gate"; every other
   response — including **any 404** — refuses the send. A 404 is ambiguous (an
   unknown/archived session, a routing regression, or an undeployed endpoint), so
   it is never read as "no policy". Rollout therefore deploys the server (which
   answers ``policy: null`` for unpinned agents) before the connector SDK.
2. Otherwise each resolved file is copied **once** into a per-call
   ``tempfile.mkdtemp()`` (opened ``O_NOFOLLOW``, refused over 100 MiB) and the
   copy is hashed, so the bytes checked are the bytes sent (no swap between
   check and send).
3. Verify again with the copies' hashes; ``set(verified)`` must equal the set
   requested. The args are rewritten to the copies; the caller removes the
   temp dir in ``finally``.

Any failure (verify unreachable / non-200 / malformed, a copy failure) refuses
the send with :class:`AttachmentGateRefused`, which the dispatcher posts as an
``is_error`` tool result. There is no retry.

**Gate workflow contract.** The pinned workflow returns
``{"attestations": [{"sha256": str, "filename": str, "gates_passed": [str, ...]}]}``
and hashes **what it built** (the exact bytes it wrote), so the agent sends that
output unchanged.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

VERIFY_PATH = "/v1/connectors/runtime/attestations/verify"

#: Largest attachment the gate will copy + hash.
MAX_GATED_BYTES = 100 * 1024 * 1024

_CHUNK = 1024 * 1024


class AttachmentGateRefused(Exception):
    """The send is refused by the outbound-attachment gate; ``str(exc)`` is the
    model-facing reason."""


@dataclass
class GateOutcome:
    """Result of :func:`apply_gate`: the (possibly rewritten) args and the temp
    dir the caller must ``shutil.rmtree`` once the tool body has run."""

    args: dict[str, Any]
    temp_dir: str | None


def refusal_message(name: str, sha: str, workflow: str) -> str:
    return (
        f"attachment {name} (sha256 {sha}) has no gate attestation: "
        f"run {workflow} and send its output unchanged"
    )


def collect_paths(sandbox_params: tuple[tuple[str, str], ...], args: dict[str, Any]) -> list[Path]:
    """Resolved host paths carried by ``args`` for the tool's ``SandboxPath`` params."""
    out: list[Path] = []
    for param_name, kind in sandbox_params:
        value = args.get(param_name)
        if value is None:
            continue
        if kind == "scalar":
            if isinstance(value, Path):
                out.append(value)
        elif isinstance(value, list):
            out.extend(v for v in value if isinstance(v, Path))
    return out


async def _verify(
    http: httpx.AsyncClient, session_id: str, shas: list[str]
) -> dict[str, Any] | None:
    """POST verify. ``None`` means "no policy" — only an explicit ``policy: null``.

    Raises :class:`AttachmentGateRefused` (with a bare reason; the caller wraps it)
    on any transport error, non-200 (404 included: fail closed), or malformed body.
    """
    try:
        response = await http.post(VERIFY_PATH, json={"session_id": session_id, "shas": shas})
    except httpx.HTTPError as exc:
        raise AttachmentGateRefused(f"gate verify unreachable: {exc!r}") from exc
    if response.status_code != 200:
        raise AttachmentGateRefused(f"gate verify returned HTTP {response.status_code}")
    try:
        body = response.json()
    except ValueError as exc:
        raise AttachmentGateRefused("gate verify returned a non-JSON body") from exc
    if not isinstance(body, dict) or "policy" not in body:
        raise AttachmentGateRefused("gate verify returned a malformed body")
    policy = body["policy"]
    if policy is None:
        return None
    if not isinstance(policy, dict) or not isinstance(policy.get("workflow_id"), str):
        raise AttachmentGateRefused("gate verify returned a malformed policy")
    for key in ("verified", "missing"):
        value = body.get(key)
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise AttachmentGateRefused(f"gate verify returned a malformed {key!r}")
    return body


def _copy_and_hash(src: Path, dst: Path) -> str:
    """Copy ``src`` to ``dst`` (``O_NOFOLLOW``, ≤ :data:`MAX_GATED_BYTES`) and return
    the sha256 of the bytes written."""
    fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"{src.name} is not a regular file")
        if st.st_size > MAX_GATED_BYTES:
            raise OSError(f"{src.name} exceeds the {MAX_GATED_BYTES} byte gate limit")
        digest = hashlib.sha256()
        written = 0
        with os.fdopen(fd, "rb", closefd=True) as reader, open(dst, "xb") as writer:
            fd = -1
            while chunk := reader.read(_CHUNK):
                written += len(chunk)
                if written > MAX_GATED_BYTES:
                    raise OSError(f"{src.name} exceeds the {MAX_GATED_BYTES} byte gate limit")
                digest.update(chunk)
                writer.write(chunk)
        return digest.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def _rewrite(
    sandbox_params: tuple[tuple[str, str], ...],
    args: dict[str, Any],
    copies: dict[Path, Path],
) -> dict[str, Any]:
    out = dict(args)
    for param_name, kind in sandbox_params:
        value = out.get(param_name)
        if value is None:
            continue
        if kind == "scalar":
            if isinstance(value, Path):
                out[param_name] = copies[value]
        elif isinstance(value, list):
            out[param_name] = [copies[v] if isinstance(v, Path) else v for v in value]
    return out


async def apply_gate(
    http: httpx.AsyncClient,
    *,
    session_id: str,
    sandbox_params: tuple[tuple[str, str], ...],
    args: dict[str, Any],
) -> GateOutcome:
    """Enforce the session's outbound-attachment policy on ``args``.

    Returns the args unchanged (``temp_dir=None``) when the call carries no file or
    no policy applies; otherwise the args rewritten to verified copies plus the temp
    dir holding them. Raises :class:`AttachmentGateRefused` to refuse the send.
    """
    paths = collect_paths(sandbox_params, args)
    if not paths:
        return GateOutcome(args=args, temp_dir=None)
    names = [p.name for p in dict.fromkeys(paths)]
    try:
        probe = await _verify(http, session_id, [])
    except AttachmentGateRefused as exc:
        raise AttachmentGateRefused(
            f"{refusal_message(names[0], 'unknown', 'the gate workflow')} ({exc})"
        ) from exc
    if probe is None:
        return GateOutcome(args=args, temp_dir=None)
    workflow = str(probe["policy"]["workflow_id"])

    temp_dir = tempfile.mkdtemp(prefix="aios-gate-")
    try:
        copies: dict[Path, Path] = {}
        sha_of: dict[Path, str] = {}
        for index, src in enumerate(dict.fromkeys(paths)):
            slot = Path(temp_dir) / str(index)
            slot.mkdir()
            dst = slot / src.name
            try:
                sha_of[src] = _copy_and_hash(src, dst)
            except OSError as exc:
                raise AttachmentGateRefused(
                    f"{refusal_message(src.name, 'unknown', workflow)} (copy failed: {exc})"
                ) from exc
            copies[src] = dst
        requested = sorted(set(sha_of.values()))
        try:
            body = await _verify(http, session_id, requested)
        except AttachmentGateRefused as exc:
            src = next(iter(sha_of))
            raise AttachmentGateRefused(
                f"{refusal_message(src.name, sha_of[src], workflow)} ({exc})"
            ) from exc
        if body is None:
            # The policy vanished between the probe and the check; fail closed
            # rather than reason about a race.
            src = next(iter(sha_of))
            raise AttachmentGateRefused(
                f"{refusal_message(src.name, sha_of[src], workflow)} "
                "(gate policy changed during the check; resend)"
            )
        verified = {v.lower() for v in body["verified"]}
        if verified != set(requested):
            unattested = [src for src, sha in sha_of.items() if sha not in verified]
            if not unattested:
                unattested = list(sha_of)
            raise AttachmentGateRefused(
                "; ".join(refusal_message(src.name, sha_of[src], workflow) for src in unattested)
            )
        return GateOutcome(args=_rewrite(sandbox_params, args, copies), temp_dir=temp_dir)
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
