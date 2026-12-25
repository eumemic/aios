"""Subprocess primitive used by sandbox host-side helpers.

Both the Docker backend (``backends/docker.py``, for ``docker`` CLI
calls) and the github-clone helpers (``github_clone.py``, for ``git``
on the host) need a non-blocking subprocess runner with timeout +
SIGKILL semantics. Lifting it out of either consumer keeps the
backend free to be a clean Protocol implementation and keeps github
clone code from depending on a backend module.

This module is sandbox-internal; nothing outside ``aios.sandbox`` should
import from it.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Protocol

from aios.sandbox.backends.base import SandboxBackendError, SandboxSnapshotTimeoutError


class StreamFilter(Protocol):
    """Transforms pipeline bytes in flight. See :mod:`aios.sandbox._tar_filter`."""

    def feed(self, chunk: bytes) -> bytes:
        """Return the bytes to forward for ``chunk`` (may be empty)."""
        ...

    def flush(self) -> bytes:
        """Return any buffered remainder at EOF."""
        ...


# Bound on the post-kill drain so a CLI stuck in an uninterruptible
# state can't hold the worker indefinitely past the wait_for timeout.
_DRAIN_AFTER_KILL_TIMEOUT_S = 2.0

_READ_SIZE = 256 * 1024


async def _collect(stream: asyncio.StreamReader, kept: bytearray, limit: int | None) -> None:
    """Read ``stream`` to its end, keeping its beginning in ``kept``.

    Everything is read, because a process whose output nobody takes stands still. What
    is over ``limit`` is dropped, but for one byte that shows there was more.
    """
    while chunk := await stream.read(_READ_SIZE):
        kept += chunk if limit is None else chunk[: max(0, limit + 1 - len(kept))]


async def run_subprocess_with_timeout(
    argv: list[str], *, timeout_s: float, max_output_bytes: int | None = None
) -> tuple[int, bytes, bytes, bool]:
    """Launch ``argv``, return ``(returncode, stdout, stderr, timed_out)``.

    ``max_output_bytes`` is for output somebody else decides about, such as an agent's
    command: of each stream, at most one byte more than that is kept in memory. A ``cat``
    of the wrong file would otherwise take the worker down, and every session with it.

    On timeout, sends SIGKILL and drains the pipes with a secondary 2s
    bound; the output so far is returned. Returns ``-1`` for ``returncode``
    if the process was never reaped. Raises :class:`SandboxBackendError`
    only on launch failure (missing binary, OS resource exhaustion, etc.).
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except (OSError, FileNotFoundError) as host_err:
        raise SandboxBackendError(f"failed to launch subprocess: {host_err}") from host_err
    stdout, stderr = bytearray(), bytearray()

    async def run_to_end() -> int:
        assert proc.stdout is not None and proc.stderr is not None
        await asyncio.gather(
            _collect(proc.stdout, stdout, max_output_bytes),
            _collect(proc.stderr, stderr, max_output_bytes),
        )
        return await proc.wait()

    try:
        returncode = await asyncio.wait_for(run_to_end(), timeout=timeout_s)
        return returncode, bytes(stdout), bytes(stderr), False
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        try:
            await asyncio.wait_for(run_to_end(), timeout=_DRAIN_AFTER_KILL_TIMEOUT_S)
        except (TimeoutError, OSError):
            # Child wedged in uninterruptible D-state: the SIGKILL above
            # stays pending until it leaves the syscall, so the pipes are
            # never closed and the child is never reaped. The parent-side
            # stdout/stderr pipe FDs are still open, and the loop only
            # reclaims them on a child-exit EOF
            # that won't come. Close the transport to free them now —
            # await proc.wait() would re-introduce the very hang this
            # branch defends against.
            proc._transport.close()  # type: ignore[attr-defined]  # typeshed omits Process._transport
        return -1, bytes(stdout), bytes(stderr), True
    except BaseException:
        # CancelledError is a BaseException, not a TimeoutError, so the
        # outer-cancel path (caller's job timeout, worker shutdown)
        # skips the give-up cleanup above — child keeps running and
        # pipe FDs leak. SIGKILL + close the transport before propagating.
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        proc._transport.close()  # type: ignore[attr-defined]
        raise


async def run_docker_cli(
    argv: list[str], *, timeout_s: float | None = None, snapshot_timeout: bool = False
) -> tuple[int, bytes, bytes]:
    """Run a ``docker`` CLI call. Returns ``(exit_code, stdout, stderr)``.

    Raises :class:`SandboxBackendError` on launch failure or timeout. A
    nonzero ``docker`` exit is returned as a regular tuple — callers
    decide whether it's fatal.
    """
    if timeout_s is None:
        # Import lazily to keep config's import graph independent of sandbox backends.
        from aios.config import get_settings

        timeout_s = get_settings().sandbox_docker_cli_timeout_seconds
    rc, stdout_bytes, stderr_bytes, timed_out = await run_subprocess_with_timeout(
        argv, timeout_s=timeout_s
    )
    if timed_out:
        error_type = SandboxSnapshotTimeoutError if snapshot_timeout else SandboxBackendError
        raise error_type(f"docker cli timed out after {timeout_s}s: {' '.join(argv)}")
    return rc, stdout_bytes, stderr_bytes


async def run_docker_pipeline(
    producer_argv: list[str],
    consumer_argv: list[str],
    *,
    stall_timeout_s: float,
    max_timeout_s: float,
    stream_filter: StreamFilter | None = None,
) -> tuple[int, bytes, bytes]:
    """Run a Docker producer/consumer pipeline with progress-based deadlines.

    The relay makes stream progress observable. A lack of bytes before EOF is
    a stall; after EOF the consumer may legitimately spend substantial time
    finalizing, so only the absolute ceiling applies then.

    ``stream_filter`` optionally transforms the bytes in flight (see
    :mod:`aios.sandbox._tar_filter`). Because the relay already copies every
    byte through this process, filtering costs a function call per chunk and
    no extra I/O. Progress deadlines are measured on bytes READ from the
    producer, not bytes written to the consumer, so a filter that legitimately
    emits nothing for a while — skipping a large dropped payload — is
    progress and does not trip the stall bound.
    """
    producer: asyncio.subprocess.Process | None = None
    consumer: asyncio.subprocess.Process | None = None
    started = asyncio.get_running_loop().time()
    moved = 0  # out here so that a relay cut short can still say how far it got

    async def _kill_all(*, close_transports: bool = False) -> None:
        for proc in (producer, consumer):
            if proc is not None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                if close_transports:
                    proc._transport.close()  # type: ignore[attr-defined]

    try:
        try:
            producer = await asyncio.create_subprocess_exec(
                *producer_argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            consumer = await asyncio.create_subprocess_exec(
                *consumer_argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except (OSError, FileNotFoundError) as host_err:
            raise SandboxBackendError(f"failed to launch docker pipeline: {host_err}") from host_err
        assert producer.stdout is not None and consumer.stdin is not None

        def _stall_deadline() -> float:
            """Per-operation timeout: the stall bound, tightened so a single
            wait can never overshoot the absolute ceiling. Raises the
            absolute-ceiling ``TimeoutError`` when the ceiling has already
            passed (evaluated *outside* the per-op ``wait_for`` so the two
            deadline classes stay distinguishable in the surfaced error)."""
            remaining = max_timeout_s - (asyncio.get_running_loop().time() - started)
            if remaining <= 0:
                raise TimeoutError("absolute ceiling")
            return min(stall_timeout_s, remaining)

        async def _pump(
            producer_stdout: asyncio.StreamReader, consumer_stdin: asyncio.StreamWriter
        ) -> None:
            # Every await that can block on a peer — the producer withholding
            # bytes (read) OR the consumer refusing to accept them (write /
            # drain / final flush) — is bounded by the SAME stall+absolute
            # pair. A read or drain that completes is progress and opens a
            # fresh stall window for the next op; the absolute ceiling caps the
            # whole relay. Bounding only the read side leaves the brick
            # half-fixed: a consumer that stops draining (a wedged
            # ``docker import``) fills the OS pipe, the writer's buffer grows
            # past its high-water mark, and ``drain()`` blocks forever with
            # neither deadline able to fire.
            nonlocal moved
            while True:
                read_timeout = _stall_deadline()
                try:
                    chunk = await asyncio.wait_for(
                        producer_stdout.read(1024 * 1024), timeout=read_timeout
                    )
                except TimeoutError as err:
                    raise TimeoutError("read stalled") from err
                if not chunk:
                    # EOF: flush and close the write side under the same
                    # deadlines, so a consumer that stops reading during the
                    # final flush can't wedge here either.
                    if stream_filter is not None:
                        tail = stream_filter.flush()
                        if tail:
                            consumer_stdin.write(tail)
                            flush_timeout = _stall_deadline()
                            try:
                                await asyncio.wait_for(
                                    consumer_stdin.drain(), timeout=flush_timeout
                                )
                            except TimeoutError as err:
                                raise TimeoutError("write stalled") from err
                    consumer_stdin.close()
                    close_timeout = _stall_deadline()
                    try:
                        await asyncio.wait_for(consumer_stdin.wait_closed(), timeout=close_timeout)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    except TimeoutError as err:
                        raise TimeoutError("close stalled") from err
                    return
                moved += len(chunk)
                payload = chunk if stream_filter is None else stream_filter.feed(chunk)
                if not payload:
                    # The filter absorbed this chunk (mid-drop). The read above
                    # was progress, so continue without a write/drain round.
                    continue
                consumer_stdin.write(payload)
                drain_timeout = _stall_deadline()
                try:
                    await asyncio.wait_for(consumer_stdin.drain(), timeout=drain_timeout)
                except TimeoutError as err:
                    raise TimeoutError("write stalled") from err

        prod_err_task = asyncio.create_task(producer.stderr.read())  # type: ignore[union-attr]
        cons_out_task = asyncio.create_task(consumer.stdout.read())  # type: ignore[union-attr]
        cons_err_task = asyncio.create_task(consumer.stderr.read())  # type: ignore[union-attr]
        try:
            await _pump(producer.stdout, consumer.stdin)
            remaining = max_timeout_s - (asyncio.get_running_loop().time() - started)
            if remaining <= 0:
                raise TimeoutError("absolute ceiling")
            await asyncio.wait_for(asyncio.gather(producer.wait(), consumer.wait()), remaining)
            prod_err, cons_out, cons_err = await asyncio.gather(
                prod_err_task, cons_out_task, cons_err_task
            )
        except TimeoutError as timeout_err:
            await _kill_all()
            raise SandboxBackendError(
                f"docker pipeline timed out ({timeout_err}; {moved} bytes moved): "
                f"{' '.join(producer_argv)} | {' '.join(consumer_argv)}"
            ) from timeout_err
        if producer.returncode != 0:
            raise SandboxBackendError(
                f"{producer_argv[0]} export failed (exit {producer.returncode}): "
                f"{prod_err.decode('utf-8', errors='replace').strip()}"
            )
        return consumer.returncode if consumer.returncode is not None else -1, cons_out, cons_err
    except BaseException:
        # Outer cancellation returns immediately, so close both transports
        # after killing to release their parent-side pipe descriptors.
        await _kill_all(close_transports=True)
        raise
