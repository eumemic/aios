"""Drive a wake of a workflow script inside the test process.

The real host starts a fresh interpreter for every wake and compiles the script again.
That isolates a tenant's code in production; in a test that drives hundreds of wakes it is
nearly all of the time. This runs the same ``main()`` on the same bytes, and leaves out
only what the process adds: isolation, the CPU and memory limits, the deadline.
``tests/integration/test_script_host_in_process.py`` holds the two to the same outcome.
"""

from __future__ import annotations

import functools
import io
import sys
from types import CodeType, SimpleNamespace
from typing import Any
from unittest import mock

from aios.workflows import host_launcher, wf_script_host


@functools.lru_cache(maxsize=32)
def _compile_once(source: str, filename: str, mode: str, *, dont_inherit: bool) -> CodeType:
    code: CodeType = compile(source, filename, mode, dont_inherit=dont_inherit)
    return code


async def drive_script_host(init_bytes: bytes, **_limits: Any) -> host_launcher.HostOutcome:
    """Stands in for :func:`aios.workflows.host_launcher.drive_script_host`."""
    out = io.BytesIO()
    pipes = SimpleNamespace(
        **{
            **vars(sys),
            "stdin": SimpleNamespace(buffer=io.BytesIO(init_bytes)),
            "stdout": SimpleNamespace(buffer=out),
        }
    )
    with (
        mock.patch.object(wf_script_host, "sys", pipes),
        mock.patch.object(wf_script_host, "compile", _compile_once, create=True),
    ):
        returncode = wf_script_host.main()
    frames = host_launcher._parse_frames(out.getvalue())
    return host_launcher._outcome_from_frames(frames, returncode)
