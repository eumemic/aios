"""The edit tool — find-and-replace in a file inside the session's sandbox.

A small script does the work in the sandbox, where the file is: strict search for
``old_string``, replacement in place, and a unified diff computed by :mod:`difflib`.
The file never passes through the worker as text, so its size doesn't matter, and bytes
that aren't valid UTF-8 stay as they are. A memory is edited in the database instead,
which holds its durable copy.

**Strict matching only.** If ``old_string`` doesn't appear byte-for-byte
in the file, the tool returns an error telling the model to re-read the
file and try again with exact content. No fuzzy matching, no whitespace
normalization, no heuristics. Models that produce imprecise arguments
will see an error, read the file, and retry — that's the session log
doing its job as the source of truth.

If ``old_string`` matches multiple locations, the tool rejects the call
and asks for more context (or ``replace_all: true``). This prevents
silent wrong-region edits.

Return shape on success::

    {"path": "/workspace/foo.py", "diff": "--- ...\\n+++ ...\\n...", "replaced": 1}

with ``"truncated": True`` if the diff was too long to show whole.

On an expected failure, raises :class:`~aios.tools.invoke.ToolBail`
(one typed failure channel — #1680) whose ``detail`` carries the
``{path[, detail, matches]}`` context; the single event writer stamps
``is_error`` and merges the detail into the tool-result ``{"error": ...}``
content.
"""

from __future__ import annotations

import base64
import difflib
import hashlib
import json
import shlex
from typing import Any

from aios.config import get_settings
from aios.errors import (
    AiosError,
    MemoryPathConflictError,
    MemoryPreconditionFailedError,
    MemoryStoreArchivedError,
)
from aios.harness import runtime
from aios.models.memory_stores import MAX_CONTENT_BYTES
from aios.sandbox.backends.base import SandboxHandle
from aios.sandbox.spec import resolve_bash_timeout_ceiling
from aios.services import memory_stores as memory_service
from aios.services import sessions as sessions_service
from aios.tools.invoke import ToolBail
from aios.tools.memory_intercept import MemoryTarget, resolve_memory_target
from aios.tools.registry import registry


class EditArgumentError(AiosError):
    """Raised when the edit tool is called with malformed arguments."""

    error_type = "edit_argument_error"
    status_code = 400


EDIT_DESCRIPTION = (
    "Find and replace text in a file inside the session's sandbox. "
    "Uses strict byte-for-byte matching: `old_string` must appear "
    "exactly as-is in the file, or the call fails with a hint to "
    "re-read the file. If `old_string` appears in multiple locations, "
    "the call fails unless you set `replace_all: true` or include "
    "more surrounding context to disambiguate. Returns a unified "
    "diff of the change. Prefer this over `sed`/`awk` via the bash "
    "tool: strict matching is more predictable than shell pattern "
    "escaping, and the diff output is easier to verify."
)

EDIT_PARAMETERS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": "Path to the file. Absolute or relative to /workspace.",
        },
        "old_string": {
            "type": "string",
            "description": (
                "Exact text to find. Must match byte-for-byte. If it "
                "matches multiple locations, either add surrounding "
                "context to disambiguate or set replace_all=true."
            ),
        },
        "new_string": {
            "type": "string",
            "description": "Replacement text.",
        },
        "replace_all": {
            "type": "boolean",
            "description": (
                "If true, replace every occurrence of old_string. "
                "Default false (requires a unique match)."
            ),
        },
    },
    "required": ["path", "old_string", "new_string"],
    "additionalProperties": False,
}


async def edit_handler(session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Handler for the edit tool. See module docstring for the return shape."""
    account_id = await sessions_service.load_session_account_id(runtime.require_pool(), session_id)
    path = arguments.get("path")
    if not isinstance(path, str) or not path.strip():
        raise EditArgumentError("edit tool requires a non-empty 'path' string")

    old_string = arguments.get("old_string")
    if not isinstance(old_string, str) or not old_string:
        raise EditArgumentError("edit tool requires a non-empty 'old_string' string")

    new_string = arguments.get("new_string")
    if not isinstance(new_string, str):
        raise EditArgumentError("edit tool requires a 'new_string' string")

    replace_all = bool(arguments.get("replace_all", False))

    if old_string == new_string:
        raise ToolBail(
            "old_string and new_string are identical; nothing to change",
            detail={"path": path},
        )

    target = resolve_memory_target(session_id, path)
    if target is not None and target.access == "read_only":
        raise ToolBail(
            f"memory store {target.store_name!r} is mounted read_only; cannot edit",
            detail={"path": path},
        )

    # Provisioned for a memory too: its mount is how the sandbox sees the change.
    handle = await runtime.require_sandbox_registry().get_or_provision(
        session_id, pool=runtime.require_pool()
    )
    if target is None:
        return await _edit_file(
            session_id, handle, path, old_string, new_string, replace_all=replace_all
        )
    return await _edit_memory(
        session_id,
        target,
        path,
        old_string,
        new_string,
        replace_all=replace_all,
        account_id=account_id,
    )


def _check_matches(path: str, matches: int, *, replace_all: bool) -> None:
    if matches == 0:
        raise ToolBail(
            f"old_string not found in {path}. Use the read tool to see "
            "the exact file content, then retry edit with text that "
            "matches byte-for-byte.",
            detail={"path": path},
        )
    if matches > 1 and not replace_all:
        raise ToolBail(
            f"old_string matches {matches} locations in {path}. "
            "Add surrounding context to make it unique, or set "
            "replace_all=true to replace every occurrence.",
            detail={"path": path, "matches": matches},
        )


# Prints how often the text was found, then the diff. Works on bytes, so what it doesn't
# replace stays as it was.
_EDIT_SCRIPT = """
import base64, difflib, json, sys

call = json.loads(base64.b64decode(sys.argv[1]))
path, old, new = call["path"], call["old"].encode(), call["new"].encode()
try:
    with open(path, "r+b") as file:
        before = file.read()
        matches = before.count(old)
        print(matches)
        if matches == 1 or matches and call["replace_all"]:
            after = before.replace(old, new)
            lines = [text.decode(errors="replace").splitlines(True) for text in (before, after)]
            diff = "".join(difflib.unified_diff(*lines, "a" + path, "b" + path))
            file.seek(0)
            file.write(after)
            file.truncate()
            sys.stdout.write(diff)
except OSError as error:
    sys.exit(f"{path}: {error.strerror}")
"""


async def _edit_file(
    session_id: str,
    handle: SandboxHandle,
    path: str,
    old_string: str,
    new_string: str,
    *,
    replace_all: bool,
) -> dict[str, Any]:
    call = {"path": path, "old": old_string, "new": new_string, "replace_all": replace_all}
    argument = base64.b64encode(json.dumps(call).encode()).decode("ascii")
    result = await runtime.require_sandbox_registry().exec(
        handle,
        # -I: a json.py in the working directory is not the one meant.
        f"python3 -I -X utf8 -c {shlex.quote(_EDIT_SCRIPT)} {argument}",
        # Honor the session's per-environment bash-timeout ceiling (#725).
        timeout_seconds=await resolve_bash_timeout_ceiling(session_id),
        max_output_bytes=get_settings().bash_max_output_bytes,
    )
    if result.exit_code != 0:
        raise ToolBail(
            result.stderr.strip() or f"edit failed with exit code {result.exit_code}",
            detail={"path": path},
        )
    matches, _, diff = result.stdout.partition("\n")
    _check_matches(path, int(matches), replace_all=replace_all)
    edited: dict[str, Any] = {"path": path, "diff": diff, "replaced": int(matches)}
    if result.truncated:
        edited["truncated"] = True  # the diff, not the file
    return edited


async def _edit_memory(
    session_id: str,
    target: MemoryTarget,
    path: str,
    old_string: str,
    new_string: str,
    *,
    replace_all: bool,
    account_id: str,
) -> dict[str, Any]:
    """Edit the durable copy; ``update_memory`` renews the one that sandboxes see."""
    pool = runtime.require_pool()
    existing = await memory_service.get_memory_by_path(
        pool, target.store_id, target.store_path, include_content=True, account_id=account_id
    )
    if existing is None:
        raise ToolBail(
            f"no memory at {path}; use the write tool to create it",
            detail={"path": path},
        )
    original = existing.content or ""
    matches = original.count(old_string)
    _check_matches(path, matches, replace_all=replace_all)
    modified = original.replace(old_string, new_string)
    size = len(modified.encode("utf-8"))
    if size > MAX_CONTENT_BYTES:
        raise ToolBail(
            f"edited content exceeds memory store cap of {MAX_CONTENT_BYTES} bytes (got {size})",
            detail={"path": path},
        )
    try:
        # The precondition gates against a concurrent edit racing past us.
        await memory_service.update_memory(
            pool,
            store_id=target.store_id,
            memory_id=existing.id,
            new_content=modified,
            precondition_sha256=existing.content_sha256,
            actor=memory_service.SessionActor(session_id=session_id),
            account_id=account_id,
        )
    except MemoryPreconditionFailedError as exc:
        raise ToolBail(exc.message, detail={"path": path}) from exc
    except MemoryPathConflictError as exc:
        raise ToolBail(exc.message, detail={"path": path, "detail": exc.detail}) from exc
    except MemoryStoreArchivedError as exc:
        raise ToolBail(exc.message, detail={"path": path}) from exc
    # Refresh the read-sha cache so a subsequent write tool call against
    # this same path doesn't fail its precondition with the now-stale
    # pre-edit sha.
    runtime.set_read_sha(
        session_id,
        target.store_id,
        target.store_path,
        hashlib.sha256(modified.encode("utf-8")).hexdigest(),
    )
    diff = difflib.unified_diff(
        original.splitlines(keepends=True),
        modified.splitlines(keepends=True),
        fromfile=f"a{path}",
        tofile=f"b{path}",
    )
    return {"path": path, "diff": "".join(diff), "replaced": matches}


def _register() -> None:
    registry.register(
        name="edit",
        description=EDIT_DESCRIPTION,
        parameters_schema=EDIT_PARAMETERS_SCHEMA,
        handler=edit_handler,
        transport="agent_tool",
        executes="sandbox",
        parallel_safe=False,
    )


_register()
