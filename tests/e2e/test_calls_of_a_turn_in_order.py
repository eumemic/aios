"""One turn makes a file and looks at it: the look must see what was made (#149).

Started together, the read used to find no file, or without any error the one from
before. Runs a real sandbox, because each tool reaches the files in its own way: a
command through the container, a read of ``/workspace`` straight from the host.
"""

from __future__ import annotations

import json

import pytest

from tests.conftest import needs_docker
from tests.e2e.harness import Harness, assistant, tool_call

pytestmark = pytest.mark.docker


@needs_docker
async def test_each_call_sees_what_the_ones_before_it_did(docker_harness: Harness) -> None:
    page = "/workspace/page.txt"
    docker_harness.script_model(
        [
            assistant(tool_calls=[tool_call("bash", {"command": f"echo old > {page}"})]),
            assistant(
                tool_calls=[
                    tool_call(
                        "bash", {"command": f"sleep 1; echo new > {page}"}, call_id="call_make"
                    ),
                    tool_call("read", {"path": page}, call_id="call_look"),
                    tool_call(
                        "write",
                        {"path": "/workspace/shout.sh", "content": f"tr a-z A-Z < {page}\n"},
                        call_id="call_write",
                    ),
                    tool_call("bash", {"command": "sh /workspace/shout.sh"}, call_id="call_run"),
                ]
            ),
            assistant("Done."),
        ]
    )
    session = await docker_harness.start("go", tools=["bash", "read", "write"])
    await docker_harness.run_until_idle(session.id)

    results = {
        event.data["tool_call_id"]: event.data["content"]
        for event in await docker_harness.events(session.id)
        if event.kind == "message" and event.data.get("role") == "tool"
    }
    assert "new" in results["call_look"] and "old" not in results["call_look"]
    assert json.loads(results["call_run"])["stdout"] == "NEW\n"
