"""The script host that some suites run in-process (``tests/helpers/script_host.py``) must
give the outcome the real one gives, for each way a script can end."""

from __future__ import annotations

import json
from typing import Any

import pytest

from aios.workflows import host_launcher
from aios.workflows._protocol import encode_init
from tests.helpers import script_host

pytestmark = pytest.mark.integration

_SCRIPTS = {
    "asks three times": (
        "async def main(input):\n"
        "    phase('é')\n"
        "    answers = [await tool('t', {'i': i}) for i in range(3)]\n"
        "    log(len(answers))\n"
        "    return {'in': input, 'answers': answers}\n"
    ),
    "fans out": (
        "async def main(input):\n"
        "    return await parallel([lambda i=i: tool('t', {'i': i}) for i in range(3)])\n"
    ),
    "catches a failed agent": (
        "async def main(input):\n"
        "    try:\n"
        "        return await agent('do', agent_id='a')\n"
        "    except AgentError as exc:\n"
        "        return str(exc)\n"
    ),
    "raises": "async def main(input):\n    return {}['missing']\n",
    "does not compile": "async def main(input:\n",
    "has no main": "x = 1\n",
    "imports what it may not": "import os\nasync def main(input):\n    return 1\n",
    "returns what JSON cannot hold": "async def main(input):\n    return {1, 2}\n",
}


@pytest.mark.parametrize("name", _SCRIPTS)
async def test_both_hosts_give_the_same_outcome(name: str) -> None:
    memo: dict[str, str] = {}
    for _ in range(4):
        init = encode_init(source=_SCRIPTS[name], input_json='{"é": [1, null]}', memo_json=memo)
        outcome = await script_host.drive_script_host(init)
        assert outcome == await host_launcher.drive_script_host(init)
        if outcome.kind != "suspended":
            return
        answer: dict[str, Any] = {"ok": {"status": 200, "n": len(memo)}}
        memo |= {call.call_key: json.dumps(answer) for call in outcome.emitted}
    raise AssertionError("the script never ended")
