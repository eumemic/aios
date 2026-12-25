"""The frames between a workflow step and its script host."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest

from aios.workflows._protocol import INIT, encode_init, read_frame_sync


@pytest.mark.parametrize(
    "memo",
    [
        {},
        {
            'sha:"a"\\b#0': {"ok": {"é": [1, None, "x\n"]}},
            "sha:c#1": {"error": {"kind": "timeout"}},
        },
    ],
)
def test_encode_init_joins_text_into_one_frame(memo: dict[str, Any]) -> None:
    source = 'async def main(input):\n    return "{}é"\n'
    frame = encode_init(
        source=source,
        input_json=json.dumps({"n": [1.5, True]}),
        memo_json={key: json.dumps(outcome) for key, outcome in memo.items()},
    )
    stream = io.BytesIO(frame)
    assert read_frame_sync(stream) == {
        "type": INIT,
        "source": source,
        "input": {"n": [1.5, True]},
        "memo": memo,
    }
    assert stream.read() == b""
