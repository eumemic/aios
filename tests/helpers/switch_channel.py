"""What a ``switch_channel`` recap is, defined over a session's whole log.

The tool reads as little of the log as it can. These read all of it, which makes
them simple enough to check against.
"""

from __future__ import annotations

from typing import Any

from aios.harness.channels import SWITCH_CHANNEL_METADATA_KEY
from aios.models.events import Event
from aios.tools.switch_channel import SWITCH_CHANNEL_TOOL_NAME, render_reorient_block


def last_seen_in_log(log: list[Event], channel: str) -> int:
    """See :func:`aios.db.queries.last_seen_on_channel`."""
    seen = [0]
    for e in log:
        marker = (e.data.get("metadata") or {}).get(SWITCH_CHANNEL_METADATA_KEY) or {}
        shown = e.orig_channel == channel and e.focal_channel_at_arrival == channel
        switched = marker.get("success") is True and marker.get("target") == channel
        if shown or switched:
            seen.append(e.seq)
    return max(seen)


def recap_from_log(log: list[Event], channel: str, **kwargs: Any) -> str | list[dict[str, Any]]:
    """The recap for switching to ``channel``, with the whole log to draw on."""
    switches = {
        call["id"]
        for e in log
        if e.data.get("role") == "assistant"
        for call in e.data.get("tool_calls") or []
        if call["function"]["name"] == SWITCH_CHANNEL_TOOL_NAME
    }
    on_channel = [
        e for e in log if e.channel == channel and e.data.get("tool_call_id") not in switches
    ]
    return render_reorient_block(
        on_channel, channel, last_seen=last_seen_in_log(log, channel), **kwargs
    )
