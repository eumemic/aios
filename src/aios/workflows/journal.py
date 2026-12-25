"""A run's journal as one wake needs it, read once per worker.

Every wake replays the script over all of the run's results so far, so it needs the
whole journal, and a run of N calls wakes about N times. Reading it from the start each
time made a run's cost grow with the square of its length. A journal is append-only and
gapless and a run's steps are serialized, so what a worker has read of one stays true:
:func:`load_journal` keeps the runs it read last and reads each only from there on.

The database stays the source of truth. A copy that was evicted, or lost with the worker,
is read again in full, and events another worker appended are read like any new ones.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import asyncpg

from aios.db import queries as db_queries
from aios.db.queries import workflows as wf_queries
from aios.models.sessions import Outcome
from aios.models.workflows import WfRunEvent

# Bounds the copies this worker holds, in characters of JSON. The run read longest ago
# goes first. A copy counts for its overhead even while it holds nothing.
MAX_HELD_CHARS = 64 * 1024 * 1024
_OVERHEAD_CHARS = 4096


def memo_outcome(outcome: Outcome) -> str:
    """An ``Outcome`` in the host memo's tagged shape, as JSON: a value the driver
    fast-forwards into the await (``{"ok": value}``), or an error it throws there as
    ``AgentError`` (``{"error": {...}}``). The discriminated union lets the host tell
    "the agent answered" from "the agent failed" even when the answer is itself a
    dict — the real value always nests one level under ``"ok"``. The kind is the
    discriminator; no ``is_error`` re-derivation."""
    if outcome.kind == "ok":
        return json.dumps({"ok": outcome.result})
    return json.dumps({"error": outcome.error})


@dataclass
class Journal:
    """What a run's first ``seq`` events amount to.

    ``memo`` and ``script_input`` are the JSON text the script host is sent, so a wake
    neither decodes nor re-encodes what an earlier one read. A ``Journal`` holds only what
    was read back: a step takes its own ``memo`` and ``inflight`` to add to, and copies an
    event's payload before handing it to a task.
    """

    seq: int = 0
    script_input: str = "null"
    # call_key -> the outcome of a resolved call.
    memo: dict[str, str] = field(default_factory=dict)
    # call_key -> the call_started event of a call with no result yet, so the harvest can
    # read a gate's signal or an agent child's response, and measure an agent call's age
    # against its wall-clock deadline (off the event's created_at).
    inflight: dict[str, WfRunEvent] = field(default_factory=dict)
    # Every call_key that was ever deferred for want of a child slot.
    deferred: set[str] = field(default_factory=set)
    agent_calls: int = 0
    chars: int = _OVERHEAD_CHARS
    # call_key -> what an open call adds to ``chars``.
    _inflight_chars: dict[str, int] = field(default_factory=dict)

    def fold(self, events: Iterable[WfRunEvent]) -> None:
        for event in events:
            assert event.seq == self.seq + 1, (event.run_id, self.seq, event.seq)
            assert (event.type == "run_started") == (event.seq == 1), event.type
            self.seq = event.seq
            key = event.call_key
            if event.type == "run_started":
                self.script_input = json.dumps(event.payload["input"])
                self.chars += len(self.script_input)
            elif event.type == "call_result" and key is not None:
                self.memo[key] = memo_outcome(db_queries.outcome_from_jsonb(event.payload))
                self.inflight.pop(key, None)
                self.chars += len(self.memo[key]) - self._inflight_chars.pop(key, 0)
            elif event.type == "call_started" and key is not None:
                self.agent_calls += event.payload.get("capability") == "agent"
                if key not in self.memo:
                    self.inflight[key] = event
                    self._inflight_chars[key] = len(json.dumps(event.payload))
                    self.chars += self._inflight_chars[key]
            elif event.type == "frontier_deferred" and key is not None:
                self.deferred.add(key)


_held: OrderedDict[str, Journal] = OrderedDict()


async def load_journal(conn: asyncpg.Connection[Any], run_id: str) -> Journal:
    """The run's whole journal, reading only the events this worker has not read yet."""
    # Taken out while it is brought up to date, so a read that fails or is cancelled
    # part-way costs a full read, never a wrong one.
    journal = _held.pop(run_id, None) or Journal()
    journal.fold(await wf_queries.list_run_events(conn, run_id, after_seq=journal.seq))
    _held[run_id] = journal
    while sum(j.chars for j in _held.values()) > MAX_HELD_CHARS:
        _held.popitem(last=False)
    return journal


def forget_journal(run_id: str) -> None:
    """Drop this worker's copy: the run ended, or a test edited its journal in place."""
    _held.pop(run_id, None)
