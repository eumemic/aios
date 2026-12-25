"""Restricted vault policy: offline decision model and negative controls (#2623).

This module is an **executable specification** of #2623, not an authorizer. It
holds a pure reference predicate over synthetic records, the strict parser that
validates the whole input first, positive and negative controls, and an
in-module mutation harness that shows each guard and validator check matters.
Nothing here touches the runtime, storage, dispatch, credentials or services;
#2622 owns integration and remains open.

Governing text (#2623)
----------------------
First independent deliverable for #2622. Tests only, under tests/unit/. Do not
change the runtime or integrate with any storage, dispatch, credentials or
services. This is an executable specification, not an authorizer. #2622 owns
integration and remains open.

Implement a pure reference predicate for synthetic records. Validate the whole
input first. Use closed records with exact keys, rejecting duplicates at
construction, byte-exact case-sensitive ASCII IDs matching [A-Za-z0-9_]{1,128},
strict booleans, strict integer generations 1 through 2^53-1 inclusive and
closed enums. Malformation takes precedence and yields DENY_INVALID. Otherwise
default to DENY.

For ALLOW require active policy (other state: revoked), verified synthetic
origin true, private workspace (other: shared), identical principal and policy
account, principal session equal to subject, and exactly one permitted edge
below. Other edges deny.

Owner edge: subject equals policy owner and receipt and delegation request are
both null. Direct edge: distinct subject, non-null receipt and request, receipt
approved and active, receipt parent equals owner, child equals subject,
account, policy ID and generation equal policy values, and receipt call ID,
task ID, agent ID and version equal corresponding request IDs. Nullability
mismatches with otherwise valid records are DENY.

Include positive controls for both edges and independent negatives varying each
comparison, especially a different authenticated session in the same account,
stale generation, mismatched call, malformed values, shared workspace and
non-direct edges. Show each guard matters by mutation. No claims about real
provenance, revocation, replay resistance or deployment.

Non-endorsement
---------------
The owner edge here grants on ``principal.session == subject == policy.owner``
with no agent binding and no live-owner record, and it does not compare the
policy ID or generation. This is a #2623 simplification for an offline model;
it is NOT an endorsed runtime rule. #2622's integration must make its own
decision on owner binding and lifecycle states (e.g. frozen/archived) and must
not inherit this edge by default.

No claims
---------
``verified_synthetic_origin`` and ``revoked`` are synthetic inputs. This model
makes no claim about real provenance, revocation, replay resistance (a
stateless model cannot show it) or deployment.
"""

from __future__ import annotations

import ast
import enum
import inspect
import random
import re
import textwrap
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

# ─── Data model ──────────────────────────────────────────────────────────────


class Verdict(enum.Enum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    DENY_INVALID = "DENY_INVALID"


class MalformedInput(Exception):
    """Raised by the parser for any malformed input."""


@dataclass(frozen=True)
class Policy:
    policy_id: str
    generation: int
    account: str
    owner: str
    state: str


@dataclass(frozen=True)
class Principal:
    account: str
    session: str


@dataclass(frozen=True)
class Receipt:
    approved: bool
    active: bool
    parent: str
    child: str
    account: str
    policy_id: str
    generation: int
    call_id: str
    task_id: str
    agent_id: str
    agent_version: str


@dataclass(frozen=True)
class DelegationRequest:
    call_id: str
    task_id: str
    agent_id: str
    agent_version: str


@dataclass(frozen=True)
class Context:
    policy: Policy
    principal: Principal
    subject: str
    workspace: str
    verified_synthetic_origin: bool
    receipt: Receipt | None
    delegation_request: DelegationRequest | None


POLICY_KEYS: Final = ("policy_id", "generation", "account", "owner", "state")
PRINCIPAL_KEYS: Final = ("account", "session")
RECEIPT_KEYS: Final = (
    "approved",
    "active",
    "parent",
    "child",
    "account",
    "policy_id",
    "generation",
    "call_id",
    "task_id",
    "agent_id",
    "agent_version",
)
REQUEST_KEYS: Final = ("call_id", "task_id", "agent_id", "agent_version")
CONTEXT_KEYS: Final = (
    "policy",
    "principal",
    "subject",
    "workspace",
    "verified_synthetic_origin",
    "receipt",
    "delegation_request",
)
NULLABLE_CONTEXT_KEYS: Final = frozenset({"receipt", "delegation_request"})

POLICY_STATES: Final = frozenset({"active", "revoked"})
WORKSPACES: Final = frozenset({"private", "shared"})
GEN_MAX: Final = 2**53 - 1
_ID_RE: Final = re.compile(r"[A-Za-z0-9_]+")  # explicit ASCII class, never \w

VALIDATOR_CHECKS: Final = frozenset(
    {
        "container_type",
        "pair_shape",
        "key_type",
        "duplicate_keys",
        "missing_keys",
        "extra_keys",
        "id_type",
        "id_length",
        "id_charset",
        "bool_strict",
        "gen_type",
        "gen_lower",
        "gen_upper",
        "enum_type",
        "enum_member",
    }
)

# ─── Strict parser (validates the whole input before any decision) ───────────


def _record_fields(
    raw: object,
    keys: tuple[str, ...],
    d: str | None,
    nullable: frozenset[str] = frozenset(),
) -> dict[str, object]:
    """Steps 1-6 of the fixed per-record check order (design §3.2)."""
    # 1. container_type (+ floor)
    items: list[object]
    if type(raw) is list or type(raw) is tuple:
        items = list(raw)
    elif type(raw) is dict and d == "container_type":
        items = list(raw.items())
    else:
        raise MalformedInput("record container")
    # 2. pair_shape (+ floor), for every element
    pairs: list[tuple[object, object]] = []
    for el in items:
        if (type(el) is tuple and len(el) == 2) or (
            d == "pair_shape" and isinstance(el, (tuple, list)) and len(el) == 2
        ):
            pairs.append((el[0], el[1]))
        else:
            raise MalformedInput("pair shape")
    # 3. key_type (+ floor), for every key; nothing hashed before this step
    str_pairs: list[tuple[str, object]] = []
    for k, v in pairs:
        if not isinstance(k, str):
            raise MalformedInput("key floor")
        if type(k) is not str and d != "key_type":
            raise MalformedInput("key type")
        str_pairs.append((k, v))
    # 4. duplicate_keys
    fields: dict[str, object] = {}
    for k, v in str_pairs:
        if k in fields and d != "duplicate_keys":
            raise MalformedInput("duplicate key")
        fields[k] = v  # lenient: last value wins
    # 5. missing_keys
    for k in keys:
        if k not in fields:
            if d == "missing_keys" and k in nullable:
                fields[k] = None
            else:
                raise MalformedInput("missing key")
    # 6. extra_keys
    known = frozenset(keys)
    extras = [k for k in fields if k not in known]
    if extras and d != "extra_keys":
        raise MalformedInput("extra key")
    return {k: fields[k] for k in keys}


def _id(v: object, d: str | None) -> str:
    if not isinstance(v, str):
        raise MalformedInput("id floor")
    if type(v) is not str and d != "id_type":
        raise MalformedInput("id type")
    if not 1 <= len(v) <= 128 and d != "id_length":
        raise MalformedInput("id length")
    if _ID_RE.fullmatch(v) is None and d != "id_charset":
        raise MalformedInput("id charset")
    return v


def _bool(v: object, d: str | None) -> bool:
    if type(v) is bool:
        return v
    if d == "bool_strict" and isinstance(v, int):
        return bool(v)
    raise MalformedInput("bool")


def _gen(v: object, d: str | None) -> int:
    if not isinstance(v, int):
        raise MalformedInput("gen floor")
    if type(v) is not int and d != "gen_type":
        raise MalformedInput("gen type")
    if v < 1 and d != "gen_lower":
        raise MalformedInput("gen lower")
    if v > GEN_MAX and d != "gen_upper":
        raise MalformedInput("gen upper")
    return v


def _enum(v: object, members: frozenset[str], d: str | None) -> str:
    if not isinstance(v, str):
        raise MalformedInput("enum floor")
    if type(v) is not str and d != "enum_type":
        raise MalformedInput("enum type")
    if v not in members and d != "enum_member":
        raise MalformedInput("enum member")
    return v


def _parse_policy(raw: object, d: str | None) -> Policy:
    f = _record_fields(raw, POLICY_KEYS, d)
    return Policy(
        policy_id=_id(f["policy_id"], d),
        generation=_gen(f["generation"], d),
        account=_id(f["account"], d),
        owner=_id(f["owner"], d),
        state=_enum(f["state"], POLICY_STATES, d),
    )


def _parse_principal(raw: object, d: str | None) -> Principal:
    f = _record_fields(raw, PRINCIPAL_KEYS, d)
    return Principal(account=_id(f["account"], d), session=_id(f["session"], d))


def _parse_receipt(raw: object, d: str | None) -> Receipt:
    f = _record_fields(raw, RECEIPT_KEYS, d)
    return Receipt(
        approved=_bool(f["approved"], d),
        active=_bool(f["active"], d),
        parent=_id(f["parent"], d),
        child=_id(f["child"], d),
        account=_id(f["account"], d),
        policy_id=_id(f["policy_id"], d),
        generation=_gen(f["generation"], d),
        call_id=_id(f["call_id"], d),
        task_id=_id(f["task_id"], d),
        agent_id=_id(f["agent_id"], d),
        agent_version=_id(f["agent_version"], d),
    )


def _parse_request(raw: object, d: str | None) -> DelegationRequest:
    f = _record_fields(raw, REQUEST_KEYS, d)
    return DelegationRequest(
        call_id=_id(f["call_id"], d),
        task_id=_id(f["task_id"], d),
        agent_id=_id(f["agent_id"], d),
        agent_version=_id(f["agent_version"], d),
    )


def parse_context(raw: object, disabled: str | None = None) -> Context:
    """Return frozen, validated records or raise ``MalformedInput``."""
    d = disabled
    f = _record_fields(raw, CONTEXT_KEYS, d, NULLABLE_CONTEXT_KEYS)
    policy = _parse_policy(f["policy"], d)
    principal = _parse_principal(f["principal"], d)
    subject = _id(f["subject"], d)
    workspace = _enum(f["workspace"], WORKSPACES, d)
    origin = _bool(f["verified_synthetic_origin"], d)
    raw_receipt = f["receipt"]
    receipt = None if raw_receipt is None else _parse_receipt(raw_receipt, d)
    raw_request = f["delegation_request"]
    request = None if raw_request is None else _parse_request(raw_request, d)
    return Context(
        policy=policy,
        principal=principal,
        subject=subject,
        workspace=workspace,
        verified_synthetic_origin=origin,
        receipt=receipt,
        delegation_request=request,
    )


# ─── Decision predicate ──────────────────────────────────────────────────────


class _Null(enum.Enum):
    NULL = "NULL"


NULL: Final = _Null.NULL


def _r(ctx: Context) -> Receipt | _Null:
    return NULL if ctx.receipt is None else ctx.receipt


def _q(ctx: Context) -> DelegationRequest | _Null:
    return NULL if ctx.delegation_request is None else ctx.delegation_request


# Common guards.
def g_policy_active(ctx: Context, m: str | None) -> bool:
    return ctx.policy.state == "active"


def g_synthetic_origin(ctx: Context, m: str | None) -> bool:
    return ctx.verified_synthetic_origin is True


def g_private_workspace(ctx: Context, m: str | None) -> bool:
    return ctx.workspace == "private"


def g_principal_account(ctx: Context, m: str | None) -> bool:
    return ctx.principal.account == ctx.policy.account


def g_principal_session(ctx: Context, m: str | None) -> bool:
    return ctx.principal.session == ctx.subject


# Owner edge.
def g_owner_subject(ctx: Context, m: str | None) -> bool:
    return ctx.subject == ctx.policy.owner


def g_owner_no_receipt(ctx: Context, m: str | None) -> bool:
    return _r(ctx) is NULL


def g_owner_no_request(ctx: Context, m: str | None) -> bool:
    return _q(ctx) is NULL


# Direct edge.
def g_direct_distinct(ctx: Context, m: str | None) -> bool:
    return ctx.subject != ctx.policy.owner


def g_receipt_approved(ctx: Context, m: str | None) -> bool:
    r = _r(ctx)
    if r is NULL:
        return m == "null_open:receipt"
    return r.approved is True


def g_receipt_active(ctx: Context, m: str | None) -> bool:
    r = _r(ctx)
    if r is NULL:
        return m == "null_open:receipt"
    return r.active is True


def g_receipt_parent(ctx: Context, m: str | None) -> bool:
    r = _r(ctx)
    if r is NULL:
        return m == "null_open:receipt"
    return r.parent == ctx.policy.owner


def g_receipt_child(ctx: Context, m: str | None) -> bool:
    r = _r(ctx)
    if r is NULL:
        return m == "null_open:receipt"
    return r.child == ctx.subject


def g_receipt_account(ctx: Context, m: str | None) -> bool:
    r = _r(ctx)
    if r is NULL:
        return m == "null_open:receipt"
    return r.account == ctx.policy.account


def g_receipt_policy_id(ctx: Context, m: str | None) -> bool:
    r = _r(ctx)
    if r is NULL:
        return m == "null_open:receipt"
    return r.policy_id == ctx.policy.policy_id


def g_receipt_generation(ctx: Context, m: str | None) -> bool:
    r = _r(ctx)
    if r is NULL:
        return m == "null_open:receipt"
    return r.generation == ctx.policy.generation


def g_call_id(ctx: Context, m: str | None) -> bool:
    r = _r(ctx)
    if r is NULL:
        return m == "null_open:receipt"
    q = _q(ctx)
    if q is NULL:
        return m == "null_open:request"
    return r.call_id == q.call_id


def g_task_id(ctx: Context, m: str | None) -> bool:
    r = _r(ctx)
    if r is NULL:
        return m == "null_open:receipt"
    q = _q(ctx)
    if q is NULL:
        return m == "null_open:request"
    return r.task_id == q.task_id


def g_agent_id(ctx: Context, m: str | None) -> bool:
    r = _r(ctx)
    if r is NULL:
        return m == "null_open:receipt"
    q = _q(ctx)
    if q is NULL:
        return m == "null_open:request"
    return r.agent_id == q.agent_id


def g_agent_version(ctx: Context, m: str | None) -> bool:
    r = _r(ctx)
    if r is NULL:
        return m == "null_open:receipt"
    q = _q(ctx)
    if q is NULL:
        return m == "null_open:request"
    return r.agent_version == q.agent_version


Guard = Callable[[Context, str | None], bool]

GUARDS: Final[tuple[tuple[str, str, Guard], ...]] = (
    ("policy_active", "common", g_policy_active),
    ("synthetic_origin", "common", g_synthetic_origin),
    ("private_workspace", "common", g_private_workspace),
    ("principal_account", "common", g_principal_account),
    ("principal_session", "common", g_principal_session),
    ("owner_subject", "owner", g_owner_subject),
    ("owner_no_receipt", "owner", g_owner_no_receipt),
    ("owner_no_request", "owner", g_owner_no_request),
    ("direct_distinct", "direct", g_direct_distinct),
    ("receipt_approved", "direct", g_receipt_approved),
    ("receipt_active", "direct", g_receipt_active),
    ("receipt_parent", "direct", g_receipt_parent),
    ("receipt_child", "direct", g_receipt_child),
    ("receipt_account", "direct", g_receipt_account),
    ("receipt_policy_id", "direct", g_receipt_policy_id),
    ("receipt_generation", "direct", g_receipt_generation),
    ("call_id", "direct", g_call_id),
    ("task_id", "direct", g_task_id),
    ("agent_id", "direct", g_agent_id),
    ("agent_version", "direct", g_agent_version),
)
GUARD_NAMES: Final = frozenset(n for n, _, _ in GUARDS)

STRUCTURAL_MUTANTS: Final = frozenset(
    {"default_allow", "edge_count_ge1", "null_open:receipt", "null_open:request"}
)
# ``edge_count_ge1`` is equivalent: ``owner_subject`` and ``direct_distinct``
# make the two edges mutually exclusive, so n == 2 is unreachable and
# ``n >= 1`` cannot differ from ``n == 1`` while both guards are present.
EQUIVALENT_MUTANTS: Final = frozenset({"edge_count_ge1"})
ALL_MUTANT_IDS: Final = (
    frozenset(f"drop:{g}" for g in GUARD_NAMES) | VALIDATOR_CHECKS | STRUCTURAL_MUTANTS
)


def active_guards(group: str, m: str | None) -> list[Guard]:
    out: list[Guard] = []
    for name, grp, fn in GUARDS:
        if grp != group:
            continue
        out.append((lambda c, mm: True) if m == f"drop:{name}" else fn)
    return out


def decide(ctx: Context, m: str | None = None) -> Verdict:
    common_ok = all(g(ctx, m) for g in active_guards("common", m))
    owner_ok = all(g(ctx, m) for g in active_guards("owner", m))
    direct_ok = all(g(ctx, m) for g in active_guards("direct", m))
    n = int(owner_ok) + int(direct_ok)
    edge_ok = (n >= 1) if m == "edge_count_ge1" else (n == 1)
    if common_ok and edge_ok:
        return Verdict.ALLOW  # the single real ALLOW site
    if m == "default_allow":
        return Verdict.ALLOW  # mutant-only site
    return Verdict.DENY


def evaluate(raw: object, mutant: str | None = None) -> Verdict:
    if mutant is not None and mutant not in ALL_MUTANT_IDS:
        raise ValueError(mutant)  # typo guard
    disabled = mutant if mutant in VALIDATOR_CHECKS else None
    dmut = mutant if mutant not in VALIDATOR_CHECKS else None
    try:
        ctx = parse_context(raw, disabled)
    except MalformedInput:
        return Verdict.DENY_INVALID
    return decide(ctx, dmut)


# ─── Fixtures (pure helpers) ─────────────────────────────────────────────────


class StrSub(str):
    pass


class IntSub(int):
    pass


class TupleSub(tuple[object, ...]):
    pass


class ListSub(list[object]):
    pass


Pairs = tuple[tuple[object, object], ...]


def _policy(
    policy_id: str = "P1",
    generation: object = 7,
    account: str = "acct_A",
    owner: str = "owner_1",
    state: str = "active",
) -> Pairs:
    return (
        ("policy_id", policy_id),
        ("generation", generation),
        ("account", account),
        ("owner", owner),
        ("state", state),
    )


def _receipt(parent: str = "owner_1", child: str = "child_1") -> Pairs:
    return (
        ("approved", True),
        ("active", True),
        ("parent", parent),
        ("child", child),
        ("account", "acct_A"),
        ("policy_id", "P1"),
        ("generation", 7),
        ("call_id", "call_1"),
        ("task_id", "task_1"),
        ("agent_id", "agent_1"),
        ("agent_version", "v1"),
    )


def _request() -> Pairs:
    return (
        ("call_id", "call_1"),
        ("task_id", "task_1"),
        ("agent_id", "agent_1"),
        ("agent_version", "v1"),
    )


def owner_base() -> Pairs:
    return (
        ("policy", _policy()),
        ("principal", (("account", "acct_A"), ("session", "owner_1"))),
        ("subject", "owner_1"),
        ("workspace", "private"),
        ("verified_synthetic_origin", True),
        ("receipt", None),
        ("delegation_request", None),
    )


def direct_base() -> Pairs:
    return (
        ("policy", _policy()),
        ("principal", (("account", "acct_A"), ("session", "child_1"))),
        ("subject", "child_1"),
        ("workspace", "private"),
        ("verified_synthetic_origin", True),
        ("receipt", _receipt()),
        ("delegation_request", _request()),
    )


def _pairs(rec: object) -> list[tuple[object, object]]:
    assert isinstance(rec, (list, tuple)), rec
    out: list[tuple[object, object]] = []
    for p in rec:
        assert isinstance(p, tuple) and len(p) == 2, p
        out.append((p[0], p[1]))
    return out


def _edit_record(raw: object, path: tuple[str, ...], fn: Callable[[object], object]) -> object:
    if not path:
        return fn(raw)
    found = False
    out: list[object] = []
    for k, v in _pairs(raw):
        if k == path[0]:
            found = True
            out.append((k, _edit_record(v, path[1:], fn)))
        else:
            out.append((k, v))
    assert found, path
    return tuple(out)


def _split(dotted: str) -> tuple[tuple[str, ...], str]:
    parts = tuple(dotted.split("."))
    return parts[:-1], parts[-1]


def with_field(raw: object, dotted: str, value: object) -> object:
    path, key = _split(dotted)

    def fn(rec: object) -> object:
        ps = _pairs(rec)
        assert any(k == key for k, _ in ps), dotted
        return tuple((k, value if k == key else v) for k, v in ps)

    return _edit_record(raw, path, fn)


def without_key(raw: object, dotted: str) -> object:
    path, key = _split(dotted)
    return _edit_record(raw, path, lambda rec: tuple(p for p in _pairs(rec) if p[0] != key))


def with_extra(raw: object, path: tuple[str, ...], k: object, v: object) -> object:
    return _edit_record(raw, path, lambda rec: (*_pairs(rec), (k, v)))


def with_dup(raw: object, dotted: str) -> object:
    """Append an identical (valid) duplicate of the named pair."""
    path, key = _split(dotted)

    def fn(rec: object) -> object:
        ps = _pairs(rec)
        dup = [p for p in ps if p[0] == key]
        assert dup, dotted
        return (*ps, dup[0])

    return _edit_record(raw, path, fn)


def with_key(raw: object, dotted: str, new_key: object) -> object:
    """Replace the key of the named pair (e.g. with a StrSub or non-str key)."""
    path, key = _split(dotted)
    return _edit_record(
        raw, path, lambda rec: tuple((new_key if k == key else k, v) for k, v in _pairs(rec))
    )


def with_container(raw: object, path: tuple[str, ...], kind: str) -> object:
    def fn(rec: object) -> object:
        ps = _pairs(rec)
        if kind == "dict":
            return dict(ps)
        if kind == "list_pair":  # one pair as a 2-element list
            first: list[object] = [ps[0][0], ps[0][1]]
            return (first, *ps[1:])
        if kind == "triple":
            return ((ps[0][0], ps[0][1], ps[0][1]), *ps[1:])
        if kind == "non_seq":
            return (*ps, 5)
        if kind == "tuple_sub":
            return TupleSub(ps)
        if kind == "list_sub":
            return ListSub(ps)
        raise AssertionError(kind)

    return _edit_record(raw, path, fn)


def _get(raw: object, dotted: str) -> object:
    cur = raw
    for part in dotted.split("."):
        cur = dict(_pairs(cur))[part]
    return cur


def with_pair_at(
    raw: object, path: tuple[str, ...], index: int, make: Callable[[object, object], object]
) -> object:
    """Replace the pair at ``index`` of the record at ``path`` with ``make(k, v)``."""

    def fn(rec: object) -> object:
        ps = _pairs(rec)
        assert 0 <= index < len(ps), (path, index)
        return tuple(make(k, v) if j == index else (k, v) for j, (k, v) in enumerate(ps))

    return _edit_record(raw, path, fn)


# Pair replacements. ``LENIENT_PAIRS`` are width-2 sequences that only the
# disabled ``pair_shape`` check would accept; ``BAD_WIDTHS`` must be rejected
# even by the lenient floor.
LENIENT_PAIRS: Final[dict[str, Callable[[object, object], object]]] = {
    "list": lambda k, v: [k, v],
    "tuple_sub": lambda k, v: TupleSub((k, v)),
    "list_sub": lambda k, v: ListSub([k, v]),
}
BAD_WIDTHS: Final[dict[str, Callable[[object, object], object]]] = {
    "tuple0": lambda k, v: (),
    "tuple1": lambda k, v: (k,),
    "tuple3": lambda k, v: (k, v, v),
    "list1": lambda k, v: [k],
    "list3": lambda k, v: [k, v, v],
    "tuple_sub1": lambda k, v: TupleSub((k,)),
    "tuple_sub3": lambda k, v: TupleSub((k, v, v)),
    "str2": lambda k, v: "ab",
}


def record_positions() -> list[tuple[str, Pairs, tuple[str, ...], int]]:
    """Every pair position of every record type, in both bases."""
    out: list[tuple[str, Pairs, tuple[str, ...], int]] = []
    for name, base in (("owner", owner_base()), ("direct", direct_base())):
        recs: list[tuple[str, ...]] = [()]
        recs += [(k,) for k, v in _pairs(base) if isinstance(k, str) and isinstance(v, tuple)]
        for path in recs:
            rec = _get(base, ".".join(path)) if path else base
            for i in range(len(_pairs(rec))):
                out.append((name, base, path, i))
    return out


def id_variants(v: str) -> dict[str, str]:
    """Valid IDs that differ from ``v`` only by case or by a prefix/suffix."""
    assert len(v) >= 2 and v.swapcase() != v, v
    return {
        "case": v.swapcase(),
        "longer_end": v + "0",  # variant.startswith(v)
        "longer_start": "0" + v,  # variant.endswith(v)
        "trunc_end": v[:-1],  # v.startswith(variant)
        "trunc_start": v[1:],  # v.endswith(variant)
    }


def rename(raw: object, old: str, new: str) -> object:
    """Replace every ID value equal to ``old`` anywhere in the tree."""
    if isinstance(raw, tuple):
        return tuple(rename(x, old, new) for x in raw)
    if type(raw) is str and raw == old:
        return new
    return raw


def _oracle_valid_id(v: object) -> bool:
    return type(v) is str and 1 <= len(v) <= 128 and re.fullmatch(r"[A-Za-z0-9_]+", v) is not None


def _oracle_valid_gen(v: object) -> bool:
    return type(v) is int and 1 <= v <= 2**53 - 1


# ─── Controls ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Control:
    cid: str
    raw: object
    expected: Verdict
    kind: str  # positive | semantic | malformed | precedence


A, D, INV = Verdict.ALLOW, Verdict.DENY, Verdict.DENY_INVALID
_ALL_CHARS = "AZaz09_" + "Mixed_Case_99"


def _build_controls() -> list[Control]:
    c: list[Control] = []

    def add(cid: str, raw: object, expected: Verdict, kind: str) -> None:
        c.append(Control(cid, raw, expected, kind))

    ob, db = owner_base(), direct_base()
    bases: tuple[tuple[str, Pairs], ...] = (("owner", ob), ("direct", db))

    # 6.1 positives
    add("pos.owner", ob, A, "positive")
    add("pos.direct", db, A, "positive")
    for g in (1, GEN_MAX):
        add(f"pos.owner.gen_{g}", with_field(ob, "policy.generation", g), A, "positive")
        dg = with_field(with_field(db, "policy.generation", g), "receipt.generation", g)
        add(f"pos.direct.gen_{g}", dg, A, "positive")
    for name, base in bases:
        for old in ("owner_1", "acct_A", "child_1", "call_1", "P1", "v1"):
            for new in ("x", "Y" * 128, _ALL_CHARS):
                add(f"pos.{name}.id.{old}.{len(new)}", rename(base, old, new), A, "positive")
    add("pos.owner.simpl.policy_id", with_field(ob, "policy.policy_id", "P2"), A, "positive")
    add("pos.owner.simpl.generation", with_field(ob, "policy.generation", 8), A, "positive")

    # 6.2 semantic negatives: common guards on both bases
    for name, base in bases:
        sess = "owner_1" if name == "owner" else "child_1"
        add(f"neg.{name}.revoked", with_field(base, "policy.state", "revoked"), D, "semantic")
        add(
            f"neg.{name}.origin_false",
            with_field(base, "verified_synthetic_origin", False),
            D,
            "semantic",
        )
        add(f"neg.{name}.shared", with_field(base, "workspace", "shared"), D, "semantic")
        add(
            f"neg.{name}.principal_account",
            with_field(base, "principal.account", "acct_B"),
            D,
            "semantic",
        )
        add(
            f"neg.{name}.other_session",
            with_field(base, "principal.session", "other_sess"),
            D,
            "semantic",
        )
        both = with_field(
            with_field(base, "principal.session", "other_sess"), "subject", "other_sess"
        )
        add(f"neg.{name}.subject_and_session", both, D, "semantic")
        add(
            f"neg.{name}.case_only_session",
            with_field(base, "principal.session", sess.capitalize()),
            D,
            "semantic",
        )
    add("neg.direct.case_only_parent", with_field(db, "receipt.parent", "Owner_1"), D, "semantic")

    # owner edge
    add("neg.owner.receipt_only", with_field(ob, "receipt", _receipt()), D, "semantic")
    add("neg.owner.request_only", with_field(ob, "delegation_request", _request()), D, "semantic")
    selfdel = with_field(
        with_field(ob, "receipt", _receipt("owner_1", "owner_1")), "delegation_request", _request()
    )
    add("neg.owner.self_delegation", selfdel, D, "semantic")

    # direct edge: null controls
    add("neg.direct.receipt_null", with_field(db, "receipt", None), D, "semantic")
    add("neg.direct.request_null", with_field(db, "delegation_request", None), D, "semantic")
    add(
        "neg.direct.both_null",
        with_field(with_field(db, "receipt", None), "delegation_request", None),
        D,
        "semantic",
    )
    # direct edge: other controls
    for cid, field, value in (
        ("approved_false", "receipt.approved", False),
        ("active_false", "receipt.active", False),
        ("transitive", "receipt.parent", "child_0"),
        ("child_mismatch", "receipt.child", "child_2"),
        ("receipt_account", "receipt.account", "acct_B"),
        ("receipt_policy_id", "receipt.policy_id", "P2"),
        ("stale_generation", "receipt.generation", 6),
        ("future_generation", "receipt.generation", 8),
        ("call_mismatch", "receipt.call_id", "call_2"),
        ("task_mismatch", "receipt.task_id", "task_2"),
        ("agent_mismatch", "receipt.agent_id", "agent_2"),
        ("version_mismatch", "receipt.agent_version", "v2"),
    ):
        add(f"neg.direct.{cid}", with_field(db, field, value), D, "semantic")
    add(
        "neg.direct.reversed",
        with_field(db, "receipt", _receipt("child_1", "owner_1")),
        D,
        "semantic",
    )

    # 6.3 malformed: container and shape
    for path in (("policy",), ("principal",), ()):
        add(
            f"bad.owner.dict.{'.'.join(path) or 'context'}",
            with_container(ob, path, "dict"),
            INV,
            "malformed",
        )
    for path in (("receipt",), ("delegation_request",)):
        add(f"bad.direct.dict.{path[0]}", with_container(db, path, "dict"), INV, "malformed")
    add("bad.owner.list_pair", with_container(ob, ("policy",), "list_pair"), INV, "malformed")
    add("bad.owner.triple", with_container(ob, ("policy",), "triple"), INV, "malformed")
    add("bad.owner.non_seq", with_container(ob, ("principal",), "non_seq"), INV, "malformed")
    add("bad.owner.policy_none", with_field(ob, "policy", None), INV, "malformed")
    add("bad.owner.principal_none", with_field(ob, "principal", None), INV, "malformed")
    add("bad.owner.receipt_str_null", with_field(ob, "receipt", "null"), INV, "malformed")
    # keys
    add("bad.owner.key_int", with_extra(ob, ("policy",), 1, "x"), INV, "malformed")
    add("bad.owner.key_list", with_extra(ob, ("policy",), ["x"], "x"), INV, "malformed")
    add("bad.owner.key_strsub", with_key(ob, "policy.owner", StrSub("owner")), INV, "malformed")
    for name, base, recs in (
        ("owner", ob, ((), ("policy",), ("principal",))),
        ("direct", db, ((), ("policy",), ("principal",), ("receipt",), ("delegation_request",))),
    ):
        for path in recs:
            rid = ".".join(path) or "context"
            pfx = ".".join(path) + "." if path else ""
            first_key = {
                "context": "subject",
                "policy": "owner",
                "principal": "account",
                "receipt": "call_id",
                "delegation_request": "call_id",
            }[rid]
            add(f"bad.{name}.{rid}.missing", without_key(base, pfx + first_key), INV, "malformed")
            add(f"bad.{name}.{rid}.extra", with_extra(base, path, "extra", "x"), INV, "malformed")
            add(f"bad.{name}.{rid}.dup", with_dup(base, pfx + first_key), INV, "malformed")
    add("bad.owner.receipt_key_omitted", without_key(ob, "receipt"), INV, "malformed")
    # IDs
    for i, v in enumerate(
        ("", "a" * 129, "é", "a-b", "a b", "owner_1\n", StrSub("owner_1"), 1, b"abc")
    ):
        add(f"bad.owner.id.{i}", with_field(ob, "policy.owner", v), INV, "malformed")
        add(f"bad.direct.id.{i}", with_field(db, "receipt.call_id", v), INV, "malformed")
    # bools
    for i, v in enumerate((1, 0, IntSub(1), "true", None)):
        add(f"bad.owner.bool.{i}", with_field(ob, "verified_synthetic_origin", v), INV, "malformed")
        add(f"bad.direct.bool.{i}", with_field(db, "receipt.approved", v), INV, "malformed")
    # generation
    for i, v in enumerate((0, -1, 2**53, True, IntSub(7), 1.0, "7")):
        add(f"bad.owner.gen.{i}", with_field(ob, "policy.generation", v), INV, "malformed")
        add(f"bad.direct.gen.{i}", with_field(db, "receipt.generation", v), INV, "malformed")
    # enums
    for i, v in enumerate(("Active", " active", "frozen", "archived", StrSub("active"), 1)):
        add(f"bad.owner.state.{i}", with_field(ob, "policy.state", v), INV, "malformed")
    for i, v in enumerate(("Private", "public", StrSub("private"), 1)):
        add(f"bad.owner.workspace.{i}", with_field(ob, "workspace", v), INV, "malformed")

    # 6.4 precedence
    add(
        "prec.revoked",
        with_field(with_field(ob, "policy.state", "revoked"), "policy.policy_id", ""),
        INV,
        "precedence",
    )
    add(
        "prec.shared",
        with_field(with_field(ob, "workspace", "shared"), "subject", "a-b"),
        INV,
        "precedence",
    )
    add(
        "prec.origin_false",
        with_field(with_field(ob, "verified_synthetic_origin", False), "policy.generation", 0),
        INV,
        "precedence",
    )
    add(
        "prec.null_mismatch",
        with_field(with_field(db, "receipt", None), "delegation_request.call_id", ""),
        INV,
        "precedence",
    )
    add(
        "prec.owner_bad_receipt",
        with_field(ob, "receipt", with_field(_receipt(), "approved", 1)),
        INV,
        "precedence",
    )
    late = with_field(
        with_field(db, "policy.state", "revoked"), "delegation_request.agent_version", "v-1"
    )
    add("prec.last_field", late, INV, "precedence")

    # 6.5 pair shape at EVERY position of every record type (incl. the final
    # element), tuple/list subclasses as pair and as container.
    for name, base, rpath, i in record_positions():
        rid = ".".join(rpath) or "context"
        for kind, make in (LENIENT_PAIRS | BAD_WIDTHS).items():
            bad = with_pair_at(base, rpath, i, make)
            add(f"bad.{name}.pair.{rid}.{i}.{kind}", bad, INV, "malformed")
    for name, base in bases:
        cpaths: list[tuple[str, ...]] = [(), ("policy",), ("principal",)]
        if name == "direct":
            cpaths += [("receipt",), ("delegation_request",)]
        for rpath in cpaths:
            rid = ".".join(rpath) or "context"
            for kind in ("tuple_sub", "list_sub"):
                bad = with_container(base, rpath, kind)
                add(f"bad.{name}.container.{rid}.{kind}", bad, INV, "malformed")

    # 6.6 same-account owner presenting the child's direct receipt while the
    # subject remains the child: the principal session is not the subject.
    add(
        "neg.direct.owner_presents_child_receipt",
        with_field(db, "principal.session", "owner_1"),
        D,
        "semantic",
    )

    # 6.7 byte-exact ID equality: case-only and prefix/suffix variants on each
    # side of every ID comparison. Each perturbs exactly one comparison.
    id_negs: list[tuple[str, Pairs, tuple[str, ...]]] = [
        ("owner", ob, ("principal.account",)),
        ("owner", ob, ("policy.account",)),
        ("owner", ob, ("principal.session",)),
        ("owner", ob, ("subject", "principal.session")),  # subject vs owner
        ("owner", ob, ("policy.owner",)),
        ("direct", db, ("principal.account",)),
        ("direct", db, ("principal.session",)),
        *(
            ("direct", db, (f"receipt.{k}",))
            for k in RECEIPT_KEYS
            if k not in ("approved", "active", "generation")
        ),
        *(("direct", db, (f"delegation_request.{k}",)) for k in REQUEST_KEYS),
    ]
    for name, base, fields in id_negs:
        orig = _get(base, fields[0])
        assert isinstance(orig, str)
        for vk, v in id_variants(orig).items():
            raw: object = base
            for f in fields:
                raw = with_field(raw, f, v)
            add(f"neg.{name}.idcmp.{'+'.join(fields)}.{vk}", raw, D, "semantic")
    # Direct edge with a child ID that differs from the owner only by case or
    # by a prefix/suffix is still a distinct subject and must be ALLOWed.
    for vk, v in id_variants("owner_1").items():
        add(f"pos.direct.child_near_owner.{vk}", rename(db, "child_1", v), A, "positive")
    # And consistent renames to near-miss IDs elsewhere stay ALLOW.
    for old in ("acct_A", "P1", "call_1", "task_1", "agent_1", "v1"):
        for vk, v in id_variants(old).items():
            add(f"pos.direct.rename.{old}.{vk}", rename(db, old, v), A, "positive")

    # 6.8 generation compared as a full integer: offset by 2**32 must DENY.
    for g in (7, 2**40):
        dg = with_field(with_field(db, "policy.generation", g), "receipt.generation", g)
        add(f"pos.direct.gen_eq.{g}", dg, A, "positive")
        add(
            f"neg.direct.gen_receipt_plus_2_32.{g}",
            with_field(dg, "receipt.generation", g + 2**32),
            D,
            "semantic",
        )
        add(
            f"neg.direct.gen_policy_plus_2_32.{g}",
            with_field(dg, "policy.generation", g + 2**32),
            D,
            "semantic",
        )
    g32 = 7 + 2**32
    both = with_field(with_field(db, "policy.generation", g32), "receipt.generation", g32)
    add("pos.direct.gen_both_plus_2_32", both, A, "positive")
    return c


CONTROLS: Final = _build_controls()
CONTROLS_BY_ID: Final = {c.cid: c for c in CONTROLS}
POSITIVES: Final = [c for c in CONTROLS if c.kind == "positive"]

MUTANTS: Final[dict[str, tuple[str, ...]]] = {
    "container_type": ("bad.owner.dict.policy",),
    "pair_shape": (
        "bad.owner.list_pair",
        *(
            f"bad.{name}.pair.{'.'.join(path) or 'context'}.{i}.{kind}"
            for name, _, path, i in record_positions()
            for kind in LENIENT_PAIRS
        ),
    ),
    "key_type": ("bad.owner.key_strsub",),
    "duplicate_keys": ("bad.owner.policy.dup",),
    "missing_keys": ("bad.owner.receipt_key_omitted",),
    "extra_keys": ("bad.owner.policy.extra",),
    "id_type": ("bad.owner.id.6",),
    "id_length": ("bad.owner.id.1",),
    "id_charset": ("bad.owner.id.2",),
    "bool_strict": ("bad.owner.bool.0", "bad.owner.bool.2"),
    "gen_type": ("bad.owner.gen.4",),
    "gen_lower": ("bad.owner.gen.0",),
    "gen_upper": ("bad.owner.gen.2",),
    "enum_type": ("bad.owner.state.4",),
    "enum_member": ("bad.owner.state.2",),
    "default_allow": ("neg.owner.revoked",),
    "null_open:receipt": ("neg.direct.receipt_null",),
    "null_open:request": ("neg.direct.request_null",),
    "drop:policy_active": ("neg.owner.revoked", "neg.direct.revoked"),
    "drop:synthetic_origin": ("neg.owner.origin_false", "neg.direct.origin_false"),
    "drop:private_workspace": ("neg.owner.shared", "neg.direct.shared"),
    "drop:principal_account": ("neg.owner.principal_account", "neg.direct.principal_account"),
    "drop:principal_session": (
        "neg.owner.other_session",
        "neg.direct.other_session",
        "neg.direct.owner_presents_child_receipt",
    ),
    "drop:owner_subject": ("neg.direct.both_null",),
    "drop:owner_no_receipt": ("neg.owner.receipt_only",),
    "drop:owner_no_request": ("neg.owner.request_only",),
    "drop:direct_distinct": ("neg.owner.self_delegation",),
    "drop:receipt_approved": ("neg.direct.approved_false",),
    "drop:receipt_active": ("neg.direct.active_false",),
    "drop:receipt_parent": ("neg.direct.transitive", "neg.direct.case_only_parent"),
    "drop:receipt_child": ("neg.direct.child_mismatch",),
    "drop:receipt_account": ("neg.direct.receipt_account",),
    "drop:receipt_policy_id": ("neg.direct.receipt_policy_id",),
    "drop:receipt_generation": ("neg.direct.stale_generation", "neg.direct.future_generation"),
    "drop:call_id": ("neg.direct.call_mismatch",),
    "drop:task_id": ("neg.direct.task_mismatch",),
    "drop:agent_id": ("neg.direct.agent_mismatch",),
    "drop:agent_version": ("neg.direct.version_mismatch",),
}

# ─── Deterministic generators (stdlib random, seed 2623) ─────────────────────

_ID_CHARS: Final = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_"
_BAD_CHARS: Final = ("é", "-", " ", "\n", ".", "\x00", "İ", "\uff21")
DRAWS: Final = 50

OWNER_ID_FIELDS: Final = (
    "policy.account",
    "policy.owner",
    "principal.account",
    "principal.session",
    "subject",
)
DIRECT_ID_FIELDS: Final = (
    "policy.policy_id",
    "policy.account",
    "policy.owner",
    "principal.account",
    "principal.session",
    "subject",
    *(f"receipt.{k}" for k in RECEIPT_KEYS if k not in ("approved", "active", "generation")),
    *(f"delegation_request.{k}" for k in REQUEST_KEYS),
)
DIRECT_GEN_FIELDS: Final = ("policy.generation", "receipt.generation")


def _valid_id(rng: random.Random) -> str:
    return "".join(rng.choice(_ID_CHARS) for _ in range(rng.randint(1, 128)))


def _valid_gen(rng: random.Random) -> int:
    return rng.randint(1, GEN_MAX)


def _leaf_paths(raw: object, prefix: str = "") -> list[str]:
    out: list[str] = []
    for k, v in _pairs(raw):
        assert isinstance(k, str)
        if isinstance(v, tuple):
            out.extend(_leaf_paths(v, f"{prefix}{k}."))
        elif v is not None:
            out.append(prefix + k)
    return out


def _kind(dotted: str) -> str:
    key = dotted.rsplit(".", 1)[-1]
    if key == "generation":
        return "gen"
    if key in ("state", "workspace"):
        return "enum"
    if key in ("approved", "active", "verified_synthetic_origin"):
        return "bool"
    return "id"


def gen_semantic_perturbations() -> list[tuple[str, object]]:
    rng = random.Random(2623)
    out: list[tuple[str, object]] = []
    plan: list[tuple[Pairs, str, str]] = [(owner_base(), f, "id") for f in OWNER_ID_FIELDS]
    plan += [(direct_base(), f, "id") for f in DIRECT_ID_FIELDS]
    plan += [(direct_base(), f, "gen") for f in DIRECT_GEN_FIELDS]
    for base, field, kind in plan:
        orig = _get(base, field)
        fixed: list[object] = ["Z", "Z" * 128] if kind == "id" else [1, GEN_MAX]
        draws = [v for v in fixed if v != orig]
        while len(draws) < DRAWS:
            v: object = _valid_id(rng) if kind == "id" else _valid_gen(rng)
            if v != orig:
                draws.append(v)
        for v in draws:
            ok = _oracle_valid_id(v) if kind == "id" else _oracle_valid_gen(v)
            assert ok, f"generator bug: {v!r} not valid for {field}"
            out.append((f"{field}={v!r}", with_field(base, field, v)))
    return out


def _bad_id(rng: random.Random) -> object:
    s = rng.randrange(4)
    if s == 0:
        return ""
    if s == 1:
        return "".join(rng.choice(_ID_CHARS) for _ in range(rng.randint(129, 256)))
    if s == 2:
        base = "".join(rng.choice(_ID_CHARS) for _ in range(rng.randint(1, 127)))
        pos = rng.randint(0, len(base))
        return base[:pos] + rng.choice(_BAD_CHARS) + base[pos:]
    pool: list[object] = [rng.randint(-5, 5), b"abc", None, 1.5, StrSub(_valid_id(rng))]
    return rng.choice(pool)


def _bad_gen(rng: random.Random) -> object:
    pool: list[object] = [
        rng.randint(-(2**70), 0),
        rng.randint(2**53, 2**70),
        rng.choice([True, False]),
        IntSub(_valid_gen(rng)),
        rng.random() * 100,
        str(_valid_gen(rng)),
    ]
    return rng.choice(pool)


def _bad_text(rng: random.Random) -> str:
    return _valid_id(rng)[:20] + rng.choice(_BAD_CHARS)


def _bad_bool(rng: random.Random) -> object:
    pool: list[object] = [1, 0, IntSub(1), "true", None, _bad_text(rng)]
    return rng.choice(pool)


def _bad_enum(rng: random.Random, members: frozenset[str]) -> object:
    pool: list[object] = [
        "Active",
        " active",
        "frozen",
        "archived",
        "Private",
        "public",
        1,
        StrSub(rng.choice(sorted(members))),
        _bad_text(rng),
    ]
    return rng.choice(pool)


def gen_malformations() -> list[tuple[str, object]]:
    rng = random.Random(2623)
    out: list[tuple[str, object]] = []
    for base in (owner_base(), direct_base()):
        for field in _leaf_paths(base):
            kind = _kind(field)
            for _ in range(DRAWS):
                v: object
                if kind == "id":
                    v = _bad_id(rng)
                    assert not _oracle_valid_id(v), f"generator bug: {v!r} valid id"
                elif kind == "gen":
                    v = _bad_gen(rng)
                    assert not _oracle_valid_gen(v), f"generator bug: {v!r} valid gen"
                elif kind == "bool":
                    v = _bad_bool(rng)
                    assert type(v) is not bool, f"generator bug: {v!r} valid bool"
                else:
                    members = POLICY_STATES if field.endswith("state") else WORKSPACES
                    v = _bad_enum(rng, members)
                    assert not (type(v) is str and v in members), f"generator bug: {v!r}"
                out.append((f"{field}={v!r}", with_field(base, field, v)))
        recs: list[tuple[str, ...]] = [()]
        recs += [(k,) for k, v in _pairs(base) if isinstance(k, str) and isinstance(v, tuple)]
        for path in recs:
            rec = _get(base, ".".join(path)) if path else base
            pfx = ".".join(path) + "." if path else ""
            for k, _ in _pairs(rec):
                assert isinstance(k, str)
                out.append((f"missing {pfx}{k}", without_key(base, pfx + k)))
                out.append((f"dup {pfx}{k}", with_dup(base, pfx + k)))
                out.append((f"strsub {pfx}{k}", with_key(base, pfx + k, StrSub(k))))
                out.append((f"intkey {pfx}{k}", with_key(base, pfx + k, 0)))
            out.append((f"extra {pfx}", with_extra(base, path, "extra_key", "x")))
    return out


def _random_object(rng: random.Random, depth: int) -> object:
    leaves: list[object] = [
        None,
        rng.choice([True, False]),
        rng.randint(-(2**70), 2**70),
        rng.random(),
        rng.choice([*CONTEXT_KEYS, *RECEIPT_KEYS, "é", "ünï", ""]),
        b"\x00",
    ]
    if depth <= 0 or rng.random() < 0.3:
        return rng.choice(leaves)
    n = rng.randint(0, 4)
    kids = [_random_object(rng, depth - 1) for _ in range(n)]
    s = rng.randrange(5)
    if s == 0:
        return kids
    if s == 1:
        return tuple(kids)
    if s == 2:
        return {str(i): k for i, k in enumerate(kids)}
    if s == 3:  # pair-shaped with real or unhashable keys
        return tuple((rng.choice([*CONTEXT_KEYS, ["x"], 1]), k) for k in kids)
    return [[rng.choice(CONTEXT_KEYS), k] for k in kids]


def gen_totality() -> list[tuple[str, object]]:
    rng = random.Random(2623)
    out: list[tuple[str, object]] = []
    for i in range(500):
        out.append((f"obj{i}", _random_object(rng, 4)))
    bases = (owner_base(), direct_base())
    for i in range(500):
        base = rng.choice(bases)
        field = rng.choice(_leaf_paths(base))
        out.append((f"edit{i}:{field}", with_field(base, field, _random_object(rng, 3))))
    return out


# ─── Tests ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("control", CONTROLS, ids=lambda c: c.cid)
def test_unmutated_baseline(control: Control) -> None:
    assert evaluate(control.raw) is control.expected


def test_parse_context_returns_frozen_records() -> None:
    ctx = parse_context(direct_base())
    assert ctx.receipt is not None and ctx.delegation_request is not None
    assert ctx.policy == Policy("P1", 7, "acct_A", "owner_1", "active")
    attr = "state"
    with pytest.raises(AttributeError):
        setattr(ctx.policy, attr, "revoked")
    with pytest.raises(MalformedInput):
        parse_context(with_field(direct_base(), "receipt.generation", 0))


def test_decide_defaults_to_deny() -> None:
    ctx = parse_context(with_field(owner_base(), "policy.state", "revoked"))
    assert decide(ctx) is Verdict.DENY
    assert decide(parse_context(owner_base())) is Verdict.ALLOW


def test_check_order_key_type_before_hashing() -> None:
    # An unhashable key next to a duplicate must hit the key floor, not TypeError.
    raw = with_extra(with_dup(owner_base(), "policy.owner"), ("policy",), ["x"], 1)
    assert evaluate(raw) is Verdict.DENY_INVALID
    for m in VALIDATOR_CHECKS:
        assert evaluate(raw, m) is Verdict.DENY_INVALID


def test_ids_are_byte_exact() -> None:
    assert evaluate(with_field(owner_base(), "subject", "owner_1 ")) is Verdict.DENY_INVALID
    assert evaluate(rename(owner_base(), "owner_1", "OWNER_1")) is Verdict.ALLOW
    assert evaluate(with_field(owner_base(), "principal.session", "Owner_1")) is Verdict.DENY


@pytest.mark.parametrize("mutant", sorted(MUTANTS))
def test_mutant_is_killed(mutant: str) -> None:
    for cid in MUTANTS[mutant]:
        control = CONTROLS_BY_ID[cid]
        try:
            got = evaluate(control.raw, mutant)
        except Exception as exc:
            pytest.fail(f"mutant raised instead of flipping verdict: {cid}: {exc!r}")
        assert got is not control.expected, f"{mutant} survived {cid}"
    for pos in POSITIVES:
        assert evaluate(pos.raw, mutant) is Verdict.ALLOW, pos.cid
    if mutant not in VALIDATOR_CHECKS:
        for control in CONTROLS:
            assert isinstance(evaluate(control.raw, mutant), Verdict), control.cid


@pytest.mark.parametrize("mutant", sorted(EQUIVALENT_MUTANTS))
def test_equivalent_mutant_is_equivalent(mutant: str) -> None:
    inputs: list[tuple[str, object]] = [(c.cid, c.raw) for c in CONTROLS]
    inputs += gen_semantic_perturbations() + gen_malformations() + gen_totality()
    for label, raw in inputs:
        assert evaluate(raw, mutant) is evaluate(raw), label
    for pos in POSITIVES:
        assert evaluate(pos.raw, mutant) is Verdict.ALLOW


def test_mutant_table_complete() -> None:
    assert frozenset(MUTANTS) | EQUIVALENT_MUTANTS == ALL_MUTANT_IDS
    assert set(MUTANTS).isdisjoint(EQUIVALENT_MUTANTS)
    assert EQUIVALENT_MUTANTS <= STRUCTURAL_MUTANTS
    assert len(VALIDATOR_CHECKS) == 15
    for cids in MUTANTS.values():
        assert cids
        for cid in cids:
            assert cid in CONTROLS_BY_ID, cid
    assert len(CONTROLS_BY_ID) == len(CONTROLS)


def test_mutant_typo_guard() -> None:
    with pytest.raises(ValueError):
        evaluate(owner_base(), "no_such_mutant")
    for m in ALL_MUTANT_IDS:
        assert isinstance(evaluate(owner_base(), m), Verdict)


def test_semantic_perturbations_deny() -> None:
    cases = gen_semantic_perturbations()
    assert len(cases) == DRAWS * (len(OWNER_ID_FIELDS) + len(DIRECT_ID_FIELDS) + 2)
    for label, raw in cases:
        assert evaluate(raw) is Verdict.DENY, label


def test_malformations_deny_invalid() -> None:
    for label, raw in gen_malformations():
        assert evaluate(raw) is Verdict.DENY_INVALID, label


def test_totality() -> None:
    for label, raw in gen_totality():
        assert isinstance(evaluate(raw), Verdict), label


def test_pair_shape_every_position_and_width() -> None:
    positions = record_positions()
    # 7 context pairs per base + policy(5) + principal(2) [+ receipt(11) + request(4)].
    assert len(positions) == (7 + 5 + 2) + (7 + 5 + 2 + 11 + 4)
    last_seen: set[tuple[str, tuple[str, ...]]] = set()
    for name, base, path, i in positions:
        rec = _get(base, ".".join(path)) if path else base
        if i == len(_pairs(rec)) - 1:
            last_seen.add((name, path))
        for kind, make in LENIENT_PAIRS.items():
            raw = with_pair_at(base, path, i, make)
            assert evaluate(raw) is Verdict.DENY_INVALID, (name, path, i, kind)
            # The check matters here: with it disabled this exact input ALLOWs.
            assert evaluate(raw, "pair_shape") is Verdict.ALLOW, (name, path, i, kind)
        for kind, make in BAD_WIDTHS.items():
            raw = with_pair_at(base, path, i, make)
            # Malformed width is rejected by the strict check AND the floor.
            for m in (None, "pair_shape"):
                assert evaluate(raw, m) is Verdict.DENY_INVALID, (name, path, i, kind, m)
    assert len(last_seen) == 3 + 5  # final element of every record exercised


# Elements that are not sequences at all. The lenient ``pair_shape`` floor must
# still reject them (as DENY_INVALID, never an exception from ``len``/indexing).
NON_SEQUENCE_ELEMENTS: Final[dict[str, Callable[[object, object], object]]] = {
    "int": lambda k, v: 5,
    "none": lambda k, v: None,
    "dict2": lambda k, v: {"a": 1, "b": 2},
}


def _malformed_reason(raw: object, disabled: str | None) -> str:
    with pytest.raises(MalformedInput) as exc_info:
        parse_context(raw, disabled)
    assert len(exc_info.value.args) == 1, exc_info.value.args
    reason = exc_info.value.args[0]
    assert isinstance(reason, str)
    return reason


def test_pair_shape_rejects_non_sequence_elements_every_position() -> None:
    for name, base, path, i in record_positions():
        for kind, make in NON_SEQUENCE_ELEMENTS.items():
            raw = with_pair_at(base, path, i, make)
            for m in (None, "pair_shape"):
                where = (name, path, i, kind, m)
                try:
                    got = evaluate(raw, m)
                except Exception as exc:
                    pytest.fail(f"raised instead of DENY_INVALID: {where}: {exc!r}")
                assert got is Verdict.DENY_INVALID, where
                assert _malformed_reason(raw, m) == "pair shape", where


def test_pair_shape_rejects_two_char_string_before_key_validation() -> None:
    # "ab" has length 2 and indexes to ("a", "b"); it must be rejected by the
    # pair-shape stage itself, not later as an extra/missing/duplicate key.
    for name, base, path, i in record_positions():
        raw = with_pair_at(base, path, i, lambda k, v: "ab")
        for m in (None, "pair_shape"):
            where = (name, path, i, m)
            assert evaluate(raw, m) is Verdict.DENY_INVALID, where
            assert _malformed_reason(raw, m) == "pair shape", where


def test_container_subclasses_rejected() -> None:
    for name, base in (("owner", owner_base()), ("direct", direct_base())):
        recs: list[tuple[str, ...]] = [(), ("policy",), ("principal",)]
        if name == "direct":
            recs += [("receipt",), ("delegation_request",)]
        for path in recs:
            for kind in ("tuple_sub", "list_sub"):
                raw = with_container(base, path, kind)
                for m in (None, "container_type", "pair_shape"):
                    assert evaluate(raw, m) is Verdict.DENY_INVALID, (name, path, kind, m)


def test_same_account_owner_cannot_present_child_receipt() -> None:
    raw = with_field(direct_base(), "principal.session", "owner_1")
    ctx = parse_context(raw)
    assert ctx.principal.account == ctx.policy.account
    assert ctx.principal.session == ctx.policy.owner
    assert ctx.receipt is not None and ctx.principal.session == ctx.receipt.parent
    assert ctx.subject == "child_1" == ctx.receipt.child
    assert evaluate(raw) is Verdict.DENY
    assert evaluate(direct_base()) is Verdict.ALLOW
    assert evaluate(owner_base()) is Verdict.ALLOW


def test_id_comparisons_are_exact_not_case_or_affix() -> None:
    cids = [c.cid for c in CONTROLS if ".idcmp." in c.cid]
    # 5 owner + 2 principal + 8 receipt + 4 request comparisons, 5 variants each.
    assert len(cids) == (5 + 2 + 8 + 4) * 5
    for cid in cids:
        assert evaluate(CONTROLS_BY_ID[cid].raw) is Verdict.DENY, cid
    for vk in id_variants("owner_1"):
        assert evaluate(CONTROLS_BY_ID[f"pos.direct.child_near_owner.{vk}"].raw) is Verdict.ALLOW


def test_generation_not_truncated() -> None:
    for cid in (
        "neg.direct.gen_receipt_plus_2_32.7",
        "neg.direct.gen_policy_plus_2_32.7",
        "neg.direct.gen_receipt_plus_2_32.1099511627776",
        "neg.direct.gen_policy_plus_2_32.1099511627776",
    ):
        assert evaluate(CONTROLS_BY_ID[cid].raw) is Verdict.DENY, cid
    assert evaluate(CONTROLS_BY_ID["pos.direct.gen_both_plus_2_32"].raw) is Verdict.ALLOW


def test_generators_are_deterministic() -> None:
    assert [lbl for lbl, _ in gen_totality()] == [lbl for lbl, _ in gen_totality()]
    assert [lbl for lbl, _ in gen_malformations()] == [lbl for lbl, _ in gen_malformations()]


# ─── Hygiene meta-tests ──────────────────────────────────────────────────────


def test_no_aios_imports() -> None:
    tree = ast.parse(Path(__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(a.name.split(".")[0] == "aios" for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "aios"


def _allow_sites(fn: Callable[..., object]) -> list[ast.AST | None]:
    """Return one entry per ALLOW site: None if mutant-independent, else the
    innermost enclosing mutant-dependent conditional."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    fdef = tree.body[0]
    assert isinstance(fdef, ast.FunctionDef)
    params = {a.arg for a in fdef.args.args} & {"m", "mutant"}
    sites: list[ast.AST | None] = []

    def visit(node: ast.AST, enclosing: ast.AST | None) -> None:
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "ALLOW"
            and isinstance(node.value, ast.Name)
            and node.value.id == "Verdict"
        ):
            sites.append(enclosing)
        if isinstance(node, (ast.If, ast.IfExp, ast.While)) and any(
            isinstance(n, ast.Name) and n.id in params for n in ast.walk(node.test)
        ):
            enclosing = node
        for child in ast.iter_child_nodes(node):
            visit(child, enclosing)

    for stmt in fdef.body:
        visit(stmt, None)
    return sites


def _scanned() -> Iterator[Callable[..., object]]:
    yield from (
        parse_context,
        _record_fields,
        _id,
        _bool,
        _gen,
        _enum,
        _parse_policy,
        _parse_principal,
        _parse_receipt,
        _parse_request,
        evaluate,
        active_guards,
        _r,
        _q,
    )
    yield from (fn for _, _, fn in GUARDS)


def test_single_real_allow_site() -> None:
    sites = _allow_sites(decide)
    independent = [s for s in sites if s is None]
    dependent = [s for s in sites if s is not None]
    assert len(independent) == 1 and len(dependent) == 1
    branch = dependent[0]
    assert isinstance(branch, ast.If)
    test = branch.test
    assert isinstance(test, ast.Compare)
    assert isinstance(test.left, ast.Name) and test.left.id == "m"
    assert len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
    assert len(test.comparators) == 1
    comp = test.comparators[0]
    assert isinstance(comp, ast.Constant) and comp.value == "default_allow"
    for fn in _scanned():
        assert _allow_sites(fn) == [], fn.__name__


def test_equivalent_set() -> None:
    assert frozenset({"edge_count_ge1"}) == EQUIVALENT_MUTANTS
