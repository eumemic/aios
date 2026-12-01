# Outbound-attachment gate (#2617)

Pins an agent so every file it sends through a connector must be the exact output of
a recent completed run of an operator-chosen workflow. Run records are platform-held,
so the agent cannot forge an attestation; a hand-built file (or a copy of one in any
directory) is refused.

## Gate workflow contract

The pinned workflow returns:

```json
{"attestations": [{"sha256": "<hex>", "filename": "packet.zip", "gates_passed": ["red_team", "render"]}]}
```

It must hash **what it built** — the exact bytes it wrote — so the agent sends that
output unchanged. Any edit after the run changes the sha and the send is refused.

## Setting the policy (operator only)

```
PUT /v1/agents/{id}
{"version": N, "outbound_attachment_policy": {
  "kind": "require_attestation",
  "workflow_id": "wf_...",
  "script_sha": "<wf_runs.script_sha of the version you trust>",
  "connectors": ["signal"],
  "window_days": 14}}
```

`null` clears it; omitting the field preserves it. `connectors` must name known
connector types (422 otherwise). The `create_agent` / `update_agent` model tools
refuse the field with 403.

A sha is attested when it appears in `output.attestations[*].sha256` of one of the
newest 200 `completed` runs of `workflow_id` whose `script_sha` equals the pin,
created within `window_days`. Inline runs never attest.

## Enforcement

The connector SDK (`aios_connector_http`) calls
`POST /v1/connectors/runtime/attestations/verify` before any send carrying a
`SandboxPath` file, copies each file once (`O_NOFOLLOW`, ≤ 100 MiB), hashes the copy,
and sends the copy only if every hash is verified. Any failure refuses the send with:

```
attachment <name> (sha256 <hex>) has no gate attestation: run <workflow> and send its output unchanged
```

Only an explicit `{"policy": null}` from verify lets an ungated send through. Any
other response — including a 404 (unknown/archived session, routing regression, or an
endpoint that is not deployed) — refuses the send; a 404 is never read as "no policy".

## Rollout order

1. Deploy the server (migration 0197 + verify endpoint). Old connector images never
   call verify, so this is unchanged behavior; with no policy set, verify answers
   `{"policy": null}`.
2. Deploy connector images with the new SDK. Do not deploy them against a server
   without the verify endpoint: they fail closed, refusing every file send.
3. The operator sets the policy on the agent.

## Scope boundary (v1)

The policy binds only the agent that carries it: a different agent without a policy
sending on the same connection is not gated. Not built: exactly-once/lease semantics,
chat-level scoping, account-wide attestations, verify cost beyond `LIMIT 200`; the
`script_sha` pin covers the script text only.
