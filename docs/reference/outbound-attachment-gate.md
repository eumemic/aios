# Outbound-attachment gate (#2614)

An agent can carry an `outbound_attachment_policy`. When it does, every
attachment that agent sends through one of the listed connectors must carry a
**gate attestation**. Agents without a policy behave exactly as before.

```json
{"kind": "require_attestation", "workflow_id": "wf_…", "script_sha": "<64 hex>",
 "connectors": ["signal"], "window_days": 14}
```

Only operators can set, change or clear the policy, using `PUT /v1/agents/{id}`.
On that endpoint, leaving the field out keeps the current value and sending
`null` clears it. The `create_agent` and `update_agent` model tools return 403
for any call that names the field.

## How it is enforced

The connector SDK copies each resolved `SandboxPath` attachment once into a
private temp directory (opened with `O_NOFOLLOW`, at most 100 MiB) and hashes
the copy. It then calls `POST /v1/connectors/runtime/attestations/verify` and
sends the copies only if every sha is verified. Any error refuses the send. The
one exception is a 404 from verify: it means the endpoint is not deployed yet,
so no policy can exist and the send proceeds.

A sha is attested when it appears in `output.attestations[].sha256` of a run
that meets all of these:

- status is `completed`
- it is a registered (non-inline) run of `workflow_id`
- its `script_sha` equals the pinned value
- it is in the same account and inside `window_days`
- it is among the newest 200 such runs

## Gate workflow contract

The pinned workflow returns

```json
{"attestations": [{"sha256": "<hex>", "filename": "<name>", "gates_passed": ["…"]}]}
```

and must hash **what it built** (the final bytes it produced), not a file it was
pointed at. The agent must send that output unchanged. Editing the workflow
changes its `script_sha`. Runs of the edited workflow then no longer attest
until the operator re-pins the new sha.

## Rollout order

1. Deploy connector images with the updated SDK. They treat a verify 404 as "no
   policy", so they are safe to deploy before the server.
2. Deploy the server, which runs migration 0197 and adds the verify endpoint.
3. The operator sets the policy with `PUT /v1/agents/{id}`.

## Accepted v1 scope boundary

These are not covered in v1:

- Sends by a different agent with no policy are not gated.
- Attestations are account-wide for the pinned workflow.
- There is no chat-level scoping.
- There are no exactly-once or lease semantics across replicas.
- Verify scans at most 200 runs.
- The `script_sha` pin covers only the script text.
