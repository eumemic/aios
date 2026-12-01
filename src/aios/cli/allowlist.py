"""OpenAPI operations intentionally not surfaced by the typer CLI.

Two categories:

``NOT_CLI_OPERATIONS`` — operations that are deliberately never going to
get hand-CLI coverage. SSE streams (we surface via dedicated stream/tail
commands or the SDK), connector-runtime endpoints (called by connector
containers, not operators), multipart upload, long-poll, one-shot
deployment bootstrap.

``NEEDS_CLI_TRACKED`` — operations that *should* get a CLI command but
haven't yet. Each entry MUST cite a real filed tracking issue (e.g.
``#1446``); ``test_cli_coverage`` fails CI on a leftover ``aios#TBD``
placeholder, so a deferral can never ship untracked. When the CLI command
lands, remove the entry and decorate the new command with ``@covers(...)``.

The coverage test treats both categories identically for pass/fail —
they're separated only so dead-entry detection (and future grepping)
can tell "should never have a CLI" apart from "needs CLI, deferred."
"""

from __future__ import annotations

NOT_CLI_OPERATIONS: dict[str, str] = {
    # ── Browser takeover surface (jarbot#106) ────────────────────────
    # The product layer (jarbot) drives human takeover of an account's
    # shared computer through these routes — a live viewer with a frame
    # stream and an input channel, not an operator CLI workflow.
    "open_takeover_v1_browser_takeover_post": (
        "Product-layer takeover control, driven by the app's viewer, not operators."
    ),
    "heartbeat_takeover_v1_browser_takeover__grant_id__heartbeat_post": (
        "Product-layer takeover control, driven by the app's viewer, not operators."
    ),
    "post_input_v1_browser_takeover__grant_id__input_post": (
        "Human input for a live takeover, posted by the app's viewer, not operators."
    ),
    "stream_frames_v1_browser_takeover__grant_id__frames_get": (
        "SSE screencast consumed by the app's takeover viewer, not operators."
    ),
    "close_takeover_v1_browser_takeover__grant_id__delete": (
        "Product-layer takeover control, driven by the app's viewer, not operators."
    ),
    "browser_status_v1_browser_status_get": (
        "Product-layer computer-status read, surfaced in the app, not operators."
    ),
    "browser_peek_v1_browser_peek_get": (
        "Product-layer live view of a page (a JPEG polled by the app's Bot sidebar), not operators."
    ),
    "revoke_site_v1_browser_sites__host__delete": (
        "Product-layer sign-out control, surfaced in the app, not operators."
    ),
    "clear_state_v1_browser_clear_post": (
        "Product-layer clear-computer control, surfaced in the app, not operators."
    ),
    # ── Server-sent event streams ────────────────────────────────────
    # Long-lived SSE streams. The CLI exposes session events via
    # `aios sessions stream` (which wraps the SDK's stream_session helper);
    # the connector-runtime SSE channels are consumed by connector containers
    # rather than operators.
    "get_connection_discovery_v1_connectors_connections_get": (
        "SSE stream consumed by connector containers, not operators."
    ),
    "get_runtime_calls_v1_connectors_runtime_calls_get": (
        "SSE stream consumed by connector containers, not operators."
    ),
    "get_runtime_management_calls_v1_connectors_runtime_management_calls_get": (
        "SSE stream consumed by connector containers, not operators."
    ),
    # ── Connector-runtime endpoints ──────────────────────────────────
    # These endpoints are called BY connector containers running inside aios,
    # not by operators. They use ephemeral runtime tokens, not the operator
    # bearer. CLI surface is inappropriate.
    "get_connector_runtime_secrets": (
        "Called by connector containers via runtime token; not for operators."
    ),
    "post_connector_runtime_inbound": (
        "Called by connector containers via runtime token; not for operators."
    ),
    "post_connector_runtime_chat_lifecycle": (
        "Called by connector containers via runtime token; not for operators."
    ),
    "post_connector_runtime_lifecycle": (
        "Called by connector containers via runtime token; not for operators."
    ),
    "post_connector_runtime_management_call_result": (
        "Called by connector containers via runtime token; not for operators."
    ),
    "post_connector_runtime_session_lifecycle": (
        "Called by connector containers via runtime token; not for operators."
    ),
    "verify_connector_runtime_attestations": (
        "Called by connector containers via runtime token (#2617 outbound-attachment "
        "gate); not for operators."
    ),
    "post_connector_runtime_tool_result": (
        "Called by connector containers via runtime token; not for operators."
    ),
    "put_connector_tools_schema": (
        "Called by connector containers via runtime token; not for operators."
    ),
    "put_connector_capabilities": (
        "Called by connector containers via runtime token; not for operators. "
        "Sibling to put_connector_tools_schema: the runtime container publishes "
        "its typed capability descriptor at startup; operators don't hand-write it."
    ),
    # ── Infra/orchestrator probe ─────────────────────────────────────
    "get_calibration_telemetry": (
        "Machine-polled observability endpoint consumed by the off-substrate ops-agent; "
        "not an interactive operator workflow."
    ),
    "get_ready": (
        "Readiness probe (SELECT 1 under a short timeout) consumed by the "
        "Docker/compose healthcheck and load balancers, not operators. "
        "Operators check reachability + auth via `aios status` (get_health)."
    ),
    # ── Multipart / long-poll ────────────────────────────────────────
    "upload_session_file": ("Multipart upload; file as a dedicated CLI issue if/when needed."),
    "download_session_file": (
        "Raw byte download (#179 image-serve slice for the jarbot client); "
        "file as a dedicated CLI issue if/when needed, same as upload_session_file."
    ),
    "wait_for_events_v1_sessions__session_id__wait_get": (
        "Long-poll endpoint; use `aios sessions stream` / `aios tail` instead."
    ),
    "await_session": (
        "Session quiescence drive-and-join long-poll (watermark only; request "
        "correlation lives on `await_task`). MCP-surfaced for agents, but "
        "operators watch a session via `aios sessions stream` / `aios tail` rather "
        "than a blocking poll."
    ),
    # ── External-event webhook ingress ───────────────────────────────
    # The per-trigger inbound webhook edge (#1281). Authenticated by a
    # path-embedded ingest token (``aios_evt_…``), not the operator bearer,
    # and called BY external systems (a GitHub webhook, a monitor alarm) to
    # push a workflow run — never by operators. Operators mint/rotate the
    # token via `aios sessions triggers create/update` (which surface the
    # plaintext once); the ingress itself is account-key-free by design.
    "ingest_external_event": (
        "Account-key-free webhook ingress authenticated by a per-trigger path "
        "token; called by external systems, not operators. Operators mint the "
        "token via trigger create/update."
    ),
    # ── Interactive (browser-redirect) OAuth ─────────────────────────
    # The vault-credential "Connect" flow returns an authorization URL for the
    # user to sign in at the provider, then exchanges the returned code. It is
    # inherently browser-interactive (driven by the console), not a CLI flow —
    # operators use `aios vaults credentials create` for the paste-tokens path.
    "start_vault_credential_oauth": (
        "Interactive OAuth: returns a provider authorization URL for a browser "
        "redirect; driven by the console, not the CLI."
    ),
    "complete_vault_credential_oauth": (
        "Interactive OAuth: exchanges a browser-redirect authorization code; "
        "driven by the console, not the CLI."
    ),
}

NEEDS_CLI_TRACKED: dict[str, str] = {
    # ── Memory stores (followup) ─────────────────────────────────────
    # Tracked: #1446 — single followup issue for `aios memory-stores ...`
    # and `aios memory-stores memories ...` command groups.
    "list_memory_stores": "needs CLI; tracked in #1446 (memory-stores group)",
    "get_memory_store": "needs CLI; tracked in #1446 (memory-stores group)",
    "create_memory_store": "needs CLI; tracked in #1446 (memory-stores group)",
    "update_memory_store": "needs CLI; tracked in #1446 (memory-stores group)",
    "delete_memory_store": "needs CLI; tracked in #1446 (memory-stores group)",
    "purge_memory_store": "needs CLI; tracked in #1446 (memory-stores group)",
    "archive_memory_store": "needs CLI; tracked in #1446 (memory-stores group)",
    "list_memories": "needs CLI; tracked in #1446 (memory-stores group)",
    "get_memory": "needs CLI; tracked in #1446 (memory-stores group)",
    "create_memory": "needs CLI; tracked in #1446 (memory-stores group)",
    "update_memory": "needs CLI; tracked in #1446 (memory-stores group)",
    "delete_memory": "needs CLI; tracked in #1446 (memory-stores group)",
    "list_memory_versions": "needs CLI; tracked in #1446 (memory-stores group)",
    "get_memory_version": "needs CLI; tracked in #1446 (memory-stores group)",
    "redact_memory_version": "needs CLI; tracked in #1446 (memory-stores group)",
    # ── Runtime tokens (followup) ────────────────────────────────────
    # Tracked: #1447 — single followup issue for `aios runtime-tokens ...`.
    "list_runtime_tokens": "needs CLI; tracked in #1447 (runtime-tokens group)",
    "issue_runtime_token": "needs CLI; tracked in #1447 (runtime-tokens group)",
    "revoke_runtime_token": "needs CLI; tracked in #1447 (runtime-tokens group)",
    # ── Session resources / context (followup) ───────────────────────
    # Tracked: #1448 — extend `aios sessions` with `context`.
    # list/add/remove/rotate resources now have `aios sessions resources …`
    # commands (#270); get_session_resource has no CLI yet.
    "get_session_context": "needs CLI; tracked in #1448 (sessions context/resources)",
    "get_session_resource": "needs CLI; tracked in #1448 (sessions context/resources)",
    # ── Account usage (followup) ─────────────────────────────────────
    # Tracked: #1449 — add `aios accounts usage <ID>`.
    "get_account_usage": "needs CLI; tracked in #1449 (accounts usage)",
    # ── Session events (followup) ────────────────────────────────────
    # Single-event lookup landed via #598 (events API gaps fix).
    # Tracked: #1450 — extend `aios sessions events` with `get <event-id>`.
    "get_session_event": "needs CLI; tracked in #1450 (sessions events get)",
}


def all_allowlisted() -> set[str]:
    """Return the union of both allowlist categories."""
    return set(NOT_CLI_OPERATIONS) | set(NEEDS_CLI_TRACKED)
