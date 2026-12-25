from __future__ import annotations

import datetime
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field
from dateutil.parser import isoparse

from ..models.wf_run_principal import WfRunPrincipal
from ..models.wf_run_status import WfRunStatus
from ..models.wf_run_visibility import WfRunVisibility
from ..models.wf_run_workspace import WfRunWorkspace
from ..types import UNSET, Unset

if TYPE_CHECKING:
    from ..models.as_agent import AsAgent
    from ..models.http_server_spec import HttpServerSpec
    from ..models.mcp_server_spec import McpServerSpec
    from ..models.request_ref import RequestRef
    from ..models.ssh_server_spec import SshServerSpec
    from ..models.tool_spec import ToolSpec
    from ..models.usage_node_ref import UsageNodeRef
    from ..models.wf_run_caller_type_0 import WfRunCallerType0
    from ..models.wf_run_request_output_schema_type_0 import (
        WfRunRequestOutputSchemaType0,
    )
    from ..models.wf_run_terminal_summary_type_0 import WfRunTerminalSummaryType0
    from ..models.wf_run_usage import WfRunUsage


T = TypeVar("T", bound="WfRun")


@_attrs_define
class WfRun:
    """A durable workflow execution instance.

    ``script`` is the workflow source as it was when the run was created
    (``script_sha`` is its hash) and never changes; every wake execs exactly this.
    ``tools``/``mcp_servers``/``http_servers`` are the matching snapshot of the
    declared tool surface — pinned at launch like ``script``, so a later
    ``update_workflow`` never shifts an in-flight run's authority.
    ``status`` is persisted (unlike sessions): the run loop writes
    ``suspended``/``completed``/``errored``.

    NB (#1140): the run's lifecycle field is ``status`` — there is no ``state``
    field on a run. A watcher polling ``.state`` reads ``None`` forever even
    though ``output`` is already populated; poll ``status`` (terminal values:
    ``completed``/``errored``/``cancelled``).

        Attributes:
            id (str):
            account_id (str):
            environment_id (str):
            principal (WfRunPrincipal): Who the run acts for: `operator` (launched through the operator API, or a sub-run of
                an operator run), `session` (launched by an agent session, directly or through its runs) or `agent` (an operator
                run's sub-run invoked with `as_agent`, or a sub-run of one: it acts with that agent's authority, so operator-
                only capabilities are refused). Fixed at creation; deleting the launching session doesn't change it.
            visibility (WfRunVisibility): Who may read the run through agent tools: `account` (any session in the account)
                or `session` (only its launching session). A workflow-as-model run is `session`, and so is a run that declares a
                replay tool (`sample_requests`, `get_request`); it has no launching session, so no agent can read it. Sub-runs
                inherit their parent's. The operator API reads every run.
            script (None | str): The script the run executes. Null in a list of runs: read one run to get it.
            script_sha (str):
            host_semantics_epoch (int):
            status (WfRunStatus): The run's lifecycle status — the ONLY lifecycle field on a run (there is no `state` field;
                a watcher keying on `.state` waits forever). Terminal values: `completed`/`errored`/`cancelled`.
            last_event_seq (int):
            created_at (datetime.datetime):
            updated_at (datetime.datetime):
            workflow_id (None | str | Unset):
            workspace (WfRunWorkspace | Unset):  Default: WfRunWorkspace.FRESH.
            workspace_path (None | str | Unset):
            parent_run_id (None | str | Unset):
            launcher_session_id (None | str | Unset):
            as_agent (AsAgent | None | Unset): Set when an operator run invoked this run with `as_agent`: the agent version
                whose surface it was clamped to, within the parent run's. The model and vaults still come from the parent run.
                The run and its sub-runs act for that agent (principal `agent`), so operator-only capabilities are refused.
            request_ref (None | RequestRef | Unset): The request this run works on, when it was created with one: a
                workflow-as-model turn's own request, or one handed to a sub-run. The run can resolve this request and no other.
                Such a run's `input` is null: the script's input (the request plus this ref) is the `run_started` event in its
                journal, which is pruned a day after the run ends. A sub-run handed a ref rebuilds the request on its first
                step.
            depth (int | Unset):  Default: 0.
            request_id (None | str | Unset):
            caller (None | Unset | WfRunCallerType0):
            request_output_schema (None | Unset | WfRunRequestOutputSchemaType0):
            source_version (int | None | Unset):
            tools (list[ToolSpec] | Unset):
            mcp_servers (list[McpServerSpec] | Unset):
            http_servers (list[HttpServerSpec] | Unset):
            ssh_servers (list[SshServerSpec] | Unset):
            input_ (Any | Unset):
            output (Any | Unset):
            budget_usd (float | None | Unset):
            budget_run_id (None | str | Unset):
            default_child_model (None | str | Unset):
            call_llm_cost_microusd (int | Unset):  Default: 0.
            call_llm_tokens_complete (bool | Unset):  Default: True.
            archived_at (datetime.datetime | None | Unset):
            terminal_summary (None | Unset | WfRunTerminalSummaryType0):
            journal_pruned_at (datetime.datetime | None | Unset):
            usage (None | Unset | WfRunUsage):
            usage_parent (None | Unset | UsageNodeRef):
    """

    id: str
    account_id: str
    environment_id: str
    principal: WfRunPrincipal
    visibility: WfRunVisibility
    script: None | str
    script_sha: str
    host_semantics_epoch: int
    status: WfRunStatus
    last_event_seq: int
    created_at: datetime.datetime
    updated_at: datetime.datetime
    workflow_id: None | str | Unset = UNSET
    workspace: WfRunWorkspace | Unset = WfRunWorkspace.FRESH
    workspace_path: None | str | Unset = UNSET
    parent_run_id: None | str | Unset = UNSET
    launcher_session_id: None | str | Unset = UNSET
    as_agent: AsAgent | None | Unset = UNSET
    request_ref: None | RequestRef | Unset = UNSET
    depth: int | Unset = 0
    request_id: None | str | Unset = UNSET
    caller: None | Unset | WfRunCallerType0 = UNSET
    request_output_schema: None | Unset | WfRunRequestOutputSchemaType0 = UNSET
    source_version: int | None | Unset = UNSET
    tools: list[ToolSpec] | Unset = UNSET
    mcp_servers: list[McpServerSpec] | Unset = UNSET
    http_servers: list[HttpServerSpec] | Unset = UNSET
    ssh_servers: list[SshServerSpec] | Unset = UNSET
    input_: Any | Unset = UNSET
    output: Any | Unset = UNSET
    budget_usd: float | None | Unset = UNSET
    budget_run_id: None | str | Unset = UNSET
    default_child_model: None | str | Unset = UNSET
    call_llm_cost_microusd: int | Unset = 0
    call_llm_tokens_complete: bool | Unset = True
    archived_at: datetime.datetime | None | Unset = UNSET
    terminal_summary: None | Unset | WfRunTerminalSummaryType0 = UNSET
    journal_pruned_at: datetime.datetime | None | Unset = UNSET
    usage: None | Unset | WfRunUsage = UNSET
    usage_parent: None | Unset | UsageNodeRef = UNSET
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        from ..models.as_agent import AsAgent
        from ..models.request_ref import RequestRef
        from ..models.usage_node_ref import UsageNodeRef
        from ..models.wf_run_caller_type_0 import WfRunCallerType0
        from ..models.wf_run_request_output_schema_type_0 import (
            WfRunRequestOutputSchemaType0,
        )
        from ..models.wf_run_terminal_summary_type_0 import WfRunTerminalSummaryType0
        from ..models.wf_run_usage import WfRunUsage

        id = self.id

        account_id = self.account_id

        environment_id = self.environment_id

        principal = self.principal.value

        visibility = self.visibility.value

        script: None | str
        script = self.script

        script_sha = self.script_sha

        host_semantics_epoch = self.host_semantics_epoch

        status = self.status.value

        last_event_seq = self.last_event_seq

        created_at = self.created_at.isoformat()

        updated_at = self.updated_at.isoformat()

        workflow_id: None | str | Unset
        if isinstance(self.workflow_id, Unset):
            workflow_id = UNSET
        else:
            workflow_id = self.workflow_id

        workspace: str | Unset = UNSET
        if not isinstance(self.workspace, Unset):
            workspace = self.workspace.value

        workspace_path: None | str | Unset
        if isinstance(self.workspace_path, Unset):
            workspace_path = UNSET
        else:
            workspace_path = self.workspace_path

        parent_run_id: None | str | Unset
        if isinstance(self.parent_run_id, Unset):
            parent_run_id = UNSET
        else:
            parent_run_id = self.parent_run_id

        launcher_session_id: None | str | Unset
        if isinstance(self.launcher_session_id, Unset):
            launcher_session_id = UNSET
        else:
            launcher_session_id = self.launcher_session_id

        as_agent: dict[str, Any] | None | Unset
        if isinstance(self.as_agent, Unset):
            as_agent = UNSET
        elif isinstance(self.as_agent, AsAgent):
            as_agent = self.as_agent.to_dict()
        else:
            as_agent = self.as_agent

        request_ref: dict[str, Any] | None | Unset
        if isinstance(self.request_ref, Unset):
            request_ref = UNSET
        elif isinstance(self.request_ref, RequestRef):
            request_ref = self.request_ref.to_dict()
        else:
            request_ref = self.request_ref

        depth = self.depth

        request_id: None | str | Unset
        if isinstance(self.request_id, Unset):
            request_id = UNSET
        else:
            request_id = self.request_id

        caller: dict[str, Any] | None | Unset
        if isinstance(self.caller, Unset):
            caller = UNSET
        elif isinstance(self.caller, WfRunCallerType0):
            caller = self.caller.to_dict()
        else:
            caller = self.caller

        request_output_schema: dict[str, Any] | None | Unset
        if isinstance(self.request_output_schema, Unset):
            request_output_schema = UNSET
        elif isinstance(self.request_output_schema, WfRunRequestOutputSchemaType0):
            request_output_schema = self.request_output_schema.to_dict()
        else:
            request_output_schema = self.request_output_schema

        source_version: int | None | Unset
        if isinstance(self.source_version, Unset):
            source_version = UNSET
        else:
            source_version = self.source_version

        tools: list[dict[str, Any]] | Unset = UNSET
        if not isinstance(self.tools, Unset):
            tools = []
            for tools_item_data in self.tools:
                tools_item = tools_item_data.to_dict()
                tools.append(tools_item)

        mcp_servers: list[dict[str, Any]] | Unset = UNSET
        if not isinstance(self.mcp_servers, Unset):
            mcp_servers = []
            for mcp_servers_item_data in self.mcp_servers:
                mcp_servers_item = mcp_servers_item_data.to_dict()
                mcp_servers.append(mcp_servers_item)

        http_servers: list[dict[str, Any]] | Unset = UNSET
        if not isinstance(self.http_servers, Unset):
            http_servers = []
            for http_servers_item_data in self.http_servers:
                http_servers_item = http_servers_item_data.to_dict()
                http_servers.append(http_servers_item)

        ssh_servers: list[dict[str, Any]] | Unset = UNSET
        if not isinstance(self.ssh_servers, Unset):
            ssh_servers = []
            for ssh_servers_item_data in self.ssh_servers:
                ssh_servers_item = ssh_servers_item_data.to_dict()
                ssh_servers.append(ssh_servers_item)

        input_ = self.input_

        output = self.output

        budget_usd: float | None | Unset
        if isinstance(self.budget_usd, Unset):
            budget_usd = UNSET
        else:
            budget_usd = self.budget_usd

        budget_run_id: None | str | Unset
        if isinstance(self.budget_run_id, Unset):
            budget_run_id = UNSET
        else:
            budget_run_id = self.budget_run_id

        default_child_model: None | str | Unset
        if isinstance(self.default_child_model, Unset):
            default_child_model = UNSET
        else:
            default_child_model = self.default_child_model

        call_llm_cost_microusd = self.call_llm_cost_microusd

        call_llm_tokens_complete = self.call_llm_tokens_complete

        archived_at: None | str | Unset
        if isinstance(self.archived_at, Unset):
            archived_at = UNSET
        elif isinstance(self.archived_at, datetime.datetime):
            archived_at = self.archived_at.isoformat()
        else:
            archived_at = self.archived_at

        terminal_summary: dict[str, Any] | None | Unset
        if isinstance(self.terminal_summary, Unset):
            terminal_summary = UNSET
        elif isinstance(self.terminal_summary, WfRunTerminalSummaryType0):
            terminal_summary = self.terminal_summary.to_dict()
        else:
            terminal_summary = self.terminal_summary

        journal_pruned_at: None | str | Unset
        if isinstance(self.journal_pruned_at, Unset):
            journal_pruned_at = UNSET
        elif isinstance(self.journal_pruned_at, datetime.datetime):
            journal_pruned_at = self.journal_pruned_at.isoformat()
        else:
            journal_pruned_at = self.journal_pruned_at

        usage: dict[str, Any] | None | Unset
        if isinstance(self.usage, Unset):
            usage = UNSET
        elif isinstance(self.usage, WfRunUsage):
            usage = self.usage.to_dict()
        else:
            usage = self.usage

        usage_parent: dict[str, Any] | None | Unset
        if isinstance(self.usage_parent, Unset):
            usage_parent = UNSET
        elif isinstance(self.usage_parent, UsageNodeRef):
            usage_parent = self.usage_parent.to_dict()
        else:
            usage_parent = self.usage_parent

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "id": id,
                "account_id": account_id,
                "environment_id": environment_id,
                "principal": principal,
                "visibility": visibility,
                "script": script,
                "script_sha": script_sha,
                "host_semantics_epoch": host_semantics_epoch,
                "status": status,
                "last_event_seq": last_event_seq,
                "created_at": created_at,
                "updated_at": updated_at,
            }
        )
        if workflow_id is not UNSET:
            field_dict["workflow_id"] = workflow_id
        if workspace is not UNSET:
            field_dict["workspace"] = workspace
        if workspace_path is not UNSET:
            field_dict["workspace_path"] = workspace_path
        if parent_run_id is not UNSET:
            field_dict["parent_run_id"] = parent_run_id
        if launcher_session_id is not UNSET:
            field_dict["launcher_session_id"] = launcher_session_id
        if as_agent is not UNSET:
            field_dict["as_agent"] = as_agent
        if request_ref is not UNSET:
            field_dict["request_ref"] = request_ref
        if depth is not UNSET:
            field_dict["depth"] = depth
        if request_id is not UNSET:
            field_dict["request_id"] = request_id
        if caller is not UNSET:
            field_dict["caller"] = caller
        if request_output_schema is not UNSET:
            field_dict["request_output_schema"] = request_output_schema
        if source_version is not UNSET:
            field_dict["source_version"] = source_version
        if tools is not UNSET:
            field_dict["tools"] = tools
        if mcp_servers is not UNSET:
            field_dict["mcp_servers"] = mcp_servers
        if http_servers is not UNSET:
            field_dict["http_servers"] = http_servers
        if ssh_servers is not UNSET:
            field_dict["ssh_servers"] = ssh_servers
        if input_ is not UNSET:
            field_dict["input"] = input_
        if output is not UNSET:
            field_dict["output"] = output
        if budget_usd is not UNSET:
            field_dict["budget_usd"] = budget_usd
        if budget_run_id is not UNSET:
            field_dict["budget_run_id"] = budget_run_id
        if default_child_model is not UNSET:
            field_dict["default_child_model"] = default_child_model
        if call_llm_cost_microusd is not UNSET:
            field_dict["call_llm_cost_microusd"] = call_llm_cost_microusd
        if call_llm_tokens_complete is not UNSET:
            field_dict["call_llm_tokens_complete"] = call_llm_tokens_complete
        if archived_at is not UNSET:
            field_dict["archived_at"] = archived_at
        if terminal_summary is not UNSET:
            field_dict["terminal_summary"] = terminal_summary
        if journal_pruned_at is not UNSET:
            field_dict["journal_pruned_at"] = journal_pruned_at
        if usage is not UNSET:
            field_dict["usage"] = usage
        if usage_parent is not UNSET:
            field_dict["usage_parent"] = usage_parent

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        from ..models.as_agent import AsAgent
        from ..models.http_server_spec import HttpServerSpec
        from ..models.mcp_server_spec import McpServerSpec
        from ..models.request_ref import RequestRef
        from ..models.ssh_server_spec import SshServerSpec
        from ..models.tool_spec import ToolSpec
        from ..models.usage_node_ref import UsageNodeRef
        from ..models.wf_run_caller_type_0 import WfRunCallerType0
        from ..models.wf_run_request_output_schema_type_0 import (
            WfRunRequestOutputSchemaType0,
        )
        from ..models.wf_run_terminal_summary_type_0 import WfRunTerminalSummaryType0
        from ..models.wf_run_usage import WfRunUsage

        d = dict(src_dict)
        id = d.pop("id")

        account_id = d.pop("account_id")

        environment_id = d.pop("environment_id")

        principal = WfRunPrincipal(d.pop("principal"))

        visibility = WfRunVisibility(d.pop("visibility"))

        def _parse_script(data: object) -> None | str:
            if data is None:
                return data
            return cast(None | str, data)

        script = _parse_script(d.pop("script"))

        script_sha = d.pop("script_sha")

        host_semantics_epoch = d.pop("host_semantics_epoch")

        status = WfRunStatus(d.pop("status"))

        last_event_seq = d.pop("last_event_seq")

        created_at = isoparse(d.pop("created_at"))

        updated_at = isoparse(d.pop("updated_at"))

        def _parse_workflow_id(data: object) -> None | str | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(None | str | Unset, data)

        workflow_id = _parse_workflow_id(d.pop("workflow_id", UNSET))

        _workspace = d.pop("workspace", UNSET)
        workspace: WfRunWorkspace | Unset
        if isinstance(_workspace, Unset):
            workspace = UNSET
        else:
            workspace = WfRunWorkspace(_workspace)

        def _parse_workspace_path(data: object) -> None | str | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(None | str | Unset, data)

        workspace_path = _parse_workspace_path(d.pop("workspace_path", UNSET))

        def _parse_parent_run_id(data: object) -> None | str | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(None | str | Unset, data)

        parent_run_id = _parse_parent_run_id(d.pop("parent_run_id", UNSET))

        def _parse_launcher_session_id(data: object) -> None | str | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(None | str | Unset, data)

        launcher_session_id = _parse_launcher_session_id(
            d.pop("launcher_session_id", UNSET)
        )

        def _parse_as_agent(data: object) -> AsAgent | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                as_agent_type_0 = AsAgent.from_dict(data)

                return as_agent_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(AsAgent | None | Unset, data)

        as_agent = _parse_as_agent(d.pop("as_agent", UNSET))

        def _parse_request_ref(data: object) -> None | RequestRef | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                request_ref_type_0 = RequestRef.from_dict(data)

                return request_ref_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(None | RequestRef | Unset, data)

        request_ref = _parse_request_ref(d.pop("request_ref", UNSET))

        depth = d.pop("depth", UNSET)

        def _parse_request_id(data: object) -> None | str | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(None | str | Unset, data)

        request_id = _parse_request_id(d.pop("request_id", UNSET))

        def _parse_caller(data: object) -> None | Unset | WfRunCallerType0:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                caller_type_0 = WfRunCallerType0.from_dict(data)

                return caller_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(None | Unset | WfRunCallerType0, data)

        caller = _parse_caller(d.pop("caller", UNSET))

        def _parse_request_output_schema(
            data: object,
        ) -> None | Unset | WfRunRequestOutputSchemaType0:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                request_output_schema_type_0 = WfRunRequestOutputSchemaType0.from_dict(
                    data
                )

                return request_output_schema_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(None | Unset | WfRunRequestOutputSchemaType0, data)

        request_output_schema = _parse_request_output_schema(
            d.pop("request_output_schema", UNSET)
        )

        def _parse_source_version(data: object) -> int | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(int | None | Unset, data)

        source_version = _parse_source_version(d.pop("source_version", UNSET))

        _tools = d.pop("tools", UNSET)
        tools: list[ToolSpec] | Unset = UNSET
        if _tools is not UNSET:
            tools = []
            for tools_item_data in _tools:
                tools_item = ToolSpec.from_dict(tools_item_data)

                tools.append(tools_item)

        _mcp_servers = d.pop("mcp_servers", UNSET)
        mcp_servers: list[McpServerSpec] | Unset = UNSET
        if _mcp_servers is not UNSET:
            mcp_servers = []
            for mcp_servers_item_data in _mcp_servers:
                mcp_servers_item = McpServerSpec.from_dict(mcp_servers_item_data)

                mcp_servers.append(mcp_servers_item)

        _http_servers = d.pop("http_servers", UNSET)
        http_servers: list[HttpServerSpec] | Unset = UNSET
        if _http_servers is not UNSET:
            http_servers = []
            for http_servers_item_data in _http_servers:
                http_servers_item = HttpServerSpec.from_dict(http_servers_item_data)

                http_servers.append(http_servers_item)

        _ssh_servers = d.pop("ssh_servers", UNSET)
        ssh_servers: list[SshServerSpec] | Unset = UNSET
        if _ssh_servers is not UNSET:
            ssh_servers = []
            for ssh_servers_item_data in _ssh_servers:
                ssh_servers_item = SshServerSpec.from_dict(ssh_servers_item_data)

                ssh_servers.append(ssh_servers_item)

        input_ = d.pop("input", UNSET)

        output = d.pop("output", UNSET)

        def _parse_budget_usd(data: object) -> float | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(float | None | Unset, data)

        budget_usd = _parse_budget_usd(d.pop("budget_usd", UNSET))

        def _parse_budget_run_id(data: object) -> None | str | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(None | str | Unset, data)

        budget_run_id = _parse_budget_run_id(d.pop("budget_run_id", UNSET))

        def _parse_default_child_model(data: object) -> None | str | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(None | str | Unset, data)

        default_child_model = _parse_default_child_model(
            d.pop("default_child_model", UNSET)
        )

        call_llm_cost_microusd = d.pop("call_llm_cost_microusd", UNSET)

        call_llm_tokens_complete = d.pop("call_llm_tokens_complete", UNSET)

        def _parse_archived_at(data: object) -> datetime.datetime | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, str):
                    raise TypeError()
                archived_at_type_0 = isoparse(data)

                return archived_at_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(datetime.datetime | None | Unset, data)

        archived_at = _parse_archived_at(d.pop("archived_at", UNSET))

        def _parse_terminal_summary(
            data: object,
        ) -> None | Unset | WfRunTerminalSummaryType0:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                terminal_summary_type_0 = WfRunTerminalSummaryType0.from_dict(data)

                return terminal_summary_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(None | Unset | WfRunTerminalSummaryType0, data)

        terminal_summary = _parse_terminal_summary(d.pop("terminal_summary", UNSET))

        def _parse_journal_pruned_at(data: object) -> datetime.datetime | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, str):
                    raise TypeError()
                journal_pruned_at_type_0 = isoparse(data)

                return journal_pruned_at_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(datetime.datetime | None | Unset, data)

        journal_pruned_at = _parse_journal_pruned_at(d.pop("journal_pruned_at", UNSET))

        def _parse_usage(data: object) -> None | Unset | WfRunUsage:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                usage_type_0 = WfRunUsage.from_dict(data)

                return usage_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(None | Unset | WfRunUsage, data)

        usage = _parse_usage(d.pop("usage", UNSET))

        def _parse_usage_parent(data: object) -> None | Unset | UsageNodeRef:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                usage_parent_type_0 = UsageNodeRef.from_dict(data)

                return usage_parent_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(None | Unset | UsageNodeRef, data)

        usage_parent = _parse_usage_parent(d.pop("usage_parent", UNSET))

        wf_run = cls(
            id=id,
            account_id=account_id,
            environment_id=environment_id,
            principal=principal,
            visibility=visibility,
            script=script,
            script_sha=script_sha,
            host_semantics_epoch=host_semantics_epoch,
            status=status,
            last_event_seq=last_event_seq,
            created_at=created_at,
            updated_at=updated_at,
            workflow_id=workflow_id,
            workspace=workspace,
            workspace_path=workspace_path,
            parent_run_id=parent_run_id,
            launcher_session_id=launcher_session_id,
            as_agent=as_agent,
            request_ref=request_ref,
            depth=depth,
            request_id=request_id,
            caller=caller,
            request_output_schema=request_output_schema,
            source_version=source_version,
            tools=tools,
            mcp_servers=mcp_servers,
            http_servers=http_servers,
            ssh_servers=ssh_servers,
            input_=input_,
            output=output,
            budget_usd=budget_usd,
            budget_run_id=budget_run_id,
            default_child_model=default_child_model,
            call_llm_cost_microusd=call_llm_cost_microusd,
            call_llm_tokens_complete=call_llm_tokens_complete,
            archived_at=archived_at,
            terminal_summary=terminal_summary,
            journal_pruned_at=journal_pruned_at,
            usage=usage,
            usage_parent=usage_parent,
        )

        wf_run.additional_properties = d
        return wf_run

    @property
    def additional_keys(self) -> list[str]:
        return list(self.additional_properties.keys())

    def __getitem__(self, key: str) -> Any:
        return self.additional_properties[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.additional_properties[key] = value

    def __delitem__(self, key: str) -> None:
        del self.additional_properties[key]

    def __contains__(self, key: str) -> bool:
        return key in self.additional_properties
