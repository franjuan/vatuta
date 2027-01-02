"""Policy service integration and trace failure tests."""

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from dspy import Prediction

from tests.policy.fake_mcp_server import FakeMCPServer, completeness_prediction, draft_evidence, selection_prediction
from vatuta.mcp.config import MCPContainerConfig
from vatuta.policy.config import PolicyConfig
from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_create_request import PolicyCreateRequest
from vatuta.policy.models.policy_create_result import PolicyCreateResult
from vatuta.policy.models.policy_execute_request import PolicyExecuteRequest
from vatuta.policy.service import PolicyService


def test_pre_execution_failure_is_recorded_in_trace(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """A failure before execution retains its diagnostic in the same invocation trace."""
    service = PolicyService(policy_config, mcp_servers)
    context = InvocationContext("pre-execution-test")
    error = ErrorDetail(code="INVALID_CONTROL_SELECTION", stage="check_rule_selection", message="Not shown.")
    result = service.finalize_pre_execution(context, [error])
    trace = service.read_trace(f"vatuta://traces/policy/execution/{result.invocation_id}")
    assert result.errors == [error]
    assert trace.stages[-1].status == "error"
    assert trace.stages[-1].errors[0]["code"] == error.code


def test_service_execute_persists_readable_trace(
    reference_control: ControlDefinition, policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """Direct execution gets a stable ID and a readable persisted trace."""
    service = PolicyService(policy_config, mcp_servers, server_factory=FakeMCPServer)
    request = PolicyExecuteRequest(
        controls=[reference_control], parameters={"repository": "example/project", "project": "EXAMPLE"}
    )
    result = asyncio.run(service.execute(request))
    assert not result.errors and result.results
    trace = service.read_trace(f"vatuta://traces/policy/execution/{result.invocation_id}")
    assert trace.invocation_id == result.invocation_id
    assert {stage.name for stage in trace.stages} >= {"input", "evidence", "selection", "criterion"}
    evidence_stage = next(stage for stage in trace.stages if stage.name == "evidence")
    assert evidence_stage.output["prs"]["items"][0]["url"] == "https://example.test/pr/101"
    assert evidence_stage.output["prs"]["items"][0]["issue_key"] == "EXAMPLE-1"


def test_service_execute_reuses_caller_context(
    reference_control: ControlDefinition, policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """Guided callers and the service retain one shared invocation identifier."""
    service = PolicyService(policy_config, mcp_servers, server_factory=FakeMCPServer)
    request = PolicyExecuteRequest(
        controls=[reference_control], parameters={"repository": "example/project", "project": "EXAMPLE"}
    )
    context = InvocationContext("shared-context")
    result = asyncio.run(service.execute(request, context))
    assert result.invocation_id == context.invocation_id and context.stages


def test_trace_write_failure_preserves_results(
    reference_control: ControlDefinition,
    policy_config: PolicyConfig,
    mcp_servers: dict[str, MCPContainerConfig],
    tmp_path: Path,
) -> None:
    """A trace failure adds a global error without losing completed findings."""
    del tmp_path
    service = PolicyService(policy_config, mcp_servers, server_factory=FakeMCPServer)
    request = PolicyExecuteRequest(
        controls=[reference_control], parameters={"repository": "example/project", "project": "EXAMPLE"}
    )
    with patch("vatuta.policy.service.write_trace", side_effect=OSError("disk error")):
        result = asyncio.run(service.execute(request))
    assert result.results and result.errors[-1].code == "TRACE_WRITE_FAILED"


def test_outage_and_trace_failure_are_both_preserved(
    reference_control: ControlDefinition, policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """Trace write failure does not replace an existing required-server outage."""

    def factory(config: MCPContainerConfig) -> FakeMCPServer:
        return FakeMCPServer(config, fail_calls={"reference_prs": "timeout"})

    service = PolicyService(policy_config, mcp_servers, server_factory=factory)
    request = PolicyExecuteRequest(
        controls=[reference_control], parameters={"repository": "example/project", "project": "EXAMPLE"}
    )
    with patch("vatuta.policy.service.write_trace", side_effect=OSError("disk error")):
        result = asyncio.run(service.execute(request))
    assert [error.code for error in result.errors] == ["MCP_SERVER_UNAVAILABLE", "TRACE_WRITE_FAILED"]


def test_execution_outage_is_recorded_in_trace(
    reference_control: ControlDefinition, policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """A global execution error remains available in the persisted trace."""

    def factory(config: MCPContainerConfig) -> FakeMCPServer:
        return FakeMCPServer(config, fail_calls={"reference_prs": "timeout"})

    service = PolicyService(policy_config, mcp_servers, server_factory=factory)
    request = PolicyExecuteRequest(
        controls=[reference_control], parameters={"repository": "example/project", "project": "EXAMPLE"}
    )
    result = asyncio.run(service.execute(request))
    trace = service.read_trace(f"vatuta://traces/policy/execution/{result.invocation_id}")
    assert trace.stages[-1].errors[0]["code"] == "MCP_SERVER_UNAVAILABLE"


def test_creation_trace_failure_releases_no_controls(
    reference_control_dict: dict[str, Any], policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """A failed creation trace prevents releasing otherwise valid constructed controls."""
    control = reference_control_dict
    predictions = [
        Prediction(
            rules=[
                {
                    "rule_id": "approved-ticket",
                    "description": control["description"],
                    "excerpt": control["source"]["excerpt"],
                    "inferred_tags": [],
                }
            ]
        ),
        Prediction(parameters=control["parameters"], evidence=draft_evidence(control)),
        completeness_prediction(control),
        selection_prediction(control),
        Prediction(criterion=control["criterion"], criterion_tests=control["test_cases"]["criterion_tests"]),
    ]
    service = PolicyService(policy_config, mcp_servers, lm_provider=lambda role: None, server_factory=FakeMCPServer)
    request = PolicyCreateRequest(policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=0)
    with patch("vatuta.policy.creation.run_signature", side_effect=predictions):
        with patch("vatuta.policy.service.write_trace", side_effect=OSError("disk error")):
            result = asyncio.run(service.create(request))
    assert result.controls == [] and result.invocation_id
    assert result.errors[-1].code == "TRACE_WRITE_FAILED"


def test_creation_trace_failure_preserves_original_error(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """A trace failure retains an existing construction error and the caller's invocation ID."""
    service = PolicyService(policy_config, mcp_servers, lm_provider=lambda role: None)
    context = InvocationContext("failed-creation", operation="construction")
    error = ErrorDetail(code="CREATION_FAILED", stage="construction", message="Creation failed.")
    failed = PolicyCreateResult(invocation_id=context.invocation_id, errors=[error])
    with (
        patch("vatuta.policy.service.create_controls", new=AsyncMock(return_value=failed)),
        patch("vatuta.policy.service.write_trace", side_effect=OSError("disk error")),
    ):
        result = asyncio.run(service.create(PolicyCreateRequest(policy_text="A rule."), context))
    assert result.invocation_id == context.invocation_id and not result.controls
    assert [item.code for item in result.errors] == ["CREATION_FAILED", "TRACE_WRITE_FAILED"]


def test_creation_provider_initialization_failure_persists_trace(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """Provider startup failure is returned safely with a readable invocation trace."""

    def broken_provider(role: str) -> Any:
        raise RuntimeError("sensitive provider diagnostic")

    service = PolicyService(policy_config, mcp_servers, lm_provider=broken_provider, server_factory=FakeMCPServer)
    result = asyncio.run(service.create(PolicyCreateRequest(policy_text="A rule.", trial_attempts=0)))
    assert result.controls == [] and result.errors[0].code == "CREATION_FAILED"
    assert "sensitive provider diagnostic" not in result.errors[0].message
    trace = service.read_trace(f"vatuta://traces/policy/construction/{result.invocation_id}")
    assert trace.stages[-1].errors[0]["code"] == "CREATION_FAILED"


def test_pre_creation_failure_is_recorded_in_trace(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """Input errors before creation are available in the persisted trace."""
    service = PolicyService(policy_config, mcp_servers)
    context = InvocationContext("pre-creation-test", operation="construction")
    error = ErrorDetail(code="INVALID_POLICY_INPUT", stage="input", message="Invalid input.")
    result = service.finalize_pre_creation(context, [error])
    trace = service.read_trace(f"vatuta://traces/policy/construction/{result.invocation_id}")
    assert trace.stages[-1].errors[0]["code"] == error.code


def test_successful_creation_writes_readable_trace(
    reference_control_dict: dict[str, Any], policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """A valid creation persists its trace before releasing the control."""
    control = reference_control_dict
    predictions = [
        Prediction(
            rules=[
                {
                    "rule_id": "approved-ticket",
                    "description": control["description"],
                    "excerpt": control["source"]["excerpt"],
                    "inferred_tags": [],
                }
            ]
        ),
        Prediction(parameters=control["parameters"]),
        Prediction(
            selected_tools=list(
                {
                    (item["server"], item["tool"]): {"server": item["server"], "tool": item["tool"]}
                    for item in draft_evidence(control)
                }.values()
            )
        ),
        Prediction(new_parameters={}, evidence=draft_evidence(control)),
        completeness_prediction(control),
        selection_prediction(control),
        Prediction(criterion=control["criterion"], criterion_tests=control["test_cases"]["criterion_tests"]),
    ]
    service = PolicyService(policy_config, mcp_servers, lm_provider=lambda role: None, server_factory=FakeMCPServer)
    request = PolicyCreateRequest(policy_text=control["source"]["excerpt"], policy_id="reference", trial_attempts=0)
    with patch("vatuta.policy.creation.run_signature", side_effect=predictions):
        result = asyncio.run(service.create(request))
    assert result.controls and not result.errors
    trace = service.read_trace(f"vatuta://traces/policy/construction/{result.invocation_id}")
    assert trace.invocation_id == result.invocation_id
    assert {stage.name for stage in trace.stages} >= {
        "decomposition",
        "policy_parameters",
        "tool_selection",
        "evidence_bindings",
        "selection_authoring",
    }


def test_invocation_context_notifies_stage_start_and_finish() -> None:
    """Stage listeners receive start ('running') and finish ('ok'/'error') events."""
    events: list[tuple[str, str, str]] = []
    ctx = InvocationContext(
        "listener-test",
        on_stage_change=lambda _c, stage, event: events.append((event, stage.name, stage.status)),
    )
    with ctx.stage("step_one"):
        pass
    assert events == [("start", "step_one", "running"), ("finish", "step_one", "ok")]


def test_incremental_trace_flushes_running_stage_before_completion(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """Attaching the trace writer persists running stages before the invocation completes."""
    service = PolicyService(policy_config, mcp_servers)
    ctx = InvocationContext("incremental-flush", operation="execution")
    service.attach_trace_writer(ctx)
    with ctx.stage("evidence", {"control_id": "demo"}):
        mid = service.read_trace("vatuta://traces/policy/execution/incremental-flush")
        assert mid.stages[0].status == "running"
    done = service.read_trace("vatuta://traces/policy/execution/incremental-flush")
    assert done.stages[0].status == "ok"


def test_redact_prompt_samples_toggle_controls_sensitive_signature_redaction() -> None:
    """Prompt sample redaction is enabled by default and can be disabled per invocation."""
    from dspy.utils.dummies import DummyLM

    from vatuta.policy.llm_runner import run_signature
    from vatuta.policy.signatures.evidence_discovery import EvidenceDiscoverySignature

    lm = DummyLM([{"done": False, "query": "evidence.items.title"}])
    default_ctx = InvocationContext("redact-default", operation="construction")
    with default_ctx.stage("evidence_discovery") as stage:
        run_signature(
            lm,
            EvidenceDiscoverySignature,
            stage=stage,
            rule={"id": "r1"},
            observations=[{"query": "q0", "result": "secret-data"}],
            available_evidence=[],
            available_parameters=[],
        )
    assert default_ctx.stages[0].llm_calls[0]["inputs"]["observations"] == "[TEXT_REDACTED]"
    assert default_ctx.stages[0].llm_calls[0]["response"]["query"] == "[TEXT_REDACTED]"

    open_ctx = InvocationContext("redact-disabled", operation="construction")
    open_ctx.redact_prompt_samples = False
    lm2 = DummyLM([{"done": False, "query": "evidence.items.title"}])
    with open_ctx.stage("evidence_discovery") as stage:
        run_signature(
            lm2,
            EvidenceDiscoverySignature,
            stage=stage,
            rule={"id": "r1"},
            observations=[{"query": "q0", "result": "visible-data"}],
            available_evidence=[],
            available_parameters=[],
        )
    assert open_ctx.stages[0].llm_calls[0]["inputs"]["observations"] == [{"query": "q0", "result": "visible-data"}]
    assert open_ctx.stages[0].llm_calls[0]["response"]["query"] == "evidence.items.title"
