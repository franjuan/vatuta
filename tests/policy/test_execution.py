"""Hermetic tests for inline policy execution."""

import asyncio
import logging
from typing import Any, Callable

import pytest

from tests.policy.fake_mcp_server import FakeMCPServer
from vatuta.mcp.config import MCPContainerConfig
from vatuta.policy.config import PolicyConfig
from vatuta.policy.evidence import EvidenceCollector
from vatuta.policy.execution import execute_controls
from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.policy_execute_request import PolicyExecuteRequest


def execute(
    request: PolicyExecuteRequest,
    config: PolicyConfig,
    servers: dict[str, MCPContainerConfig],
    factory: Callable[[MCPContainerConfig], Any] = FakeMCPServer,
    lm_provider: Callable[[], Any] | None = None,
) -> Any:
    """Execute a request with fake MCP servers and no LLM."""

    async def run() -> Any:
        def no_model() -> Any:
            raise AssertionError("The language model must not be initialized")

        async with EvidenceCollector(config, servers, factory) as collector:
            return await execute_controls(request, InvocationContext("test-id"), collector, lm_provider or no_model)

    return asyncio.run(run())


@pytest.mark.parametrize("result_filter", ["all", "violations"])
def test_reference_control_findings(
    reference_control: ControlDefinition,
    policy_config: PolicyConfig,
    mcp_servers: dict[str, MCPContainerConfig],
    result_filter: str,
) -> None:
    """PR 101 passes, 102 and 103 fail, and filters preserve provenance."""
    request = PolicyExecuteRequest.model_validate(
        {
            "controls": [reference_control],
            "parameters": {"repository": "example/project", "project": "EXAMPLE"},
            "result_filter": result_filter,
        }
    )
    result = execute(request, policy_config, mcp_servers)
    assert result.invocation_id == "test-id" and not result.errors
    control = result.results[0]
    assert control.source == reference_control.source
    assert control.parameters == {"repository": "example/project", "project": "EXAMPLE"}
    assert [(subject.id, subject.state) for subject in control.subjects] == (
        [("101", "COMPLIANT"), ("102", "NON_COMPLIANT"), ("103", "NON_COMPLIANT")]
        if result_filter == "all"
        else [("102", "NON_COMPLIANT"), ("103", "NON_COMPLIANT")]
    )
    assert all(subject.violation_message for subject in control.subjects if subject.state == "NON_COMPLIANT")


def test_execution_logs_control_status_without_evidence(
    reference_control: ControlDefinition,
    policy_config: PolicyConfig,
    mcp_servers: dict[str, MCPContainerConfig],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Execution emits progress and status without logging runtime input values."""
    request = PolicyExecuteRequest(
        controls=[reference_control], parameters={"repository": "private/repository", "project": "EXAMPLE"}
    )
    with caplog.at_level(logging.INFO, logger="vatuta.policy.execution"):
        result = execute(request, policy_config, mcp_servers)
    assert not result.errors
    assert "Policy execution started" in caplog.text and "status COMPLETED" in caplog.text
    assert "private/repository" not in caplog.text


def test_missing_parameters_stop_before_mcp(
    reference_control: ControlDefinition,
    policy_config: PolicyConfig,
    mcp_servers: dict[str, MCPContainerConfig],
) -> None:
    """Input errors are reported before starting any server."""
    result = execute(PolicyExecuteRequest(controls=[reference_control]), policy_config, mcp_servers)
    assert result.results == []
    assert {error.code for error in result.errors} == {"MISSING_PARAMETER"}
    assert not FakeMCPServer.registry


@pytest.mark.parametrize("result_filter", ["all", "violations"])
def test_missing_semantic_subject_path_keeps_error_under_both_filters(
    reference_control_dict: dict[str, Any],
    policy_config: PolicyConfig,
    mcp_servers: dict[str, MCPContainerConfig],
    result_filter: str,
) -> None:
    """Missing semantic projections are subject errors and do not invoke an LLM."""
    reference_control_dict["criterion"] = {
        "mode": "llm",
        "condition": "Complies",
        "deterministic_insufficiency": "Meaning",
        "subject_paths": ["/absent"],
        "violation_message": "Fix {id}",
    }
    control = ControlDefinition.model_validate(reference_control_dict)
    request = PolicyExecuteRequest.model_validate(
        {
            "controls": [control],
            "result_filter": result_filter,
            "parameters": {"repository": "example/project", "project": "EXAMPLE"},
        }
    )
    result = execute(request, policy_config, mcp_servers)
    assert [error.code for error in result.results[0].errors] == ["MISSING_SUBJECT_PATH"] * 3
    assert all("/absent" in error.message for error in result.results[0].errors)
    assert len(result.results[0].subjects) == (3 if result_filter == "all" else 0)


def test_mcp_timeout_stops_before_next_control(
    reference_control: ControlDefinition,
    policy_config: PolicyConfig,
    mcp_servers: dict[str, MCPContainerConfig],
) -> None:
    """A transport timeout stops the invocation with a global server-unavailable error."""
    second = reference_control.model_copy(update={"id": "other-control"})
    request = PolicyExecuteRequest(
        controls=[reference_control, second], parameters={"repository": "example/project", "project": "EXAMPLE"}
    )

    def factory(config: MCPContainerConfig) -> FakeMCPServer:
        return FakeMCPServer(config, fail_calls={"reference_prs": "timeout"})

    result = execute(request, policy_config, mcp_servers, factory)
    assert result.results == []
    assert result.errors[0].code == "MCP_SERVER_UNAVAILABLE"
    assert "reference" in result.errors[0].message
    assert FakeMCPServer.total_calls() == 1


@pytest.mark.parametrize("failure", ["timeout", "unavailable", "tool_error"])
@pytest.mark.parametrize("result_filter", ["violations", "all"])
def test_failure_after_completed_control_preserves_earlier_result(
    reference_control: ControlDefinition,
    policy_config: PolicyConfig,
    mcp_servers: dict[str, MCPContainerConfig],
    failure: str,
    result_filter: str,
) -> None:
    """A later outage or tool error retains previous findings and isolates subsequent work."""
    from vatuta.policy.models.argument_binding import ArgumentBinding

    second = reference_control.model_copy(deep=True, update={"id": "other-control"})
    second.evidence[0].arguments["repository"] = ArgumentBinding(literal="other/project")
    third = reference_control.model_copy(deep=True, update={"id": "third-control"})

    class FailingSecondServer(FakeMCPServer):
        async def call_tool(self, name: str, arguments: Any = None) -> Any:
            """Fail only the second repository's call."""
            if name == "reference_prs" and arguments.get("repository") == "other/project":
                self.fail_calls[name] = failure
            else:
                self.fail_calls.pop(name, None)
            return await super().call_tool(name, arguments)

    request = PolicyExecuteRequest.model_validate(
        {
            "controls": [reference_control, second, third],
            "parameters": {"repository": "example/project", "project": "EXAMPLE"},
            "result_filter": result_filter,
        }
    )
    result = execute(request, policy_config, mcp_servers, FailingSecondServer)
    assert result.results[0].control_id == reference_control.id
    if failure in {"timeout", "unavailable"}:
        assert len(result.results) == 1 and result.errors[0].code == "MCP_SERVER_UNAVAILABLE"
    else:
        assert len(result.results) == 3 and result.results[1].outcome == "ERROR"
        assert result.results[2].control_id == "third-control" and not result.errors


def test_empty_and_duplicate_control_lists_fail_before_mcp(
    reference_control: ControlDefinition,
    policy_config: PolicyConfig,
    mcp_servers: dict[str, MCPContainerConfig],
) -> None:
    """Empty and duplicate control requests produce request-level errors."""
    for controls in ([], [reference_control, reference_control]):
        result = execute(PolicyExecuteRequest(controls=controls), policy_config, mcp_servers)
        assert result.results == [] and result.errors
    assert not FakeMCPServer.registry


def test_incompatible_and_invalid_parameters_fail_before_mcp(
    reference_control: ControlDefinition, policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """Conflicting declarations and schema violations never start an MCP server."""
    conflicting = reference_control.model_copy(deep=True, update={"id": "other-control"})
    conflicting.parameters["repository"].value_schema = {"type": "integer"}
    request = PolicyExecuteRequest(
        controls=[reference_control, conflicting], parameters={"repository": "example/project", "project": "EXAMPLE"}
    )
    assert execute(request, policy_config, mcp_servers).errors[0].code == "PARAMETER_CONFLICT"
    request = PolicyExecuteRequest(controls=[reference_control], parameters={"repository": 3, "project": "EXAMPLE"})
    assert execute(request, policy_config, mcp_servers).errors[0].code == "INVALID_PARAMETER_VALUE"
    assert not FakeMCPServer.registry


def test_semantic_provider_failure_is_isolated_to_subject(reference_control_dict: dict[str, Any]) -> None:
    """Model initialization failures produce subject errors rather than crashing an invocation."""
    from vatuta.policy.execution import _evaluate_subject

    reference_control_dict["criterion"] = {
        "mode": "llm",
        "condition": "Complies",
        "deterministic_insufficiency": "Meaning required",
        "subject_paths": ["/title"],
        "violation_message": "Fix {id}",
    }
    control = ControlDefinition.model_validate(reference_control_dict)

    def broken_provider() -> Any:
        raise RuntimeError("sensitive model detail")

    result, errors = _evaluate_subject(
        control, {"id": "1", "descriptive_id": "PR", "title": "title"}, {}, None, broken_provider
    )
    assert result.state == "ERROR" and errors[0].code == "CRITERION_ERROR"
    assert "sensitive model detail" not in errors[0].message


def test_invalid_cel_is_a_criterion_error_for_each_subject(
    reference_control_dict: dict[str, Any], policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """A malformed deterministic criterion does not masquerade as a selection failure."""
    reference_control_dict["criterion"]["expression"] = "("
    control = ControlDefinition.model_validate(reference_control_dict)
    request = PolicyExecuteRequest(
        controls=[control], parameters={"repository": "example/project", "project": "EXAMPLE"}, result_filter="all"
    )
    result = execute(request, policy_config, mcp_servers)
    assert [item.state for item in result.results[0].subjects] == ["ERROR", "ERROR", "ERROR"]
    assert [error.code for error in result.results[0].errors] == ["CRITERION_ERROR"] * 3


def test_invalid_and_duplicate_selection_subjects_are_isolated(
    reference_control_dict: dict[str, Any], policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """Invalid and duplicate selected subjects are skipped while valid unique subjects are evaluated."""
    reference_control_dict["selection"] = (
        '[{"id":"1","descriptive_id":"PR1","ticket_status":"Approved"},'
        '{"id":" ","descriptive_id":"invalid"},'
        '{"id":"1","descriptive_id":"duplicate"},'
        '{"id":"2","descriptive_id":"PR2","ticket_status":"Pending"}]'
    )
    control = ControlDefinition.model_validate(reference_control_dict)
    request = PolicyExecuteRequest(
        controls=[control], parameters={"repository": "example/project", "project": "EXAMPLE"}, result_filter="all"
    )
    result = execute(request, policy_config, mcp_servers)
    assert [(item.id, item.state) for item in result.results[0].subjects] == [
        ("1", "COMPLIANT"),
        ("2", "NON_COMPLIANT"),
    ]
    assert [(error.code, error.selection_index) for error in result.results[0].errors] == [
        ("INVALID_SUBJECT", 1),
        ("DUPLICATE_SUBJECT_ID", 2),
    ]


def test_incomplete_control_does_not_poison_cached_evidence(
    reference_control: ControlDefinition, policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """The next control can accept a cached response rejected by another rule."""
    incomplete = reference_control.model_copy(deep=True, update={"id": "partial-pr-list"})
    incomplete.evidence[0].complete_when = "$count(data.items) = 4"
    request = PolicyExecuteRequest(
        controls=[incomplete, reference_control],
        parameters={"repository": "example/project", "project": "EXAMPLE"},
        result_filter="all",
    )

    result = execute(request, policy_config, mcp_servers)

    failed, succeeded = result.results
    assert failed.outcome == "ERROR" and failed.errors[0].code == "EVIDENCE_INCOMPLETE"
    assert not failed.subjects
    assert not succeeded.errors and len(succeeded.subjects) == 3
    assert [name for name, _ in FakeMCPServer.registry[0].calls] == ["reference_prs", "reference_issues"]


@pytest.mark.parametrize(
    "selection,outcome",
    [("[]", "NOT_APPLICABLE"), ("evidence.missing", "NOT_APPLICABLE"), ("null", "ERROR"), ("42", "ERROR")],
)
def test_selection_empty_null_and_scalar_have_distinct_outcomes(
    reference_control: ControlDefinition,
    policy_config: PolicyConfig,
    mcp_servers: dict[str, MCPContainerConfig],
    selection: str,
    outcome: str,
) -> None:
    """Missing or empty selections are inapplicable; root null and scalars are errors."""
    control = reference_control.model_copy(update={"selection": selection})
    request = PolicyExecuteRequest(
        controls=[control], parameters={"repository": "example/project", "project": "EXAMPLE"}
    )
    result = execute(request, policy_config, mcp_servers)
    assert result.results[0].outcome == outcome
    assert not result.results[0].subjects


def test_message_render_error_is_isolated_per_subject(
    reference_control_dict: dict[str, Any], policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """A missing message field affects only non-compliant subjects and never invokes a model."""
    reference_control_dict["criterion"]["violation_message"] = "Fix {missing}"
    control = ControlDefinition.model_validate(reference_control_dict)
    request = PolicyExecuteRequest(
        controls=[control], parameters={"repository": "example/project", "project": "EXAMPLE"}, result_filter="all"
    )
    result = execute(request, policy_config, mcp_servers)
    assert [item.state for item in result.results[0].subjects] == ["COMPLIANT", "ERROR", "ERROR"]
    assert [error.code for error in result.results[0].errors] == ["VIOLATION_MESSAGE_RENDER_ERROR"] * 2


def test_semantic_violation_message_uses_original_subject(reference_control_dict: dict[str, Any]) -> None:
    """Semantic findings render fields from the original subject, including fields outside the projection."""
    from unittest.mock import patch

    from vatuta.policy.execution import _evaluate_subject

    reference_control_dict["criterion"] = {
        "mode": "llm",
        "condition": "Complies",
        "subject_paths": ["/title"],
        "deterministic_insufficiency": "Meaning required",
        "violation_message": "Fix {private_id}",
    }
    control = ControlDefinition.model_validate(reference_control_dict)
    subject = {"id": "1", "descriptive_id": "PR", "title": "text", "private_id": "ABC"}
    with patch("vatuta.policy.execution.evaluate_semantic", return_value=False):
        result, errors = _evaluate_subject(control, subject, {}, None, lambda: None)
    assert not errors and result.violation_message == "Fix ABC"


@pytest.mark.parametrize("result_filter", ["all", "violations"])
def test_missing_semantic_path_does_not_prevent_other_subjects(
    reference_control_dict: dict[str, Any],
    policy_config: PolicyConfig,
    mcp_servers: dict[str, MCPContainerConfig],
    result_filter: str,
) -> None:
    """Only the subject missing a projected field skips the model call."""
    from unittest.mock import patch

    reference_control_dict["selection"] = (
        '[{"id":"1","descriptive_id":"PR1"}, {"id":"2","descriptive_id":"PR2","title":"ok"}]'
    )
    reference_control_dict["criterion"] = {
        "mode": "llm",
        "condition": "Complies",
        "subject_paths": ["/title"],
        "deterministic_insufficiency": "Meaning required",
        "violation_message": "Fix {id}",
    }
    control = ControlDefinition.model_validate(reference_control_dict)
    request = PolicyExecuteRequest.model_validate(
        {
            "controls": [control],
            "result_filter": result_filter,
            "parameters": {"repository": "example/project", "project": "EXAMPLE"},
        }
    )
    with patch("vatuta.policy.execution.evaluate_semantic", return_value=True) as model:
        result = execute(request, policy_config, mcp_servers, lm_provider=lambda: None)
    assert model.call_count == 1
    assert result.results[0].errors[0].code == "MISSING_SUBJECT_PATH"
    assert result.results[0].errors[0].subject_id == "1"
    assert [(item.id, item.state) for item in result.results[0].subjects] == (
        [("1", "ERROR"), ("2", "COMPLIANT")] if result_filter == "all" else []
    )


@pytest.mark.parametrize("result_filter", ["all", "violations"])
def test_server_connection_failure_preserves_prior_control(
    reference_control: ControlDefinition,
    policy_config: PolicyConfig,
    mcp_servers: dict[str, MCPContainerConfig],
    result_filter: str,
) -> None:
    """A later server failing to connect stops work and keeps earlier results."""
    second = reference_control.model_copy(deep=True, update={"id": "other-control"})
    second.evidence[0].server = "down"
    mcp_servers["down"] = mcp_servers["reference"].model_copy(update={"name": "down"})
    policy_config.evidence_tools["down"] = ["reference_prs"]

    def factory(config: MCPContainerConfig) -> FakeMCPServer:
        return FakeMCPServer(config, fail_calls={"start": "unavailable"} if config.name == "down" else None)

    request = PolicyExecuteRequest.model_validate(
        {
            "controls": [reference_control, second],
            "result_filter": result_filter,
            "parameters": {"repository": "example/project", "project": "EXAMPLE"},
        }
    )
    result = execute(request, policy_config, mcp_servers, factory)
    assert len(result.results) == 1 and result.results[0].control_id == reference_control.id
    assert result.errors[0].code == "MCP_SERVER_UNAVAILABLE" and "down" in result.errors[0].message
