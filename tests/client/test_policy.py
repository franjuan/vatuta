"""Policy CLI tests for local query and startup behavior."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import yaml
from typer.testing import CliRunner

from vatuta.client.client import app
from vatuta.models.config import ConfigLoader
from vatuta.policy.files import save_controls
from vatuta.policy.models.client_control_query_result import ClientControlQueryResult
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.control_result import ControlResult
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_create_result import PolicyCreateResult
from vatuta.policy.models.policy_execute_result import PolicyExecuteResult


@pytest.fixture
def reference_control() -> ControlDefinition:
    """Load the provider-neutral reference control."""
    path = Path("specs/002-policy-checker/contracts/reference-control.yaml")
    return ControlDefinition.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def test_create_query_execute_and_read_trace(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """The CLI can create, discover and execute a control with readable traces for both operations."""
    from dspy import Prediction

    from tests.policy.fake_mcp_server import (
        FakeMCPServer,
        completeness_prediction,
        draft_evidence,
        selection_prediction,
    )
    from vatuta.policy.service import PolicyService

    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    config.policy.trace_directory = str(tmp_path / "traces")
    data = reference_control.model_dump(mode="json")
    predictions = [
        Prediction(
            rules=[
                {
                    "rule_id": data["source"]["rule"],
                    "description": data["description"],
                    "excerpt": data["source"]["excerpt"],
                    "inferred_tags": [],
                }
            ]
        ),
        Prediction(parameters=data["parameters"]),
        Prediction(
            selected_tools=list(
                {
                    (item["server"], item["tool"]): {"server": item["server"], "tool": item["tool"]}
                    for item in draft_evidence(data)
                }.values()
            )
        ),
        Prediction(new_parameters={}, evidence=draft_evidence(data)),
        completeness_prediction(data),
        selection_prediction(data),
        Prediction(criterion=data["criterion"], criterion_tests=data["test_cases"]["criterion_tests"]),
    ]
    service = PolicyService(config.policy, config.mcp_servers, lambda role: None, FakeMCPServer)
    controls = tmp_path / "controls"
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy._service", return_value=service),
        patch("vatuta.policy.creation.run_signature", side_effect=predictions),
    ):
        runner = CliRunner()
        created = runner.invoke(
            app,
            [
                "policy",
                "create",
                "--policy-text",
                data["source"]["excerpt"],
                "--policy-id",
                data["source"]["policy"],
                "--trial-attempts",
                "0",
                "--output-dir",
                str(controls),
            ],
        )
        queried = runner.invoke(app, ["policy", "query", "--controls-dir", str(controls)])
        executed = runner.invoke(
            app,
            [
                "policy",
                "execute",
                "--controls-dir",
                str(controls),
                "--parameters",
                '{"repository":"example/project","project":"EXAMPLE"}',
            ],
        )
    assert created.exit_code == queried.exit_code == executed.exit_code == 0
    assert json.loads(queried.stdout)["controls"]
    for operation, result in (("construction", created), ("execution", executed)):
        invocation_id = json.loads(result.stdout)["invocation_id"]
        assert service.read_trace(f"vatuta://traces/policy/{operation}/{invocation_id}").invocation_id == invocation_id


def test_check_selection_is_scoped_and_confirmed(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """Guided CLI selection stays within the requested file and persists a shared execution trace."""
    from dspy import Prediction

    from tests.policy.fake_mcp_server import FakeMCPServer
    from vatuta.policy.service import PolicyService

    save_controls([reference_control], tmp_path / "allowed")
    (tmp_path / "broken.yaml").write_text("invalid: [", encoding="utf-8")
    path = f"allowed/{reference_control.id}.yaml"
    answers = [
        Prediction(done=False, query={}),
        Prediction(done=True, selected_controls=[{"file": path, "id": reference_control.id}]),
        Prediction(values={"repository": "example/project", "project": "EXAMPLE"}),
    ]
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    config.policy.trace_directory = str(tmp_path / "traces")
    service = PolicyService(config.policy, config.mcp_servers, lambda role: None, FakeMCPServer)
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy._service", return_value=service),
        patch("vatuta.policy.agent.run_signature", side_effect=answers),
    ):
        result = CliRunner().invoke(
            app, ["policy", "check", "Check this", "--controls-dir", str(tmp_path), "--control", path]
        )
    assert result.exit_code == 0, result.output
    invocation_id = json.loads(result.stdout)["invocation_id"]
    trace = service.read_trace(f"vatuta://traces/policy/execution/{invocation_id}")
    assert {stage.name for stage in trace.stages} >= {"check_control_query", "check_parameter_extraction", "criterion"}


def test_execute_cli_persists_trace_on_server_outage(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """A required-server outage returns a readable trace for the failed CLI invocation."""
    from tests.policy.fake_mcp_server import FakeMCPServer
    from vatuta.policy.service import PolicyService

    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    config.policy.trace_directory = str(tmp_path / "traces")
    controls = tmp_path / "controls"
    save_controls([reference_control], controls)

    def server(server_config: Any) -> FakeMCPServer:
        return FakeMCPServer(server_config, fail_calls={"reference_prs": "timeout"})

    service = PolicyService(config.policy, config.mcp_servers, server_factory=server)
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy._service", return_value=service),
    ):
        result = CliRunner().invoke(
            app,
            [
                "policy",
                "execute",
                "--controls-dir",
                str(controls),
                "--parameters",
                '{"repository":"example/project","project":"EXAMPLE"}',
            ],
        )
    payload = json.loads(result.stdout)
    assert result.exit_code == 1 and payload["errors"][0]["code"] == "MCP_SERVER_UNAVAILABLE"
    trace = service.read_trace(f"vatuta://traces/policy/execution/{payload['invocation_id']}")
    assert trace.stages[-1].errors[0]["code"] == "MCP_SERVER_UNAVAILABLE"


def test_execute_cli_preserves_completed_results_if_outage_and_trace_write_fail(
    reference_control: ControlDefinition, tmp_path: Path
) -> None:
    """A failed trace write preserves both the server outage and completed control results."""
    from vatuta.policy.service import PolicyService

    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    save_controls([reference_control], tmp_path)
    service = PolicyService(config.policy, config.mcp_servers)
    completed = ControlResult(
        control_id=reference_control.id, source=reference_control.source, parameters={}, evaluation_mode="deterministic"
    )

    async def execute(request: Any, context: Any, *args: Any) -> PolicyExecuteResult:
        return PolicyExecuteResult(
            invocation_id=context.invocation_id,
            results=[completed],
            errors=[ErrorDetail(code="MCP_SERVER_UNAVAILABLE", stage="evidence", message="Unavailable.")],
        )

    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy._service", return_value=service),
        patch("vatuta.policy.service.execute_controls", side_effect=execute),
        patch("vatuta.policy.service.write_trace", side_effect=OSError("disk error")),
    ):
        result = CliRunner().invoke(app, ["policy", "execute", "--controls-dir", str(tmp_path)])
    payload = json.loads(result.stdout)
    assert result.exit_code == 1 and payload["results"][0]["control_id"] == reference_control.id
    assert [error["code"] for error in payload["errors"]] == ["MCP_SERVER_UNAVAILABLE", "TRACE_WRITE_FAILED"]


def test_policy_query_skips_provider_preflight(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """A local query does not validate or initialize language model providers."""
    save_controls([reference_control], tmp_path)
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.client._run_preflight_validation") as preflight,
    ):
        result = CliRunner().invoke(app, ["policy", "query", "--controls-dir", str(tmp_path), "--format", "json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["controls"][0]["id"] == reference_control.id
    preflight.assert_not_called()


def test_policy_query_reports_empty_selection(tmp_path: Path) -> None:
    """No matching controls produces a structured input error."""
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
    ):
        result = CliRunner().invoke(app, ["policy", "query", "--controls-dir", str(tmp_path), "--format", "json"])
    assert result.exit_code == 2
    assert json.loads(result.stdout)["errors"][0]["code"] == "NO_CONTROLS_MATCHED"


def test_policy_query_runs_without_config_file_using_xdg_defaults(
    reference_control: ControlDefinition, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Policy query succeeds with zero config files by resolving XDG controls directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    for key in ("VATUTA_CONFIG", "VATUTA_CONTROLS_DIR", "VATUTA_TRACE_DIR", "VATUTA_HOME"):
        monkeypatch.delenv(key, raising=False)

    controls_dir = tmp_path / "xdg-data" / "vatuta" / "controls"
    save_controls([reference_control], controls_dir)
    result = CliRunner().invoke(app, ["policy", "query", "--format", "json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["controls"][0]["id"] == reference_control.id
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "logs").exists()


def test_policy_query_selectors_and_projection(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """Query selectors filter local controls while stdout retains the query result contract."""
    save_controls([reference_control], tmp_path)
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    arguments = [
        "policy",
        "query",
        "--controls-dir",
        str(tmp_path),
        "--id",
        reference_control.id,
        "--policy-id",
        reference_control.source.policy,
        "--projection",
        "id",
        "--no-merged-parameters",
    ]
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
    ):
        result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    parsed = ClientControlQueryResult.model_validate(payload)
    assert parsed.controls == [{"file": f"{reference_control.id}.yaml", "id": reference_control.id}]
    assert "merged_parameters" not in payload
    assert "Policy invocation: " in result.stderr


def test_query_reports_distinct_invocation_ids_even_on_invalid_options(tmp_path: Path) -> None:
    """Standalone queries report different IDs, including command-line parse failures."""
    import re

    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
    ):
        runner = CliRunner()
        first = runner.invoke(app, ["policy", "query", "--controls-dir", str(tmp_path)])
        second = runner.invoke(app, ["policy", "query", "--unknown-option"])
    first_id = re.search(r"Policy invocation: ([0-9a-f]+)", first.stderr)
    second_id = re.search(r"Policy invocation: ([0-9a-f]+)", second.stderr)
    assert first_id and second_id and first_id.group(1) != second_id.group(1)


@pytest.mark.parametrize("code", ["TRACE_WRITE_FAILED", "MCP_SERVER_UNAVAILABLE"])
def test_policy_create_does_not_write_on_service_failure(tmp_path: Path, code: str) -> None:
    """Trace failures and MCP outages prevent writing generated YAML."""
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    failure = PolicyCreateResult(
        invocation_id="id",
        errors=[ErrorDetail(code=code, stage="construction", message="Creation failed.")],
    )
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy.PolicyService") as service,
    ):
        service.return_value.create = AsyncMock(return_value=failure)
        result = CliRunner().invoke(
            app, ["policy", "create", "--policy-text", "A rule.", "--output-dir", str(tmp_path), "--format", "json"]
        )
    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["errors"][0]["code"] == code
    assert not list(tmp_path.glob("*.yaml"))


@pytest.mark.parametrize("filename,content", [("policy.pdf", b"A rule."), ("policy.txt", b"\xff")])
def test_policy_create_rejects_invalid_files_before_model_use(tmp_path: Path, filename: str, content: bytes) -> None:
    """Unsupported extensions and non-UTF-8 input fail before service creation is called."""
    path = tmp_path / filename
    path.write_bytes(content)
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    failure = PolicyCreateResult(
        invocation_id="id", errors=[ErrorDetail(code="INVALID_POLICY_INPUT", stage="input", message="Invalid file.")]
    )
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy.PolicyService") as service,
    ):
        service.return_value.finalize_pre_creation.return_value = failure
        service.return_value.create = AsyncMock()
        result = CliRunner().invoke(app, ["policy", "create", "--policy-file", str(path)])
    assert result.exit_code == 2
    assert json.loads(result.stdout)["errors"][0]["code"] == "INVALID_POLICY_INPUT"
    service.return_value.create.assert_not_called()


def test_policy_create_rejects_invalid_format_before_model_use() -> None:
    """Unsupported output formats fail before invoking the creation service."""
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    failure = PolicyCreateResult(
        invocation_id="id", errors=[ErrorDetail(code="INVALID_POLICY_INPUT", stage="input", message="Invalid format.")]
    )
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy.PolicyService") as service,
    ):
        service.return_value.finalize_pre_creation.return_value = failure
        service.return_value.create = AsyncMock()
        result = CliRunner().invoke(app, ["policy", "create", "--policy-text", "A rule.", "--format", "yaml"])
    assert result.exit_code == 2
    assert json.loads(result.stdout)["errors"][0]["code"] == "INVALID_POLICY_INPUT"
    service.return_value.create.assert_not_called()


@pytest.mark.parametrize("inline", [True, False])
def test_policy_create_forwards_options_and_writes_nested_output(
    reference_control: ControlDefinition, tmp_path: Path, inline: bool
) -> None:
    """Creation forwards UTF-8 policy options and saves the validated service result."""
    path = tmp_path / "policy.md"
    path.write_text("A policy rule.", encoding="utf-8")
    output = tmp_path / "nested" / "controls"
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    created = PolicyCreateResult(invocation_id="id", controls=[reference_control])
    source = ["--policy-text", "A policy rule."] if inline else ["--policy-file", str(path)]
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy.PolicyService") as service,
    ):
        service.return_value.create = AsyncMock(return_value=created)
        result = CliRunner().invoke(
            app,
            [
                "policy",
                "create",
                *source,
                "--policy-id",
                "policy",
                "--tag",
                "security",
                "--construction-context",
                "context",
                "--trial-attempts",
                "0",
                "--output-dir",
                str(output),
            ],
        )
    assert result.exit_code == 0, result.output
    request = service.return_value.create.await_args.args[0]
    assert (
        request.policy_text,
        request.policy_id,
        request.tags,
        request.construction_context,
        request.trial_attempts,
    ) == ("A policy rule.", "policy", ["security"], "context", 0)
    assert (output / f"{reference_control.id}.yaml").is_file()


def test_policy_execute_reads_parameter_file_and_preserves_outage(
    reference_control: ControlDefinition, tmp_path: Path
) -> None:
    """Execution forwards JSON file parameters and reports an MCP outage."""
    save_controls([reference_control], tmp_path)
    arguments = tmp_path / "parameters.json"
    arguments.write_text('{"repository":"example/project","project":"EXAMPLE"}', encoding="utf-8")
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    failure = PolicyExecuteResult(
        invocation_id="id", errors=[ErrorDetail(code="MCP_SERVER_UNAVAILABLE", stage="evidence", message="Unavailable")]
    )
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy.PolicyService") as service,
    ):
        service.return_value.execute = AsyncMock(return_value=failure)
        result = CliRunner().invoke(
            app,
            [
                "policy",
                "execute",
                "--controls-dir",
                str(tmp_path),
                "--parameters",
                f"@{arguments}",
                "--result-filter",
                "all",
                "--format",
                "json",
            ],
        )
    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["errors"][0]["code"] == "MCP_SERVER_UNAVAILABLE"
    request = service.return_value.execute.call_args.args[0]
    assert request.parameters["project"] == "EXAMPLE" and request.result_filter == "all"


def test_guided_check_persists_preexecution_failure(tmp_path: Path) -> None:
    """Guided failures before execution still persist the invocation trace."""
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    failure = PolicyExecuteResult(
        invocation_id="id",
        errors=[ErrorDetail(code="CONTROL_SELECTION_INCOMPLETE", stage="check_rule_selection", message="Incomplete")],
    )
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy.PolicyService") as service,
        patch("vatuta.client.policy.guided_check", new_callable=AsyncMock, return_value=failure),
    ):
        service.return_value.finalize_pre_execution.return_value = failure
        result = CliRunner().invoke(
            app, ["policy", "check", "Check the policy", "--controls-dir", str(tmp_path), "--format", "json"]
        )
    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["errors"][0]["code"] == "CONTROL_SELECTION_INCOMPLETE"
    service.return_value.finalize_pre_execution.assert_called_once()


def test_missing_parameters_rejects_before_external_calls(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """Inline execution with missing parameters writes a trace without starting MCP or an LLM."""
    save_controls([reference_control], tmp_path / "controls")
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    config.policy.trace_directory = str(tmp_path / "traces")
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.policy.evidence.MCPServer.start") as start,
        patch("vatuta.client.policy.LLMProviderManager") as provider,
    ):
        result = CliRunner().invoke(
            app, ["policy", "execute", "--controls-dir", str(tmp_path / "controls"), "--format", "json"]
        )
    assert result.exit_code == 2, result.output
    payload = json.loads(result.stdout)
    assert {error["code"] for error in payload["errors"]} == {"MISSING_PARAMETER"}
    assert (tmp_path / "traces" / "execution" / payload["invocation_id"] / "trace.json").exists()
    start.assert_not_called()
    provider.assert_not_called()


def test_policy_json_output_is_separate_from_logging(reference_control: ControlDefinition, tmp_path: Path) -> None:
    """Policy diagnostics use stderr while stdout remains one JSON response."""
    import logging

    save_controls([reference_control], tmp_path)
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")

    async def execute(request: Any, context: Any) -> PolicyExecuteResult:
        logging.getLogger("vatuta.policy.evidence").info("safe policy status")
        return PolicyExecuteResult(invocation_id=context.invocation_id)

    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.policy.PolicyService") as service,
    ):
        service.return_value.execute.side_effect = execute
        result = CliRunner().invoke(app, ["policy", "execute", "--controls-dir", str(tmp_path), "--format", "json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["results"] == []
    assert "safe policy status" in result.stderr and "safe policy status" not in result.stdout


@pytest.mark.parametrize("command", ["execute", "check"])
def test_cli_outage_keeps_completed_results(reference_control: ControlDefinition, tmp_path: Path, command: str) -> None:
    """Inline and guided execution report outage while retaining earlier completed controls."""
    save_controls([reference_control], tmp_path)
    config = ConfigLoader.load("tests/fixtures/policy/vatuta.yaml")
    completed = ControlResult(
        control_id=reference_control.id,
        source=reference_control.source,
        parameters={"repository": "repo", "project": "P"},
        evaluation_mode="deterministic",
    )

    async def execute(request: Any, context: Any) -> PolicyExecuteResult:
        return PolicyExecuteResult(
            invocation_id=context.invocation_id,
            results=[completed],
            errors=[ErrorDetail(code="MCP_SERVER_UNAVAILABLE", stage="evidence", message="MCP server unavailable")],
        )

    async def guided(prompt: Any, root: Any, config: Any, context: Any, lm: Any, dispatch: Any, *args: Any) -> Any:
        return await dispatch(None, context)

    args = ["policy", command]
    if command == "check":
        args.append("Check these controls")
    args += ["--controls-dir", str(tmp_path), "--format", "json"]
    if command == "execute":
        args += ["--parameters", '{"repository":"repo","project":"P"}']
    with (
        patch("vatuta.client.client.ConfigLoader.load", return_value=config),
        patch("vatuta.client.client.setup_logging"),
        patch("vatuta.client.policy.PolicyService") as service,
        patch("vatuta.client.policy.guided_check", side_effect=guided),
    ):
        service.return_value.execute.side_effect = execute
        result = CliRunner().invoke(app, args)
    payload = json.loads(result.stdout)
    assert result.exit_code == 1 and payload["results"][0]["control_id"] == reference_control.id
    assert payload["errors"][0]["code"] == "MCP_SERVER_UNAVAILABLE"
